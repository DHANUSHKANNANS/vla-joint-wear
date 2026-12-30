"""Scripted pick-and-place expert: inverse kinematics plus smooth waypoints."""
import numpy as np
import mujoco
from env import BOWL, HALF, COLOURS

HOME = np.array([0, 0, 0, -1.5708, 0, 1.5708, -0.7853])
TIP = np.array([0.0, 0.0, 0.103])              # fingertip point in the hand frame
OPEN, CLOSED = 255.0, 0.0

def ik(model, scratch, target, q0, iters=100):
    """Damped least squares IK with the gripper pointing straight down."""
    q = q0.copy()
    hand = model.body("hand").id
    down = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float)
    for _ in range(iters):
        scratch.qpos[:7] = q
        mujoco.mj_kinematics(model, scratch)
        mujoco.mj_comPos(model, scratch)
        R = scratch.xmat[hand].reshape(3, 3)
        p = scratch.xpos[hand] + R @ TIP
        err_p = target - p
        err_r = 0.5 * sum(np.cross(R[:, i], down[:, i]) for i in range(3))
        err = np.concatenate([err_p, err_r])
        if np.linalg.norm(err) < 1e-4:
            break
        jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        mujoco.mj_jac(model, scratch, jp, jr, p, hand)
        J = np.vstack([jp[:, :7], jr[:, :7]])
        q += J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), err)
        q = np.clip(q, model.jnt_range[:7, 0], model.jnt_range[:7, 1])
    return q

def reset(model, data, rng):
    """Home the arm and scatter the three blocks without overlap."""
    mujoco.mj_resetData(model, data)
    data.qpos[:7] = HOME
    data.qpos[7:9] = 0.04
    data.ctrl[:7] = HOME
    data.ctrl[7] = OPEN
    placed = []
    for name in COLOURS:
        while True:
            xy = rng.uniform([0.38, -0.05], [0.60, 0.25])
            if all(np.linalg.norm(xy - p) > 0.085 for p in placed):
                break
        placed.append(xy)
        adr = model.jnt_qposadr[model.body(name).jntadr[0]]
        data.qpos[adr:adr + 7] = [xy[0], xy[1], HALF, 1, 0, 0, 0]
        model.body_mass[model.body(name).id] = rng.uniform(0.03, 0.10)
    mujoco.mj_forward(model, data)

def run_episode(model, data, colour, rng, frame_cb=None, on_step=None, shake=0.0):
    """Pick the named block and place it in the tray. Returns (success, log)."""
    reset(model, data, rng)
    scratch = mujoco.MjData(model)
    block = data.body(colour).xpos.copy()
    above_b = np.array([block[0], block[1], 0.18])
    grasp = np.array([block[0], block[1], HALF])
    above_t = np.array([BOWL[0], BOWL[1], 0.22])
    drop = np.array([BOWL[0], BOWL[1], 0.07])
    # (target, gripper, seconds)
    plan = [(above_b, OPEN, 1.2), (grasp, OPEN, 0.9), (grasp, CLOSED, 0.6),
            (above_b, CLOSED, 0.8), (above_t, CLOSED, 1.4), (drop, CLOSED, 0.9),
            (drop, OPEN, 0.5), (above_t, OPEN, 0.8)]
    q_cmd = HOME.copy()
    log = {"q_cmd": [], "q": [], "torque": []}
    every = 40                                  # 50 Hz control (timestep 0.5 ms)
    noise = 0.0005                              # encoder noise (rad)
    offset = np.zeros(7)                        # disturbance, so demos show recovery
    for target, grip, seconds in plan:
        q_goal = ik(model, scratch, target, q_cmd)
        start, n = q_cmd.copy(), int(seconds / model.opt.timestep / every)
        for t in range(n):
            s = min(1.0, (t + 1) / (0.8 * n))
            s = s * s * (3 - 2 * s)             # smooth start and stop
            q_cmd = start + s * (q_goal - start)
            if on_step:
                on_step(data, q_cmd, grip)
            if shake:
                offset = 0.95 * offset + rng.normal(0, shake * 0.31, 7)
            data.ctrl[:7], data.ctrl[7] = q_cmd + offset, grip
            mujoco.mj_step(model, data, every)
            log["q_cmd"].append(q_cmd.copy())
            log["q"].append(data.qpos[:7] + rng.normal(0, noise, 7))
            log["torque"].append(data.actuator_force[:7].copy())
            if frame_cb:
                frame_cb(data)
    p = data.body(colour).xpos
    success = bool(np.all(np.abs(p[:2] - BOWL[:2]) < 0.075) and p[2] < 0.08)
    return success, {k: np.array(v) for k, v in log.items()}
