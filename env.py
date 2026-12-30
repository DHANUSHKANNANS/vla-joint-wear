"""Panda pick-and-place scene with an adjustable worn joint."""
import os
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
COLOURS = {"red": (0.85, 0.1, 0.1, 1), "green": (0.1, 0.7, 0.2, 1), "blue": (0.1, 0.3, 0.9, 1)}
BOWL = np.array([0.45, -0.28, 0.0])
HALF = 0.022                                   # block half-size (m)

def build_model():
    spec = mujoco.MjSpec.from_file(os.path.join(HERE, "panda", "panda.xml"))
    w = spec.worldbody
    w.add_light(pos=[0.5, 0, 1.8], dir=[0, 0, -1])
    w.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.1], rgba=[0.8, 0.8, 0.78, 1])
    for name, rgba in COLOURS.items():
        b = w.add_body(name=name, pos=[0.5, 0, HALF])
        b.add_freejoint()
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[HALF] * 3, rgba=rgba,
                   mass=0.05, friction=[1.5, 0.02, 0.001], condim=4)
    # a square tray that acts as the bowl
    for dx, dy, sx, sy in [(0.08, 0, 0.005, 0.085), (-0.08, 0, 0.005, 0.085),
                           (0, 0.08, 0.085, 0.005), (0, -0.08, 0.085, 0.005)]:
        w.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[sx, sy, 0.02],
                   pos=[BOWL[0] + dx, BOWL[1] + dy, 0.02], rgba=[0.9, 0.8, 0.4, 1])
    cam = w.add_camera(name="front", pos=[1.45, -0.55, 0.85], fovy=54)
    cam.mode = mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY
    w.add_body(name="look", pos=[0.4, -0.05, 0.15])
    cam.targetbody = "look"
    work = w.add_camera(name="work", pos=[1.12, 0.0, 0.72], fovy=40)
    work.mode = mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY
    w.add_body(name="table_centre", pos=[0.47, -0.03, 0.02])
    work.targetbody = "table_centre"
    for body in spec.bodies:                   # real arms compensate gravity
        if body.name.startswith("link") or body.name in ("hand", "left_finger", "right_finger"):
            body.gravcomp = 1.0
    spec.option.timestep = 0.0005
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.visual.quality.offsamples = 0
    return spec.compile()

class Wear:
    """Worn joint: weaker servo, lower torque limit and more friction.

    severity 0 = healthy, 1 = completely worn. joint is 1..7.
    """
    FRICTION = 30.0                            # extra friction torque at severity 1 (Nm)

    def __init__(self, model):
        self.m = model
        self.gain = model.actuator_gainprm.copy()
        self.bias = model.actuator_biasprm.copy()
        self.force = model.actuator_forcerange.copy()
        self.friction = model.dof_frictionloss.copy()

    def apply(self, joint=4, severity=0.0):
        m, i = self.m, joint - 1
        m.actuator_gainprm[:] = self.gain
        m.actuator_biasprm[:] = self.bias
        m.actuator_forcerange[:] = self.force
        m.dof_frictionloss[:] = self.friction
        k = 1.0 - severity
        m.actuator_gainprm[i, 0] *= k
        m.actuator_biasprm[i, 1] *= k
        m.actuator_forcerange[i] *= k
        m.dof_frictionloss[i] += self.FRICTION * severity
