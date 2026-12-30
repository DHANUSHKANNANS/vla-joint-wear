"""Run the trained VLA in the simulator, optionally with a worn joint."""
import argparse
import numpy as np
import mujoco
import torch
import imageio.v2 as imageio
from env import build_model, Wear, BOWL, COLOURS
from expert import reset
from policy import SmallVLA, IMG, EVERY, TEMPLATES, observe, tokenize

def in_tray(data, colour):
    p = data.body(colour).xpos
    return bool(np.all(np.abs(p[:2] - BOWL[:2]) < 0.075) and p[2] < 0.08)

@torch.no_grad()
def rollout(model, data, renderer, vla, colour, text, rng, execute=8, frames=None):
    reset(model, data, rng)
    tokens = torch.from_numpy(tokenize(text))[None]
    command = data.ctrl[:7].copy()
    view = mujoco.Renderer(model, 360, 480) if frames is not None else None
    for _ in range(int(10 * 10 / execute)):                 # up to about 10 seconds
        img, state = observe(renderer, data)
        out = vla(torch.from_numpy(img)[None], tokens, torch.from_numpy(state)[None])
        plan = (out[0] * vla.a_std + vla.a_mean).numpy()
        for action in plan[:execute]:
            start = command.copy()
            grip = 255.0 if action[7] > 0.5 else 0.0
            for t in range(EVERY):
                command = start + (t + 1) / EVERY * (action[:7] - start)
                data.ctrl[:7], data.ctrl[7] = command, grip
                mujoco.mj_step(model, data, 40)
            if view:
                view.update_scene(data, camera="front")
                frames.append(view.render())
    others = any(in_tray(data, c) for c in COLOURS if c != colour)
    return in_tray(data, colour), others

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="vla.pt")
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--severity", type=float, default=0.0)
    ap.add_argument("--joint", type=int, default=4)
    ap.add_argument("--gif", help="save the first trial to this file")
    a = ap.parse_args()
    model = build_model()
    data = mujoco.MjData(model)
    Wear(model).apply(a.joint, a.severity)
    renderer = mujoco.Renderer(model, IMG, IMG)
    vla = SmallVLA()
    vla.load_state_dict(torch.load(a.weights, map_location="cpu"))
    vla.eval()
    rng = np.random.default_rng(12345)                      # scenes not used in training
    wins = wrong = 0
    for i in range(a.trials):
        colour = list(COLOURS)[i % 3]
        text = TEMPLATES[i % len(TEMPLATES)].format(c=colour)
        frames = [] if (a.gif and i == 0) else None
        ok, other = rollout(model, data, renderer, vla, colour, text, rng, frames=frames)
        wins += ok
        wrong += other
        if frames:
            imageio.mimsave(a.gif, frames[::2], duration=200, loop=0)
    print(f"severity {a.severity:.2f}: success {wins}/{a.trials}, wrong block placed {wrong}/{a.trials}")

if __name__ == "__main__":
    main()
