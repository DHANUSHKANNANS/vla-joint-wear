"""Save a GIF of one episode: python3 demo.py --severity 0.75"""
import argparse
import numpy as np
import mujoco
import imageio.v2 as imageio
from env import build_model, Wear
from expert import run_episode

ap = argparse.ArgumentParser()
ap.add_argument("--severity", type=float, default=0.0)
ap.add_argument("--joint", type=int, default=4)
ap.add_argument("--colour", default="red", choices=["red", "green", "blue"])
a = ap.parse_args()

model = build_model()
data = mujoco.MjData(model)
Wear(model).apply(a.joint, a.severity)
renderer = mujoco.Renderer(model, 360, 480)
frames, count = [], 0

def grab(d):
    global count
    if count % 4 == 0:
        renderer.update_scene(d, camera="front")
        frames.append(renderer.render())
    count += 1

ok, _ = run_episode(model, data, a.colour, np.random.default_rng(1), grab)
name = f"demo_wear{int(a.severity * 100):02d}.gif"
imageio.mimsave(name, frames, duration=80, loop=0)
print(("success" if ok else "failed"), "->", name)
