import sys, time
import numpy as np
import mujoco, mujoco.viewer
from env import build_model, Wear
from expert import run_episode

severity = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
model = build_model()
data = mujoco.MjData(model)
Wear(model).apply(4, severity)
rng = np.random.default_rng()

with mujoco.viewer.launch_passive(model, data) as viewer:
    def show(d):
        viewer.sync()
        time.sleep(0.02)

    for colour in ["red", "green", "blue"]:
        if not viewer.is_running():
            break
        ok, _ = run_episode(model, data, colour, rng, show)
        print(colour, "success" if ok else "failed")

    while viewer.is_running():
        time.sleep(0.1)
