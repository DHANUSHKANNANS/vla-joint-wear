import sys, time
import numpy as np, mujoco, mujoco.viewer, torch
from env import build_model, Wear
from policy import SmallVLA, IMG, TEMPLATES
from eval import rollout

colour = sys.argv[1] if len(sys.argv) > 1 else "red"
severity = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0

model = build_model()
data = mujoco.MjData(model)
Wear(model).apply(4, severity)
renderer = mujoco.Renderer(model, IMG, IMG)
vla = SmallVLA()
vla.load_state_dict(torch.load("vla.pt", map_location="cpu"))
vla.eval()

with mujoco.viewer.launch_passive(model, data) as viewer:
    class Live:                      # refreshes the window after each action
        def append(self, _):
            viewer.sync()
            time.sleep(0.1)
    text = TEMPLATES[0].format(c=colour)
    print("instruction:", text)
    ok, _ = rollout(model, data, renderer, vla, colour, text,
                    np.random.default_rng(), frames=Live())
    print("success" if ok else "failed")
    while viewer.is_running():
        time.sleep(0.1)
