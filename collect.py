"""Record demonstrations: camera images, instruction, robot state and actions."""
import argparse
import numpy as np
import mujoco
from env import build_model, COLOURS
from expert import run_episode
from policy import IMG, CHUNK, EVERY, TEMPLATES, observe, tokenize

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--out", default="demos.npz")
    a = ap.parse_args()
    model = build_model()
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, IMG, IMG)
    rng = np.random.default_rng(a.seed)
    images, states, tokens, actions = [], [], [], []
    kept = tried = 0
    while kept < a.episodes:
        colour = list(COLOURS)[tried % 3]
        tried += 1
        obs, commands = [], []

        def on_step(d, q_cmd, grip):
            if len(commands) % EVERY == 0:
                obs.append(observe(renderer, d))
            commands.append(np.append(q_cmd, grip / 255))

        ok, _ = run_episode(model, data, colour, rng, on_step=on_step, shake=0.02)
        if not ok:
            continue                              # learn only from successes
        text = TEMPLATES[rng.integers(len(TEMPLATES))].format(c=colour)
        cmd = np.array(commands, np.float32)
        for k, (img, state) in enumerate(obs):
            idx = np.minimum((k + np.arange(CHUNK)) * EVERY + EVERY - 1, len(cmd) - 1)
            images.append(img)
            states.append(state)
            tokens.append(tokenize(text))
            actions.append(cmd[idx])
        kept += 1
        if kept % 50 == 0:
            print(f"{kept}/{a.episodes} demonstrations ({tried - kept} discarded)", flush=True)
    np.savez(a.out, images=np.array(images, np.uint8), states=np.array(states),
             tokens=np.array(tokens), actions=np.array(actions))
    print(f"saved {len(images)} frames to {a.out}")

if __name__ == "__main__":
    main()
