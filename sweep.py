"""Sweep joint wear, record success and tracking error, test an early warning."""
import argparse, csv, math
import numpy as np
import mujoco
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from env import build_model, Wear, COLOURS
from expert import run_episode

def wilson(s, n, z=1.96):
    p, d = s / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

def run(model, data, wear, joint, severity, episodes, seed):
    wear.apply(joint, severity)
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(episodes):
        colour = list(COLOURS)[i % 3]
        ok, log = run_episode(model, data, colour, rng)
        err = np.sqrt(((log["q_cmd"] - log["q"]) ** 2).mean(0))[joint - 1]
        bad = int(data.warning[mujoco.mjtWarning.mjWARN_BADQPOS].number
                  + data.warning[mujoco.mjtWarning.mjWARN_BADQVEL].number
                  + data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0)
        rows.append((joint, severity, i, colour, int(ok), float(err), bad))
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joint", type=int, default=4, choices=range(1, 8))
    ap.add_argument("--episodes", type=int, default=60)
    a = ap.parse_args()
    model = build_model()
    data, wear = mujoco.MjData(model), Wear(model)

    # warning threshold: 99th percentile of healthy runs, on separate seeds
    calib = run(model, data, wear, a.joint, 0.0, 100, seed=999)
    threshold = float(np.percentile([r[5] for r in calib], 99))
    print(f"warning threshold on joint {a.joint}: {threshold:.4f} rad")

    levels = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9]
    rows, summary = [], []
    for s in levels:
        r = run(model, data, wear, a.joint, s, a.episodes, seed=1)
        rows += r
        wins = sum(x[4] for x in r)
        warn = np.mean([x[5] > threshold for x in r])
        low, high = wilson(wins, len(r))
        summary.append((s, wins / len(r), low, high, warn))
        unstable = sum(x[6] for x in r)
        print(f"unstable {unstable:2d}  wear {s:.2f}  success {wins/len(r):6.1%}  [{low:.0%}, {high:.0%}]  warnings {warn:6.1%}")

    with open(f"results_joint{a.joint}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["joint", "severity", "episode", "colour", "success", "rms_error_rad", "sim_unstable"])
        w.writerows(rows)

    s, rate, low, high, warn = map(np.array, zip(*summary))
    plt.figure(figsize=(7, 4))
    plt.plot(s, rate, "o-", label="task success")
    plt.fill_between(s, low, high, alpha=0.2)
    plt.plot(s, warn, "s--", label="warning raised")
    plt.xlabel(f"wear severity, joint {a.joint}")
    plt.ylabel("fraction of episodes")
    plt.title("Scripted expert: success and early warning against joint wear")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"wear_joint{a.joint}.png", dpi=150)

if __name__ == "__main__":
    main()
