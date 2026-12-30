"""Train the small VLA by behaviour cloning."""
import argparse
import time
import numpy as np
import torch
from policy import SmallVLA

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["demos.npz"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--out", default="vla.pt")
    a = ap.parse_args()
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    parts = [np.load(f) for f in a.data]
    img, state, tok, act = (torch.from_numpy(np.concatenate([p[k] for p in parts]))
                            for k in ("images", "states", "tokens", "actions"))
    print(f"{len(img)} frames, training on {device}")
    model = SmallVLA()
    model.s_mean, model.s_std = state.mean(0), state.std(0) + 1e-2
    flat = act.reshape(-1, 8)
    model.a_mean, model.a_std = flat.mean(0), flat.std(0) + 1e-2
    target = (act - model.a_mean) / model.a_std
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = a.epochs * (len(img) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.05)
    for epoch in range(a.epochs):
        total, start = 0.0, time.time()
        order = torch.randperm(len(img))
        n = len(img) // a.batch
        for i in range(n):
            j = order[i * a.batch:(i + 1) * a.batch]
            pred = model(img[j].to(device), tok[j].to(device), state[j].to(device))
            loss = (pred - target[j].to(device)).abs().mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            total += loss.item()
        torch.save(model.state_dict(), a.out)
        print(f"epoch {epoch + 1}/{a.epochs}  loss {total / n:.4f}  {time.time() - start:.0f}s", flush=True)

if __name__ == "__main__":
    main()
