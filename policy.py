"""A small vision-language-action model and helpers shared by training and testing."""
import mujoco
import numpy as np
import torch
from torch import nn

IMG = 96
CHUNK = 16                      # future actions predicted at once (10 Hz)
EVERY = 5                       # control steps (50 Hz) per action
CAMERAS = ("work", "front")
TEMPLATES = [
    "pick up the {c} block and put it in the tray",
    "place the {c} cube into the tray",
    "move the {c} block to the tray",
    "put the {c} one in the tray",
    "grab the {c} block",
]
WORDS = sorted({w for t in TEMPLATES for c in ("red", "green", "blue")
                for w in t.format(c=c).split()})

def tokenize(text, length=12):
    ids = [WORDS.index(w) + 1 for w in text.lower().split() if w in WORDS][:length]
    return np.array(ids + [0] * (length - len(ids)), np.int64)

def observe(renderer, data):
    """Stacked camera images (6, H, W) and robot state."""
    views = []
    for cam in CAMERAS:
        renderer.update_scene(data, camera=cam)
        for flag in (mujoco.mjtRndFlag.mjRND_SHADOW, mujoco.mjtRndFlag.mjRND_REFLECTION):
            renderer.scene.flags[flag] = 0          # faster to render
        views.append(renderer.render().transpose(2, 0, 1))
    state = np.concatenate([data.qpos[:7], [data.qpos[7] * 25, data.ctrl[7] / 255]])
    return np.concatenate(views), state.astype(np.float32)

class Block(nn.Module):
    """Convolution whose features are scaled and shifted by the instruction (FiLM)."""
    def __init__(self, i, o, text_dim):
        super().__init__()
        self.conv = nn.Conv2d(i, o, 3, 2, 1)
        self.norm = nn.GroupNorm(8, o)
        self.film = nn.Linear(text_dim, 2 * o)

    def forward(self, x, text):
        x = self.norm(self.conv(x))
        scale, shift = self.film(text)[:, :, None, None].chunk(2, dim=1)
        return torch.relu(x * (1 + scale) + shift)

class SmallVLA(nn.Module):
    def __init__(self, text_dim=64):
        super().__init__()
        self.words = nn.Embedding(len(WORDS) + 1, text_dim, padding_idx=0)
        self.text = nn.Sequential(nn.Linear(text_dim, text_dim), nn.ReLU())
        chans = [8, 32, 64, 128, 128]                  # 6 image + 2 coordinate channels
        self.blocks = nn.ModuleList(Block(i, o, text_dim) for i, o in zip(chans, chans[1:]))
        self.keypoints = nn.Conv2d(128, 64, 1)
        self.head = nn.Sequential(
            nn.Linear(64 * 2 + 128 + 9, 512), nn.ReLU(),
            nn.Linear(512, 512), nn.ReLU(),
            nn.Linear(512, CHUNK * 8))
        for name, size in [("s_mean", 9), ("s_std", 9), ("a_mean", 8), ("a_std", 8)]:
            self.register_buffer(name, torch.zeros(size) if "mean" in name else torch.ones(size))

    def forward(self, img, tokens, state):
        mask = (tokens > 0).float()[:, :, None]
        text = self.text((self.words(tokens) * mask).sum(1) / mask.sum(1).clamp(min=1))
        x = img.float() / 255 - 0.5
        b, _, h, w = x.shape
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, h, device=x.device),
                                torch.linspace(-1, 1, w, device=x.device), indexing="ij")
        x = torch.cat([x, torch.stack([xx, yy]).expand(b, -1, -1, -1)], 1)
        for block in self.blocks:
            x = block(x, text)
        # spatial softmax: where in the image each feature is strongest
        p = self.keypoints(x).flatten(2).softmax(-1)
        h, w = x.shape[2:]
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, h, device=x.device),
                                torch.linspace(-1, 1, w, device=x.device), indexing="ij")
        points = torch.cat([p @ xx.flatten(), p @ yy.flatten()], 1)
        state = (state - self.s_mean) / self.s_std
        feats = torch.cat([points, x.mean((2, 3)), state], 1)
        return self.head(feats).view(-1, CHUNK, 8)     # normalised actions
