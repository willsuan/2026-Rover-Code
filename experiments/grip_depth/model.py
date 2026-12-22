"""Small paired verifier of proposed tool identity and visible grip position."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .dataset import load

SEEDS = (137, 211, 367)


def conv(n, m, stride=1):
    return nn.Sequential(
        nn.Conv2d(n, m, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(m),
        nn.SiLU(),
    )


class Verifier(nn.Module):
    """Share a body between identity, grasp-pixel and joint correctness tasks."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(conv(4, 12, 2), conv(12, 16, 2), conv(16, 16))
        self.context = nn.Sequential(
            conv(16, 24, 2), conv(24, 32), conv(32, 40, 2), conv(40, 40)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(40 * 6 * 5, 64),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Linear(64, 3),
        )
        self.local = nn.Sequential(
            nn.Flatten(), nn.Linear(16 * 5 * 6, 32), nn.SiLU(), nn.Linear(32, 1)
        )

    def forward(self, x):
        shared = self.stem(x)
        global_out = self.classifier(self.context(shared))
        local = self.local(shared[:, :, 14:19, 7:13])
        return torch.cat((global_out, local), dim=1)


def normalize(patches, device="cpu"):
    return (torch.as_tensor(patches, device=device).float() / 127.5 - 1.0).contiguous(
        memory_format=torch.channels_last
    )


def save(path, net):
    with path.open("xb") as handle:
        np.savez(
            handle, **{k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
        )


def restore(path: Path):
    model = Verifier()
    with np.load(path, allow_pickle=False) as weights:
        model.load_state_dict({k: torch.from_numpy(weights[k]) for k in weights.files})
    return model.eval().to(memory_format=torch.channels_last)


def train(rows, patches, seed, device="cpu", epochs=14):
    torch.manual_seed(seed)
    model = Verifier().to(device=device, memory_format=torch.channels_last).train()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs, eta_min=0.00012
    )
    # Labels are never concatenated to the observed crop. Empty/failed proposals
    # are ineligible regardless of the learned decision.
    valid = rows["x"] >= 0
    correct = rows["hit"]
    identity = (rows["label"] == "pick") & valid
    targets = torch.from_numpy(
        np.column_stack([identity, correct, correct, correct]).astype(np.float32)
    )
    if correct[1::2].any() or not np.all(rows["key"][::2] == rows["key"][1::2]):
        raise ValueError("unpaired rows")
    x = torch.from_numpy(patches)
    history = []
    clock = time.monotonic()
    for epoch in range(epochs):
        losses = []
        for keys in torch.randperm(len(rows) // 2).split(32):
            indices = torch.stack([keys * 2, keys * 2 + 1], dim=1).flatten()
            obs = normalize(x[indices], device)
            y = targets[indices].to(device)
            # Reversing the horizontal axis leaves the tool class unchanged.
            if torch.rand(()) < 0.5:
                obs = obs.flip(-1)
            logits = model(obs)
            a, b, joint, local = logits.unbind(1)
            cls = F.binary_cross_entropy_with_logits(a, y[:, 0])
            # Estimate conditional grip placement for positives separately.
            position = F.binary_cross_entropy_with_logits(b[::2], y[::2, 1])
            witness = F.binary_cross_entropy_with_logits(local[::2], y[::2, 3])
            decision = F.binary_cross_entropy_with_logits(joint, y[:, 2])
            margin = F.softplus(2.0 - joint[::2] + joint[1::2])
            rank = (y[::2, 2] * margin).mean()
            loss = decision + 0.4 * cls + 0.3 * position + 0.2 * witness + 0.25 * rank
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        schedule.step()
        history.append(float(torch.stack(losses).mean()))
        print(
            seed,
            epoch + 1,
            round(history[-1], 5),
            round(time.monotonic() - clock, 2),
            "s",
            flush=True,
        )
    return model.eval(), history


@torch.inference_mode()
def scores(models, patches):
    batches = []
    for src in torch.from_numpy(patches).split(64):
        obs = normalize(src)
        ensemble = torch.stack([model(obs) for model in models])
        # Average calibrated inputs before ranking. Penalize ensemble disagreement.
        by_member = (
            ensemble[:, :, 2]
            + 0.35 * ensemble[:, :, 0]
            + 0.15 * ensemble[:, :, 1]
            + 0.10 * ensemble[:, :, 3]
        )
        batches.append(
            (by_member.mean(0) - 0.35 * by_member.std(0, unbiased=False)).numpy()
        )
    return np.concatenate(batches).astype(float)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fit", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    rows, patches = load(args.fit, "fit")
    args.output.mkdir(parents=True, exist_ok=False)
    training = dict(
        torch=torch.__version__,
        numpy=np.__version__,
        device=args.device,
        threads=args.threads,
        parameters=sum(p.numel() for p in Verifier().parameters()),
        pairs=len(rows) // 2,
        losses={},
    )
    for seed in SEEDS:
        model, losses = train(rows, patches, seed, args.device)
        save(args.output / f"model_{seed}.npz", model)
        training["losses"][str(seed)] = losses
    (args.output / "training.json").write_text(json.dumps(training, indent=2) + "\n")


if __name__ == "__main__":
    main()
