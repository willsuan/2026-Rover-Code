"""Small residual convolutional models over a metric stereo grid."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from . import features as f
from .predict import ARCH, LIMIT


class Network(nn.Module):
    def __init__(self, kind):
        super().__init__()
        width, rates = ARCH[kind]
        self.blocks = nn.ModuleList(
            [
                nn.Conv2d(
                    width if j else len(f.CHANNELS), width, 3, padding=d, dilation=d
                )
                for j, d in enumerate(rates)
            ]
        )
        self.head = nn.Conv2d(width, 2, 1)
        with torch.no_grad():
            self.head.bias[0] = -3.5
            self.head.bias[1] = 0.0

    def forward(self, x):
        for j, layer in enumerate(self.blocks):
            if j % 2 == 1:
                skip = x
            z = layer(x)
            if j > 0 and j % 2 == 0:
                z = z + skip
            x = F.relu(z)
        return self.head(x)


def objective(out, height):
    # Positive cells occupy about 2 percent of a development grid.
    # The first channel is a ranking score, not a calibrated probability.
    y = (height >= LIMIT).to(dtype=out.dtype)
    logits = out[:, 0]
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    bce = (bce * (1 + 4 * y)).mean()
    soft = torch.sigmoid(logits)
    dice = 1 - (2 * (y * soft).sum() + 1) / (y.sum() + soft.sum() + 1)
    reg = F.smooth_l1_loss(
        out[:, 1], height / f.HEIGHT_SCALE, beta=0.12, reduction="none"
    )
    return bce + 0.13 * dice + 0.8 * (reg * (1 + 5 * (height > 0.02))).mean()
