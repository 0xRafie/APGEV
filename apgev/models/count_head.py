"""Counting head: a density map per class whose sum is the plate count.

It reads the last encoder feature map and gives a count that does not come from
the point proposals. Post-processing uses it to choose the chain length.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CountHead(nn.Module):
    def __init__(self, in_ch: int, n_cls: int = 2, width: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, width, 3, padding=1),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, width, 3, padding=1),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, n_cls, 1),
        )
        # Start near the right total: about 0.1 plate per feature cell, softplus(-2.2) = 0.1.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -2.2)

    def forward(self, f):
        d = F.softplus(self.net(f))          # (B, 2, h, w), never negative
        return d.sum(dim=(2, 3)), d          # counts (B, 2) and the map


def count_loss(pred_count, targets, anode: int, cathode: int):
    """L1 on each class count, divided by the true count."""
    true = torch.stack([
        torch.tensor([float((t["labels"] == anode).sum()), float((t["labels"] == cathode).sum())],
                     device=pred_count.device)
        for t in targets])
    return (pred_count - true).abs().div(true.clamp(min=1.0)).mean()
