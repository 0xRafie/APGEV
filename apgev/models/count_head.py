"""Counting head: a density map per class whose sum is the plate count."""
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
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -2.2)

    def forward(self, f):
        d = F.softplus(self.net(f))
        return d.sum(dim=(2, 3)), d


def count_loss(pred_count, targets, anode: int, cathode: int):
    true = torch.stack([
        torch.tensor([float((t["labels"] == anode).sum()), float((t["labels"] == cathode).sum())],
                     device=pred_count.device)
        for t in targets])
    return (pred_count - true).abs().div(true.clamp(min=1.0)).mean()
