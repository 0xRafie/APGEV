"""The eight official PBD5K metrics.

A port of PBD_metrics/metric.py and test_score.py from the PBD5K repository
(https://github.com/NTU-AI4X/X-ray-PBD). It follows the released code, not the
equation in the PBD5K article, so the numbers stay comparable with MDCNeXt:

- OH-MAE loops over cathodes with divisor 2 x n_cathode, and uses the x
  coordinate only. AL-MAE and CL-MAE use the full Euclidean distance.
- All position errors are divided by the image area h x w.
- Predictions are sorted by y; the ground truth is assumed sorted already.
- neg = anode, pos = cathode, as in the released files.
"""
from __future__ import annotations

import numpy as np

KEYS = ("AN-MAE", "CN-MAE", "AN-ACC", "CN-ACC", "PN-ACC", "AL-MAE", "CL-MAE", "OH-MAE")


def sort_by_y(p):
    a = np.asarray(p, dtype=float)
    return a[np.argsort(a[:, 1])] if len(a) else a.reshape(0, 2)


def _dist(a, b):
    return np.sqrt(((np.asarray(a, float) - np.asarray(b, float)) ** 2).sum(axis=1))


def overhang(neg, pos):
    """Left and right overhang of every cathode: [left_0, right_0, left_1, ...]."""
    neg = np.asarray(neg, float)
    pos = np.asarray(pos, float)
    left = np.abs(neg[:-1, 0] - pos[:, 0])
    right = np.abs(neg[1:, 0] - pos[:, 0])
    return np.stack([left, right], axis=1).ravel()


class Evaluator:
    """Call update() once per image, then result()."""

    def __init__(self):
        self.an_mae, self.cn_mae = [], []
        self.an_acc, self.cn_acc, self.pn_acc = [], [], []
        self.al_mae, self.cl_mae, self.oh_mae = [], [], []

    def update(self, neg_pre, pos_pre, neg_gt, pos_gt, h, w):
        neg_pre, pos_pre = sort_by_y(neg_pre), sort_by_y(pos_pre)
        neg_gt, pos_gt = np.asarray(neg_gt, float), np.asarray(pos_gt, float)
        an_hit = len(neg_pre) == len(neg_gt)
        cn_hit = len(pos_pre) == len(pos_gt)
        self.an_mae.append(abs(len(neg_pre) - len(neg_gt)))
        self.cn_mae.append(abs(len(pos_pre) - len(pos_gt)))
        self.an_acc.append(int(an_hit))
        self.cn_acc.append(int(cn_hit))
        self.pn_acc.append(int(an_hit and cn_hit))
        # position metrics only count on images whose counts are right
        if an_hit:
            self.al_mae.append(_dist(neg_pre, neg_gt).mean() / (h * w))
        if cn_hit:
            self.cl_mae.append(_dist(pos_pre, pos_gt).mean() / (h * w))
        if an_hit and cn_hit and len(pos_pre) + 1 == len(neg_pre):
            d = np.abs(overhang(neg_pre, pos_pre) - overhang(neg_gt, pos_gt))
            self.oh_mae.append(d.mean() / (h * w))

    def result(self) -> dict:
        r = lambda v: float(np.mean(v)) if len(v) else float("nan")
        return {
            "AN-MAE": r(self.an_mae), "CN-MAE": r(self.cn_mae),
            "AN-ACC": r(self.an_acc), "CN-ACC": r(self.cn_acc), "PN-ACC": r(self.pn_acc),
            "AL-MAE": r(self.al_mae), "CL-MAE": r(self.cl_mae), "OH-MAE": r(self.oh_mae),
            "n_images": len(self.an_mae), "n_al": len(self.al_mae),
            "n_cl": len(self.cl_mae), "n_oh": len(self.oh_mae),
        }
