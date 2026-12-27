"""Auxiliary Point Guidance (APG) loss, built from the APGCC article.

The APGCC release ships the APG loss but not the generator of auxiliary points
(the decoder branch raises NotImplemented). This module builds that part from
Chen et al. (ECCV 2024, Sec. 4.1) with the article's settings: for every
ground-truth point, k_pos = 2 positive points offset by U[-2, 2] px per axis and
k_neg = 2 negative points offset by 2 to 8 px. Their features are read with IFI
at those positions, and the shared heads predict class and offset. Positives
target the class of their ground truth and a proposal on it; negatives target
background and zero offset.

Three choices of ours: BatchNorm in the heads uses its running statistics for
the auxiliary queries; negatives that fall inside the positive box of another
ground-truth point of the same image are dropped, because plates sit closer than
crowd heads; and the auxiliary offsets come from their own random generator.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .apgcc.modules import make_coord


def _corners(res, coords, size, stride):
    """ifi_feat(local=True) at arbitrary coords (B, Q, 2), normalised (y, x)."""
    bs, hh, ww = res.shape[0], res.shape[-2], res.shape[-1]
    h, w = size
    feat_coords = (make_coord((hh, ww), flatten=False).to(res.device)
                   .permute(2, 0, 1).unsqueeze(0).expand(bs, 2, hh, ww))
    rx, ry = stride / h, stride / w
    results = []
    for vx in (-1, 1):
        for vy in (-1, 1):
            c = coords.clone()
            c[:, :, 0] += vx * rx + 1e-6
            c[:, :, 1] += vy * ry + 1e-6
            c.clamp_(-1 + 1e-6, 1 - 1e-6)
            g = c.flip(-1).unsqueeze(1)
            q_feat = F.grid_sample(res, g, mode="nearest", align_corners=False)[:, :, 0, :].permute(0, 2, 1)
            q_coord = F.grid_sample(feat_coords, g, mode="nearest", align_corners=False)[:, :, 0, :].permute(0, 2, 1)
            rel = coords - q_coord
            rel[:, :, 0] *= hh
            rel[:, :, 1] *= ww
            results.append((rel, q_feat, torch.abs(rel[:, :, 0] * rel[:, :, 1]) + 1e-9))
    return results


def _context(ifi, x, coords, size, level):
    """The local branch of ifi_simfpn.forward at arbitrary coords, as released (last corner only)."""
    corners = _corners(x, coords, size, ifi.stride)
    total = torch.stack([a for _, _, a in corners]).sum(0)
    ctx = [torch.cat([getattr(ifi, f"pos{level}")(r) if ifi.ultra_pe else r, q], -1) for r, q, _ in corners]
    area = [a for _, _, a in corners]
    area[0], area[3], area[1], area[2] = area[3], area[0], area[2], area[1]
    return ctx[-1] * (area[-1] / total).unsqueeze(-1)


def _predict(dec, coords_px, img_hw):
    """Class logits and offsets for points given in input pixels (Q, 2) as (x, y)."""
    feats, ht, wt = dec._apg_feat
    H, W = img_hw
    yx = torch.stack([coords_px[:, 1] / H * 2 - 1, coords_px[:, 0] / W * 2 - 1], -1).unsqueeze(0)
    ctx = torch.cat([_context(dec.ifi, f, yx, [ht, wt], i + 1) for i, f in enumerate(feats)], -1)
    bn = [m for m in list(dec.ifi.confidence_head) + list(dec.ifi.offset_head)
          if isinstance(m, torch.nn.modules.batchnorm._BatchNorm) and m.training]
    for m in bn:
        m.eval()
    try:
        offset, logits = dec.ifi(ctx.permute(0, 2, 1), size=[1, yx.shape[1]], after_cat=True)
    finally:
        for m in bn:
            m.train()
    offset = offset * 100
    k = offset.shape[1] // yx.shape[1]                       # reference points per query
    return logits[0], offset[0], coords_px.repeat_interleave(k, 0) + offset[0], k


class APGLoss:
    """L_APG for one batch. Call right after the forward pass, while the decoder features are fresh."""

    def __init__(self, number=(2, 2), rng=(2.0, 8.0), pos_loc=2e-4, neg_loc=2e-4, seed=None, device="cpu"):
        self.number, self.rng = tuple(number), tuple(float(v) for v in rng)
        self.pos_loc, self.neg_loc = pos_loc, neg_loc
        self.gen = torch.Generator(device=device).manual_seed(int(seed)) if seed is not None else None

    def _random(self, like):
        if self.gen is None:
            return torch.rand_like(like)
        return torch.rand(like.shape, generator=self.gen, device=like.device)

    def __call__(self, decoder, targets, img_hw):
        dec = decoder
        dev = dec._apg_feat[0][0].device
        p = torch.cat([t["point"] for t in targets]).to(dev)
        lab = torch.cat([t["labels"] for t in targets]).to(dev)
        if len(p) == 0:
            return p.sum() * 0
        n_pos, n_neg = self.rng
        ids = torch.cat([torch.full((len(t["point"]),), b, dtype=torch.long)
                         for b, t in enumerate(targets)]).to(dev)

        def predict(points, idx):
            logit, off, prop, k = [], [], [], 1
            for b in range(len(targets)):
                m = idx == b
                if not m.any():
                    continue
                feats, ht, wt = dec._apg_feat
                dec._apg_feat = ([f[b:b + 1] for f in feats], ht, wt)
                try:
                    lg, of, pr, k = _predict(dec, points[m], img_hw)
                finally:
                    dec._apg_feat = (feats, ht, wt)
                logit.append(lg); off.append(of); prop.append(pr)
            return torch.cat(logit), torch.cat(off), torch.cat(prop), k

        loss_pos = p.new_zeros(())
        for _ in range(self.number[0]):
            aux = p + (self._random(p) * 2 - 1) * n_pos
            lg, _, prop, k = predict(aux, ids)
            y = torch.cat([lab[ids == b] for b in range(len(targets))]).repeat_interleave(k)
            gt = torch.cat([p[ids == b] for b in range(len(targets))]).repeat_interleave(k, 0)
            loss_pos = loss_pos + F.cross_entropy(lg, y) + self.pos_loc * F.mse_loss(prop, gt, reduction="sum") / len(prop)
        loss_neg = p.new_zeros(())
        for _ in range(self.number[1]):
            large = n_pos + self._random(p) * (n_neg - n_pos)
            sign = torch.where(self._random(p) < 0.5, -1.0, 1.0)
            neg = p + sign * large
            near = ((neg[:, None, :] - p[None, :, :]).abs() <= n_pos).all(-1) & (ids[:, None] == ids[None, :])
            valid = ~near.any(1)
            if not valid.any():
                continue
            lg, of, _, k = predict(neg[valid], ids[valid])
            y = torch.zeros(len(lg), dtype=torch.long, device=dev)
            loss_neg = loss_neg + F.cross_entropy(lg, y) + self.neg_loc * F.mse_loss(of, torch.zeros_like(of), reduction="sum") / len(of)
        return loss_pos / max(self.number[0], 1e-9) + loss_neg / max(self.number[1], 1e-9)
