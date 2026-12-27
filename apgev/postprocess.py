"""Post-processing: from APGCC point proposals to one endpoint chain per class.

Every step works on one image. The steps, in order:

1. Confidence filtering and class-wise distance-NMS. The NMS radius is a
   multiple of the plate pitch read off the detections themselves.
2. Hybrid decode. A global chain decode (dynamic programming over candidates
   sorted by y) and a local repair (merge near-duplicates, fill gaps of whole
   pitches, then nudge the counts towards anode = cathode + 1) both run, and the
   one that explains the detections better is kept.
3. Count gate. When the counting head's estimate is close to an integer, the
   chain length closest to it is chosen among variants within +-2 plates.
4. Minimal decode. The chain length from step 3 is kept, but the points are
   taken from the NMS candidates again, inserting into the widest gaps or
   dropping the tightest neighbours only as needed.
5. Head veto. A chain still more than 2.5 plates away from the counting head is
   rebuilt at the head's count.
6. Gap swap (cathode only). A gap wider than 1.6 pitch next to a pair closer
   than 0.6 pitch is one plate detected twice and its neighbour missed: drop the
   weaker point of the pair and insert the midpoint of the gap.

All thresholds and radii were chosen on the 450-image validation split.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PostprocessConfig:
    threshold: tuple = (0.08, 0.08)       # anode, cathode
    radius: tuple = (0.4, 0.5)            # NMS radius as a multiple of the pitch
    head_veto: float = 2.5                # plates; 0 turns the veto off
    gap_swap: bool = True                 # cathode only
    confidence_limit: float = 0.40        # count gate: max distance to an integer


DEFAULT = PostprocessConfig()

CANDIDATE_FLOOR = 0.02 - 1e-6   # lowest threshold of the validation grid
PRE_NMS_RADIUS = 2.0     # px; a first, conservative NMS that only feeds the pitch estimate
FALLBACK_RADIUS = 8.0     # px; used when the pitch cannot be estimated
FALLBACK_PITCH = 25.0     # px

# local repair
REPAIR_MIN_POINTS = 5     # below this there is not enough signal to fit a pitch
MERGE_FRAC = 0.5          # gaps below this fraction of a pitch are duplicates
INSERT_TOL = 0.35         # a gap must sit this close to a whole number of pitches
MAX_INSERT = 20

# global chain decode
DECODE_MIN_POINTS = 6
LARGE = 1e9
W_SKIP, W_PITCH = 2.0, 12.0
MAX_JUMP = 6


def sort_by_y(p):
    a = np.asarray(p, dtype=float)
    return a[np.argsort(a[:, 1])] if len(a) else a.reshape(0, 2)


def distance_nms(points, scores, radius):
    """Greedy NMS by descending score. Returns the kept indices, sorted."""
    if len(points) == 0:
        return np.zeros(0, int)
    order = np.argsort(-scores)
    keep, taken = [], np.zeros(len(points), bool)
    for i in order:
        if taken[i]:
            continue
        keep.append(i)
        d = np.linalg.norm(points - points[i], axis=1)
        taken |= d < radius
        taken[i] = True
    return np.array(sorted(keep), int)


def estimate_pitch(y):
    """Median spacing of the gaps that already look like a single step."""
    d = np.diff(np.sort(y))
    d = d[d > 0]
    if len(d) < 2:
        return None
    p = float(np.median(d))
    for _ in range(3):
        inlier = d[(d > 0.6 * p) & (d < 1.4 * p)]
        if len(inlier) < 2:
            return p
        new = float(np.median(inlier))
        if abs(new - p) < 1e-3:
            break
        p = new
    return p


def pitch_of(points):
    return estimate_pitch(np.sort(np.asarray(points, float).reshape(-1, 2)[:, 1]))


# --- step 1 ------------------------------------------------------------------

def filter_and_nms(points, scores, threshold, radius_frac):
    keep = scores > threshold
    p, s = points[keep], scores[keep]
    if len(p) < 3:
        return p.reshape(-1, 2)
    q = p[distance_nms(p, s, PRE_NMS_RADIUS)]
    pit = estimate_pitch(np.sort(q[:, 1])) if len(q) >= 3 else None
    r = radius_frac * pit if pit and pit > 0 else FALLBACK_RADIUS
    if r > 0 and len(p):
        p = p[distance_nms(p, s, r)]
    return p.reshape(-1, 2)


# --- step 2: local repair -----------------------------------------------------

def periodic_repair(points):
    """Merge points closer than half a pitch, fill gaps of whole pitches."""
    pts = np.asarray(points, float).reshape(-1, 2)
    if len(pts) < REPAIR_MIN_POINTS:
        return pts
    pts = pts[np.argsort(pts[:, 1])]
    pitch = estimate_pitch(pts[:, 1])
    if pitch is None or pitch <= 0:
        return pts
    keep = [0]
    for i in range(1, len(pts)):
        if pts[i, 1] - pts[keep[-1], 1] >= MERGE_FRAC * pitch:
            keep.append(i)
    pts = pts[keep]
    out = [pts[0]]
    for i in range(1, len(pts)):
        k = (pts[i, 1] - pts[i - 1, 1]) / pitch
        n_missing = int(round(k)) - 1
        if 0 < n_missing <= MAX_INSERT and abs(k - round(k)) < INSERT_TOL:
            for j in range(1, n_missing + 1):
                out.append(pts[i - 1] + j / (n_missing + 1) * (pts[i] - pts[i - 1]))
        out.append(pts[i])
    return np.array(out, float).reshape(-1, 2)


def _fill_largest_gap(pts):
    if len(pts) < REPAIR_MIN_POINTS:
        return pts, False
    pts = pts[np.argsort(pts[:, 1])]
    pitch = estimate_pitch(pts[:, 1])
    if not pitch:
        return pts, False
    gaps = np.diff(pts[:, 1])
    i = int(np.argmax(gaps))
    if gaps[i] < 1.5 * pitch:
        return pts, False
    return np.insert(pts, i + 1, (pts[i] + pts[i + 1]) / 2, axis=0), True


def _drop_tightest(pts):
    """Drop a point only if it sits inside a gap well under one pitch."""
    if len(pts) < REPAIR_MIN_POINTS:
        return pts
    pts = pts[np.argsort(pts[:, 1])]
    pitch = estimate_pitch(pts[:, 1]) or 1.0
    d = np.diff(pts[:, 1])
    i = int(np.argmin(d))
    if d[i] >= 0.8 * pitch:
        return pts
    return np.delete(pts, i + 1, axis=0)


def balance_counts(a, c):
    """Nudge the two chains towards anode = cathode + 1, at most three steps."""
    a = np.asarray(a, float).reshape(-1, 2)
    c = np.asarray(c, float).reshape(-1, 2)
    if len(a) < REPAIR_MIN_POINTS or len(c) < REPAIR_MIN_POINTS:
        return a, c
    for _ in range(3):
        d = len(a) - (len(c) + 1)
        if d == 0:
            break
        n_a, n_c = len(a), len(c)
        if d > 0:
            c2, ok = _fill_largest_gap(c)
            if ok:
                c = c2
            else:
                a = _drop_tightest(a)
        else:
            a2, ok = _fill_largest_gap(a)
            if ok:
                a = a2
            else:
                c = _drop_tightest(c)
        if len(a) == n_a and len(c) == n_c:
            break
    return a, c


def local_repair(a, c):
    return balance_counts(periodic_repair(a), periodic_repair(c))


# --- step 2: global chain decode ------------------------------------------------

def _step_cost(dy, pitch):
    """Cost of a step of dy when the spacing is pitch, and the plates it skips."""
    if dy <= 0:
        return None
    k = dy / pitch
    n = int(round(k))
    if n < 1 or n > MAX_JUMP:
        return None
    err = abs(k - n) / n
    return W_PITCH * err * err + (n - 1), n - 1


def decode_chain(points, pitch, force_n=None):
    """Best chain through the candidates by dynamic programming over y.

    force_n fixes the number of plates in the chain, including the plates the
    chain inserts into gaps of several pitches.
    """
    p = np.asarray(points, float).reshape(-1, 2)
    if len(p) < DECODE_MIN_POINTS or not pitch or pitch <= 0:
        return p
    p = p[np.argsort(p[:, 1])]
    n = len(p)
    reward = W_SKIP * 2.0              # every candidate counts as fully trusted
    m_max = n * MAX_JUMP + 1 if force_n is None else max(force_n, n) + 2
    dp = np.full((n, m_max + 1), LARGE)
    back = np.full((n, m_max + 1), -1, int)
    dp[:, 1] = -reward
    for i in range(n):
        for j in range(i + 1, n):
            st = _step_cost(p[j, 1] - p[i, 1], pitch)
            if st is None:
                continue
            cost, lost = st
            for m in range(1, m_max):
                if dp[i, m] >= LARGE:
                    continue
                m2 = m + 1 + lost
                if m2 > m_max:
                    continue
                cand = dp[i, m] + cost - reward
                if cand < dp[j, m2]:
                    dp[j, m2] = cand
                    back[j, m2] = i
    if force_n is None:
        j, m = np.unravel_index(int(np.argmin(dp)), dp.shape)
    else:
        col = dp[:, force_n] if force_n < dp.shape[1] else None
        if col is None or not np.isfinite(col).any() or col.min() >= LARGE:
            return p
        j, m = int(np.argmin(col)), force_n
    if dp[j, m] >= LARGE:
        return p
    chain = []
    while j >= 0:
        chain.append(j)
        j2 = back[j, m]
        if j2 < 0:
            break
        st = _step_cost(p[j, 1] - p[j2, 1], pitch)
        m -= 1 + (st[1] if st else 0)
        j = j2
    chain = chain[::-1]
    out = [p[chain[0]]]
    for a, b in zip(chain, chain[1:]):
        st = _step_cost(p[b, 1] - p[a, 1], pitch)
        lost = st[1] if st else 0
        for t in range(1, lost + 1):
            out.append(p[a] + t / (lost + 1) * (p[b] - p[a]))
        out.append(p[b])
    return np.array(out, float).reshape(-1, 2)


def decode_pair(anode, cathode, pitch_a, pitch_c):
    """Decode both chains, then enforce anode = cathode + 1 across them."""
    a = decode_chain(anode, pitch_a)
    c = decode_chain(cathode, pitch_c)
    if len(a) == len(c) + 1:
        return a, c
    options = []
    for na in (len(a), len(c) + 1, len(a) - 1, len(a) + 1):
        nc = na - 1
        if na < DECODE_MIN_POINTS or nc < DECODE_MIN_POINTS:
            continue
        a2 = decode_chain(anode, pitch_a, force_n=na)
        c2 = decode_chain(cathode, pitch_c, force_n=nc)
        if len(a2) == len(c2) + 1:
            options.append((abs(len(a2) - len(a)) + abs(len(c2) - len(c)), na, a2, c2))
    if options:
        options.sort(key=lambda t: t[0])
        a, c = options[0][2], options[0][3]
    return a, c


def _coverage(out_pts, in_pts, tolerance=3.0):
    """Fraction of the input detections that some output point still explains."""
    m = np.asarray(in_pts, float).reshape(-1, 2)
    k = np.asarray(out_pts, float).reshape(-1, 2)
    if not len(m):
        return 1.0
    if not len(k):
        return 0.0
    d = np.abs(m[:, None, 1] - k[None, :, 1]).min(axis=1)
    return float((d <= tolerance).mean())


def _quality(a, c, in_a, in_c):
    """Lower is better: count relation, regularity of each chain, coverage."""
    score = 0.0 if len(a) == len(c) + 1 else 1.0
    for q in (a, c):
        if len(q) < 4:
            score += 1.0
            continue
        d = np.diff(np.sort(np.asarray(q, float)[:, 1]))
        d = d[d > 0]
        score += float(d.std() / d.mean()) if len(d) > 1 and d.mean() > 0 else 1.0
    for q, m in ((a, in_a), (c, in_c)):
        score += 2.0 * (1.0 - _coverage(q, m))
    return score


def hybrid_decode(anode, cathode):
    pa, pc = pitch_of(anode), pitch_of(cathode)
    if not pa or not pc:
        return local_repair(anode, cathode)
    a1, c1 = decode_pair(anode, cathode, pa, pc)
    a2, c2 = local_repair(anode, cathode)
    if _quality(a1, c1, anode, cathode) <= _quality(a2, c2, anode, cathode):
        return a1, c1
    return a2, c2


# --- step 3: count gate --------------------------------------------------------

def length_variants(a_in, c_in, a0, c0, pitch_a, pitch_c, dn=(-2, -1, 0, 1, 2)):
    """Chains with the length shifted by dn, keeping anode = cathode + 1."""
    options = {0: (a0, c0)}
    if not pitch_a or not pitch_c:
        return options
    for k in dn:
        if k == 0:
            continue
        na, nc = len(a0) + k, len(c0) + k
        if na < 3 or nc < 2:
            continue
        a = decode_chain(a_in, pitch_a, force_n=na)
        c = decode_chain(c_in, pitch_c, force_n=nc)
        if len(a) == na and len(c) == nc:
            options[k] = (a, c)
    return options


def count_gate(raw_a, raw_c, a, c, n_head, limit):
    na, nc = n_head
    if max(abs(na - round(na)), abs(nc - round(nc))) > limit:
        return a, c
    options = length_variants(raw_a, raw_c, a, c, pitch_of(raw_a), pitch_of(raw_c))
    k = min(options, key=lambda k: abs(len(options[k][0]) - na) + abs(len(options[k][1]) - nc))
    return options[k]


# --- step 4: minimal decode --------------------------------------------------------

def _insert(p, k, pitch):
    """Add k points to the gap that most exceeds one pitch."""
    p = p[np.argsort(p[:, 1])]
    for _ in range(k):
        if len(p) < 2:
            break
        d = np.diff(p[:, 1])
        i = int(np.argmax(d))
        n_new = max(1, int(round(d[i] / pitch)) - 1)
        t = 1.0 / (n_new + 1)
        y = p[i, 1] + d[i] * t
        x = p[i, 0] + t * (p[i + 1, 0] - p[i, 0])
        p = np.insert(p, i + 1, [x, y], axis=0)
    return p


def _drop(p, k):
    """Remove k points from the tightest pairs, the one farther from the chain's median x."""
    p = p[np.argsort(p[:, 1])]
    for _ in range(k):
        if len(p) <= 2:
            break
        d = np.diff(p[:, 1])
        i = int(np.argmin(d))
        if len(p) >= 3:
            xm = float(np.median(p[:, 0]))
            drop = i if abs(p[i, 0] - xm) >= abs(p[i + 1, 0] - xm) else i + 1
        else:
            drop = i if (i == 0 or (i + 1 < len(d) and d[i - 1] > d[i + 1])) else i + 1
        p = np.delete(p, min(drop, len(p) - 1), axis=0)
    return p


def minimal(raw, length, pitch):
    """Change the number of points in raw to length, touching as few as possible."""
    p = np.asarray(raw, float).reshape(-1, 2)
    if len(p) == length or length <= 0 or not pitch or pitch <= 0:
        return p
    return _insert(p, length - len(p), pitch) if length > len(p) else _drop(p, len(p) - length)


# --- steps 5 and 6 -----------------------------------------------------------------

def head_veto(chain, raw, n, d):
    if abs(len(chain) - n) <= d:
        return chain
    src = raw if len(raw) >= n else chain
    return minimal(src, n, pitch_of(src) or FALLBACK_PITCH)


def gap_swap(p, cand, cand_s, big=1.6, small=0.6, max_iter=3):
    p = sort_by_y(np.asarray(p, float).reshape(-1, 2))
    if len(p) < 5:
        return p
    for _ in range(max_iter):
        pit = pitch_of(p) or FALLBACK_PITCH
        g = np.diff(p[:, 1]) / pit
        ib, js = int(np.argmax(g)), int(np.argmin(g))
        if g[ib] < big or g[js] > small:
            break
        support = [float(cand_s[np.hypot(*(cand - p[t]).T) < 0.35 * pit].max(initial=0.0)) if len(cand) else 0.0
                   for t in (js, js + 1)]
        mid = (p[ib] + p[ib + 1]) / 2
        p = sort_by_y(np.vstack([np.delete(p, js + int(np.argmin(support)), 0), mid]))
    return p


# --- the whole chain -------------------------------------------------------------------

def postprocess(neg_p, neg_s, pos_p, pos_s, n_head, cfg: PostprocessConfig = DEFAULT):
    """Anode (neg) and cathode (pos) proposals of one image -> two endpoint chains.

    neg_p, pos_p: (N, 2) proposal coordinates (x, y) in original image pixels.
    neg_s, pos_s: (N,) class confidence of each proposal.
    n_head: (anode count, cathode count) from the counting head.
    """
    neg_p = np.asarray(neg_p, float).reshape(-1, 2)
    pos_p = np.asarray(pos_p, float).reshape(-1, 2)
    neg_s, pos_s = np.asarray(neg_s, float), np.asarray(pos_s, float)
    keep = pos_s > CANDIDATE_FLOOR            # the gap swap looks at candidates above this
    pos_p, pos_s = pos_p[keep], pos_s[keep]
    raw_a = filter_and_nms(neg_p, neg_s, cfg.threshold[0], cfg.radius[0])
    raw_c = filter_and_nms(pos_p, pos_s, cfg.threshold[1], cfg.radius[1])
    a, c = hybrid_decode(raw_a, raw_c)
    a, c = count_gate(raw_a, raw_c, a, c, n_head, cfg.confidence_limit)
    a = minimal(raw_a, len(a), pitch_of(raw_a) or FALLBACK_PITCH)
    c = minimal(raw_c, len(c), pitch_of(raw_c) or FALLBACK_PITCH)
    if cfg.head_veto:
        a = head_veto(a, raw_a, int(round(n_head[0])), cfg.head_veto)
        c = head_veto(c, raw_c, int(round(n_head[1])), cfg.head_veto)
    if cfg.gap_swap:
        c = gap_swap(c, pos_p, pos_s)
    return sort_by_y(a), sort_by_y(c)
