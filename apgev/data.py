"""PBD5K loading for APGEV.

Expected layout (the released PBD5K archive):

    <root>/train_data/img_crop/*                cropped training images
    <root>/train_data/neg_point_mask_crop/*     anode point masks
    <root>/train_data/pos_point_mask_crop/*     cathode point masks
    <root>/PBD5K_test_data/img/*                full test frames
    <root>/PBD5K_test_data/crop_mask/*          battery cell region per test frame
    <root>/PBD5K_test_data/{neg,pos}_location/{regular,difficult,tough}/*.npy

Training images are already cropped to the cell. Test images are full frames:
they are cropped with crop_mask, and their ground truth is moved into crop
coordinates. Every image is resized to the input size (320 x 896 by default),
so x and y scale differently; `scale` in the target undoes the resize.

neg = anode (label 1), pos = cathode (label 2), as in the released files.
"""
from __future__ import annotations

import collections
import glob
import os
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from torch.utils.data import Dataset

ANODE, CATHODE = 1, 2
GROUPS = ("regular", "difficult", "tough")

# PBD5K attribute vocabulary, most specific first ("fork" is also inside
# "pole_piece_fork_interference"). The validation split is stratified by it.
ATTRIBUTES = [
    "the_pole_piece_is_too_close_to_the_tray",
    "battery_separator_shadow_interference",
    "pole_piece_fork_interference",
    "NG_lose_point",
    "clear", "blur", "fork", "tip", "bend",
]


def _one(pattern):
    c = glob.glob(pattern)
    if not c:
        raise FileNotFoundError(pattern)
    return c[0]


def attribute(name: str) -> str:
    s = os.path.splitext(os.path.basename(name))[0]
    for a in ATTRIBUTES:
        if a in s:
            return a
    return "other"


def mask_to_coords(path) -> np.ndarray:
    """Binary point mask -> (x, y) centroid of each connected component, sorted by y."""
    with Image.open(path) as im:
        a = np.array(im.convert("L")) > 127
    lab, n = ndimage.label(a)
    if n == 0:
        return np.zeros((0, 2), float)
    c = np.array(ndimage.center_of_mass(a, lab, range(1, n + 1)))   # (row, col)
    xy = c[:, ::-1]
    return xy[np.argsort(xy[:, 1])]


def crop_box(path):
    """Cell bounding box from a crop mask, as (left, top, right, bottom)."""
    with Image.open(path) as im:
        a = np.array(im.convert("L")) > 127
    ys, xs = np.where(a)
    if len(xs) == 0:
        raise ValueError(f"empty crop mask: {path}")
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def split_val(root, n_val=450, seed=42):
    """Hold out n_val training images as validation, stratified by attribute.
    Returns (val_names, train_names)."""
    names = sorted(os.path.splitext(os.path.basename(p))[0]
                   for p in glob.glob(str(Path(root) / "train_data" / "img_crop" / "*")))
    groups = collections.defaultdict(list)
    for s in names:
        groups[attribute(s)].append(s)
    rng = np.random.default_rng(seed)
    val = []
    for a in sorted(groups):
        g = sorted(groups[a])
        k = round(len(g) * n_val / len(names))
        val += list(rng.permutation(g)[:k])
    rest = [s for s in names if s not in set(val)]
    while len(val) < n_val:
        val.append(rest.pop(rng.integers(len(rest))))
    while len(val) > n_val:
        val.pop(rng.integers(len(val)))
    vs = set(val)
    return sorted(vs), [s for s in names if s not in vs]


class PBD5K(Dataset):
    """split: "train" (2,550 images), "val" (450), "trainval" (all 3,000), or "test" (2,000)."""

    def __init__(self, root, split, input_size=(320, 896), n_val=450, split_seed=42):
        self.root = Path(root)
        self.train_dir, self.test_dir = self.root / "train_data", self.root / "PBD5K_test_data"
        self.split, self.is_test = split, split == "test"
        self.input_size = tuple(input_size)
        self.group = {}
        if self.is_test:
            self.names = []
            for g in GROUPS:
                for f in sorted(glob.glob(str(self.test_dir / "neg_location" / g / "*.npy"))):
                    n = os.path.basename(f)[:-4]
                    self.names.append(n)
                    self.group[n] = g
        else:
            val, tr = split_val(self.root, n_val, split_seed)
            self.names = {"train": tr, "val": val, "trainval": sorted(val + tr)}[split]
        self._points = {}

    def __len__(self):
        return len(self.names)

    def _train_points(self, n):
        if n not in self._points:
            self._points[n] = (
                mask_to_coords(_one(str(self.train_dir / "neg_point_mask_crop" / (n + ".*")))),
                mask_to_coords(_one(str(self.train_dir / "pos_point_mask_crop" / (n + ".*")))))
        return self._points[n]

    def __getitem__(self, i):
        n = self.names[i]
        if self.is_test:
            box = crop_box(_one(str(self.test_dir / "crop_mask" / (n + ".*"))))
            with Image.open(_one(str(self.test_dir / "img" / (n + ".*")))) as im:
                full_w, full_h = im.size
                img = im.convert("RGB").crop(box)
            g, origin = self.group[n], np.array(box[:2], float)
            neg = np.load(self.test_dir / "neg_location" / g / (n + ".npy")).astype(float) - origin
            pos = np.load(self.test_dir / "pos_location" / g / (n + ".npy")).astype(float) - origin
        else:
            with Image.open(_one(str(self.train_dir / "img_crop" / (n + ".*")))) as im:
                img = im.convert("RGB")
                full_w, full_h = im.size
                box = (0, 0, full_w, full_h)
            neg, pos = self._train_points(n)
        x, scale = to_input(img, self.input_size)
        points = (np.concatenate([neg, pos]) if len(pos) else neg) * scale
        labels = np.concatenate([np.full(len(neg), ANODE), np.full(len(pos), CATHODE)])
        W, H = img.size
        target = {
            "point": torch.from_numpy(points).float(),
            "labels": torch.from_numpy(labels).long(),
            "name": n,
            "scale": torch.tensor(scale, dtype=torch.float),     # undoes the resize
            "orig_size": torch.tensor([W, H]),                     # crop size
            "full_size": torch.tensor([full_w, full_h]),           # frame size, the metrics' h x w
            "box": torch.tensor(box),
        }
        return x, target


def to_input(img: Image.Image, input_size=(320, 896)):
    """Resize a cell crop to the network input. Returns (tensor CxHxW in [0, 1], (sx, sy))."""
    W, H = img.size
    tw, th = input_size
    x = img.resize((tw, th), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(x, np.float32).transpose(2, 0, 1) / 255.0)
    return x, np.array([tw / W, th / H])


class HFlip(Dataset):
    """Mirror image and points left to right with probability p. Plates stack
    vertically, so a mirror keeps the anode and cathode identity."""

    def __init__(self, ds, p=0.5):
        self.ds, self.p = ds, p

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        x, t = self.ds[i]
        if random.random() < self.p:
            x = torch.flip(x, dims=[2])
            t = dict(t)
            pts = t["point"].clone()
            pts[:, 0] = x.shape[2] - 1 - pts[:, 0]
            t["point"] = pts
        return x, t


def collate(batch):
    return torch.stack([b[0] for b in batch]), [b[1] for b in batch]
