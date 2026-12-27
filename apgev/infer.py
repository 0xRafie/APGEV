"""From images to endpoint coordinates and plate counts."""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from .data import ANODE, CATHODE, crop_box, to_input
from .postprocess import CANDIDATE_FLOOR, PostprocessConfig, postprocess


@torch.no_grad()
def proposals(model, x, scales):
    """One forward pass. Returns, per image, the proposals above CANDIDATE_FLOOR in
    crop pixels (neg = anode, pos = cathode), their scores, and the head counts.

    x: (B, 3, H, W) input batch; scales: (B, 2) float32 (sx, sy) of the resize.
    """
    model.eval()
    out = model(x)
    prob = torch.softmax(out["pred_logits"], -1).cpu().numpy()
    pts = out["pred_points"].cpu().numpy()
    counts = out["pred_count"].cpu().numpy()
    items = []
    for b in range(len(x)):
        item = {"n_head": counts[b]}
        for k, name in ((ANODE, "neg"), (CATHODE, "pos")):
            s = prob[b, :, k]
            keep = s > CANDIDATE_FLOOR
            item[name + "_p"] = pts[b][keep] / scales[b]
            item[name + "_s"] = s[keep]
        items.append(item)
    return items


def decode(item, cfg: PostprocessConfig):
    return postprocess(item["neg_p"], item["neg_s"], item["pos_p"], item["pos_s"], item["n_head"], cfg)


def predict_image(model, image, cfg: PostprocessConfig, crop_mask=None, box=None,
                  input_size=(320, 896), device="cpu"):
    """Predict one X-ray image.

    image: path or PIL image. The cell region comes from crop_mask (a PBD5K crop
    mask), from box (left, top, right, bottom), or is the whole image.
    Returns anode and cathode endpoints in the coordinates of the full image,
    each sorted from top to bottom, plus the counting head's estimate.
    """
    img = Image.open(image) if not isinstance(image, Image.Image) else image
    img = img.convert("RGB")
    if crop_mask is not None:
        box = crop_box(crop_mask)
    if box is None:
        box = (0, 0, *img.size)
    x, scale = to_input(img.crop(box), input_size)
    item = proposals(model, x[None].to(device), scale[None].astype(np.float32))[0]
    anode, cathode = decode(item, cfg)
    origin = np.array(box[:2], float)
    return {"anode": anode + origin, "cathode": cathode + origin,
            "count_head": item["n_head"].tolist(), "box": tuple(box)}
