"""One-image inference for the web demo, built on the apgev package (the same functions as apgev.evaluate).

    pipe = Pipeline("apgev_final.pt")
    res = pipe.predict_image(pil_image, box=None)     # box = crop (left, top, right, bottom); None = whole image
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from apgev.data import to_input                                   # noqa: E402
from apgev.infer import decode, proposals                         # noqa: E402
from apgev.metrics import overhang                                # noqa: E402
from apgev.models import APGEV, load_weights                      # noqa: E402
from apgev.postprocess import FALLBACK_PITCH, pitch_of            # noqa: E402
from apgev.train import postprocess_config                        # noqa: E402

CONFIG = REPO / "configs/apgev.yaml"


def _confidence(pts, cand, cand_s):
    """Display only: score of the nearest proposal within 0.35 pitch, None if the point was inserted."""
    if not len(pts):
        return []
    pitch = pitch_of(pts) or FALLBACK_PITCH
    out = []
    for q in pts:
        d = np.hypot(*(cand - q).T) if len(cand) else np.array([])
        j = int(np.argmin(d)) if len(d) else -1
        out.append(float(cand_s[j]) if j >= 0 and d[j] < 0.35 * pitch else None)
    return out


class Pipeline:
    def __init__(self, weights, config=CONFIG):
        cfg = yaml.safe_load(open(config))
        self.pp = postprocess_config(cfg)
        self.input_size = tuple(cfg["data"]["input_size"])
        self.net = APGEV(cfg["model"])
        ck = load_weights(self.net, weights)
        self.net.eval()
        w, h = self.input_size
        p = cfg["postprocess"]
        self.info = {"apgcc_epoch": int(ck.get("epoch", -1)), "input": f"{w}x{h}",
                     "postproc": {"ta": p["threshold"][0], "tc": p["threshold"][1],
                                  "ra": p["radius"][0], "rc": p["radius"][1]}}

    def predict_image(self, image: Image.Image, box=None):
        t0 = time.time()
        box = tuple(int(v) for v in (box or (0, 0, image.width, image.height)))
        crop = image.convert("RGB").crop(box)
        x, scale = to_input(crop, self.input_size)
        item = proposals(self.net, x[None], scale[None])[0]
        a, c = decode(item, self.pp)                       # both sorted top to bottom
        conf_a = _confidence(a, item["neg_p"], item["neg_s"])
        conf_c = _confidence(c, item["pos_p"], item["pos_s"])
        if len(a) == len(c) + 1 and len(c):
            oh = overhang(a, c).reshape(-1, 2)
            over = {"status": "dihitung", "left_right_px": oh.tolist()}
        else:
            over = {"status": "tidak dapat dihitung",
                    "reason": f"syarat jumlah anoda = katoda + 1 tidak terpenuhi ({len(a)} anoda, {len(c)} katoda)"}
        off = np.array(box[:2], float)
        return {"anode": (a + off).tolist(), "cathode": (c + off).tolist(),
                "anode_crop": a.tolist(), "cathode_crop": c.tolist(),
                "anode_confidence": conf_a, "cathode_confidence": conf_c,
                "counts": {"anode": len(a), "cathode": len(c)},
                "count_head": [float(v) for v in item["n_head"]], "overhang": over, "box": list(box),
                "crop_size": [crop.width, crop.height], "position_source": "APGCC",
                "seconds": round(time.time() - t0, 3)}
