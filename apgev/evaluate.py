"""Score APGEV on the PBD5K test split with the eight official metrics.

    python -m apgev.evaluate --data PBD5K --weights apgev_final.pt --out results/

Prints the metrics per difficulty group and for all 2,000 images (the
per-image average, as in the PBD5K article), and writes them to metrics.json.
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import ANODE, CATHODE, GROUPS, PBD5K, collate
from .infer import decode, proposals
from .metrics import KEYS, Evaluator
from .models import APGEV, load_weights
from .train import load_config, postprocess_config


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="PBD5K root folder")
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=Path(__file__).resolve().parent.parent / "configs/apgev.yaml")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--save-predictions", action="store_true", help="also write predictions.pkl")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    pp = postprocess_config(cfg)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = APGEV(cfg["model"])
    load_weights(model, args.weights)
    model.to(dev).eval()
    d = cfg["data"]
    ds = PBD5K(args.data, args.split, d["input_size"], d["n_val"], d["split_seed"])
    dl = DataLoader(ds, batch_size=args.batch, shuffle=False, collate_fn=collate)

    ev = {"all": Evaluator()}
    preds, t0 = {}, time.time()
    for x, targets in dl:
        scales = np.stack([t["scale"].numpy() for t in targets])
        for item, t in zip(proposals(model, x.to(dev), scales), targets):
            a, c = decode(item, pp)
            gt = t["point"].numpy() / t["scale"].numpy()
            lab = t["labels"].numpy()
            W, H = t["full_size"].tolist()     # the metrics divide by the full frame area
            g = ds.group.get(t["name"])
            for k in ("all", g) if g else ("all",):
                ev.setdefault(k, Evaluator()).update(a, c, gt[lab == ANODE], gt[lab == CATHODE], H, W)
            preds[t["name"]] = {"anode": a, "cathode": c, "group": g}
        print(f"  {len(preds)}/{len(ds)}  {time.time() - t0:.0f}s", flush=True)

    res = {k: ev[k].result() for k in [g for g in GROUPS if g in ev] + ["all"]}
    print(f"\n{'':10}" + "".join(f"{k:>9}" for k in KEYS))
    for g, r in res.items():
        print(f"{g:10}" + "".join(f"{r[k] * 1e6:9.4f}" if k.endswith("L-MAE") or k == "OH-MAE"
                                   else f"{r[k]:9.4f}" for k in KEYS))
    print("(AL-MAE, CL-MAE and OH-MAE are shown x 1e-6)")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(res, indent=1))
    if args.save_predictions:
        with open(args.out / "predictions.pkl", "wb") as f:
            pickle.dump(preds, f)
    print(f"saved    : {args.out / 'metrics.json'}")


if __name__ == "__main__":
    main()
