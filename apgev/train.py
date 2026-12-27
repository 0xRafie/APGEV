"""Train APGEV in two stages.

    # stage 1: from the APGCC ShanghaiTech A weights, 70 epochs, constant learning rate
    python -m apgev.train --data PBD5K --stage 1 --init SHHA_best.pth --out runs/stage1
    # stage 2: 20-epoch linear decay from the stage-1 weights, stopped after epoch 14
    python -m apgev.train --data PBD5K --stage 2 --init runs/stage1/last.pt --out runs/stage2

The thesis model trains on all 3,000 training images (--split trainval). Use
--split train to keep the 450 validation images out, and --val-every to score
them with the full post-processing during training. Training on a GPU is not
bit-for-bit reproducible, so a new run lands near, not exactly on, the
reported numbers.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from .data import ANODE, CATHODE, HFlip, PBD5K, collate
from .metrics import Evaluator
from .models import APGEV, APGLoss, build_criterion, count_loss
from .infer import decode, proposals
from .postprocess import PostprocessConfig


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def postprocess_config(cfg):
    return PostprocessConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg["postprocess"].items()})


def seed_everything(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_init(model, path, stage):
    """Stage 1 starts from an APGCC checkpoint: tensors whose shape differs (the
    two-class head of ShanghaiTech A) and the counting head start from their
    initialisation. Stage 2 loads everything from the stage-1 checkpoint."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck.get("model", ck)
    if "count_head" in ck:
        sd = {**sd, **{"count_head." + k: v for k, v in ck["count_head"].items()}}
    own = model.state_dict()
    match = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    model.load_state_dict(match, strict=False)
    skipped = sorted(set(sd) - set(match))
    missing = sorted(set(own) - set(match))
    if stage == 2 and missing:
        raise SystemExit(f"stage 2 needs a full APGEV checkpoint; missing {missing[:3]}...")
    print(f"init     : {path}: {len(match)} tensors loaded, {len(skipped)} skipped (shape), "
          f"{len(missing)} start from initialisation")


def make_optimizer(model, lr, lr_backbone, weight_decay):
    """Two groups as in APGCC: the encoder learns ten times slower."""
    enc = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    return torch.optim.AdamW([{"params": enc, "lr": lr_backbone}, {"params": rest, "lr": lr}],
                             weight_decay=weight_decay)


def train_step(model, criterion, apg, x, targets, opt, loss_cfg, clip):
    out = model(x)
    losses = criterion(out, targets)
    loss = losses["loss_ce"] * loss_cfg["ce"] + losses["loss_points"] * loss_cfg["points"]
    losses["loss_count"] = count_loss(out["pred_count"], targets, ANODE, CATHODE)
    loss = loss + loss_cfg["count"] * losses["loss_count"]
    if apg is not None:
        losses["loss_apg"] = apg(model.decoder, targets, tuple(x.shape[-2:]))
        loss = loss + loss_cfg["apg"] * losses["loss_apg"]
    if not torch.isfinite(loss):
        raise RuntimeError("non-finite loss: " + ", ".join(f"{k}={float(v)}" for k, v in losses.items()))
    opt.zero_grad()
    loss.backward()
    if clip > 0:   # as trained: the clip covers the APGCC part, not the counting head
        torch.nn.utils.clip_grad_norm_([p for n, p in model.named_parameters()
                                        if not n.startswith("count_head.")], clip)
    opt.step()
    return float(loss), {k: float(v) for k, v in losses.items()}


@torch.no_grad()
def evaluate_split(model, loader, pp_cfg, device):
    ev = Evaluator()
    for x, targets in loader:
        scales = np.stack([t["scale"].numpy() for t in targets])
        for item, t in zip(proposals(model, x.to(device), scales), targets):
            a, c = decode(item, pp_cfg)
            gt = t["point"].numpy() / t["scale"].numpy()
            lab = t["labels"].numpy()
            W, H = t["full_size"].tolist()
            ev.update(a, c, gt[lab == ANODE], gt[lab == CATHODE], H, W)
    return ev.result()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="PBD5K root folder")
    ap.add_argument("--config", type=Path, default=Path(__file__).resolve().parent.parent / "configs/apgev.yaml")
    ap.add_argument("--stage", type=int, choices=[1, 2], required=True)
    ap.add_argument("--init", type=Path, required=True,
                    help="stage 1: APGCC ShanghaiTech A weights; stage 2: the stage-1 checkpoint")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", default="trainval", choices=["trainval", "train"])
    ap.add_argument("--val-every", type=int, default=0, help="score the validation split every N epochs (0 = never)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--resume", action="store_true", help="continue from <out>/last.pt")
    ap.add_argument("--max-hours", type=float, default=0,
                    help="stop after the last epoch that fits in this many hours (0 = no limit); "
                         "continue later with --resume, e.g. across 12-hour Kaggle sessions")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    tc, lc = cfg["train"], cfg["loss"]
    sc = tc[f"stage{args.stage}"]
    seed_everything(sc["seed"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = APGEV(cfg["model"])
    load_init(model, args.init, args.stage)
    model.to(dev)
    criterion = build_criterion(lc).to(dev)
    apg = (APGLoss(lc["apg_number"], lc["apg_range"], *lc["apg_loc"], seed=sc["seed"] + 1, device=dev)
           if lc["apg"] > 0 else None)
    opt = make_optimizer(model, sc["lr"], sc["lr_backbone"], tc["weight_decay"])
    lr0 = [g["lr"] for g in opt.param_groups]

    d = cfg["data"]
    ds = PBD5K(args.data, args.split, d["input_size"], d["n_val"], d["split_seed"])
    train_set = HFlip(ds, tc["flip"]) if tc["flip"] > 0 else ds
    dl = DataLoader(train_set, batch_size=tc["batch"], shuffle=True, collate_fn=collate, num_workers=args.workers)
    dl_val = None
    if args.val_every:
        dl_val = DataLoader(PBD5K(args.data, "val", d["input_size"], d["n_val"], d["split_seed"]),
                            batch_size=tc["batch"], shuffle=False, collate_fn=collate, num_workers=args.workers)
    pp_cfg = postprocess_config(cfg)

    args.out.mkdir(parents=True, exist_ok=True)
    start = 0
    if args.resume and (args.out / "last.pt").exists():
        ck = torch.load(args.out / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start = ck["epoch"] + 1
        print(f"resume   : epoch {start}")
    last_epoch = min(sc["epochs"] - 1, sc.get("stop_after", sc["epochs"] - 1))
    print(f"device {dev} | {args.split} {len(ds)} images | epochs {start}..{last_epoch} | "
          f"lr {sc['lr']} / encoder {sc['lr_backbone']} ({sc['schedule']})")

    log = open(args.out / "log.jsonl", "a")
    t_start, slowest = time.time(), 0.0
    for epoch in range(start, last_epoch + 1):
        if args.max_hours and time.time() - t_start + slowest > args.max_hours * 3600:
            print(f"stopped  : time budget of {args.max_hours} h reached before epoch {epoch}; "
                  f"continue with --resume", flush=True)
            return False
        f = 1.0 if sc["schedule"] == "constant" else 1 - epoch / sc["epochs"]
        for g, base in zip(opt.param_groups, lr0):
            g["lr"] = base * f
        model.train(); criterion.train()
        t0, total, n = time.time(), 0.0, 0
        for x, targets in dl:
            x = x.to(dev)
            for t in targets:
                t["point"], t["labels"] = t["point"].to(dev), t["labels"].to(dev)
            loss, _ = train_step(model, criterion, apg, x, targets, opt, lc, tc["clip_max_norm"])
            total, n = total + loss, n + 1
        rec = {"epoch": epoch, "loss": total / max(n, 1), "seconds": round(time.time() - t0, 1)}
        if dl_val is not None and (epoch + 1) % args.val_every == 0:
            rec["val"] = evaluate_split(model, dl_val, pp_cfg, dev)
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n"); log.flush()
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch}, args.out / "last.pt")
        slowest = max(slowest, time.time() - t0)
    torch.save({"model": model.state_dict(), "epoch": last_epoch}, args.out / "final.pt")
    print(f"weights  : {args.out / 'final.pt'}")
    return True


if __name__ == "__main__":
    main()
