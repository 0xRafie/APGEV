"""APGEV network: APGCC (VGG16-BN encoder, IFI decoder) plus a counting head."""
from __future__ import annotations

import torch
import torch.nn as nn

from .apgcc.criterion import SetCriterion_Crowd
from .apgcc.decoder import IFI_Decoder_Model
from .apgcc.encoder import Base_VGG
from .apgcc.matcher import HungarianMatcher_Crowd
from .apg import APGLoss
from .count_head import CountHead, count_loss

ANODE, CATHODE = 1, 2      # class indices; 0 is background


class APGEV(nn.Module):
    def __init__(self, model_cfg: dict, pretrained_backbone: bool = False):
        super().__init__()
        m = model_cfg
        self.encoder = Base_VGG(name=m["encoder"], last_pool=False, pretrained=pretrained_backbone)
        n_anchor = m["row"] * m["line"]
        self.decoder = IFI_Decoder_Model(
            in_planes=self.encoder.get_outplanes(), line=m["line"], row=m["row"],
            num_anchor_points=n_anchor, sync_bn=False,
            AUX_EN=False, AUX_NUMBER=None, AUX_RANGE=None, AUX_kwargs=None, **m["decoder"])
        self.count_head = CountHead(self.encoder.get_outplanes()[-1])

    def forward(self, x):
        feats = self.encoder(x)
        out = self.decoder(x, feats)
        out["pred_count"], out["count_map"] = self.count_head(feats[-1])
        return out


def build_criterion(loss_cfg: dict):
    matcher = HungarianMatcher_Crowd(cost_class=loss_cfg["cost_class"], cost_point=loss_cfg["cost_point"])
    return SetCriterion_Crowd(num_classes=2, matcher=matcher,
                              weight_dict={"loss_ce": loss_cfg["ce"], "loss_points": loss_cfg["points"]},
                              eos_coef=loss_cfg["eos_coef"],
                              aux_kwargs={"AUX_NUMBER": None, "AUX_RANGE": None, "AUX_kwargs": None})


def load_weights(model: APGEV, path, map_location="cpu"):
    """Load an APGEV checkpoint. Also reads the training checkpoints of the thesis,
    which keep the APGCC weights under "model" and the counting head under "count_head"."""
    ck = torch.load(path, map_location=map_location, weights_only=False)
    if "count_head" in ck:
        sd = dict(ck["model"])
        sd.update({"count_head." + k: v for k, v in ck["count_head"].items()})
    else:
        sd = ck["model"]
    model.load_state_dict(sd)
    return ck


__all__ = ["APGEV", "ANODE", "CATHODE", "APGLoss", "build_criterion", "count_loss", "load_weights"]
