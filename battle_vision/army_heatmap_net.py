"""Siamese-Diff FPN network for real-time main_army spatial heatmap prediction.

Uses a lightweight 3-stage ResNet18 encoder (stem + layer1..3, strides 4/8/16,
2.8M params, FrozenBN to avoid small-batch shift and village memorization),
fuses [cur, cur - pre, |cur - pre|] across strides 4/8/16 via a compact FPN
decoder, and outputs a 128x160 probability heatmap of Miner + Hog + Druid density.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

INPUT_W = 640
INPUT_H = 512
OUT_W = INPUT_W // 4  # 160
OUT_H = INPUT_H // 4  # 128

# Bottom HUD occupies y >= 840/960 = 0.875 -> row 112..127 in OUT_H=128
HUD_BOTTOM_Y_FRAC = 840.0 / 960.0

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class _ConvGNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, groups: int = 8, dropout: float = 0.0):
        super().__init__()
        g = min(groups, out_ch)
        while out_ch % g != 0 and g > 1:
            g -= 1
        layers: List[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=k // 2, bias=False),
            nn.GroupNorm(g, out_ch),
            nn.SiLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SiameseArmyHeatmapNet(nn.Module):
    """Shared 3-stage ResNet18 encoder (strides 4/8/16, FrozenBN) + change-aware FPN."""

    def __init__(
        self,
        fpn_dim: int = 64,
        pretrained: bool = True,
        dropout: float = 0.20,
        use_layer4: bool = False,
        freeze_bn: bool = True,
    ):
        super().__init__()
        self.use_layer4 = bool(use_layer4)
        self.freeze_bn = bool(freeze_bn)
        weights = tvm.ResNet18_Weights.DEFAULT if pretrained else None
        enc = tvm.resnet18(weights=weights)
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu, enc.maxpool)
        self.layer1 = enc.layer1  # 64,  stride 4
        self.layer2 = enc.layer2  # 128, stride 8
        self.layer3 = enc.layer3  # 256, stride 16
        self.layer4 = enc.layer4 if self.use_layer4 else None

        # Fuse [cur, cur - pre, |cur - pre|] -> 3*C -> fpn_dim at each pyramid level
        self.lat2 = _ConvGNAct(64 * 3, fpn_dim, k=1)
        self.lat3 = _ConvGNAct(128 * 3, fpn_dim, k=1)
        self.lat4 = _ConvGNAct(256 * 3, fpn_dim, k=1)
        self.lat5 = _ConvGNAct(512 * 3, fpn_dim, k=1) if self.use_layer4 else None

        self.smooth4 = _ConvGNAct(fpn_dim, fpn_dim, k=3, dropout=dropout)
        self.smooth3 = _ConvGNAct(fpn_dim, fpn_dim, k=3, dropout=dropout)
        self.smooth2 = _ConvGNAct(fpn_dim, fpn_dim, k=3, dropout=dropout)

        self.head = nn.Sequential(
            _ConvGNAct(fpn_dim, fpn_dim // 2, k=3, dropout=0.0),
            nn.Conv2d(fpn_dim // 2, 1, kernel_size=1),
        )
        nn.init.constant_(self.head[-1].bias, -2.5)
        if self.freeze_bn:
            self._freeze_backbone_bn()

    def _freeze_backbone_bn(self) -> None:
        mods = [self.stem, self.layer1, self.layer2, self.layer3]
        if self.layer4 is not None:
            mods.append(self.layer4)
        for mod in mods:
            for m in mod.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
                    for p in m.parameters():
                        p.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.freeze_bn:
            self._freeze_backbone_bn()
        return self

    def _encode_single(self, x: torch.Tensor):
        s = self.stem(x)
        c2 = self.layer1(s)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4) if self.layer4 is not None else None
        return c2, c3, c4, c5

    def forward(self, cur: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
        b = cur.shape[0]
        both = torch.cat([cur, pre], dim=0)
        c2, c3, c4, c5 = self._encode_single(both)

        def _fuse(feat: torch.Tensor, proj: nn.Module) -> torch.Tensor:
            f_cur, f_pre = feat[:b], feat[b:]
            diff = f_cur - f_pre
            return proj(torch.cat([f_cur, diff, diff.abs()], dim=1))

        if self.use_layer4 and c5 is not None and self.lat5 is not None:
            p5 = _fuse(c5, self.lat5)
            p4 = self.smooth4(_fuse(c4, self.lat4) + F.interpolate(p5, size=c4.shape[-2:], mode="bilinear", align_corners=False))
        else:
            p4 = self.smooth4(_fuse(c4, self.lat4))

        p3 = self.smooth3(_fuse(c3, self.lat3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False))
        p2 = self.smooth2(_fuse(c2, self.lat2) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False))
        return self.head(p2)


def preprocess_bgr_pair(
    frame_bgr: np.ndarray,
    pre_bgr: np.ndarray,
    in_w: int = INPUT_W,
    in_h: int = INPUT_H,
) -> Tuple[torch.Tensor, torch.Tensor]:
    cur = cv2.resize(frame_bgr, (in_w, in_h), interpolation=cv2.INTER_AREA)
    pre = cv2.resize(pre_bgr, (in_w, in_h), interpolation=cv2.INTER_AREA)
    cur = cv2.cvtColor(cur, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    pre = cv2.cvtColor(pre, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    cur = (cur - mean) / std
    pre = (pre - mean) / std
    cur_t = torch.from_numpy(cur.transpose(2, 0, 1)).unsqueeze(0)
    pre_t = torch.from_numpy(pre.transpose(2, 0, 1)).unsqueeze(0)
    return cur_t, pre_t


def load_army_heatmap_model(
    weights_path: Path,
    device: str = "cuda",
) -> Tuple[SiameseArmyHeatmapNet, Dict]:
    ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    model = SiameseArmyHeatmapNet(
        fpn_dim=int(cfg.get("fpn_dim", 64)),
        pretrained=False,
        dropout=0.0,
        use_layer4=bool(cfg.get("use_layer4", True)),
        freeze_bn=bool(cfg.get("freeze_bn", False)),
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, ckpt


@torch.no_grad()
def predict_army_heatmap(
    model: SiameseArmyHeatmapNet,
    frame_bgr: np.ndarray,
    pre_bgr: np.ndarray,
    device: str = "cuda",
    use_amp: bool = True,
) -> np.ndarray:
    cur_t, pre_t = preprocess_bgr_pair(frame_bgr, pre_bgr)
    cur_t = cur_t.to(device, non_blocking=True)
    pre_t = pre_t.to(device, non_blocking=True)
    amp_ok = use_amp and str(device).startswith("cuda")
    with torch.amp.autocast(device_type="cuda", enabled=amp_ok):
        logits = model(cur_t, pre_t)
    prob = torch.sigmoid(logits)[0, 0].float().cpu().numpy()
    hud_row = int(round(prob.shape[0] * HUD_BOTTOM_Y_FRAC))
    prob[hud_row:, :] = 0.0
    return prob


def heatmap_centroid_and_mass(
    prob_map: np.ndarray,
    thresh: float = 0.45,
    orig_w: int = 1200,
    orig_h: int = 960,
) -> Tuple[Optional[Tuple[float, float]], float, float]:
    max_p = float(prob_map.max())
    active = prob_map >= thresh
    n_act = int(active.sum())
    if n_act == 0:
        return None, 0.0, max_p
    w = np.where(active, prob_map, 0.0)
    total = float(w.sum())
    ys, xs = np.indices(prob_map.shape, dtype=np.float32)
    cx = float((w * (xs + 0.5)).sum() / max(total, 1e-6)) * (float(orig_w) / float(prob_map.shape[1]))
    cy = float((w * (ys + 0.5)).sum() / max(total, 1e-6)) * (float(orig_h) / float(prob_map.shape[0]))
    return (cx, cy), float(n_act) / float(prob_map.size), max_p


def heatmap_to_polygons(
    prob_map: np.ndarray,
    thresh: float = 0.45,
    min_area_px: float = 220.0,
    orig_w: int = 1200,
    orig_h: int = 960,
) -> List[np.ndarray]:
    mask_u8 = (prob_map >= thresh).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    sx = float(orig_w) / float(prob_map.shape[1])
    sy = float(orig_h) / float(prob_map.shape[0])
    polys: List[np.ndarray] = []
    for cnt in contours:
        if len(cnt) < 3:
            continue
        eps = 0.025 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2).astype(np.float32)
        if len(approx) < 3:
            continue
        approx[:, 0] = np.clip((approx[:, 0] + 0.5) * sx, 0.0, float(orig_w - 1))
        approx[:, 1] = np.clip((approx[:, 1] + 0.5) * sy, 0.0, float(orig_h - 1))
        if cv2.contourArea(approx) >= min_area_px:
            polys.append(approx)
    return polys
