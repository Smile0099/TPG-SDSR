# -*- coding: utf-8 -*-
"""Loss utilities for precipitation and vector-wind super-resolution."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def charbonnier(x: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    return torch.sqrt(x * x + eps * eps)


def channel_rmse(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return torch.sqrt(F.mse_loss(pred, target) + eps)


def gradient_xy(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    dx = x[..., :, 1:] - x[..., :, :-1]
    dy = x[..., 1:, :] - x[..., :-1, :]
    dx = F.pad(dx, (0, 1, 0, 0), mode="replicate")
    dy = F.pad(dy, (0, 0, 0, 1), mode="replicate")
    return dx, dy


def coarse_consistency_loss(pred_hr: torch.Tensor, lr: torch.Tensor, scale: int, channels=None) -> torch.Tensor:
    if channels is not None:
        pred_hr = pred_hr[:, channels]
        lr = lr[:, channels]
    coarse = F.avg_pool2d(pred_hr, kernel_size=int(scale), stride=int(scale))
    return F.l1_loss(coarse, lr)


class PositiveSoftmaxLossMixer(nn.Module):
    """Positive learnable mixer; weights stay positive and normalized around mean=1."""
    def __init__(self, num_losses: int, max_factor: float = 2.5):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(int(num_losses)))
        self.max_factor = float(max_factor)

    def forward(self, losses):
        stacked = torch.stack(list(losses))
        weights = torch.softmax(self.logits, dim=0) * len(losses)
        if self.max_factor > 0:
            weights = weights.clamp(max=self.max_factor)
            weights = weights * (len(losses) / weights.sum().clamp_min(1e-6))
        return (weights.to(stacked.device, stacked.dtype) * stacked).sum(), weights.detach()


class MeteorologyDownscaleLoss(nn.Module):
    """
    Objective for [precip, u, v] downscaling.

    loss_family:
      - 'rmse_balanced' default: precip/u/v all use RMSE, keeps precipitation and wind terms on comparable metric scales;
      - 'charbonnier_precip': precip uses Charbonnier, winds use channel RMSE.
    """
    def __init__(self, configs):
        super().__init__()
        self.cfg = configs
        self.pc = int(getattr(configs, "precip_channel", 0))
        self.uc = int(getattr(configs, "u_channel", 1))
        self.vc = int(getattr(configs, "v_channel", 2))
        self.scale = int(getattr(configs, "scale", 8))
        self.charb_eps = float(getattr(configs, "charbonnier_eps", 1e-3))
        self.loss_family = str(getattr(configs, "loss_family", "rmse_balanced")).lower()

        self.precip_w = float(getattr(configs, "precip_loss_weight", 1.0))
        self.precip_grad_w = float(getattr(configs, "precip_grad_weight", 0.0))
        self.precip_extreme_gamma = float(getattr(configs, "precip_extreme_gamma", 0.0))
        self.precip_wet_bce_w = float(getattr(configs, "precip_wet_bce_weight", 0.0))
        self.precip_wet_threshold_norm = getattr(configs, "precip_wet_threshold_norm", None)
        self.precip_wet_temp = float(getattr(configs, "precip_wet_temp_norm", getattr(configs, "precip_wet_temp_raw", 1.0)))

        self.wind_w = float(getattr(configs, "wind_loss_weight", 1.0))
        self.wind_vector_w = float(getattr(configs, "wind_vector_weight", 0.0))
        self.wind_grad_w = float(getattr(configs, "wind_grad_weight", 0.0))
        self.coarse_w = float(getattr(configs, "coarse_consistency_weight", 0.0))

        mixer = str(getattr(configs, "loss_mixer", "fixed")).lower()
        self.mixer = PositiveSoftmaxLossMixer(4, max_factor=float(getattr(configs, "loss_mixer_max_factor", 2.5))) \
            if mixer == "positive_softmax" else None

    def _extreme_weight(self, tgt_p: torch.Tensor) -> torch.Tensor:
        if self.precip_extreme_gamma <= 0:
            return torch.ones_like(tgt_p)
        ref = tgt_p.detach().abs()
        scale = ref.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        return 1.0 + self.precip_extreme_gamma * torch.clamp(ref / scale - 1.0, min=0.0, max=3.0)

    def _precip_base_loss(self, pred_p: torch.Tensor, tgt_p: torch.Tensor) -> torch.Tensor:
        diff = pred_p - tgt_p
        weight = self._extreme_weight(tgt_p)
        if self.loss_family in ("charbonnier_precip", "charb", "rain_charb"):
            return (charbonnier(diff, self.charb_eps) * weight).sum() / weight.sum().clamp_min(1e-6)
        # default: RMSE with optional extreme weighting, same scale as the main training loss.
        return torch.sqrt(((diff * diff) * weight).sum() / weight.sum().clamp_min(1e-6) + 1e-8)

    def _precip_grad_loss(self, pred_p: torch.Tensor, tgt_p: torch.Tensor) -> torch.Tensor:
        px, py = gradient_xy(pred_p)
        tx, ty = gradient_xy(tgt_p)
        return charbonnier(px - tx, self.charb_eps).mean() + charbonnier(py - ty, self.charb_eps).mean()

    def _wet_bce_loss(self, pred_p: torch.Tensor, tgt_p: torch.Tensor) -> torch.Tensor:
        if self.precip_wet_threshold_norm is None or self.precip_wet_bce_w <= 0:
            return pred_p.new_tensor(0.0)
        threshold = float(self.precip_wet_threshold_norm)
        temp = max(float(self.precip_wet_temp), 1e-6)
        logits = (pred_p - threshold) / temp
        target = (tgt_p > threshold).to(dtype=pred_p.dtype)
        return F.binary_cross_entropy_with_logits(logits, target)

    def _wind_channel_loss(self, pred: torch.Tensor, tgt: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u = channel_rmse(pred[:, self.uc:self.uc + 1], tgt[:, self.uc:self.uc + 1])
        v = channel_rmse(pred[:, self.vc:self.vc + 1], tgt[:, self.vc:self.vc + 1])
        return u + v, u, v

    def _wind_vector_loss(self, pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        pred_w = pred[:, [self.uc, self.vc]]
        tgt_w = tgt[:, [self.uc, self.vc]]
        pred_mag = torch.sqrt((pred_w * pred_w).sum(dim=1, keepdim=True) + 1e-6)
        tgt_mag = torch.sqrt((tgt_w * tgt_w).sum(dim=1, keepdim=True) + 1e-6)
        mag = F.l1_loss(pred_mag, tgt_mag)
        cos = (pred_w * tgt_w).sum(dim=1, keepdim=True) / (pred_mag * tgt_mag + 1e-6)
        direction = (1.0 - cos.clamp(-1.0, 1.0)).mean()
        return mag + 0.05 * direction

    def _wind_grad_loss(self, pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        pred_w = pred[:, [self.uc, self.vc]]
        tgt_w = tgt[:, [self.uc, self.vc]]
        px, py = gradient_xy(pred_w)
        tx, ty = gradient_xy(tgt_w)
        return F.l1_loss(px, tx) + F.l1_loss(py, ty)

    def forward(self, pred: torch.Tensor, target: torch.Tensor, lr: Optional[torch.Tensor] = None, return_components: bool = False):
        pred_p = pred[:, self.pc:self.pc + 1]
        tgt_p = target[:, self.pc:self.pc + 1]

        precip = self._precip_base_loss(pred_p, tgt_p)
        precip_grad = self._precip_grad_loss(pred_p, tgt_p) if self.precip_grad_w > 0 else pred.new_tensor(0.0)
        wet_bce = self._wet_bce_loss(pred_p, tgt_p)
        precip_total = self.precip_w * precip + self.precip_grad_w * precip_grad + self.precip_wet_bce_w * wet_bce

        wind_base, wind_u, wind_v = self._wind_channel_loss(pred, target)
        wind_vec = self._wind_vector_loss(pred, target) if self.wind_vector_w > 0 else pred.new_tensor(0.0)
        wind_grad = self._wind_grad_loss(pred, target) if self.wind_grad_w > 0 else pred.new_tensor(0.0)
        wind_total = self.wind_w * wind_base + self.wind_vector_w * wind_vec + self.wind_grad_w * wind_grad

        coarse = pred.new_tensor(0.0)
        if lr is not None and self.coarse_w > 0:
            coarse = coarse_consistency_loss(pred, lr, self.scale)

        coarse_total = self.coarse_w * coarse
        if self.mixer is not None:
            total, mix_w = self.mixer([precip_total, wind_total, coarse_total, pred.new_tensor(0.0)])
        else:
            mix_w = pred.new_tensor([1.0, 1.0, 1.0, 1.0])
            total = precip_total + wind_total + coarse_total

        components = {
            "precip_total": precip_total,
            "wind_total": wind_total,
            "coarse_total": coarse_total,
        }

        stats: Dict[str, torch.Tensor] = {
            "loss": total.detach(),
            "precip": precip.detach(),
            "precip_grad": precip_grad.detach(),
            "wet_bce": wet_bce.detach(),
            "wind": wind_base.detach(),
            "wind_u": wind_u.detach(),
            "wind_v": wind_v.detach(),
            "wind_vec": wind_vec.detach(),
            "wind_grad": wind_grad.detach(),
            "coarse": coarse.detach(),
            "mixer_weights": mix_w.detach(),
        }
        if return_components:
            return total, stats, components
        return total, stats
