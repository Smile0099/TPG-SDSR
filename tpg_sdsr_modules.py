# -*- coding: utf-8 -*-
"""Base modules for TPG-SDSR.

This file contains U-TGRC, PPS Decoder and PCM components named as in the paper.
"""

from __future__ import annotations

from typing import Iterable, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _cfg_value(configs, canonical_name: str, default=None):
    if configs is None:
        return default
    return getattr(configs, canonical_name, default)


def _cfg_bool(configs, canonical_name: str, default: bool = True) -> bool:
    return bool(_cfg_value(configs, canonical_name, default))


def _tuple_int(value, default: Iterable[int]) -> Tuple[int, ...]:
    if value is None:
        return tuple(int(v) for v in default)
    if isinstance(value, int):
        return (int(value),)
    if isinstance(value, str):
        clean = value.replace('(', '').replace(')', '').replace('[', '').replace(']', '')
        parts = [p.strip() for p in clean.split(',') if p.strip()]
        return tuple(int(p) for p in parts) if parts else tuple(int(v) for v in default)
    if isinstance(value, (list, tuple)):
        return tuple(int(v) for v in value)
    raise TypeError(f'Unsupported tuple config type: {type(value)}')


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, int(channels), 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, int(channels), 1, 1))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        return (x - mean) * torch.rsqrt(var + self.eps) * self.weight + self.bias


class SimpleGate(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x.chunk(2, dim=1)
        return a * b


class TopographyInformedGatedResidualCell(nn.Module):
    """TGRC cell used repeatedly inside the U-TGRC backbone.

    The cell follows Eq. (25)-(32): normalization, gate/value split, local-dilated value mixing, channel attention and gated feed-forward update.
    """

    def __init__(self, channels: int, configs=None, dilation: int = 2):
        super().__init__()
        channels = int(channels)
        expansion = float(_cfg_value(configs, 'utgrc_expansion', 1.75))
        hidden = max(int(round(channels * expansion)), channels)
        dropout = float(_cfg_value(configs, 'utgrc_dropout', _cfg_value(configs, 'dropout', 0.05)))
        layer_scale = float(_cfg_value(configs, 'utgrc_layer_scale_init', 1e-2))
        dilation = max(int(dilation), 1)
        use_value_refine = bool(_cfg_value(configs, 'utgrc_value_refine', True))

        self.norm1 = LayerNorm2d(channels)
        self.pw1 = nn.Conv2d(channels, hidden * 2, 1)
        self.local_conv = nn.Conv2d(hidden, hidden, 3, padding=1)
        self.dilated_conv = nn.Conv2d(hidden, hidden, 3, padding=dilation, dilation=dilation)
        self.value_act = nn.LeakyReLU(0.2, inplace=True)
        self.value_refine = nn.Conv2d(hidden, hidden, 3, padding=1) if use_value_refine else nn.Identity()
        self.value_refine_scale = nn.Parameter(torch.ones(1, hidden, 1, 1) * layer_scale) if use_value_refine else None
        self.ca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(hidden, hidden, 1), nn.Sigmoid())
        self.pw2 = nn.Conv2d(hidden, channels, 1)
        self.drop1 = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.beta = nn.Parameter(torch.ones(1, channels, 1, 1) * layer_scale)

        self.norm2 = LayerNorm2d(channels)
        self.ffn1 = nn.Conv2d(channels, hidden * 2, 1)
        self.ffn_gate = SimpleGate()
        self.ffn2 = nn.Conv2d(hidden, channels, 1)
        self.drop2 = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.gamma = nn.Parameter(torch.ones(1, channels, 1, 1) * layer_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.pw1(self.norm1(x))
        gate, value = y.chunk(2, dim=1)
        value = self.local_conv(value) + self.dilated_conv(value)
        if self.value_refine_scale is not None:
            value = value + self.value_refine_scale * self.value_refine(self.value_act(value))
        y = torch.sigmoid(gate) * value
        y = y * self.ca(y)
        x = x + self.beta * self.drop1(self.pw2(y))
        y = self.ffn_gate(self.ffn1(self.norm2(x)))
        return x + self.gamma * self.drop2(self.ffn2(y))


class UShapedTGRCBackbone(nn.Module):
    """U-TGRC: U-shaped Topography-informed Gated Residual Cell Backbone."""

    def __init__(self, channels: int, num_blocks: int, configs=None):
        super().__init__()
        channels = int(channels)
        self.channels = channels
        self.up_mode = str(_cfg_value(configs, 'utgrc_unet_upsample', 'bilinear')).lower()
        self.cycle = _tuple_int(_cfg_value(configs, 'utgrc_dilation_cycle', (1, 2, 3)), (1, 2, 3))
        depth = int(_cfg_value(configs, 'utgrc_unet_depth', 2))
        self.depth = max(depth, 1)
        counts = self._resolve_stage_blocks(num_blocks, configs, self.depth)

        self.enc_blocks = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.skip_fuse = nn.ModuleList()

        offset = 0
        for level in range(self.depth):
            n = counts[level]
            self.enc_blocks.append(self._make_stage(n, configs, offset))
            offset += n
            self.downs.append(nn.Sequential(
                nn.Conv2d(channels, channels, 3, stride=2, padding=1),
                nn.LeakyReLU(0.2, inplace=True),
            ))

        bottleneck_n = counts[self.depth]
        self.bottleneck = self._make_stage(bottleneck_n, configs, offset)
        offset += bottleneck_n

        dec_counts = counts[self.depth + 1:]
        for i in range(self.depth):
            n = dec_counts[i]
            self.ups.append(nn.Conv2d(channels, channels, 3, padding=1))
            self.skip_fuse.append(nn.Conv2d(channels * 2, channels, 1))
            self.dec_blocks.append(self._make_stage(n, configs, offset))
            offset += n

        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    @staticmethod
    def _resolve_stage_blocks(num_blocks: int, configs, depth: int) -> Tuple[int, ...]:
        explicit = _cfg_value(configs, 'utgrc_unet_blocks', None)
        stages = depth * 2 + 1
        if explicit is not None:
            values = _tuple_int(explicit, ())
            if len(values) != stages:
                raise ValueError(f'utgrc_unet_blocks should have {stages} integers for depth={depth}, got {values}')
            return tuple(max(int(v), 0) for v in values)

        n = max(int(num_blocks), stages)
        weights = [1] * depth + [2] + [1] * depth
        total_w = float(sum(weights))
        counts = [max(1, int(n * w / total_w)) for w in weights]
        while sum(counts) < n:
            idx = max(range(stages), key=lambda k: weights[k])
            counts[idx] += 1
        while sum(counts) > n:
            candidates = [i for i, c in enumerate(counts) if c > 1]
            idx = min(candidates, key=lambda k: weights[k]) if candidates else stages - 1
            counts[idx] -= 1
        return tuple(counts)

    def _make_stage(self, n_blocks: int, configs, offset: int) -> nn.Module:
        blocks = []
        for j in range(max(int(n_blocks), 0)):
            dilation = self.cycle[(offset + j) % len(self.cycle)]
            blocks.append(TopographyInformedGatedResidualCell(self.channels, configs, dilation=dilation))
        return nn.Sequential(*blocks) if blocks else nn.Identity()

    def _upsample_to(self, x: torch.Tensor, size) -> torch.Tensor:
        if self.up_mode == 'nearest':
            return F.interpolate(x, size=size, mode='nearest')
        return F.interpolate(x, size=size, mode='bilinear', align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        y = x
        skips = []
        for enc, down in zip(self.enc_blocks, self.downs):
            y = enc(y)
            skips.append(y)
            y = down(y)

        y = self.bottleneck(y)

        for i in range(self.depth):
            skip = skips[-1 - i]
            y = self._upsample_to(y, skip.shape[-2:])
            y = self.ups[i](y)
            y = self.skip_fuse[i](torch.cat([y, skip], dim=1))
            y = self.dec_blocks[i](y)

        return residual + self.conv(y)


def _upsample_factors(scale: int):
    scale = int(scale)
    if scale in (2, 3):
        return [scale]
    if scale == 4:
        return [2, 2]
    if scale == 8:
        return [2, 2, 2]
    return []


class ProgressivePixelShuffleDecoder(nn.Module):
    """PPS Decoder: Progressive PixelShuffle Decoder."""

    def __init__(self, in_ch: int, out_ch: int, scale: int, configs=None):
        super().__init__()
        self.scale = int(scale)
        factors = _upsample_factors(self.scale)
        self.use_pixelshuffle = len(factors) > 0
        dropout = float(_cfg_value(configs, 'decoder_dropout', 0.0))
        layer_scale = float(_cfg_value(configs, 'decoder_layer_scale_init', 1e-2))
        refine_blocks = int(_cfg_value(configs, 'decoder_refine_blocks', 0))

        if self.use_pixelshuffle:
            stages = []
            cur = int(in_ch)
            for f in factors:
                stage = [nn.Conv2d(cur, int(out_ch) * f * f, 3, padding=1), nn.PixelShuffle(f), nn.LeakyReLU(0.2, inplace=True)]
                for _ in range(max(refine_blocks, 0)):
                    stage.append(TopographyInformedGatedResidualCell(out_ch, configs, dilation=1))
                stages.append(nn.Sequential(*stage))
                cur = int(out_ch)
            self.net = nn.Sequential(*stages)
        else:
            self.proj = nn.Sequential(
                nn.Conv2d(int(in_ch), int(out_ch), 3, padding=1),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
                nn.Conv2d(int(out_ch), int(out_ch), 3, padding=1),
            )
            self.scale_param = nn.Parameter(torch.ones(1, int(out_ch), 1, 1) * layer_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_pixelshuffle:
            return self.net(x)
        y = F.interpolate(x, scale_factor=self.scale, mode='bilinear', align_corners=False)
        return y + self.scale_param * self.proj(y)


class ResidualOutputHead(nn.Module):
    """Small residual head for precipitation and wind channels."""

    def __init__(self, in_ch: int, out_nc: int, configs=None):
        super().__init__()
        hidden = max(int(_cfg_value(configs, 'head_hidden_ch', in_ch)), int(in_ch))
        dropout = float(_cfg_value(configs, 'head_dropout', 0.0))
        self.net = nn.Sequential(
            nn.Conv2d(int(in_ch), hidden, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(hidden, int(out_nc), 3, padding=1),
        )
        if bool(_cfg_value(configs, 'main_zero_init_output', True)):
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AssimilationUnit(nn.Module):
    """Assimilation Unit used inside PCM."""

    def __init__(self, channels: int, configs=None):
        super().__init__()
        channels = int(channels)
        hidden = max(int(_cfg_value(configs, 'pcm_hidden_ch', channels)), channels)
        self.norm = LayerNorm2d(channels)
        self.tendency = nn.Sequential(
            nn.Conv2d(channels, hidden, 1),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden, channels, 1),
        )
        self.assimilate = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, 1),
            nn.Sigmoid(),
        )
        self.step_size = nn.Parameter(torch.tensor(float(_cfg_value(configs, 'pcm_step_init', 0.5))))

    def forward(self, state: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        pred = state + self.step_size * self.tendency(self.norm(state))
        gain = self.assimilate(torch.cat([pred, obs], dim=1))
        return pred + gain * (obs - pred)


class PhysicsConstrainedCorrectionModule(nn.Module):
    """PCM: Physics-constrained Correction Module."""

    def __init__(self, nf: int, unf: int, out_nc: int, scale: int, configs=None):
        super().__init__()
        self.scale = int(scale)
        self.out_nc = int(out_nc)
        steps = max(int(_cfg_value(configs, 'pcm_num_steps', 2)), 1)
        self.stem = nn.Sequential(nn.Conv2d(int(nf), int(nf), 3, padding=1), nn.LeakyReLU(0.2, inplace=True))
        self.cells = nn.ModuleList([AssimilationUnit(int(nf), configs) for _ in range(steps)])
        self.decoder = ProgressivePixelShuffleDecoder(int(nf), int(unf), int(scale), configs)
        self.head = nn.Conv2d(int(unf), int(out_nc), 3, padding=1)
        if bool(_cfg_value(configs, 'pcm_zero_init_output', True)):
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def forward(self, shared_lr_fea: torch.Tensor) -> torch.Tensor:
        obs = self.stem(shared_lr_fea)
        state = obs
        for cell in self.cells:
            state = cell(state, obs)
        return self.head(self.decoder(state))

