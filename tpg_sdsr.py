# -*- coding: utf-8 -*-
"""TPG-SDSR: Terrain- and Physics-Guided Super-Resolution Network.

Paper module structure:
  TFM      ->  U-TGRC  ->  PPS Decoder  ->  Residual head
                             └── PCM physics-constrained residual correction

TFM    : Terrain-prior Fusion Module.
U-TGRC : U-shaped Topography-informed Gated Residual Cell Backbone.
PCM    : Physics-constrained Correction Module.

"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from tpg_sdsr_modules import (
    _cfg_bool,
    _cfg_value,
    PhysicsConstrainedCorrectionModule,
    ProgressivePixelShuffleDecoder,
    ResidualOutputHead,
    UShapedTGRCBackbone,
)


class TerrainPrimitiveConstruction(nn.Module):
    """Terrain Primitive Construction for DEM-derived descriptors."""

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        sx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], dtype=torch.float32).view(1, 1, 3, 3) / 8.0
        sy = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]], dtype=torch.float32).view(1, 1, 3, 3) / 8.0
        lap = torch.tensor([[0., -1., 0.], [-1., 4., -1.], [0., -1., 0.]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('sobel_x', sx, persistent=False)
        self.register_buffer('sobel_y', sy, persistent=False)
        self.register_buffer('lap', lap, persistent=False)

    @staticmethod
    def _conv(x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
        # Apply each terrain kernel independently to every DEM channel.
        c = int(x.size(1))
        base = kernel.to(dtype=x.dtype, device=x.device).view(3, 3)
        k = x.new_zeros((c, c, 3, 3))
        idx = torch.arange(c, device=x.device)
        k[idx, idx, :, :] = base
        return F.conv2d(x, k, padding=1)

    def forward(self, dem: torch.Tensor) -> torch.Tensor:
        gx = self._conv(dem, self.sobel_x)
        gy = self._conv(dem, self.sobel_y)
        slope = torch.sqrt(gx * gx + gy * gy + self.eps)
        curvature = self._conv(dem, self.lap)
        return torch.cat([dem, gx, gy, slope, curvature], dim=1)


class TerrainEncoder(nn.Module):
    """Terrain Encoder for DEM-derived terrain priors."""

    def __init__(self, dem_nc: int, out_ch: int, hidden_ch: Optional[int] = None, eps: float = 1e-6):
        super().__init__()
        self.dem_nc = int(dem_nc)
        out_ch = int(out_ch)
        hidden_ch = int(hidden_ch or max(out_ch // 2, 8))
        self.terrain_primitive_construction = TerrainPrimitiveConstruction(eps=eps)

        in_ch = self.dem_nc * 5
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, hidden_ch, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        # Local terrain detail and wider terrain context are extracted inside TFM.
        self.local_extract = nn.Conv2d(hidden_ch, hidden_ch, 3, padding=1)
        self.context_extract = nn.Conv2d(hidden_ch, hidden_ch, 3, padding=2, dilation=2)
        self.proj = nn.Sequential(
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden_ch, out_ch, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def extract(self, dem: torch.Tensor) -> torch.Tensor:
        return self.terrain_primitive_construction(dem)

    def encode_features(self, raw: torch.Tensor) -> torch.Tensor:
        y = self.stem(raw)
        y = self.local_extract(y) + self.context_extract(y)
        return self.proj(y)

    def forward(self, dem: torch.Tensor) -> torch.Tensor:
        return self.encode_features(self.extract(dem))


class BoundedTerrainModulation(nn.Module):
    """Bounded Terrain Modulation used in the TFM."""

    def __init__(self, meteo_ch: int, terrain_ch: int, out_ch: int):
        super().__init__()
        self.mix = nn.Sequential(
            nn.Conv2d(int(meteo_ch) + int(terrain_ch), int(out_ch), 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(int(out_ch), int(out_ch), 3, padding=1),
        )
        self.film = nn.Sequential(
            nn.Conv2d(int(terrain_ch), int(out_ch) * 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(int(out_ch) * 2, int(out_ch) * 2, 3, padding=1),
        )
        self.alpha = nn.Parameter(torch.tensor(-1.5))

    def forward(self, meteo: torch.Tensor, terrain: torch.Tensor) -> torch.Tensor:
        y = self.mix(torch.cat([meteo, terrain], dim=1))
        gamma, beta = self.film(terrain).chunk(2, dim=1)
        y = y * (1.0 + 0.1 * torch.tanh(gamma)) + 0.1 * torch.tanh(beta)
        return meteo + torch.sigmoid(self.alpha) * y


class TPGSDSRNet(nn.Module):
    """TPG-SDSR model with TFM, U-TGRC, PPS Decoder and PCM."""

    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        self.in_nc = int(_cfg_value(configs, 'in_nc', 3))
        self.out_nc = int(_cfg_value(configs, 'out_nc', 3))
        self.nf = int(_cfg_value(configs, 'nf', 48))
        self.unf = int(_cfg_value(configs, 'unf', 32))
        self.nb = int(_cfg_value(configs, 'blocknum', 16))
        self.scale = int(_cfg_value(configs, 'scale', 8))
        self.precip_channel = int(_cfg_value(configs, 'precip_channel', 0))
        self.u_channel = int(_cfg_value(configs, 'u_channel', 1))
        self.v_channel = int(_cfg_value(configs, 'v_channel', 2))

        self.use_tfm = _cfg_bool(configs, 'use_TFM', True)
        self.use_u_tgrc = _cfg_bool(configs, 'use_U_TGRC', True)
        self.use_pcm = _cfg_bool(configs, 'use_PCM', True)
        self.use_dem = self.use_tfm and bool(_cfg_value(configs, 'use_dem', True))
        self.dem_nc = int(_cfg_value(configs, 'dem_nc', 1))
        self.dem_resize_mode = str(_cfg_value(configs, 'dem_resize_mode', 'bilinear')).lower()
        self.tfm_input_fuse = bool(_cfg_value(configs, 'tfm_input_fuse', True))
        self.tfm_decoder_fuse = bool(_cfg_value(configs, 'tfm_decoder_fuse', True))
        self.assume_static_dem = bool(_cfg_value(configs, 'assume_static_dem', False))
        self.static_dem_encode_batch1 = bool(_cfg_value(configs, 'static_dem_encode_batch1', True))

        self.stem = nn.Conv2d(self.in_nc, self.nf, 3, padding=1)
        self.u_tgrc_backbone = UShapedTGRCBackbone(self.nf, self.nb, configs) if self.use_u_tgrc else nn.Identity()
        self.pps_decoder = ProgressivePixelShuffleDecoder(self.nf, self.unf, self.scale, configs)
        self.residual_head = ResidualOutputHead(self.unf, self.out_nc, configs)

        if self.use_dem:
            dem_eps = float(_cfg_value(configs, 'dem_eps', 1e-6))
            self.tfm_lr_terrain_encoder = TerrainEncoder(self.dem_nc, self.nf, max(self.nf // 2, 8), eps=dem_eps)
            self.tfm_lr_bounded_modulation = BoundedTerrainModulation(self.nf, self.nf, self.nf)
            self.tfm_hr_terrain_encoder = TerrainEncoder(self.dem_nc, self.unf, max(self.unf // 2, 8), eps=dem_eps)
            self.tfm_hr_bounded_modulation = BoundedTerrainModulation(self.unf, self.unf, self.unf)
        else:
            self.tfm_lr_terrain_encoder = self.tfm_lr_bounded_modulation = None
            self.tfm_hr_terrain_encoder = self.tfm_hr_bounded_modulation = None

        self.pcm = PhysicsConstrainedCorrectionModule(self.nf, self.unf, self.out_nc, self.scale, configs) if self.use_pcm else None
        self.pcm_out_alpha = nn.Parameter(torch.tensor(float(_cfg_value(configs, 'pcm_out_alpha_init', -2.4))))
        self.pcm_residual_limit = float(_cfg_value(configs, 'pcm_residual_limit', 0.20))
        self.pcm_rain_mass_conserve = bool(_cfg_value(configs, 'pcm_rain_mass_conserve', True))
        self.pcm_output_channels = str(_cfg_value(configs, 'pcm_output_channels', 'all')).lower()

        self.residual_interp = str(_cfg_value(configs, 'residual_interp', 'bilinear')).lower()
        self.enforce_nonneg_precip = bool(_cfg_value(configs, 'enforce_nonneg_precip', False))
        self.nonneg_mode = str(_cfg_value(configs, 'nonneg_mode', 'clamp')).lower()

    def _interp(self, x: torch.Tensor, scale_factor: int, mode: str) -> torch.Tensor:
        if mode == 'nearest':
            return F.interpolate(x, scale_factor=scale_factor, mode='nearest')
        if mode == 'bicubic':
            return F.interpolate(x, scale_factor=scale_factor, mode='bicubic', align_corners=False)
        return F.interpolate(x, scale_factor=scale_factor, mode='bilinear', align_corners=False)

    def _resize_dem(self, dem: torch.Tensor, size) -> torch.Tensor:
        if self.dem_resize_mode == 'nearest':
            return F.interpolate(dem, size=size, mode='nearest')
        if self.dem_resize_mode == 'bicubic':
            return F.interpolate(dem, size=size, mode='bicubic', align_corners=False)
        return F.interpolate(dem, size=size, mode='bilinear', align_corners=False)

    def _prepare_dem(self, x: torch.Tensor, dem: torch.Tensor):
        if dem.dim() == 2:
            dem = dem.unsqueeze(0).unsqueeze(0)
        elif dem.dim() == 3:
            dem = dem.unsqueeze(1)
        if dem.dim() != 4:
            raise ValueError(f'dem shape should be 2D/3D/4D, got {tuple(dem.shape)}')
        if dem.size(0) == 1 and x.size(0) > 1:
            dem = dem.expand(x.size(0), -1, -1, -1)
        elif dem.size(0) != x.size(0):
            raise ValueError(f'DEM batch size {dem.size(0)} != input batch size {x.size(0)}')
        if dem.size(1) != self.dem_nc:
            if dem.size(1) == 1 and self.dem_nc > 1:
                dem = dem.repeat(1, self.dem_nc, 1, 1)
            else:
                raise ValueError(f'Expected dem channel={self.dem_nc}, got {tuple(dem.shape)}')
        h, w = x.shape[-2:]
        hr_size = (h * self.scale, w * self.scale)
        if dem.shape[-2:] == (h, w):
            return dem, self._resize_dem(dem, hr_size)
        if dem.shape[-2:] == hr_size:
            return self._resize_dem(dem, (h, w)), dem
        return self._resize_dem(dem, (h, w)), self._resize_dem(dem, hr_size)

    def _prepare_dem_fast(self, x: torch.Tensor, dem: torch.Tensor):
        if self.assume_static_dem and self.static_dem_encode_batch1 and dem is not None and dem.dim() >= 3 and dem.size(0) > 1:
            dem_lr, dem_hr = self._prepare_dem(x[:1], dem[:1])
            return dem_lr, dem_hr, True
        dem_lr, dem_hr = self._prepare_dem(x, dem)
        return dem_lr, dem_hr, False

    @staticmethod
    def _expand_to_batch(t: Optional[torch.Tensor], batch: int):
        return t.expand(batch, -1, -1, -1) if t is not None and t.size(0) == 1 and batch > 1 else t

    def _project_lr_cell_mean(self, residual: torch.Tensor) -> torch.Tensor:
        s = max(int(self.scale), 1)
        h, w = residual.shape[-2:]
        if s > 1 and h >= s and w >= s and h % s == 0 and w % s == 0:
            return F.interpolate(F.avg_pool2d(residual, s, s), size=(h, w), mode='nearest')
        return residual.new_zeros(residual.shape)

    @staticmethod
    def _limit(x: torch.Tensor, limit: float) -> torch.Tensor:
        return x if limit <= 0 else float(limit) * torch.tanh(x / float(limit))

    def _stabilize_pcm_correction(self, corr: torch.Tensor) -> torch.Tensor:
        mode = self.pcm_output_channels
        if mode in ('none', 'off', 'false'):
            corr = torch.zeros_like(corr)
        elif mode in ('wind', 'wind_only', 'uv', 'u_v'):
            m = torch.zeros_like(corr)
            if corr.size(1) > self.u_channel:
                m[:, self.u_channel:self.u_channel + 1] = corr[:, self.u_channel:self.u_channel + 1]
            if corr.size(1) > self.v_channel:
                m[:, self.v_channel:self.v_channel + 1] = corr[:, self.v_channel:self.v_channel + 1]
            corr = m
        elif mode in ('rain', 'precip', 'precip_only'):
            m = torch.zeros_like(corr)
            if corr.size(1) > self.precip_channel:
                m[:, self.precip_channel:self.precip_channel + 1] = corr[:, self.precip_channel:self.precip_channel + 1]
            corr = m
        corr = self._limit(corr, self.pcm_residual_limit)
        if self.pcm_rain_mass_conserve and corr.size(1) > self.precip_channel:
            pc = self.precip_channel
            rain = corr[:, pc:pc + 1] - self._project_lr_cell_mean(corr[:, pc:pc + 1])
            corr = torch.cat([corr[:, :pc], rain, corr[:, pc + 1:]], dim=1)
        return corr

    def get_output_fusion_weight(self) -> torch.Tensor:
        return torch.sigmoid(self.pcm_out_alpha)

    def forward(self, x: torch.Tensor, dem: Optional[torch.Tensor] = None) -> torch.Tensor:
        shared = self.stem(x)
        dem_hr = None
        dem_static_fast = False

        if self.use_dem and dem is not None:
            dem_lr, dem_hr, dem_static_fast = self._prepare_dem_fast(x, dem)
            if self.tfm_input_fuse:
                terrain_lr = self.tfm_lr_terrain_encoder(dem_lr)
                terrain_lr = self._expand_to_batch(terrain_lr, x.size(0)) if dem_static_fast else terrain_lr
                shared = self.tfm_lr_bounded_modulation(shared, terrain_lr)

        lr_fea = self.u_tgrc_backbone(shared)
        hr_fea = self.pps_decoder(lr_fea)

        if self.use_dem and dem_hr is not None and self.tfm_decoder_fuse:
            terrain_hr = self.tfm_hr_terrain_encoder(dem_hr)
            terrain_hr = self._expand_to_batch(terrain_hr, x.size(0)) if dem_static_fast else terrain_hr
            hr_fea = self.tfm_hr_bounded_modulation(hr_fea, terrain_hr)

        ilr = self._interp(x, self.scale, self.residual_interp)
        out = ilr + self.residual_head(hr_fea)

        if self.pcm is not None:
            corr = self._stabilize_pcm_correction(self.pcm(shared))
            out = out + self.get_output_fusion_weight() * corr

        if self.enforce_nonneg_precip and out.size(1) > self.precip_channel:
            pc = self.precip_channel
            rain = F.softplus(out[:, pc:pc + 1]) if self.nonneg_mode == 'softplus' else torch.clamp(out[:, pc:pc + 1], min=0.0)
            out = torch.cat([out[:, :pc], rain, out[:, pc + 1:]], dim=1)
        return out

