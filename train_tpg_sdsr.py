# -*- coding: utf-8 -*-
"""
Training and inference script for TPG-SDSR.

Files:
  - tpg_sdsr.py: TPG-SDSR network with TFM, U-TGRC, PPS Decoder and PCM
  - tpg_sdsr_modules.py: U-TGRC, PPS Decoder and PCM modules
  - tpg_sdsr_loss.py: MeteorologyDownscaleLoss
  - tpg_sdsr_config.py: experiment configuration
"""

from __future__ import annotations

import copy
import datetime
import math
import os
import pickle
import shutil
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from tpg_sdsr_config import configs
from tpg_sdsr_loss import MeteorologyDownscaleLoss
from tpg_sdsr import TPGSDSRNet


_cudnn_benchmark = bool(getattr(configs, "cudnn_benchmark", False))
torch.backends.cudnn.deterministic = not _cudnn_benchmark
torch.backends.cudnn.benchmark = _cudnn_benchmark
try:
    torch.set_float32_matmul_precision('high')
except Exception:
    pass


def cfg_bool(c, canonical_name: str, default: bool = True) -> bool:
    return bool(getattr(c, canonical_name, default))


# -----------------------------
# I/O and normalization helpers
# -----------------------------
def seed_everything(seed: int) -> None:
    seed = int(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_np_or_npz(path: str, preferred_keys=("data", "dem", "topo", "elev", "orog", "arr_0")) -> np.ndarray:
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    if path.endswith(".npy"):
        return np.load(path)

    obj = np.load(path, allow_pickle=True)
    if isinstance(obj, np.ndarray):
        return obj

    if len(obj.files) == 1:
        return obj[obj.files[0]]

    for key in preferred_keys:
        if key in obj.files:
            return obj[key]

    raise KeyError(f"Cannot find usable key in {path}, available keys: {obj.files}")


def ensure_channel_first_4d(arr: np.ndarray, n_samples: int = None, name: str = "array") -> np.ndarray:
    """
    把 DEM 调整为：
      - 静态 DEM: [1, 1, H, W]
      - 动态 DEM: [N, 1, H, W]
    """
    arr = np.asarray(arr)

    if arr.ndim == 2:
        return arr[None, None, :, :].astype(np.float32)

    if arr.ndim == 3:
        if n_samples is not None and arr.shape[0] == n_samples:
            arr = arr[:, None, :, :]  # [N,H,W] -> [N,1,H,W]
        elif arr.shape[0] == 1:
            arr = arr[:, None, :, :]  # [1,H,W] -> [1,1,H,W]
        else:
            raise ValueError(
                f"{name} with ndim=3 is ambiguous: got shape {arr.shape}. "
                f"Expected [N,H,W] or [1,H,W]."
            )
        return arr.astype(np.float32)

    if arr.ndim == 4:
        if arr.shape[1] != 1:
            raise ValueError(f"{name} should have channel=1, but got shape {arr.shape}")
        return arr.astype(np.float32)

    raise ValueError(f"Unsupported {name} shape: {arr.shape}")


def zscore_pair(lr: np.ndarray, hr: np.ndarray, eps: float = 1e-6):
    """
    使用 LR 的 channel mean/std 同时归一化 LR 和 HR。
    与原脚本保持一致，避免 HR 信息泄漏到归一化统计。
    """
    lr = np.asarray(lr, dtype=np.float32)
    hr = np.asarray(hr, dtype=np.float32)

    mean = lr.mean(axis=(0, 2, 3), keepdims=True)
    std = lr.std(axis=(0, 2, 3), keepdims=True)
    std = np.maximum(std, eps)

    lr_n = (lr - mean) / std
    hr_n = (hr - mean) / std

    stats = {
        "mean": mean.squeeze().astype(np.float32),
        "std": std.squeeze().astype(np.float32),
    }
    return lr_n.astype(np.float32), hr_n.astype(np.float32), stats


def zscore_dem(dem: np.ndarray, eps: float = 1e-6):
    dem = np.asarray(dem, dtype=np.float32)
    mean = dem.mean(keepdims=True)
    std = dem.std(keepdims=True)
    std = np.maximum(std, eps)
    dem_n = (dem - mean) / std
    stats = {
        "mean": mean.astype(np.float32),
        "std": std.astype(np.float32),
    }
    return dem_n.astype(np.float32), stats


def denormalize_fields(arr, field_stats: Dict[str, np.ndarray]) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        arr = arr.detach().cpu().numpy()
    arr = np.asarray(arr, dtype=np.float32)

    mean = np.asarray(field_stats["mean"], dtype=np.float32).reshape(1, -1, 1, 1)
    std = np.asarray(field_stats["std"], dtype=np.float32).reshape(1, -1, 1, 1)
    return arr * std + mean


def format_loss_str(loss_value: float, decimals: int = 7) -> str:
    return f"{float(loss_value):.{decimals}f}"


def get_channel_stat(configs_obj, key: str, channel: int, default: float) -> float:
    value = getattr(configs_obj, key, None)
    if value is None:
        return float(default)
    arr = np.asarray(value, dtype=np.float32).reshape(-1)
    if arr.size <= channel:
        return float(default)
    return float(arr[channel])


# -----------------------------
# Dataset
# -----------------------------
class DEMSuperResolutionDataset(Dataset):
    def __init__(self, data_lr: np.ndarray, data_hr: np.ndarray, dem: np.ndarray):
        super().__init__()
        self.data_lr = np.asarray(data_lr, dtype=np.float32)
        self.data_hr = np.asarray(data_hr, dtype=np.float32)
        self.dem = np.asarray(dem, dtype=np.float32)

        if self.data_lr.shape[0] != self.data_hr.shape[0]:
            raise ValueError("LR and HR sample counts do not match.")

        if self.dem.shape[0] not in (1, self.data_lr.shape[0]):
            raise ValueError(
                f"DEM first dim must be 1 or N, but got {self.dem.shape[0]}, "
                f"while N={self.data_lr.shape[0]}"
            )

        self.dem_is_static = self.dem.shape[0] == 1

    def __len__(self):
        return self.data_lr.shape[0]

    def __getitem__(self, idx):
        dem = self.dem[0] if self.dem_is_static else self.dem[idx]
        return (
            torch.from_numpy(self.data_lr[idx]),
            torch.from_numpy(dem),
            torch.from_numpy(self.data_hr[idx]),
        )

    def get_shape(self):
        return {
            "lr": self.data_lr.shape,
            "dem": self.dem.shape,
            "hr": self.data_hr.shape,
            "dem_static": self.dem_is_static,
        }


# -----------------------------
# EMA helper
# -----------------------------
class ModelEMA:
    """Exponential Moving Average of model weights for stabler validation/inference."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.backup = None

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        ema_state = self.ema.state_dict()
        model_state = model.state_dict()
        for key, ema_value in ema_state.items():
            model_value = model_state[key].detach()
            if ema_value.dtype.is_floating_point:
                ema_value.mul_(self.decay).add_(model_value.to(dtype=ema_value.dtype), alpha=1.0 - self.decay)
            else:
                ema_value.copy_(model_value)

    def state_dict(self):
        return self.ema.state_dict()

    def load_state_dict(self, state_dict) -> None:
        self.ema.load_state_dict(state_dict)

    def store(self, model: nn.Module) -> None:
        self.backup = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def copy_to(self, model: nn.Module) -> None:
        model.load_state_dict(self.ema.state_dict(), strict=True)

    def restore(self, model: nn.Module) -> None:
        if self.backup is None:
            return
        model.load_state_dict(self.backup, strict=True)
        self.backup = None


# -----------------------------
# Trainer
# -----------------------------
class Trainer:
    def __init__(self, configs_obj):
        self.configs = configs_obj
        self.device = configs_obj.device

        seed_everything(configs_obj.seed)

        self.network = TPGSDSRNet(configs_obj).to(self.device)
        self.criterion = MeteorologyDownscaleLoss(configs_obj).to(self.device)
        self.mseloss = nn.MSELoss()

        net_params = list(self.network.parameters())
        loss_params = [p for p in self.criterion.parameters() if p.requires_grad]
        param_groups = [{"params": net_params, "weight_decay": configs_obj.weight_decay}]
        if loss_params:
            param_groups.append({"params": loss_params, "weight_decay": 0.0})

        self.optimizer = torch.optim.Adam(param_groups, lr=configs_obj.lr)
        self.scheduler = None
        if bool(getattr(configs_obj, "use_plateau_lr", False)):
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="min",
                factor=float(getattr(configs_obj, "plateau_lr_factor", 0.5)),
                patience=int(getattr(configs_obj, "plateau_lr_patience", 2)),
                threshold=float(getattr(configs_obj, "plateau_lr_threshold", 1e-4)),
                threshold_mode="abs",
                min_lr=float(getattr(configs_obj, "plateau_lr_min", 1e-6)),
            )

        self.use_ema = bool(getattr(configs_obj, "use_ema", False))
        self.ema = ModelEMA(self.network, decay=float(getattr(configs_obj, "ema_decay", 0.999))) if self.use_ema else None
        print(
            "TPG-SDSR module switches: "
            f"TFM={cfg_bool(configs_obj, 'use_TFM', True)}, "
            f"U-TGRC={cfg_bool(configs_obj, 'use_U_TGRC', True)}, "
            f"PCM={cfg_bool(configs_obj, 'use_PCM', True)}"
        )

    def one_channel_mse(self, y_pred: torch.Tensor, y_true: torch.Tensor, idx: int) -> torch.Tensor:
        return self.mseloss(y_pred[:, idx], y_true[:, idx])

    @staticmethod
    def stats_to_float_dict(stats: Dict[str, torch.Tensor]) -> Dict[str, float]:
        out = {}
        for key, value in stats.items():
            if key == "mixer_weights":
                continue
            if isinstance(value, torch.Tensor):
                out[key] = float(value.detach().mean().cpu())
            else:
                out[key] = float(value)
        return out

    def _pcgrad_backward(self, task_losses):
        """Project conflicting task gradients before optimizer.step().

        This is used only for network parameters. It is not another loss term; it changes
        the multi-task optimization direction when precipitation and wind gradients conflict.
        """
        params = [p for p in self.network.parameters() if p.requires_grad]
        task_losses = [loss for loss in task_losses if isinstance(loss, torch.Tensor) and loss.requires_grad]
        if len(task_losses) == 0:
            return
        if len(task_losses) == 1:
            task_losses[0].backward()
            return

        raw_grads = []
        for loss in task_losses:
            grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
            fixed = []
            for p, g in zip(params, grads):
                fixed.append(torch.zeros_like(p) if g is None else g.detach().clone())
            raw_grads.append(fixed)

        proj_grads = [[g.clone() for g in grads] for grads in raw_grads]
        n_tasks = len(proj_grads)
        for i in range(n_tasks):
            order = torch.randperm(n_tasks).tolist()
            for j in order:
                if i == j:
                    continue
                dot = sum((gi * gj).sum() for gi, gj in zip(proj_grads[i], raw_grads[j]))
                norm = sum((gj * gj).sum() for gj in raw_grads[j]).clamp_min(1e-12)
                if dot < 0:
                    coeff = dot / norm
                    for k in range(len(params)):
                        proj_grads[i][k].sub_(coeff * raw_grads[j][k])

        for k, p in enumerate(params):
            p.grad = sum(proj_grads[i][k] for i in range(n_tasks))

    def train_once(self, lr: torch.Tensor, dem: torch.Tensor, hr: torch.Tensor):
        lr = lr.float().to(self.device, non_blocking=True)
        dem = dem.float().to(self.device, non_blocking=True)
        hr = hr.float().to(self.device, non_blocking=True)

        self.network.train()
        self.optimizer.zero_grad(set_to_none=True)

        sr = self.network(lr, dem)
        use_pcgrad = bool(getattr(self.configs, "use_pcgrad", False))
        if use_pcgrad:
            loss, loss_stats, components = self.criterion(sr, hr, lr=lr, return_components=True)
            task_losses = [
                components.get("precip_total"),
                components.get("wind_total"),
            ]
            if float(getattr(self.configs, "pcgrad_include_coarse", False)):
                task_losses.append(components.get("coarse_total"))
            self._pcgrad_backward(task_losses)
        else:
            loss, loss_stats = self.criterion(sr, hr, lr=lr)
            loss.backward()

        if self.configs.gradient_clipping:
            nn.utils.clip_grad_norm_(self.network.parameters(), self.configs.clipping_threshold)

        self.optimizer.step()
        if self.ema is not None:
            self.ema.update(self.network)

        return loss.item(), sr.detach(), loss_stats

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader, use_ema: Optional[bool] = None):
        if use_ema is None:
            use_ema = bool(getattr(self.configs, "use_ema_for_eval", True)) and self.ema is not None

        if use_ema and self.ema is not None:
            self.ema.store(self.network)
            self.ema.copy_to(self.network)

        try:
            sr_pred = []
            total_model_loss = 0.0
            total_interp_loss = 0.0
            total_p = 0.0
            total_u = 0.0
            total_v = 0.0
            steps = 0

            self.network.eval()

            p_idx = int(self.configs.precip_channel)
            u_idx = int(self.configs.u_channel)
            v_idx = int(self.configs.v_channel)
            p_eval_weight = float(getattr(self.configs, "eval_rain_weight", 1.0))

            for lr, dem, hr in dataloader:
                lr = lr.float().to(self.device, non_blocking=True)
                dem = dem.float().to(self.device, non_blocking=True)
                hr = hr.float().to(self.device, non_blocking=True)

                sr = self.network(lr, dem)
                sr_inter = F.interpolate(lr, scale_factor=self.configs.scale, mode="bilinear", align_corners=False)

                loss_p = self.one_channel_mse(sr, hr, p_idx)
                loss_u = self.one_channel_mse(sr, hr, u_idx)
                loss_v = self.one_channel_mse(sr, hr, v_idx)
                loss_p_i = self.one_channel_mse(sr_inter, hr, p_idx)
                loss_u_i = self.one_channel_mse(sr_inter, hr, u_idx)
                loss_v_i = self.one_channel_mse(sr_inter, hr, v_idx)

                loss_model = p_eval_weight * loss_p + loss_u + loss_v
                loss_interp = p_eval_weight * loss_p_i + loss_u_i + loss_v_i

                total_model_loss += float(loss_model.item())
                total_interp_loss += float(loss_interp.item())
                total_p += float(loss_p.item())
                total_u += float(loss_u.item())
                total_v += float(loss_v.item())
                steps += 1
                sr_pred.append(sr.cpu())

            steps = max(steps, 1)
            print(
                "eval channel mse: rainfall={:.6f}, u={:.6f}, v={:.6f}, metric={:.6f}".format(
                    total_p / steps,
                    total_u / steps,
                    total_v / steps,
                    total_model_loss / steps,
                )
            )
            self.last_eval_metrics = {
                "rainfall": total_p / steps,
                "u": total_u / steps,
                "v": total_v / steps,
                "wind": (total_u + total_v) / steps,
                "metric": total_model_loss / steps,
                "interp": total_interp_loss / steps,
            }
            sr_pred = torch.cat(sr_pred, dim=0) if len(sr_pred) > 0 else torch.empty(0)
            return sr_pred, total_model_loss / steps, total_interp_loss / steps
        finally:
            if use_ema and self.ema is not None:
                self.ema.restore(self.network)

    def save_configs(self, config_path: str):
        with open(config_path, "wb") as f:
            pickle.dump(self.configs, f)

    def _atomic_torch_save(self, payload, path: str) -> None:
        """Save a checkpoint safely.

        Large blocknum=32 runs can create hundreds of MB checkpoints.  A direct
        torch.save(path) may leave a corrupt *.chk if the filesystem runs out of
        space halfway through.  Writing to a temporary file and then os.replace()
        keeps existing checkpoints valid and makes the real cause easier to read.
        """
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        if not bool(getattr(self.configs, "atomic_checkpoint_save", True)):
            torch.save(payload, path)
            return

        tmp_path = f"{path}.tmp.{os.getpid()}"
        try:
            torch.save(payload, tmp_path)
            os.replace(tmp_path, path)
        except Exception as e:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
            raise RuntimeError(
                "checkpoint save failed while writing to disk. This is usually "
                "caused by insufficient free space/quota or an interrupted filesystem write. "
                "This build prunes checkpoints and saves compact EMA-only "
                "checkpoints by default; if it still happens, remove files under "
                f"{self.configs.save_dir!r} or set a save_dir with more space."
            ) from e

    def _current_lrs(self):
        return [float(group.get("lr", 0.0)) for group in self.optimizer.param_groups]

    def _step_plateau_lr(self, metric: float, tag: str = "eval") -> None:
        if self.scheduler is None:
            return
        before = self._current_lrs()
        self.scheduler.step(float(metric))
        after = self._current_lrs()
        if any(abs(a - b) > 1e-12 for a, b in zip(after, before)):
            print(f"plateau lr scheduler stepped after {tag}: {before} -> {after}")

    def _copy_checkpoint_shortcut(self, src_path: str, shortcut_name: str) -> Optional[str]:
        if not src_path or not os.path.exists(src_path):
            return None
        dst_path = os.path.join(self.configs.save_dir, shortcut_name)
        tmp_path = dst_path + f".tmp.{os.getpid()}"
        try:
            shutil.copy2(src_path, tmp_path)
            os.replace(tmp_path, dst_path)
            return dst_path
        except Exception as exc:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except Exception:
                pass
            print(f"warning: failed to update checkpoint shortcut {shortcut_name}: {exc}")
            return None

    def _protected_checkpoint_paths(self, extra_keep=None):
        keep = set()
        extra_keep = extra_keep or []
        for p in extra_keep:
            if p:
                keep.add(os.path.abspath(str(p)))
        for attr in ("best_rain_ckpt_path", "best_wind_ckpt_path"):
            p = getattr(self, attr, None)
            if p:
                keep.add(os.path.abspath(str(p)))
        for shortcut in ("best_single.chk", "best_rain.chk", "best_wind.chk"):
            p = os.path.join(self.configs.save_dir, shortcut)
            if os.path.exists(p):
                keep.add(os.path.abspath(p))
        return keep

    def _prune_checkpoints(self, extra_keep=None):
        if not bool(getattr(self.configs, "checkpoint_auto_prune", True)):
            return
        save_dir = getattr(self.configs, "save_dir", None)
        if not save_dir or not os.path.isdir(save_dir):
            return
        prefix = getattr(self.configs, "checkpoint_prefix", "checkpoint")
        candidates = []
        for name in os.listdir(save_dir):
            if not (name.startswith(prefix + "_") and name.endswith(".chk")):
                continue
            if name.endswith(".tmp"):
                continue
            path = os.path.join(save_dir, name)
            if os.path.isfile(path):
                candidates.append(path)
        if not candidates:
            return

        keep = self._protected_checkpoint_paths(extra_keep=extra_keep)
        # Keep a small number of most recent checkpoints as a safety net.
        keep_last = max(0, int(getattr(self.configs, "checkpoint_keep_last", 2)))
        keep_top_extra = max(0, int(getattr(self.configs, "checkpoint_keep_top_extra", 6)))
        recent = sorted(candidates, key=lambda p: os.path.getmtime(p), reverse=True)[:keep_last]
        for p in recent:
            keep.add(os.path.abspath(p))

        # Also keep a few numerically best checkpoint filenames.
        scored = []
        for p in candidates:
            stem = os.path.basename(p)
            try:
                score_part = stem[len(prefix) + 1:].split("_epoch")[0].split("_step")[0].replace(".chk", "")
                scored.append((float(score_part), p))
            except Exception:
                pass
        for _, p in sorted(scored, key=lambda x: x[0])[:keep_top_extra]:
            keep.add(os.path.abspath(p))

        removed = 0
        for p in candidates:
            ap = os.path.abspath(p)
            if ap in keep:
                continue
            try:
                os.remove(p)
                removed += 1
            except OSError:
                pass
        if removed > 0:
            print(f"pruned {removed} checkpoint file(s) to avoid disk-full save errors")

    def save_model(self, path: str, epoch: int = None, best_metric: float = None):
        payload = {
            "epoch": epoch,
            "best_metric": best_metric,
        }

        save_net = bool(getattr(self.configs, "save_net_state", self.ema is None))
        save_ema = bool(getattr(self.configs, "save_ema_state", True))
        if save_net or self.ema is None:
            payload["net"] = self.network.state_dict()
        if self.ema is not None and save_ema:
            payload["ema"] = self.ema.state_dict()

        if bool(getattr(self.configs, "save_criterion_state", False)):
            payload["criterion"] = self.criterion.state_dict()
        if bool(getattr(self.configs, "save_optimizer_state", False)):
            payload["optimizer"] = self.optimizer.state_dict()

        self._atomic_torch_save(payload, path)

    def build_checkpoint_path(self, loss_value: float, epoch: int, step: Optional[int] = None) -> str:
        os.makedirs(self.configs.save_dir, exist_ok=True)

        prefix = getattr(self.configs, "checkpoint_prefix", "checkpoint")
        loss_str = format_loss_str(loss_value)
        base_filename = f"{prefix}_{loss_str}.chk"
        base_path = os.path.join(self.configs.save_dir, base_filename)

        if not os.path.exists(base_path):
            return base_path

        suffix = f"_epoch{epoch}"
        if step is not None:
            suffix = f"{suffix}_step{step}"
        candidate = os.path.join(self.configs.save_dir, f"{prefix}_{loss_str}{suffix}.chk")

        if not os.path.exists(candidate):
            return candidate

        dup_idx = 1
        while True:
            candidate = os.path.join(self.configs.save_dir, f"{prefix}_{loss_str}{suffix}_dup{dup_idx}.chk")
            if not os.path.exists(candidate):
                return candidate
            dup_idx += 1

    def save_checkpoint_by_loss(self, loss_value: float, epoch: int, step: Optional[int] = None) -> str:
        # Prune before saving so a large checkpoint directory does not interrupt torch.save.
        self._prune_checkpoints()
        ckpt_path = self.build_checkpoint_path(loss_value, epoch=epoch, step=step)
        self.save_model(ckpt_path, epoch=epoch, best_metric=float(loss_value))
        print(f"saved checkpoint: {ckpt_path}")
        self._prune_checkpoints(extra_keep=[ckpt_path])
        return ckpt_path

    def update_channel_best_paths(self, ckpt_path: str) -> None:
        metrics = getattr(self, "last_eval_metrics", None)
        if not metrics:
            return
        rain = float(metrics.get("rainfall", math.inf))
        wind = float(metrics.get("wind", math.inf))
        if rain < getattr(self, "best_rain_loss", math.inf):
            self.best_rain_loss = rain
            self.best_rain_ckpt_path = ckpt_path
            shortcut = self._copy_checkpoint_shortcut(ckpt_path, "best_rain.chk")
            print(f"rainfall channel improved to {rain:.6f}: {ckpt_path}")
            if shortcut:
                print(f"updated stable rain shortcut: {shortcut}")
        if wind < getattr(self, "best_wind_loss", math.inf):
            self.best_wind_loss = wind
            self.best_wind_ckpt_path = ckpt_path
            shortcut = self._copy_checkpoint_shortcut(ckpt_path, "best_wind.chk")
            print(f"wind channels improved to {wind:.6f}: {ckpt_path}")
            if shortcut:
                print(f"updated stable wind shortcut: {shortcut}")

    def load_model_for_inference(self, checkpoint_path: str):
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        if "net" not in checkpoint and "ema" not in checkpoint:
            raise KeyError(f'Checkpoint missing both "net" and "ema": {checkpoint_path}')

        use_ema_ckpt = bool(getattr(self.configs, "use_ema_for_inference", True)) and "ema" in checkpoint
        state_key = "ema" if use_ema_ckpt else "net"
        if state_key not in checkpoint:
            state_key = "ema" if "ema" in checkpoint else "net"
        self.network.load_state_dict(checkpoint[state_key], strict=True)

        if "criterion" in checkpoint:
            self.criterion.load_state_dict(checkpoint["criterion"], strict=False)

        self.network.eval()
        print(f"loaded checkpoint for inference: {checkpoint_path} ({state_key})")
        return checkpoint


    def inference_and_save_results(
        self,
        dataset_eval: Dataset,
        checkpoint_path: str,
        field_stats: Dict[str, np.ndarray],
        result_path: Optional[str] = None,
    ) -> str:
        if len(dataset_eval) == 0:
            raise ValueError("dataset_eval is empty, cannot run inference.")

        self.load_model_for_inference(checkpoint_path)

        data_loader = DataLoader(
            dataset_eval,
            batch_size=self.configs.batch_size_test,
            shuffle=False,
            num_workers=self.configs.num_workers,
            pin_memory=self.configs.pin_memory,
            drop_last=False,
        )

        lr_list = []
        pred_list = []
        label_list = []

        starttime = datetime.datetime.now()
        for lr, dem, hr in data_loader:
            pred_temp = self.network(lr.float().to(self.device), dem.float().to(self.device))
            lr_list.append(lr.cpu())
            pred_list.append(pred_temp.cpu())
            label_list.append(hr.cpu())

        endtime = datetime.datetime.now()
        print("SPEND TIME:", endtime - starttime)

        lr_all = torch.cat(lr_list, dim=0)
        pred_all = torch.cat(pred_list, dim=0)
        label_all = torch.cat(label_list, dim=0)

        ilr = F.interpolate(lr_all, scale_factor=self.configs.scale, mode="bilinear", align_corners=False)

        ilr_denorm = denormalize_fields(ilr, field_stats)
        sr_denorm = denormalize_fields(pred_all, field_stats)
        hr_denorm = denormalize_fields(label_all, field_stats)

        if result_path is None:
            ckpt_name = os.path.splitext(os.path.basename(checkpoint_path))[0]
            result_path = os.path.join(self.configs.save_dir, f"result_{ckpt_name}.npz")

        np.savez(result_path, ilr=ilr_denorm, sr=sr_denorm, hr=hr_denorm)
        print("saved inference result to:", result_path)
        return result_path

    @torch.no_grad()
    def _predict_all_from_checkpoint(self, dataset_eval: Dataset, checkpoint_path: str):
        self.load_model_for_inference(checkpoint_path)
        data_loader = DataLoader(
            dataset_eval,
            batch_size=self.configs.batch_size_test,
            shuffle=False,
            num_workers=self.configs.num_workers,
            pin_memory=self.configs.pin_memory,
            drop_last=False,
        )
        lr_list, pred_list, label_list = [], [], []
        for lr, dem, hr in data_loader:
            pred = self.network(lr.float().to(self.device), dem.float().to(self.device))
            lr_list.append(lr.cpu())
            pred_list.append(pred.cpu())
            label_list.append(hr.cpu())
        return torch.cat(lr_list, 0), torch.cat(pred_list, 0), torch.cat(label_list, 0)

    @torch.no_grad()
    def inference_and_save_channelwise_results(
        self,
        dataset_eval: Dataset,
        rain_checkpoint_path: str,
        wind_checkpoint_path: str,
        field_stats: Dict[str, np.ndarray],
        result_path: Optional[str] = None,
    ) -> str:
        """Use the best rain snapshot for precip and the best wind snapshot for U/V.

        This is optional but useful for this dataset because the log shows rain and wind
        reach their best points at different epochs.
        """
        if len(dataset_eval) == 0:
            raise ValueError("dataset_eval is empty, cannot run inference.")
        starttime = datetime.datetime.now()
        lr_all, rain_pred, label_all = self._predict_all_from_checkpoint(dataset_eval, rain_checkpoint_path)
        _, wind_pred, _ = self._predict_all_from_checkpoint(dataset_eval, wind_checkpoint_path)
        pred_all = wind_pred.clone()
        pc = int(self.configs.precip_channel)
        pred_all[:, pc:pc + 1] = rain_pred[:, pc:pc + 1]
        endtime = datetime.datetime.now()
        print("SPEND TIME channelwise:", endtime - starttime)

        ilr = F.interpolate(lr_all, scale_factor=self.configs.scale, mode="bilinear", align_corners=False)
        ilr_denorm = denormalize_fields(ilr, field_stats)
        sr_denorm = denormalize_fields(pred_all, field_stats)
        hr_denorm = denormalize_fields(label_all, field_stats)

        if result_path is None:
            rain_name = os.path.splitext(os.path.basename(rain_checkpoint_path))[0]
            wind_name = os.path.splitext(os.path.basename(wind_checkpoint_path))[0]
            result_path = os.path.join(self.configs.save_dir, f"result_channelwise_{rain_name}_{wind_name}.npz")

        np.savez(
            result_path,
            ilr=ilr_denorm,
            sr=sr_denorm,
            hr=hr_denorm,
            rain_checkpoint=np.array([rain_checkpoint_path]),
            wind_checkpoint=np.array([wind_checkpoint_path]),
        )
        print("saved channelwise inference result to:", result_path)
        return result_path

    def train(self, dataset_train: Dataset, dataset_eval: Dataset):
        train_loader = DataLoader(
            dataset_train,
            batch_size=self.configs.batch_size,
            shuffle=True,
            num_workers=self.configs.num_workers,
            pin_memory=self.configs.pin_memory,
            drop_last=False,
        )
        eval_loader = DataLoader(
            dataset_eval,
            batch_size=self.configs.batch_size_test,
            shuffle=False,
            num_workers=self.configs.num_workers,
            pin_memory=self.configs.pin_memory,
            drop_last=False,
        )

        print("train data shape:", dataset_train.get_shape())
        print("eval  data shape:", dataset_eval.get_shape())

        best = math.inf
        best_ckpt_path = None
        no_improve = 0
        self.best_rain_loss = math.inf
        self.best_wind_loss = math.inf
        self.best_rain_ckpt_path = None
        self.best_wind_ckpt_path = None

        for epoch in range(self.configs.num_epochs):
            print(f"\nepoch: {epoch + 1}/{self.configs.num_epochs}")

            for step, (lr, dem, hr) in enumerate(train_loader):
                batch_loss, _, loss_stats = self.train_once(lr, dem, hr)

                if step % self.configs.display_interval == 0:
                    stats = self.stats_to_float_dict(loss_stats)
                    stat_msg = ", ".join([f"{k}={v:.5f}" for k, v in stats.items() if k != "loss"])
                    if stat_msg:
                        stat_msg = ", " + stat_msg
                    print(f"batch training loss: {batch_loss:.6f}{stat_msg}")

                eval_interval = int(getattr(self.configs, "mid_eval_interval", 120))
                if (epoch + 1 >= int(getattr(self.configs, "mid_eval_start_epoch", 11))) and eval_interval > 0 and ((step + 1) % eval_interval == 0):
                    _, eval_loss_mid, _ = self.evaluate(eval_loader)
                    print("mid-epoch eval loss: {:.6f}".format(eval_loss_mid))

                    mid_ckpt_path = self.save_checkpoint_by_loss(
                        loss_value=eval_loss_mid,
                        epoch=epoch + 1,
                        step=step + 1,
                    )
                    self.update_channel_best_paths(mid_ckpt_path)

                    if eval_loss_mid < best:
                        print("mid-epoch eval loss improved from {:.6f} to {:.6f}".format(best, eval_loss_mid))
                        best = eval_loss_mid
                        best_ckpt_path = mid_ckpt_path
                        shortcut = self._copy_checkpoint_shortcut(mid_ckpt_path, "best_single.chk")
                        if shortcut:
                            print(f"updated stable single shortcut: {shortcut}")
                        no_improve = 0

            _, eval_loss, interp_loss = self.evaluate(eval_loader)
            print("epoch eval loss: {:.6f}, interp loss: {:.6f}".format(eval_loss, interp_loss))

            epoch_ckpt_path = self.save_checkpoint_by_loss(loss_value=eval_loss, epoch=epoch + 1, step=None)
            self.update_channel_best_paths(epoch_ckpt_path)

            if eval_loss < best:
                print("eval loss improved from {:.6f} to {:.6f}".format(best, eval_loss))
                best = eval_loss
                best_ckpt_path = epoch_ckpt_path
                shortcut = self._copy_checkpoint_shortcut(epoch_ckpt_path, "best_single.chk")
                if shortcut:
                    print(f"updated stable single shortcut: {shortcut}")
                no_improve = 0
            else:
                no_improve += 1
                print("eval loss did not improve for {} epoch(s)".format(no_improve))

            self._step_plateau_lr(eval_loss, tag=f"epoch {epoch + 1}")

            if self.configs.early_stopping and no_improve >= self.configs.patience:
                print("early stopping reached, best eval loss = {:.6f}".format(best))
                break

        return {
            "best_loss": best,
            "best_ckpt_path": best_ckpt_path,
            "best_rain_loss": getattr(self, "best_rain_loss", math.inf),
            "best_wind_loss": getattr(self, "best_wind_loss", math.inf),
            "best_rain_ckpt_path": getattr(self, "best_rain_ckpt_path", None),
            "best_wind_ckpt_path": getattr(self, "best_wind_ckpt_path", None),
        }


# -----------------------------
# Data construction
# -----------------------------
def build_dummy_data(configs_obj):
    n = configs_obj.dummy_num_samples
    c, h, w = configs_obj.dummy_lr_shape
    hr_h, hr_w = h * configs_obj.scale, w * configs_obj.scale

    data_lr = np.random.randn(n, c, h, w).astype(np.float32)
    data_hr = np.random.randn(n, c, hr_h, hr_w).astype(np.float32)
    dem = np.random.randn(1, 1, hr_h, hr_w).astype(np.float32)
    return data_lr, data_hr, dem


def split_train_eval(lr: np.ndarray, hr: np.ndarray, dem: np.ndarray, configs_obj):
    n = lr.shape[0]
    if configs_obj.train_size is not None:
        train_n = int(configs_obj.train_size)
        train_n = min(train_n, n - 1) if n > 1 else n
    else:
        train_n = int(n * configs_obj.train_ratio)
        train_n = max(1, min(train_n, n - 1)) if n > 1 else n

    train_lr, eval_lr = lr[:train_n], lr[train_n:]
    train_hr, eval_hr = hr[:train_n], hr[train_n:]

    if dem.shape[0] == 1:
        train_dem = dem
        eval_dem = dem
    else:
        train_dem, eval_dem = dem[:train_n], dem[train_n:]

    return train_lr, train_hr, train_dem, eval_lr, eval_hr, eval_dem


def update_precip_threshold_stats(configs_obj, field_stats: Dict[str, np.ndarray]) -> None:
    """把 raw 降水阈值换算到 zscore 空间，给 loss_utils 使用。"""
    pc = int(configs_obj.precip_channel)
    p_mean = get_channel_stat(configs_obj, "field_mean", pc, 0.0)
    p_std = max(get_channel_stat(configs_obj, "field_std", pc, 1.0), 1e-6)

    threshold_raw = float(getattr(configs_obj, "precip_wet_threshold_raw", 0.1))
    temp_raw = float(getattr(configs_obj, "precip_wet_temp_raw", 1.0))

    configs_obj.precip_wet_threshold_norm = (threshold_raw - p_mean) / p_std
    configs_obj.precip_wet_temp_norm = max(temp_raw / p_std, 1e-6)


def load_and_prepare_data(configs_obj):
    if configs_obj.use_dummy_data:
        print("using dummy data for quick sanity check...")
        data_lr, data_hr, dem = build_dummy_data(configs_obj)
    else:
        print("reading lr data from:", configs_obj.lr_path)
        data_lr = load_np_or_npz(configs_obj.lr_path)

        print("reading hr data from:", configs_obj.hr_path)
        data_hr = load_np_or_npz(configs_obj.hr_path)

        print("reading dem data from:", configs_obj.dem_path)
        dem = load_np_or_npz(configs_obj.dem_path)

    data_lr = np.asarray(data_lr, dtype=np.float32)
    data_hr = np.asarray(data_hr, dtype=np.float32)

    if data_lr.ndim != 4 or data_hr.ndim != 4:
        raise ValueError(f"LR/HR must be 4D [N,C,H,W], got {data_lr.shape} and {data_hr.shape}")

    if data_lr.shape[0] != data_hr.shape[0]:
        raise ValueError("LR and HR sample counts do not match.")

    dem = ensure_channel_first_4d(dem, n_samples=data_lr.shape[0], name="DEM")

    if configs_obj.norm_mode.lower() == "zscore":
        data_lr, data_hr, field_stats = zscore_pair(data_lr, data_hr, eps=configs_obj.dem_eps)
    else:
        raise ValueError(f"Unsupported norm_mode: {configs_obj.norm_mode}")

    if configs_obj.normalize_dem:
        dem, dem_stats = zscore_dem(dem, eps=configs_obj.dem_eps)
    else:
        dem_stats = {"mean": np.array([0.0], dtype=np.float32), "std": np.array([1.0], dtype=np.float32)}

    configs_obj.field_mean = np.asarray(field_stats["mean"], dtype=np.float32)
    configs_obj.field_std = np.asarray(field_stats["std"], dtype=np.float32)
    update_precip_threshold_stats(configs_obj, field_stats)

    return data_lr, data_hr, dem, field_stats, dem_stats


# -----------------------------
# Main
# -----------------------------
def main():
    os.makedirs(configs.save_dir, exist_ok=True)
    seed_everything(configs.seed)

    print("configs:")
    for k, v in configs.__dict__.items():
        print(f"  {k}: {v}")

    data_lr, data_hr, dem, field_stats, dem_stats = load_and_prepare_data(configs)

    train_lr, train_hr, train_dem, eval_lr, eval_hr, eval_dem = split_train_eval(data_lr, data_hr, dem, configs)

    dataset_train = DEMSuperResolutionDataset(train_lr, train_hr, train_dem)
    dataset_eval = DEMSuperResolutionDataset(eval_lr, eval_hr, eval_dem)

    with open(os.path.join(configs.save_dir, "config_train.pkl"), "wb") as f:
        pickle.dump(configs, f)

    np.savez(
        os.path.join(configs.save_dir, "norm_stats.npz"),
        field_mean=field_stats["mean"],
        field_std=field_stats["std"],
        dem_mean=dem_stats["mean"],
        dem_std=dem_stats["std"],
        precip_wet_threshold_norm=np.array([configs.precip_wet_threshold_norm], dtype=np.float32),
        precip_wet_temp_norm=np.array([configs.precip_wet_temp_norm], dtype=np.float32),
    )

    trainer = Trainer(configs)
    train_info = trainer.train(dataset_train, dataset_eval)

    if getattr(configs, "save_inference_results", True):
        best_ckpt_path = train_info.get("best_ckpt_path", None)
        inference_result_path = getattr(configs, "inference_result_path", None)
        if best_ckpt_path is None:
            print("warning: no checkpoint available for inference result export, skip saving npz.")
        elif len(dataset_eval) == 0:
            print("warning: eval dataset is empty, skip saving inference npz.")
        else:
            trainer.inference_and_save_results(
                dataset_eval=dataset_eval,
                checkpoint_path=best_ckpt_path,
                field_stats=field_stats,
                result_path=inference_result_path,
            )

            if bool(getattr(configs, "save_channelwise_inference_results", True)):
                rain_ckpt = train_info.get("best_rain_ckpt_path")
                wind_ckpt = train_info.get("best_wind_ckpt_path")
                if rain_ckpt is not None and wind_ckpt is not None:
                    trainer.inference_and_save_channelwise_results(
                        dataset_eval=dataset_eval,
                        rain_checkpoint_path=rain_ckpt,
                        wind_checkpoint_path=wind_ckpt,
                        field_stats=field_stats,
                        result_path=getattr(configs, "channelwise_inference_result_path", None),
                    )


if __name__ == "__main__":
    main()
