# -*- coding: utf-8 -*-
"""Configuration for TPG-SDSR.

The names follow the paper: TFM, U-TGRC, PPS Decoder and PCM.
"""

import torch


class Configs:
    pass


configs = Configs()

# -----------------------------
# Training
# -----------------------------
configs.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
configs.seed = 5
configs.batch_size = 3
configs.batch_size_test = 6
configs.lr = 2.8e-4
configs.weight_decay = 5e-5
configs.display_interval = 60
configs.mid_eval_start_epoch = 12
configs.mid_eval_interval = 180
configs.num_epochs = 1000
configs.early_stopping = True
configs.patience = 14
configs.gradient_clipping = True
configs.clipping_threshold = 1.0
configs.num_workers = 0
configs.pin_memory = True
configs.cudnn_benchmark = True

configs.use_ema = True
configs.ema_decay = 0.9985
configs.use_ema_for_eval = True
configs.use_ema_for_inference = True

configs.use_plateau_lr = True
configs.plateau_lr_factor = 0.5
configs.plateau_lr_patience = 2
configs.plateau_lr_min = 3.0e-5
configs.plateau_lr_threshold = 2.0e-4

# -----------------------------
# Data and output paths
# -----------------------------
configs.scale = 8
configs.lr_path = '/data/SD/SDSR_EUR/data/AREA_EUR/lr_data_tp_wind100u_wind100v_X8_A2.npz'
configs.hr_path = '/data/SD/SDSR_EUR/data/AREA_EUR/hr_data_tp_wind100u_wind100v_A2.npz'
configs.dem_path = '/data/SD/SDSR_EUR/data/High_EUR/hr_data_h_A2.npz'
configs.use_dummy_data = False
configs.dummy_num_samples = 24
configs.dummy_lr_shape = (3, 20, 20)
configs.train_size = 1168
configs.train_ratio = 0.9
configs.norm_mode = 'zscore'
configs.normalize_dem = True
configs.dem_eps = 1e-6

configs.save_dir = './checkpoints_tpg_sdsr'
configs.exp_name = 'TPG_SDSR'
configs.checkpoint_prefix = 'tpg_sdsr'
configs.save_net_state = False
configs.save_ema_state = True
configs.save_optimizer_state = False
configs.save_criterion_state = False
configs.atomic_checkpoint_save = True
configs.checkpoint_auto_prune = True
configs.checkpoint_keep_last = 2
configs.checkpoint_keep_top_extra = 6
configs.save_inference_results = True
configs.inference_result_path = None
configs.save_channelwise_inference_results = True
configs.channelwise_inference_result_path = None

# -----------------------------
# Variables
# -----------------------------
configs.in_nc = 3
configs.out_nc = 3
configs.dem_nc = 1
configs.precip_channel = 0
configs.u_channel = 1
configs.v_channel = 2

# -----------------------------
# TPG-SDSR modules
# -----------------------------
configs.use_TFM = True       # Terrain-prior Fusion Module
configs.use_U_TGRC = True    # U-shaped Topography-informed Gated Residual Cell Backbone
configs.use_PCM = True       # Physics-constrained Correction Module

# -----------------------------
# Stem, U-TGRC and PPS Decoder
# -----------------------------
configs.nf = 48
configs.unf = 32
configs.blocknum = 18
configs.dropout = 0.05

configs.utgrc_expansion = 1.75
configs.utgrc_dropout = 0.05
configs.utgrc_layer_scale_init = 1e-2
configs.utgrc_dilation_cycle = (1, 2, 3)
configs.utgrc_unet_depth = 2
configs.utgrc_unet_blocks = (3, 3, 6, 3, 3)
configs.utgrc_unet_upsample = 'bilinear'
configs.utgrc_value_refine = True

configs.decoder_refine_blocks = 0
configs.decoder_dropout = 0.0
configs.decoder_layer_scale_init = 1e-2
configs.head_hidden_ch = 48
configs.head_dropout = 0.0
configs.main_zero_init_output = True
configs.residual_interp = 'bilinear'
configs.enforce_nonneg_precip = False
configs.nonneg_mode = 'clamp'

# -----------------------------
# TFM terrain-prior fusion
# -----------------------------
configs.use_dem = True
configs.tfm_input_fuse = True
configs.tfm_decoder_fuse = True
configs.dem_resize_mode = 'bilinear'
configs.assume_static_dem = True
configs.static_dem_encode_batch1 = True

# -----------------------------
# PCM physics-constrained correction
# -----------------------------
configs.pcm_num_steps = 2
configs.pcm_hidden_ch = 48
configs.pcm_step_init = 0.5
configs.pcm_out_alpha_init = -2.4
configs.pcm_zero_init_output = True
configs.pcm_residual_limit = 0.20
configs.pcm_output_channels = 'all'
configs.pcm_rain_mass_conserve = True

# -----------------------------
# Loss
# -----------------------------
configs.tau = 0.1
configs.eps = 1e-12
configs.use_adaptive_loss = False
configs.loss_mixer = 'fixed'
configs.loss_mixer_max_factor = 2.5
configs.use_pcgrad = False
configs.pcgrad_include_coarse = False
configs.loss_mode = 'rmse_balanced_conflictaware'
configs.loss_family = 'rmse_balanced'
configs.eval_rain_weight = 1.0
configs.eval_precip_weight = 1.0
configs.precip_loss_weight = 1.0
configs.precip_grad_weight = 0.02
configs.precip_wet_bce_weight = 0.0
configs.precip_extreme_gamma = 0.15
configs.precip_wet_threshold_raw = 0.1
configs.precip_wet_temp_raw = 1.0
configs.charbonnier_eps = 1e-3
configs.wind_loss_weight = 1.0
configs.wind_vector_weight = 0.04
configs.wind_grad_weight = 0.015
configs.coarse_consistency_weight = 0.03
