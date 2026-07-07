# TPG-SDSR Code

This package follows the paper naming of **TPG-SDSR: A Terrain- and Physics-Guided Super-Resolution Network for Offshore Wind-Relevant Meteorological Reconstruction**.

## Script mapping

| Paper name | Code file / class |
| --- | --- |
| TPG-SDSR | `tpg_sdsr.py` / `TPGSDSRNet` |
| Stem | `TPGSDSRNet.stem` |
| Terrain-prior Fusion Module (TFM) | `TerrainPrimitiveConstruction`, `TerrainEncoder`, `BoundedTerrainModulation` |
| U-shaped Topography-informed Gated Residual Cell Backbone (U-TGRC) | `tpg_sdsr_modules.py` / `UShapedTGRCBackbone` |
| Topography-informed Gated Residual Cell (TGRC) | `TopographyInformedGatedResidualCell` |
| Progressive PixelShuffle Decoder (PPS Decoder) | `ProgressivePixelShuffleDecoder` |
| Residual head | `ResidualOutputHead` |
| Physics-constrained Correction Module (PCM) | `PhysicsConstrainedCorrectionModule` |
| Assimilation Unit | `AssimilationUnit` |
| Training and inference | `train_tpg_sdsr.py` |
| Configuration | `tpg_sdsr_config.py` |
| Loss | `tpg_sdsr_loss.py` |

## Default paper settings

```python
configs.scale = 8
configs.nf = 48
configs.unf = 32
configs.utgrc_unet_blocks = (3, 3, 6, 3, 3)
configs.utgrc_dilation_cycle = (1, 2, 3)
configs.pcm_num_steps = 2
configs.pcm_residual_limit = 0.20
configs.lr = 2.8e-4
configs.weight_decay = 5e-5
configs.batch_size = 3
configs.batch_size_test = 6
configs.num_epochs = 1000
configs.patience = 14
configs.ema_decay = 0.9985
configs.clipping_threshold = 1.0
```

## Run

Edit the paths in `tpg_sdsr_config.py`, then run:

```bash
python train_tpg_sdsr.py
```
