# Training-free baselines on PixelDiT (200 test ids, same seeds and scorer as the SPROUT comparison)

| Method | KID x100 (lower better) | Legibility 1-5 | CLIP-IQA | Unrecognisable area |
|---|---|---|---|---|
| no loop | 5.47 | 2.88 | 0.749 | 0.311 |
| **SPROUT (sampled)** | **3.64** | **3.10** | **0.811** | **0.260** |
| SEG (sigma -> inf, middle third of blocks) | 5.55 | 2.91 | 0.708 | 0.271 |
| PAG, s=0.25 (best of sweep) | 2.99 | 2.98 | 0.687 | 0.261 |
| **PAG + SPROUT, s=0.25** | **2.96** | **3.21** | 0.750 | **0.191** |
| PAG, s=3 (latent-space default) | 27.6 | 1.37 | 0.188 | 0.452 |
| PAG + SPROUT, s=3 | 21.6 | 1.50 | 0.212 | 0.441 |

PAG at s=3 diverges on pixel-space PixelDiT (pure noise). Scale sweep on 16 ids (`pag_scale_sweep.jpg`,
columns: no loop, s=0.25, 0.5, 1, 2): quality falls monotonically with scale and s>=1 collapses to texture.
At s=0.25, SPROUT adds on top of PAG: legibility +0.23 [0.15, 0.32], CLIP-IQA +0.063 [0.031, 0.094], unrecognisable area -0.071 [-0.122, -0.019] (paired bootstrap, 200 ids).

Code: `scripts/ada/tb_eval.py --mode guidance` (`install_perturbation`, `generate_pair_guid`),
`scripts/ada/pag_sweep.sh`; scale/arms/output set by `TB_GUID_SCALE`, `TB_GUID_ARMS`, `TB_OUT`.
