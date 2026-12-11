# Turbo Basins & Dials — Idle-GPU Work Queue

Standing guardrails for every scheduled check-in:
- **Idle-GPU Gate (Desktop-Aware):** Check `nvidia-smi` (prefer GPU 1; GPU 1 runs the desktop display so ~5–7 GiB VRAM and brief 5–10% chatter is normal — treat a card as idle when `memory.used < 12000 MiB` AND `utilization.gpu < 15%`, confirmed clean with no running background GPU task). Never touch GPU 0 while occupied (`>= 12000 MiB`); never touch live ComfyUI ports (`:8188`, `:8189`, `:8753`).
- **System Gate:** Require host `MemAvailable >= 14 GiB` and healthy free disk space on both code and weights volumes. Always set `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `OMP_NUM_THREADS=8`, `OPENBLAS_NUM_THREADS=8`, `MKL_NUM_THREADS=8`.
- **Storage & Git Gate:** All weights/renders/tensors go strictly under `$DETANGLE_TURBO_OUT` (never inside code repos). Eyeball-verify every rendered contact sheet / frame grid before marking any item `[x]`. Commit clean code/docs locally only (zero pushes without explicit approval; zero private paths/usernames in repo files).

---

## Ordered GPU Queue

- [x] **Q1 — Live ComfyUI Node Parity Render (`MOSS-Image-SFT-DeBand`):** *(COMPLETED & EYEBALL-VERIFIED)*
  - Ran shipped `MAIDialTurboUnclamp` and `MAIDialBasinRack` through real `comfy.sample.sample` (`euler`/`simple`, `CFG=1.0`, peak `11.72 GB` VRAM, zero leaks).
  - Suite A (`4.47 MB` `B21–41` R1, **`0.92–0.96 s/img`**): `M=1.0` `DINO=12.82 / PatD=39.90 / LumD=36.18 / lap=10.45` → `M=0.25` **`19.03 / 47.97 / 45.38 / lap=10.70`** → `M=0.00` **`23.68 / 51.96 / 52.81`**; on-the-fly QR-SVD from `1.13 GB` visually matched `4.47 MB` pre-pruned (`DINO=18.96 vs 19.03`); `node_graft_5s` (`1.48 s/img`) hit `DINO=21.13, lap=11.79` (crispest).
  - Caught & fixed `MAIDialBasinRack` multi-block `1/sqrt(N)` scaling + default strength calibration (`ComfyUI-MAINodes` `bf8abd4`, synced to `ComfyUI-Dials` `c3691fd`).
  - Calibrated Suite B (`M=0.25` + `strength=2.5`, 4 NFEs): Cross-Turbo PCA `B34` 8-corners hit `clockmaker` **`DINO=18.68, PatD=36.42, LumD=68.54`** (`knight` `PatD=27.82`); Counterfactual `B26+30+34` hit `cafe_sign` `DINO=12.23, PatD=23.41, lap=16.48` with crisp `OPEN 24H / FLAT WHITE $4.50`; `832x1216` portrait Auto-Spread jumped `PatD 33.4 -> 45.4, LumD 9.5 -> 19.9` with zero aspect distortion.

- [x] **Q2 (`Exp 6B` + `Exp 6B-2`) — MiniMax-H3 Cross-Architecture Live Video Truth Table:** *(COMPLETED & EYEBALL-VERIFIED)*
  - Ran `MAIDialTurboUnclamp` live on `minimax_h3_fl2va_pruned_int8_convrot` + `minimax_h3_fl2v_lightx2v_turbo_4step_v0.1_comfy` (`832x480`, `39` frames, `4` steps `euler`/`simple`, `shift_video=12.0`, `38.2 GB` peak VRAM).
  - **477× Compression + 1.66× Speedup Live in Video:** On-the-fly pruned `r1_B28–49` (`3.91 MB` BF16 eq vs `1,865.6 MB` full) ran **`3.55 s/clip` vs `5.88 s/clip`** with full 39-frame motion (`motion_L1 11.09 vs 10.64`, `tCos 0.857 vs 0.847`) and crisp detail (`clockmaker` smoothly lifts brass gear to glasses `f0 -> f38`).
  - **`shift_video=12.0` Horizon Discovery (`Exp 6B-2`):** At `shift_video=12.0`, 4-step sigmas are `[1.0, 0.973, 0.923, 0.800, 0.0]`, so `gate_steps=1` only covers `Δσ=0.027`. Extending to `gate_steps=2–3` confirms `S0_M1` stays collapsed (`DINO 7.77` vs `7.99`), while `M0_g2` (`DINO 8.96, PatD 45.66, LumD 43.29, tCos 0.975`), `M0_g3` (`DINO 9.80`), and `S0_M0_g2` (**`DINO 10.95`, +37%, beating full `1.87 GB`'s `9.0`**) cleanly lift diversity without the blur/motion drop of naive `step1_scale=0` (`lap 9.84, mot 8.82`). Early H3 blocks `B00–27` retain extra layout spread on complex scenes (`clockmaker` `46.9 -> 30.8` when pruned), highlighting why Q4 Cross-Turbo PCA residual basins at `B44` are a natural complement on H3.

- [x] **Q3 (`Exp 7`) — Closed-Form DeTangle Compiled Step-1 Kohya Basin LoRAs (`MOSS-Image`):** *(COMPLETED & EYEBALL-VERIFIED)*
  - Captured Step-1 (`Xt`) vs Steps 2–4 (`Xc`) `ffn_down` activations across `B26, B30, B34` (`22.4s`) and solved 3 standalone Rank-2 Kohya `.safetensors` LoRAs (**`265.2 KB` FP32 each!**) directly via DeTangle's untouched `delta_surgery_seed.core.solve`.
  - Held-out `response_metrics`: Step-1 retained `0.90–1.00` (`cos 0.991–1.000`) while Steps 2–4 were silenced **`4.9×–10.3×` quieter** (`Step1/Late SNR` jumped up to **`15.46×`** on `b26_k2` and `12.13×` on `b34_k2`).
  - Live `2³ = 8` corner grids (`s4001`, 4 NFEs): **`detangle_all4_0hooks`** (ALL 4 steps active, ZERO activation hooks / timestep gating!) visually matched explicit `detangle_step1_only` and beat `MAIDialBasinRack` residual ref on `DINO` (`10.57` vs `9.75`), sharpness (`lap 14.03` vs `12.20`), and DeBand (`band 1.160` vs `1.194`) while eliminating double-chalkboard artifacts seen in `unreg_all4`.
  - Exported ready-to-use `moss_detangle_basin_{1,2,3}_r2_fp32.safetensors` (`265.2 KB` each) under `$DETANGLE_MODELS_ROOT/loras/moss_image/basin_loras/`.

- [x] **Q4 (`Exp 6C`) — Zero-Base-Rollout Cross-Turbo PCA Basins for MiniMax-H3:** *(COMPLETED & EYEBALL-VERIFIED)*
  - Captured Step-1 `B36, B40, B44` `4×4` spatial + channel activations across **8 ComfyUI-format MiniMax-H3 Turbo LoRAs** (`127.1s`, **0 slow 25-step base rollouts!**). Variance concentrates sharply at `B44` (**Channel PC1+2 = `73.6%`**, **Spatial PC1+2 = `59.7%`**, PC1–3 = `64.3%`).
  - Compiled canonical `dials_basin_v1` (`model_family="MiniMax H3"`) files directly into `$DETANGLE_MODELS_ROOT/loras/dials/basins/`: `h3_b44_cross_turbo_pca.basin.safetensors` (`2.19 MB`) and `h3_b36_40_44_cross_turbo_pca.basin.safetensors` (`6.58 MB`).
  - Live 39-frame `832×480` fixed-seed `2³ = 8` corner video grids (`s6001`, 4 NFEs, stacked on `3.91 MB` Rank-1 `B28–49`, `gate_steps = 2` via `MAIDialBasinRack`): **`B36+40+44`** hit `clockmaker_vid` **`DINO = 20.10, PatD = 37.00, LumD = 18.81, lap = 16.51, tCos = 0.819`** (distinct desk lamps, outfits, props, and lighting across corners while smoothly lifting the brass gear `f0 → f38`!), and **`B44`** hit `knight_vid` **`PatD = 39.04, LumD = 24.68, mot = 11.37, tCos = 0.947`**.

- [ ] **Q5 (`Exp 8`) — MiniMax-H3-Image & Krea 2 Cross-Check / Paper Table Polish:**
  - If MiniMax-H3-Image weights are present locally, verify `MAIDialTurboUnclamp` + `MAIDialBasinRack` transfer cleanly; assemble final cross-architecture publication tables and figures in `FINDINGS_AND_ROADMAP.md` and the visual dossier.
