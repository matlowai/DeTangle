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

- [ ] **Q2 (`Exp 6B`) — MiniMax-H3 Cross-Architecture Live Video/Image Truth Table:**
  - Test our shipped `MAIDialTurboUnclamp` on MiniMax-H3 (`ref2v_4s` full `1.87 GB` vs pruned `3.94 MB` `r1_B28_49`, plus `mean_clamp ∈ {1.0, 0.50, 0.25, 0.0}` and key `{S, M, D}` ablation arms) across 4 seeds × 2 rich prompts.
  - Measure cross-seed DINOv2 diversity, temporal smoothness, sharpness (`lapRMS`), and `s/clip`; render multi-frame contact grids and eyeball-inspect.

- [ ] **Q3 (`Exp 7`) — Closed-Form DeTangle Compiled Step-1 Kohya Basin LoRAs (`MOSS-Image`):**
  - Use DeTangle activation-weighted least-squares refitting (with Steps 2–4 null-space regularization) to compile the top-3 orthogonal Cross-Turbo / Counterfactual basin axes into standalone `~2 MB` Rank-1 Kohya `.safetensors` files (`Basin_1..3`).
  - Verify `2³ = 8` sign-permutation grids on fixed seeds inside a vanilla LoRA loader (zero activation hooks!), eyeball-check sharpness & DeBand stripe score, and export ready-to-use files under `$DETANGLE_MODELS_ROOT/loras/moss_image/basin_loras/`.

- [ ] **Q4 (`Exp 6C`) — Zero-Base-Rollout Cross-Turbo PCA Basins for MiniMax-H3:**
  - Capture Step-1 `B44` (and `B36+B40+B44`) `4×4` spatial activations across our 8 MiniMax-H3 Turbo LoRAs on disk (zero slow base rollouts), compile `h3_b44_cross_turbo_pca.basin.safetensors` into `$DETANGLE_MODELS_ROOT/loras/dials/basins/` via `turbo_basin_cli.py`, and run a fixed-seed `2³` corner verification grid through `MAIDialBasinRack` + eyeball inspection.

- [ ] **Q5 (`Exp 8`) — MiniMax-H3-Image & Krea 2 Cross-Check / Paper Table Polish:**
  - If MiniMax-H3-Image weights are present locally, verify `MAIDialTurboUnclamp` + `MAIDialBasinRack` transfer cleanly; assemble final cross-architecture publication tables and figures in `FINDINGS_AND_ROADMAP.md` and the visual dossier.
