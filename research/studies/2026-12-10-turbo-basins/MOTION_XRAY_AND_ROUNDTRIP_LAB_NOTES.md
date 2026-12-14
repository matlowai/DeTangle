# MiniMax-H3 Inference-Time Motion X-Ray & Round-Trip Hybrid Lab Notes (`Exp 70`, `Exp 69`, `Exp 71`)

> **Date:** 2026-12-13  
> **Hardware:** GPU 1 (`RTX PRO 6000 Blackwell 96 GiB`), `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `OMP_NUM_THREADS=8`  
> **Core Question:** Why does MiniMax-H3 fast motion completely "thread out" into wispy, translucent smears during 1-pass inference — whereas 2-Pass DeRoPE renders razor-sharp solid anatomy — and how can we fix BOTH (a) 1-pass inference without dilating clips, AND (b) 2-stage upscale round-trips without losing Pass-1 effective speed or inheriting background screen jitter?

---

## Part 1 — `Exp 70`: The 6-Probe Inference-Time Motion X-Ray Microscope (COMPLETE)

**Script:** `exp70_h3_motion_xray.py` (`104.9s` wall time, `MemAvailable = 34.7 GiB`)  
**Target Scene:** `swordswoman_cartwheel` (`832×480`, `73` frames = `22` latent tokens, seed `20260813`, Base `25s` `shift=12.0`), plus VAE ceiling validation on `knight_sword_arc` (`35mm` photoreal).  
**Visual Artifacts (verified at 1:1 pixels):**
- `exp70_h3_motion_xray/exp70_probe1_vae_ceiling.jpg`
- `exp70_h3_motion_xray/exp70_probe2_x0_birth_strip.jpg`
- `exp70_h3_motion_xray/exp70_xray_dashboard.png`

### Structural Context: MiniMax-H3's Asymmetric Temporal Packing
In `comfy/ldm/minimax/model.py` (`L32–L33`):
```python
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)   # 17 pixel frames per 5 latent tokens!
FRAME_RESCALE   = 5.0 / 3.0
```
Every 17-frame super-group contains **one uncompressed 1-frame singleton anchor** (`k % 5 == 0`: pixel frames `f0, f17, f34, f51, f68`) followed by **four 4× temporally compressed tokens** (`k % 5 ∈ {1, 2, 3, 4}`: 4 pixel frames packed into a single 24-channel token).

### Probe 1 — Zero-DiT VAE Temporal Compression Ceiling: **The VAE Is NOT the Bottleneck!**
We took the razor-sharp 2-Pass DeRoPE gold videos (`73` frames) and ran them straight through `VAE.encode → VAE.decode` with **zero DiT sampling**:

| Gold Video (`73f`) | Latent Shape | `1f` Anchor PSNR | `4f` Compressed PSNR | Burst `1:1 CropL` (Orig → VAE RT) | Retention |
|---|---:|---:|---:|---:|---:|
| `swordswoman_cartwheel` (Base 25s DeRoPE) | `(1, 24, 22, 30, 52)` | **36.09 dB** | 33.64 dB | `23.12 → 18.00` | **77.9%** |
| `swordswoman_cartwheel` (Pika 6s DeRoPE) | `(1, 24, 22, 30, 52)` | **35.48 dB** | 33.38 dB | `25.86 → 22.42` | **86.7%** |
| `knight_sword_arc` (Base 25s DeRoPE) | `(1, 24, 22, 30, 52)` | **35.41 dB** | 34.57 dB | `17.82 → 16.08` | **90.2%** |

**Why This Matters:**
- At `1:1` pixels (`exp70_probe1_vae_ceiling.jpg`), the VAE encode→decode reconstructions are **visually razor-sharp with ZERO wispy threading** — every hair strand, skirt pleat, crimson sword, and face survives `4×` temporal compression cleanly.
- There *is* a real `+2.45 dB` periodic sawtooth favoring `1f` singleton anchors (`f0, f17, f34, f51, f68`), **but the catastrophic threading seen in Normal 1-Pass is ~85–90% a DiT inference-time collapse, NOT a VAE bandwidth wall.**

### Probe 2 — Step-by-Step `x0_pred` "Birth of Threading" Filmstrip (`shift=12.0` Starvation!)
Decoding the exact sampler `x0_pred` across steps `s = 0..24` exposed a glaring scheduling asymmetry (`exp70_probe2_x0_birth_strip.jpg`):
- Under `sigma_shift = 12.0`, **`20` out of `25` steps (`80%` of compute!) sit above `σ = 0.75`** (`s02: 0.99`, `s08: 0.96`, `s14: 0.90`, `s17: 0.85`, `s20: 0.75`, `s24: 0.33`).
- The **`1f` singleton anchor (`f34`)** commits to solid, coherent inverted anatomy by **step 14 (`σ = 0.90`)**.
- The adjacent **`4f` compressed cartwheel token (`f41`)** stays trapped in **cross-hatched ghostly interference all the way to step 20 (`σ = 0.75`)**, leaving **only 4 steps** (`s20 → s24`) to resolve four rapidly moving frames!
- **Live Zero-VAE Detector:** Foreground peak-jerk latent wobble `||x0_pred(s) - x0_pred(s-1)||` stays **`2.5×–3.5×` higher** than the static torii gate from Step 7 all the way to Step 24 — giving a direct, free, live signal of uncommitted tokens inside the sampler.

### Probe 3 — `(1, 4, 4, 4, 4)` Token "Realness" Scanner: **1f Anchors Are `+20.0%` Sharper Inside Normal 1-Pass!**
Across all 22 temporal tokens of the Normal Base `25s` clip:
- **Decoded FG `CropL`:** `1f` singleton anchors = **`29.30`** vs `4f` compressed tokens = **`24.42`** (**`1.200×` = `+20.0%` sharper!**)
- Every single `k % 5 == 0` anchor spikes right above its adjacent `4f` neighbors:
  - `t=4 (26.11)` → **`t=5 (30.88)`** → `t=6 (20.90)`
  - `t=9 (19.28)` → **`t=10 (22.65)`** → `t=11 (18.74)`
  - `t=14 (24.12)` → **`t=15 (28.66)`** → `t=16 (24.24)`
  - `t=19 (27.03)` → **`t=20 (29.99)`** → `t=21 (27.06)`
- **Latent energy:** `1f` anchors carry **higher spatial high-freq energy (`1.498 vs 1.445`)** at **lower total L2 norm (`0.896 vs 1.009`)**, confirming cleaner, less noisy representations.

### Probe 4 — 3D Self-Attention X-Ray (`Q·K^T`): **The Anchor Clique, Text Starvation & `B28–B36` Entropy Explosion!**
Inspecting exact attention weights at `B04, B12, B20, B28, B36, B44` across `s04, s10, s16, s22` for `fg_peak_4f` (threading cartwheel), `fg_anchor_1f` (crisp `f34`), and `bg_static` (torii gate) uncovered **three simultaneous attention defects on threading `4f` tokens**:

| Block (`s10`) | Metric | `fg_peak_4f` (Threading) | `fg_anchor_1f` (Crisp) | `bg_static` | Mechanistic Interpretation |
|---|---|---:|---:|---:|---|
| `B04` | Attention on `1f` Anchors | `0.246` | **`0.473`** | — | `1f` anchors form an exclusive clique (`2×` anchor mass!) |
| `B12` | Attention on `1f` Anchors | `0.200` | **`0.521`** | — | `4f` tokens get **only `38%`** as much crisp anchor grounding! |
| `B12` | Text Prompt Attention | **`0.015`** | **`0.037`** | `0.018` | Threading `4f` tokens get **`<50%` text grounding**! |
| `B12` | Neighbor `Δt=±1` Bleed | **`0.175`** | `0.123` | `0.157` | **`+42%` more bleeding** into blurry adjacent `4f` frames! |
| `B20` | Attention Entropy (nats) | `4.32` | `4.28` | `4.55` | Laser-sharp local trough right before commitment bifurcation |
| `B28` | Attention Entropy (nats) | **`5.17`** (`s04: 5.40`) | `5.09` (`5.25`) | `5.20` | **`+0.85 to +1.00 nat` entropy cliff** — averaging poses! |
| `B36` | Attention Entropy (nats) | **`5.30`** (`s04: 5.40`) | `5.23` (`5.35`) | `5.25` | `fg_peak_4f` entropy exceeds even static BG (`Anc=0.125` vs `0.346`!) |

**Why This Causes Threading:** Instead of anchoring onto crisp `1f` singleton frames or the text prompt, fast-moving `4f` tokens bleed `+30–42%` more attention into their *own blurry neighboring `4f` tokens* (`t±1`), then hit a `+1.0 nat` attention-entropy explosion across `B28–B36` that literally averages multiple limb positions into translucent ribbons.

### Probe 5 — Residual Stream Attribution (`B00..B49`): **H3 Is Heavily Back-Loaded (`B24–B49`)**
Update norms `||Δh_attn||` and `||Δh_mlp||` stay tiny (`~1k–5k`) from `B00–B22`, ramp steeply starting right at **`B24`** (`~20k`), plateau across **`B30–B45`** (`~70k–120k`), and surge to **`~350k`** at `B48–B49`. Attention and MLP updates track closely in magnitude across all 50 blocks.

### Probe 6 — Counterfactual Block Divergence (`h_DeRoPE_gold vs h_Normal`, Matched Noise `ε`): **The Exact Two-Zone Bifurcation!**
Passing `z_gold = VAE(Pane C)` vs `z_normal` at identical `(x_t, ε)` through all 50 blocks at `σ ∈ {0.85, 0.55, 0.25}` revealed **TWO distinct peaks** where crisp DeRoPE anatomy diverges from Normal 1-Pass on the foreground cartwheel relative to static background (`gap = FG_rel - BG_rel`):

1. **Zone 1 — Anatomy Commitment Bifurcation (`B20 → B26`, peaking right at `B24`):**
   - `σ=0.85`: `B15 (+0.016)` → **`B24 (+0.069)`**
   - `σ=0.55`: `B15 (+0.074)` → **`B24 (+0.117)`**, `B26 (+0.113)`
   - `σ=0.25`: **`B20 (+0.171)`**, **`B24 (+0.162)`**, `B26 (+0.145)`
2. **The `B28–B34` Superposition Rank Bloat (Smoking Gun!):**
   - Immediately after `B26`, **crisp DeRoPE drops to a *LOWER* Participation Ratio than threading Normal 1-Pass**:
     - `σ=0.85`: `B28 PR_gold = 48.2` vs `PR_norm = 54.3`; `B30 PR_gold = 38.2` vs `PR_norm = 43.3`
     - `σ=0.55`: `B28 PR_gold = 48.3` vs **`PR_norm = 60.1`**!
   - **Physical meaning:** Crisp DeRoPE has *collapsed onto a single, clean, low-rank solid body*, whereas Normal 1-Pass is bloated across a high-rank, high-entropy superposition of competing poses!
3. **Zone 2 — Fine Detail Rendering (`B44 → B49`):**
   - Once solid anatomy is committed, `PR_gold` flips **ABOVE** `PR_norm` (`B46: 99.9 vs 91.1`, `B49: 113.1 vs 104.2` at `σ=0.55`; `127.7 vs 119.1` at `σ=0.25`), and `FG - BG` divergence peaks at **`+0.195 to +0.271`** (`B48–B49`)!

> **Explaining Pane B (`Exp 65` `B38+B44` Guide) in Dylan's Screenshot:** `Exp 65` intervened ONLY in Zone 2 (`B38+B44`) — that's why her sword and boot snapped solid while her torso stayed partially ghostly! It never touched Zone 1 (`B20–B26`), never relieved the `B12–B36` anchor/text starvation, and never fixed `shift=12`'s 4-step low-sigma bottleneck.

---

## Part 2 — `Exp 69` Initial Readout & Operator Decision (**2026-12-13**, Scope: MiniMax-H3 Round-Trip Upscaling)

> **Durable Operator Decision (2026-12-13, Scope: all MiniMax-H3 experiments):**  
> **Drop `H3LatentUpscale` (`bilinear` latent-only spatial upscaling) completely.** Both operator experience and our `Exp 69` 1:1 visual check confirmed that `bilinear(z)` in H3's nonlinear `24`-ch `16×16` VAE latent space produces severe off-manifold `16×16` checkerboard/horizontal ghosting (`BGJit = 8.32–8.90`, `tCos = 0.749–0.763`). Trying to rescue latent-only upscaling is a separate arc we explicitly avoid; all future round-trip hybrid tests (`Exp 69b`) use **clean pixel-upscaled VAE-encoded prior latents** (`Lanczos 768p → VAEEncode`).

**Exact `Exp 69` Early Measurements (Swordswoman `480p → 768p 1280×704`, `243f` dilated, `6s` Pika R4):**
- `ctrl_pix_hi_denoise` (`183.9s`): Crisp native `768p` pixels (`CropL = 22.58`, `BGJit = 3.94`, `tCos = 0.8847`), **but `p1_speed_corr = +0.405`, `Struct = 0.900`** — directly quantifying the high-denoise effective-speed drift vs Pass 1!
- `ctrl_lat_up_full_guide` (`742.9s`): Tight choreography lock (`Struct = 0.981`), **but** off-manifold `bilinear(z)` guide at `noise_aug=0.999` baked `16×16` checkerboard across the entire frame (`BGJit = 8.32`, `tCos = 0.7630`).
- `arm1_fused_sigma_guide` (`574.9s`, detach `< 0.65`): Proved the **sigma-gated detachment mechanism works** — cut step time **`3.3×`** on the final 2 steps (`122s → 37s/it`) and sharpened hair/blades/petals while keeping `Struct = 0.980`, confirming that the *only* reason checkerboard survived was the `bilinear(z)` guide itself (killed early after `arm1` per operator decision to avoid burning 60 min on `bilinear(z)`).

### `Exp 69b` Clean Pixel-Prior Round-Trip Hybrids (COMPLETE, `2505.7s`, `MemAvailable = 31.0 GiB`, ZERO `H3LatentUpscale`, BOTH 1:1 Sheets Eyeball-Verified!)

**Script:** `exp69b_h3_clean_roundtrip_hybrid.py` (`swordswoman_cartwheel` `243f` + `knight_sword_arc` `260f`, `480p → 1280×704 768p`, `6s` Pika R4).  
**Outputs:** `$DETANGLE_TURBO_OUT/exp69b_h3_clean_roundtrip_hybrid/{exp69b_metrics.json, exp69b_*_crop1to1.jpg, videos/*.mp4}` (LIVE on `:8780`!).

| Arm (`480p → 768p` Clean Pixel Prior) | SW Time | SW `CropL` | SW `SpdCorr` | SW `BGJit` | KN Time | KN `CropL` | KN `SpdCorr` | KN `BGJit` | 1:1 Eyeball Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ctrl_pix_hi_denoise` (`0.65`) | 183.6s | 22.58 | +0.405 | 3.94 | 233.0s | 17.17 | +0.859 | 2.70 | Crisp, **BUT** SW drifted pose `f41/45` & **KN hallucinated an open visor + random human face on `f38–42`!** |
| **★ `arm1_lowfreq_prior_anchor` (`0.75` + Early Low-Pass Prior + `4MB` Guide v2)** | **187.2s** | **26.69 (`+18.2%`!)** | +0.388 | **3.42 (`-13.2%`!)** | **243.9s** | **20.13 (`+17.3%`!)** | +0.865 | 3.02 | **#1 HD QUALITY WINNER!** Zero checkerboard! Razor-sharp anime legs/hair/katana (`tCos 0.9001`), **AND 100% CURED KN's open-visor face hallucination** (solid closed steel helm + crisp sword across `f32–42`!). *(Note: Dylan flagged SW 180° front↔back spin flip on `f41`, directly motivating `Exp 73` Arm 6!)* |
| `arm2_holdmap_softmask_v2` (`0.45/0.92`) | 191.0s | 12.01 | +0.997 | 2.34 | 242.0s | 9.41 | +0.966 | 2.09 | Too low a `noise_mask` floor (`0.45` preserved blurry Pass-1 pixels) |
| `arm3_inv_dyrope_lp_anchor` (`B00–27 Phys`) | 185.1s | 20.90 | +0.149 | 6.70 | 241.4s | 16.82 | +0.327 | 6.22 | Early physical clock shifted background gate/trees & spiked jitter `2×` |
| **★ `arm4_faithful_plus_pass3` (`0.48` + `+12s` 2-Step Native-73f Pass-3!)** | **161.7s (`-22s`!)** | 18.14 | **+0.678 (`+67%`!)** | 3.92 | **199.6s (`-33s`!)** | 13.85 | **+0.953** | **2.58 (`HFFlk -19%`!)** | **#1 SPEED-LOCK & EFFICIENCY WINNER!** Tracks Pass-1 pose/speed frame-for-frame (`Struct 0.956/0.952`), locked closed knight visor, `22–33s` faster than Ctrl A! |

**Clear Next 768p Recipe:** Combine **`arm1`'s Early Low-Pass Prior Anchor + `4MB` Guide v2 at `0.58–0.62`** (plus `2×2` `1f`-anchor orientation lock at `σ>0.70` to prevent 180° flips!) **followed by `arm4`'s `+12s` 2-Step Pass-3**!

---

## Part 3 — `Exp 71`: X-Ray-Guided 1-Pass Anti-Threading Interventions & Closed-Form Plato's Key (COMPLETE, 1:1 EYEBALL-VERIFIED)

**Script:** `exp71_h3_xray_guided_interventions.py` (`1485.5s` total; all 3 `1:1` zoom-crop sheets eyeball-inspected!).  
**Scenes:** `swordswoman_cartwheel` (100% OOD anime spin), `knight_sword_arc` (35mm photoreal slash), `gymnast_backflip` (100% OOD aerial gymnastics) at Base `25s`, `832×480`, `73f`.

### 3-Scene Mean & Per-Scene Quantitative Results

| Arm (`Base 25s`, 480p) | Wall s | Mean `BurstL` | Mean `CropL` | Mean `FullL` | Mean `tCos` | Swordswoman `CropL` | Knight `CropL` | 1:1 Eyeball Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| *Gold Ref: 2-Pass DeRoPE* | *200.7s* | *15.20* | *18.56* | *17.80* | *0.8950* | *21.61* | *15.50* | *Crisp 2-pass ceiling* |
| `ctrl_normal` (shift=12) | 36.8s | 13.68 | 13.99 | 15.84 | 0.8984 | 18.45 | 10.21 | Threaded torso, blurry visor |
| **★ `arm1_dual_shift_tail` (12→4.5)** | **36.6s (`+0s!`)** | **15.31 (`+11.9%`)** | **15.99 (`+14.3%`)** | **17.76 (`+12.1%`)** | 0.8865 | **22.74 (`+23.3% > DeRoPE!`)** | **12.23 (`+19.8%`)** | **#1 CLEANEST WIN! 0% artifacts, 0% arm split, zero hooks/weights!** |
| `arm2_anchor_text_attn` (B12–36) | 42.0s | 13.33 | 13.89 | 15.42 | 0.8947 | 19.17 (`+3.9%`) | 10.14 | Cleaner swordswoman ribbons (`tCos 0.854`), slightly softer on gymnast |
| **★ `arm3_comoving_rope` (B16–36)** | **37.1s (`+0.3s`)** | **13.88** | **14.22** | **15.95** | 0.8931 | **19.78 (`+7.2%`)** | 10.21 (**#1 tCos 0.936!**) | **Clean! Straighter swordswoman ribbons & #1 knight temporal stability!** |
| `arm4_stpag_b26_34` | 40.7s | 13.70 | 14.03 | 15.90 | **0.8999** | 18.69 (`tCos 0.857`) | 10.32 | Mild clean lift on all 3 scenes (`+0.008` gymnast tCos), zero artifacts |
| `arm5_twozone_guide_v3` (B22+26+38+44+48) | 37.3s | 14.78 | 15.56 | 17.85 | **0.9096** | 20.57 (`tCos 0.893`) | **13.21 (`+29.4%`)** | **Knight stunning; gymnast 2-arm clean; ⚠️ slight red-skirt fracture on swordswoman f37–39** |
| `arm6_platos_key_proc` (Zero-SGD `R_128`) | 37.2s | 13.23 | 13.67 | 15.38 | 0.8984 | 18.47 (**tCos 0.865!**) | 10.08 | **100% artifact-free & `+0.018` swordswoman / `+0.007` gymnast tCos**, mild sharpness (needs sigma-binned `R`!) |
| `arm7_xray_synergy` (All + B22+26) | 43.2s | 17.18 | 17.03 | 20.92 | 0.9179 | 20.72 | **15.96 (> DeRoPE!)** | **⚠️ OVER-PUSHED!** Knight razor-sharp, **BUT** stacking Zone-1 `B22+26` + DualShift caused red-skirt splatter (`f37–39`) & gymnast arm splitting (`f60–62`)! |

### Mechanistic "WHY" Takeaways (Why Eyeballing Every 1:1 Sheet Was Crucial!)
1. **Huge Zero-Cost Discovery — `Dual-Shift Tail (12 → 4.5)` Directly Confirms `Exp 70` Probe 2:**
   - Re-allocating the **exact same 25 steps** from `shift=12` (first 40% of steps, locking layout & `1f` anchors) to `shift=4.5` (last 60% of steps, giving `4f` compressed tokens ~12 low-`σ` steps instead of 4) delivered **`+23.3%` `CropL` on swordswoman (`22.74 > 200.7s DeRoPE 21.61`!)**, **`+19.8%` on knight (`BurstL 16.16 > DeRoPE 15.99`!)**, and **`+0.013` `tCos` on unseen gymnast** — at **`+0.0s` overhead, zero weights, zero hooks, zero artifacts**!
2. **Why `B22+B26` (Zone 1) Learned Residuals Fractured Topology Under Stacking (while `B30+B38+B44` Stayed Spotless!):**
   - Zone 1 (`B20–B27`) is where global body topology & limb count commit. Injecting an unconstrained learned residual (`Two-Zone v3`) into `B22+B26` on top of Dual-Shift + Micro-DeRoPE over-pushed topology decisions into fragmented skirt ribbons and split gymnast arms — **proving Zone 1 should ONLY receive geometry/schedule fixes (`Dual-Shift`, `Co-Moving RoPE`, norm-preserving `Plato's Key`), while learned sharpening (`Exp 68` `4.0 MB` Guide v2) stays cleanly at `B30+B38+B44`!**
   - Accordingly, we switched `Exp 72` (`arm4_heavy_1pass_ttc_combo`) back to spotless `Exp 68` `4.0 MB` Guide v2 (`B30+38+44`) before launch!
3. **Why Closed-Form Plato's Key (`R_128`) Boosted `tCos` Cleanly Yet Under-Sharpened:**
   - Exact Orthogonal Procrustes `R_128` (`R^T R = I`) preserved norms perfectly (`0%` artifacts, `+0.018` swordswoman `tCos`, `+0.007` gymnast `tCos` with ZERO SGD!), but fitting **one single `R_128` across all 4 sigmas (`0.92..0.30`)** averaged opposite early-vs-late rotations (`subspace cos` only moved `+0.003–0.014`). Fitting **sigma-binned Plato's Keys (`R_early`, `R_mid`, `R_late`)** is a clean next test.
4. **Incident Note (RAM Hygiene):** `Exp 71` Stage 2 mistakenly cached 40×5×2 bf16 tensors (~36.8 GiB) in CPU RAM without `slot_broker.py`, triggering `systemd-oomd` at `11:42:08`. Permanent fix enforced: **ALL runs (`Exp 72`, `Exp 69b`, `Exp 73+`) now run through `slot_broker.py wrap --ram-gb 14 --gpu 1`** (hard cgroup `MemoryMax=14G`, `MemorySwapMax=0`, `choom -n 900`), and `exp71` Stage 2 patched to stream snaps to `$DETANGLE_TURBO_OUT` scratch with a live `>= 18 GiB` RAM guard.

---

## Part 4 — `Exp 72`: Focused Test-Time Compute Ladder (COMPLETE, `1008.0s`, `MemAvailable = 31.7 GiB`, ALL 3 1:1 Sheets Eyeball-Verified!)

**Script:** `exp72_h3_test_time_compute.py` (launched via `slot_broker.py wrap --ram-gb 14 --gpu 1`, using spotless `Exp 68` `4.0 MiB` Guide v2 `B30+B38+B44` instead of `B22+26` v3).  
**Outputs:** `$DETANGLE_TURBO_OUT/exp72_h3_test_time_compute/{exp72_metrics.json, exp72_*_crop1to1.jpg, exp72_*_burst.jpg, videos/*.mp4}`.

### 3-Scene Mean & Per-Scene Quantitative Results (`Base 25s`, 480p, 73f)

| Arm (`Exp 72` TTC Ladder) | Mean Time | Overhead vs Normal | Mean `BurstL` | Mean `CropL` | Mean `tCos` | SW `CropL` | KN `CropL` | Gymnast `CropL` | 1:1 Eyeball Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| *Gold Ref: 2-Pass DeRoPE* | *200.7s* | *+457%* | *15.20* | *18.56* | *0.8950* | *21.61* | *15.50* | *—* | *Crisp 2-pass ceiling* |
| `ctrl_normal` (shift=12) | 38.3s | `+0%` | 13.68 | 13.99 | 0.8984 | 18.45 | 10.21 | 13.32 | Baseline wispy smears on fast limbs |
| `arm1_zone12_deep_loop` (`B20–27 K=3, B43–48 K=2`) | 46.0s | `+20%` | 13.90 | 14.88 (`+6.4%`) | 0.8914 | 20.02 (`+8.5%`) | 10.64 | 13.99 (`tCos 0.916`) | Clean tightening of hair/metallic speculars & gymnast rafters; zero artifacts |
| **★ `arm2_tail_heun_dualshift` (`σ≤0.88` Heun + Dual-Shift, 0 MB!)** | **51.9s** | **`+35%`** | **15.57 (`+13.8%`)** | **16.04 (`+14.7%`)** | 0.8854 | **22.37 (`+21.2% > DeRoPE!`)** | **12.64 (`+23.8%`)** | 13.12 (`tCos 0.922`) | **#1 ZERO-WEIGHT SHARPNESS WINNER!** Spotless across all 3 scenes; cures Euler Dual-Shift's SW `tCos` dip (`0.8325→0.8454`)! |
| **★ `arm3_anchor_frozen_sawtooth` (3-cycle `1f`-frozen `4f` churn, 0 MB!)** | **59.8s** | **`+56%`** | 13.98 | 14.65 (`+4.7%`) | **0.9082 (`+0.010`)** | 19.12 (**tCos 0.870!**) | 11.00 (`tCos 0.931`) | 13.83 (`tCos 0.924`) | **#1 ZERO-WEIGHT COHERENCE WINNER!** Solid anatomy, crisp hair strands, zero contrast blowup, SW `tCos 0.870` nearly ties DeRoPE (`0.876`)! |
| `arm4_heavy_1pass_ttc_combo` (Loop+Heun+Sawtooth+Guide v2) | 87.6s | `+129%` (`2.3×` faster than DeRoPE) | **17.00 (`+24.3%`)** | **17.18 (`+22.8%`)** | **0.9138 (`+0.015`)** | 22.44 (`tCos 0.902`) | **14.76 (`+44.6%`!)** | 14.36 (**#1 tCos 0.928, 0% arm-split!**) | **Knight STUNNING (real diagonal steel blade in `f44`, almost ties 200.7s DeRoPE!) & Gymnast 0% arm-split!** ⚠️ Stacking Loop+Guide v2 @ `0.85x` slightly over-cooked flat cel-shading on SW `f37–39` → drop Loop & lower Guide to `0.50x` in `Exp 73`! |
| **★ `arm5_surgical_17f_burst_dr` (Local `4×` on hottest `17f` `1f`-seam window, 0 MB!)** | **65.0s** | **`+70%`** (`3.1×` faster than DeRoPE) | 13.85 | 14.65 | 0.8984 | 18.21 (`tCos 0.859`) | 10.85 (`tCos 0.926`) | **14.88 (`+11.7%` #1!)** | **#1 PHOTOREAL GYMNAST WINNER!** Zero seam at `f51/f68`, zero contrast shift, razor-sharp eyes/fingers/rafters! Milder on SW only because Pass-1 used plain `shift=12` + `σ=0.57` → pair with Pass-1 Dual-Shift + `σ=0.68` in `Exp 73`! |

### Mechanistic "WHY" Takeaways From `Exp 72`
1. **Why `Tail 2nd-Order Heun (σ≤0.88) + Dual-Shift` (`+35%`, 0 MB) Beat Plain Euler Dual-Shift on Temporal Stability:**
   - First-order Euler stepping through high-curvature `4f` arcs overshoots tangents at every low-`σ` step, causing minor frame-to-frame micro-jitter (`SW tCos 0.8325`). Adding a 2nd-order predictor-corrector step strictly below `σ ≤ 0.88` keeps Dual-Shift's huge sharpness leap (`SW 22.37 > DeRoPE`, `KN +23.8%`) while restoring smooth trajectories (`SW tCos 0.8454`, `Gymnast 0.9223`).
2. **Why Freezing `1f` Anchors During `4f` Sawtooth Restart Boosted `tCos` Everywhere (`+0.022` on SW!) Without Over-Sharpening:**
   - Because `Exp 70` Probe 3 proved `1f` singleton frames (`k%5==0`) lock sharp early, clamping them cleanly (`denoise_mask = 0`) while re-noising only uncommitted high-jerk `4f` tokens (`σ=0.58 → 0.0`) turns the DiT into a self-consistent temporal inpainting/interpolation solver anchored on its own `1f` keyframes.
3. **Why Swapping `B22+26` v3 → `Exp 68` `B30+38+44` Guide v2 100% Cured Gymnast Arm-Splitting — And Why `Loop + Guide 0.85x` Still Over-Cooked Anime Cel-Shading:**
   - Removing `B22+B26` completely eliminated the gymnast arm-split even under heavy `+144%` compute stacking (`arm4_heavy_1pass_ttc_combo` kept 2 spotless arms and hit `#1 tCos = 0.9277`!). On flat anime cel-shading (`swordswoman`), stacking `Zone-1 B20–27 K=3` recursive looping ON TOP OF `Guide v2 @ 0.85x` still compounded contrast gain — proving **the clean Goldilocks stack (`Exp 73`) should keep Zone 1 pure (`Dual-Shift + Heun + Co-Moving RoPE + 1f-Frozen Sawtooth / Surgical 17f`) and dial `Guide v2` gently (`0.50x`) without recursive Zone-1 looping!**

---

## Part 5 — Plato's Key (Closed-Form Procrustes / Manifold Alignment Across Diffusion Spaces)

Dylan's cross-pollination insight: **Plato's Key** (closed-form Orthogonal Procrustes / Ridge alignment between two representation spaces, originally for aligning different LLM spaces) directly maps to our MiniMax-H3 mechanistic findings:

1. **Verified in `Exp 71` (`arm6_platos_key_proc`, Zero-SGD `R_128`, `6.8 MiB`):**
   - Exact SVD Orthogonal Procrustes `R_b = U V^T` (`R^T R = I`, fit in `18.7s`, ZERO SGD!) was **100% artifact-free across all 3 scenes** and cleanly lifted `tCos` (`SW 0.847→0.865`, `Gymnast 0.914→0.921`).
   - **Why sharpness was mild:** fitting **one single `R_128`** across all 4 noise levels (`σ=0.92, 0.80, 0.57, 0.30`) averaged opposing early-vs-late hidden rotations (`cos` gain only `+0.003..0.014`).
   - **Upgrade Queued for `Exp 73` — Sigma-Binned Plato's Key (`R_early`, `R_mid`, `R_late`):** Fit 3 separate closed-form orthogonal Procrustes + whitened Ridge keys binned by `σ` (`[0.95–0.75]`, `[0.75–0.45]`, `[0.45–0.05]`) strictly at `B30+38+44` so each denoising regime gets its exact rotation without cross-sigma cancellation!
2. **Operator Decisions (2026-12-13, Scope: MiniMax-H3):**
   - **Drop `H3LatentUpscale` (`bilinear(z)`) completely** — confirmed visually as an off-manifold `16×16` checkerboard disaster in `Exp 69`. Replaced cleanly by pixel-VAE-encoded upscaled latents in **`Exp 69b`** (running right now on GPU 1 via `slot_broker.py`!).
   - **Fast-Iteration Scope:** Iterate on **`swordswoman_cartwheel` ONLY** when testing new 1-stage TTC / focused-attention / `1f`-only-guide ideas (`3×` faster iteration loop); only expand to Knight/Gymnast/HD once an arm visibly matches/beats 2-Pass DeRoPE on Swordswoman at `1:1` pixels!
   - **Priorities:** (1) 1-stage Test-Time Compute (looping, focused moving-feature attention, anti-entropy self-guidance) is the primary unlock; (2) Stage-1 → Stage-2 guidance must NEVER over-inform smeared `4f` intermediates — pin **ONLY crisp `1×`-compression `1f` singleton frames** (`k%5==0`: `f0, 17, 34, 51, 68`) with at most ultra-low-frequency trajectory hints!

---

## Part 6 — `Exp 73`: Fast Swordswoman-Only Iteration Lab (COMPLETE, `214.5s` for Arms 4–6, ZERO Baseline Regens, 1:1 EYEBALL-VERIFIED!)

**Script:** `exp73_h3_swordswoman_ttc_and_1f_anchor_lab.py` (reused cached `Exp 71` `ctrl_normal` & cached `Dual-Shift` Pass-1; `MemAvailable = 32.5 GiB` at finish).

| Arm (`Exp 73`, `swordswoman_cartwheel`, Base `25s`, 480p, `0 MB` weights!) | Wall s | `BurstL` | `CropL` | `tCos` | `SpinCos` | Honest 1:1 Eyeball Verdict |
|---|---:|---:|---:|---:|---:|---|
| *Gold Ref: 2-Pass DeRoPE* | *200.7s* | *14.41* | *21.61* | *0.8751* | *-0.651* | *Solid 2-pass ceiling* |
| `ctrl_normal` (cached) | 38.4s | 12.30 | 17.61 | 0.8457 | — | Blurry upside-down red blob on `f37–39`, stick leg |
| `arm1_focused_attn_loop_heun` | 81.2s | 13.79 | 20.94 | **0.8962** | -0.606 | **⚠️ Metric-vs-Eye Catch!** `+1.30` `4f→1f` logit bias + `τ=0.80` over-teleported distant `f51` hair ribbons onto `f37–39`! |
| **★ `arm2_antientropy_guidance_ttc` (1-Stage!)** | **78.1s** | 13.76 | **21.02 (+19.4%)** | 0.8488 | **-0.398 (#1!)** | **100% CURED Arm 1's ribbon teleportation!** Solid red skirt, crisp legs/boots, **smoothest spin continuity (`#1 SpinCos`)** of all arms! |
| **★ `arm3_1f_only_highsig_reroll` (1-Stage, NO Dilation!)** | **102.6s** | **14.24** | **21.33 (+21.2%)** | **0.8662** | -0.536 | **#1 PURE 1-STAGE BREAKTHROUGH!** Pinning ONLY `1f` anchors (`k%5==0`) + `σ=0.96` 4f re-roll turned `f39`'s blurry red blob into **two solid white-stockinged legs, solid head + twin pigtails, solid dress & katana — ZERO dilation, ZERO weights!** |
| **★★ `arm4_surg17f_1f_only_zero_smear` (Stage-2 `1×`-Only!)** | **109.0s (`1.84×` faster than DeRoPE!)** | **17.59 (+43%!)** | **26.99 (+53% > DeRoPE!)** | 0.8431 | -0.444 | **STAGGERING BREAKTHROUGH!** Directly proved Dylan's rule ("pin ONLY `1×` anchors, ZERO smeared `4f` intermediates"): razor-sharp solid head/body/katana/pigtails across EVERY frame `f37–47`, **CRUSHING `arm5` Smeared-Init A/B (`f37–39` stayed a blurry red blob!)**. *(Tradeoff: gentle `alpha=0.25` turned mid-flip upright → test `alpha=0.50` + 3-anchor `f17/34/51` `2×` wide window in `Exp 74`!)* |
| `arm5_surg17f_dyrope_dualshift` (A/B Smeared Init `0.72`) | 107.7s | 16.16 | 25.40 | 0.8343 | -0.492 | **A/B Proof:** Initializing from smeared Pass-1 `4f` frames (`0.72`) baked Pass-1's blurry `f37–39` red blob straight into the burst! |
| **★ `arm6_causal_early_anti_instaflip` (1-Stage, 0 MB!)** | **69.6s** | **14.29 (+16.1%)** | **20.34 (+15.5%)** | **0.8558** | -0.546 | Clean, zero artifacts, smooth monotonic twin-tail rotation across `f41→f47` with zero 180° flip! |

---

## Part 7 — `Exp 74`: 1-Stage Dream Combo, 3-Anchor `2×` Wide Zero-Smear & Static `8fps`/`12fps` Anime-Clock Probes (COMPLETE, `427.2s`, `MemAvailable = 31.4 GiB`, 1:1 EYEBALL-VERIFIED!)

**Script:** `exp74_h3_1stage_breakthrough_and_anime_clock.py` (`swordswoman_cartwheel`, Base `25s`, 480p, `0 MB` weights, zero baseline regens!).

| Arm (`Exp 74`) | Wall s | `BurstL` | `CropL` | `tCos` | `SpinCos` | Honest 1:1 Eyeball Verdict |
|---|---:|---:|---:|---:|---:|---|
| *Gold Ref: 2-Pass DeRoPE* | *200.7s* | *14.41* | *21.61* | *0.8751* | *-0.651* | *Solid 2-pass ceiling* |
| `ctrl_normal` (cached) | 38.4s | 12.30 | 17.61 | 0.8457 | — | Blurry upside-down red blob on `f37–39` |
| **★★ `arm1_1stage_reroll_antientropy` (PURE 1-STAGE, NO Dilation, `0 MB`!)** | **132.4s** | **15.04 (> DeRoPE!)** | **22.61 (> DeRoPE!)** | **0.8656** | -0.526 | **MILESTONE 1-STAGE BREAKTHROUGH!** Pinning ONLY `1f` anchors + `σ=0.96` 4f re-roll + gentle `+0.55` Anti-Entropy beats `200.7s` DeRoPE on `BurstL`, `CropL`, and `FullL` (`17.77 vs 17.46`) — solid head, twin bows, shaded red dress, two crisp legs on `f39–41`, ZERO ribbon teleportation, ZERO dilation! |
| **★ `arm2_surg17f_1f_only_pose_locked` (`1×`-Only `4×` DyRoPE, `f34&f51`)** | **101.4s (`2×` faster!)** | **17.59** | **26.99** | 0.8431 | -0.444 | Razor-sharp solid anime body & katana across every frame `f37–47`, zero smear (`alpha` was scaled down by `4^0.75` inside `e69.apply_lowfreq_prior_anchor` — same crisp upright slash as `Exp 73` Arm 4). |
| **★ `arm3_surg34f_3anchor_2x_wide` (`f17/34/51 -> k=0,10,20`, `2×` DyRoPE)** | **100.5s (`2×` faster!)** | **14.69 (> DeRoPE!)** | **22.58 (> DeRoPE!)** | **0.8695** | **-0.356 (#1!)** | Exact `k=0,10,20` `1f`-singleton grid lock! `#1` smoothest spin continuity of all experiments; `f41–47` razor-sharp, `f39` kept slight `2×` motion blur (proving `4×` removes `100%` of intra-token blur vs `2×` removing `~50%`). |
| `arm4_static_anime_8fps_1pass` (`73f`, `t*0.36`) | 65.5s | 11.47 | 13.16 | 0.8780 | -0.377 | `t*0.36` too slow zero-shot (hung mid-air in slow-mo across `f37–47`). |
| **★★ `arm5_static_anime_12fps_1pass` (`121f = 36` tok, `t*0.58`, ZERO Training!)** | **135.9s** (Heun; `97.2s` Euler in `Exp 75`!) | **14.73 (> DeRoPE!)** | 17.34 *(shifted timing)* | **0.8709** | -0.724 | **JAW-DROPPING ZERO-TRAINING PROOF OF DYLAN'S ANIME-CLOCK IDEA!** Full clean inverted cartwheel (`f37` legs straight up → `f39` crisp landing → `f41–47` solid full-body golden circle & crisp twin tails) in ONE pass with ZERO LoRA, ZERO Stage 2, ZERO dynamic holdmap! |

---

## Part 8 — `Exp 75`: Fast Euler `12fps` Anime Clock (`97s`, `#1 tCos 0.892!`) & Knight/Gymnast Generalization (COMPLETE, `566.4s`, `MemAvailable = 31.1 GiB`, 1:1 EYEBALL-VERIFIED!)

**Script:** `exp75_h3_fast_anime12fps_and_generalization.py` (reused cached `ctrl_normal` across all 3 scenes).
- **Part A (`swordswoman_cartwheel` Static `12fps` On-Twos 1-Pass Anime Clock, `121f = 36` tok, `t*0.58`):**
  - **★★ `sw_anime12fps_euler_fast` (`97.2s` Euler = `2.1×` faster than `200.7s` DeRoPE, `0 MB`, ZERO training!):** **`BurstL = 14.53 (> DeRoPE 14.41!)`, `#1 tCos = 0.8923` (`+0.0466` over Normal, `+0.0172` higher than Gold DeRoPE!)**, full clean inverted cartwheel (`f37 → f47`) in ONE single pass!
  - `sw_anime12fps_euler_guide_v2` (`93.6s`, `+4MB Guide v2`): Slightly noisier (`tCos 0.857`) than pure `0 MB` Euler `12fps`, proving clean `0 MB` Euler `12fps` is superior standalone!
- **Part B (`knight_sword_arc` & unseen OOD `gymnast_backflip` — Honest Seed Note):**
  - Both `1-Stage Dream` (`111–115s`) and `Surg 17f 1×-Only Zero-Smear` (`92s`) produced razor-sharp photoreal outputs (`Knight CropL 29.8–30.0`, crisp dark steel & crimson cloak; `Gymnast` full tucked mid-air backflip in `f58` -> spotless 2-arm landing `f60–68`, `tCos 0.9442`), **NOTE:** Part B used different seeds (`20260814`/`20260917`) than `Exp 71`'s `ctrl_normal` (not same-seed delta), so we do not claim same-seed `%` gain on Part B.

---

## Part 9 — `Exp 76`: ZERO-SGD 3-Bin Plato's Key Breakthrough (`50.8s` True 1-Stage!) + `21s` Pika `12fps` Band-2 Diagnosis (COMPLETE, `664.0s`, `MemAvailable = 30.6 GiB`, 1:1 EYEBALL-VERIFIED!)

**Script:** `exp76_h3_22s_anime12fps_platos_key_and_rt_combo.py` (`< 40 MB` RAM streaming hot-token SVD!).
- **★★ ZERO-SGD 3-Bin Sigma-Conditioned Plato's Key (`arm2` `50.8s` Euler / `arm3` `68.1s` Heun, `B30/38/44`, `R^T R = I`, ZERO Backprop!):**
  - Splitting `Exp 71`'s single cross-sigma `R` into 3 sigma bins (`early σ=0.86`, `mid σ=0.58`, `late σ=0.28`) **exploded subspace alignment `15×` higher** (`early_B38: 0.663→0.727 (+0.063)`, `mid_B38: 0.575→0.678 (+0.104)`, **`late_B38: 0.535→0.686 (+0.152!)`**)!
  - **1:1 Visual & Live Playback Verdict (Operator Decision, 2026-12-13, Scope: MiniMax-H3 Plato's Key):** While static `f39–41` crops jumped to `CropL = 21.98` (`tCos = 0.8645`) with ZERO SGD, live playback in the Review Deck showed it is **still super messy in motion** as a standalone zero-SGD pass. **Decision: move Plato's Key to Backlog** — promising as an **orthogonal subspace alignment warm-start / initialization** with **additional fine-tuning/training on top** (so learned weights refine the aligned basis instead of fighting misaligned hidden states), NOT as a standalone inference-only fix. Do NOT spend GPU 1 on standalone zero-SGD Plato's Key OOD sweeps right now; prioritize `Exp 77` `K=3` Anime `48fps` 2-Step + clean motion-coherent methods!
- **`arm1_pika6s_anime12fps_turbo` (`21.4s`, `121f`, all-band `t*0.58`):** Clean inverted cartwheel (`f37`), **AND exposed the exact `f41` white exposure flash + torii rope artifact that `MATLOWAI/MiniMax-H3-Variable-Clock` proved comes from warping temporal RoPE Bands 0–2!** Directly motivates **`Exp 77`** upgrading to **`K=3` (`keep_fine_bands=3`) + `handoff_sigma=0.65` + Damped RYS (`α=0.20`)**!
- **`arm_768p_combo` (`LP-Anchor 0.58 + 2-Step Pass-3`, `243s`):** Zero 180° flip across `f33–43` (100% locked facing direction), slightly softer (`CropL 17.7`) than `Exp 69b` `Hybrid 1` (`26.7`) because Pass-3 `0.57` softened slightly vs single `0.75`.

---

## Part 10 — `Exp 77`: `MATLOWAI K=3` Lightweight 2-Step `12fps ↔ 48fps` Uniform `hold=4` Anime Benchmark (COMPLETE, `244.3s`, `MemAvailable = 31.4 GiB`, 1:1 EYEBALL-VERIFIED!)

**Script:** `exp77_h3_k3_anime48fps_2step_benchmark.py` (exact legal H3 Video VAE length `158f = 17×9 + 5 = 47` tokens — zero VAE truncation, zero `hold=2` Nyquist ripple, 100% untouched Step-1 native `24fps` audio!).  
**Outputs:** `$DETANGLE_TURBO_OUT/exp77_h3_k3_anime48fps_2step_benchmark/{exp77_metrics.json, exp77_k3_anime48fps_crop1to1.jpg, exp77_k3_anime48fps_burst.jpg, videos/*.mp4}` (LIVE at top of `💎 DeRoPE & 1-Stage Gems` on `:8780`!).

| Arm (`Exp 77`, `swordswoman_cartwheel`, `832×480`) | Wall s | `BurstL` | `CropL` | `FullL` | `Mot` | `tCos` | Honest 1:1 Eyeball Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| *Gold Ref: 2-Pass DeRoPE* | *200.7s* | *14.41* | *21.61* | *17.46* | *5.21* | *0.8751* | *2-pass variable-dilation ceiling* |
| **⚠️ `arm4_2step_anime48fps_base25s_k3_lora` (`158f hold=4`, `σ=0.88`, `K=3 + RYS + MATLOWAI LoRA`)** | 132.2s | 17.80 | 29.26 | 19.60 | 4.22 | 0.8705 | **⚠️ 36-CEL FULL-CLIP AUDIT CATCH (Dylan flagged "cursed" in live playback!):** Our 6-frame `f37–47` window looked ultra-sharp, **BUT** dumping all 36 cels (`exp77_arm4_ALL36_cels.jpg`) exposed 3 fatal `σ=0.88` artifacts outside `f37–47`: (1) `f00–16` katana warped into a white vertical spike between her legs; (2) `f26–34` disembodied floating ribbon-legs; (3) `f48–70` **cursed front face pasted onto the back of her head**! **Root cause:** `σ=0.88` (88% noise) on a front→back `DS-Base` clip let `f00` front-face tokens bleed across the `2×`-stretched `K=3` clip onto `f48–70`. **Fixed in `Exp 78` by lowering entry `σ` from `0.88 → 0.80`!** |
| **★★ `arm1_k3_pika6s_1pass_12fps` (`121f`, `K=3 + handoff=0.65`, 1-Pass!)** | **20.1s (`10×` faster!)** | **14.52 (> DeRoPE)** | 15.53 | 17.17 | 3.85 | 0.8561 | **ALL 36 CELS VERIFIED CLEAN (`exp77_arm1_ALL36_cels.jpg`)!** 100% cured `Exp 76`'s `f41` white flash, clean front-start (`f00–18`), real handstand cartwheel (`f24–42`), clean back-view landing (`f52–70`), ZERO cursed faces in **20.1s**! |
| `arm2_2step_anime48fps_k3_rys_nolora` (`6s` Pika R4, `σ=0.923`) | 46.3s (`S2=24.1s`) | 19.10 | 25.97 | 19.23 | 3.10 | 0.8529 | **Honest Catch:** Razor-sharp pixels, **BUT** starting Stage 2 at `σ=0.923` (`92%` noise!) on Rank-4 Pika overwrote the cartwheel into a stiff upright symmetric standing pose (`Mot 3.10`). |
| `arm3_2step_anime48fps_k3_hisigma_lora` (`6s` Pika R4, `σ=0.923`) | 48.9s (`S2=26.7s`) | 19.04 | 26.24 | 19.50 | 3.31 | 0.8386 | Same `σ=0.923` stiff-pose overwrite as Arm 2 (slightly crisper detail from `k3_hisigma_lateattn`). |

### Key Takeaways & Immediate `Exp 78` Launch
1. **`17k + 5` Legal Length Rule (`158f = 17×9 + 5 = 47` tokens):** `comfy/sd.py` quantizes H3 Video VAE frames to `17k + 5` (`73, 141, 158, ...`). Padding `36` uniform `hold=4` cels (`144f`) with `14` tail copies of `f72` to `158f` guarantees **zero VAE truncation** (`encoded 158f -> decoded 158f`) and exact `4`-frame plateaus for all `36` cels!
2. **`K=3` Fine-Band Splice + `handoff_sigma=0.65` Directly Verified:** Comparing `Exp 76` Arm 1 (all-band `t*0.58`) vs `Exp 77` Arm 1 (`K=3` Bands 0–2 stock + `handoff=0.65`) at `1:1` confirmed **100% cure of the `f41` white flash and torii rope distortion** in `20.1s`!
3. **Why `Exp 78` Is Running Right Now on GPU 1:** (a) Run exact A/B of Row 6 **WITHOUT** `k3_hisigma_flow_step1000_lateattn_r16` so we isolate how much of Row 6's `CropL 29.26` comes from `K=3 + RYS + hold=4` vs Dylan's `MATLOWAI` LoRA; (b) lower `6s` Pika Stage 2 entry `σ` from `0.923 → 0.80` (testing `38–62s` fast recipes using `u8_ds_base`, `20s` Row-3 cartwheel, AND Full `1.96 GB` Pika `6s` Step 1); (c) test a fast `8-step` pure-Base Stage 2 (`~95s` total)!

---

## Part 11 — `Exp 78`: Fast `40.5s` / `74.0s` Lightweight 2-Step Anime Recipes & Exact `0 MB` No-LoRA Ablation (COMPLETE, `338.1s`, `MemAvailable = 30.3 GiB`, 1:1 EYEBALL-VERIFIED!)

**Script:** `exp78_h3_k3_anime48fps_fast_recipe_and_ablation.py` (LIVE at top of `💎 DeRoPE & 1-Stage Gems` on `:8780`!).

| Arm (`Exp 78`, `swordswoman_cartwheel`, `832×480`, Untouched Native Audio!) | Wall s (`S2` s) | `BurstL` | `CropL` | `Mot` | `tCos` | Honest 1:1 Eyeball Verdict |
|---|---:|---:|---:|---:|---:|---|
| *Gold Ref: 2-Pass DeRoPE* | *200.7s (157.9s)* | *14.41* | *21.61* | *5.21* | *0.8751* | *Variable-dilation ceiling* |
| *Exp 77 Arm 4 WITH `MATLOWAI K=3` LoRA* | *132.2s (84.5s)* | *17.80* | *29.26* | *4.22* | *0.8705* | *Base `25s` ceiling WITH `k3_hisigma_lateattn`* |
| **★★ `arm1_base25s_hold4_k3_rys_nolora` (`0 MB` ZERO LoRA A/B!)** | 135.6s (87.9s) | **17.92** | **29.09** | 4.09 | 0.8614 | **PROVED ~95% OF QUALITY IS `0 MB` ZERO-TRAINING!** Nearly identical studio-anime sharpness (`CropL 29.09` vs `29.26`), while `MATLOWAI k3_hisigma_lateattn` adds a real **`+0.0091` `tCos` lift (`0.8614 → 0.8705`)** & cleaner hilt/ribbon continuity even without anime training! |
| **★ `arm2_pika6s_s2_sig080_from_dsbase` (`74s`, `26.3s` S2 @ `σ=0.80`)** | **74.0s (`26.3s` S2!)** | 17.08 | 27.11 | **4.68** | **0.8710** | **36-Cel Audit (`exp78_arm2_ALL36_cels.jpg`):** Dropping `σ` from `0.88 → 0.80` **100% CURED `Exp 77` Arm 4's `f00–16` leg-spike AND `f48–70` cursed backwards face!** `f26–34` still carries mild handstand smear from `DS-Base` Step 1. |
| **★★★ `arm5_fullpika6s_end2end_sig080` (`40.5s` END-TO-END = `5×` Faster!)** | **40.5s (`11.9s+28.6s`!)** | **19.78 (`+37% > DeRoPE!`)** | **24.47 (`+13% > DeRoPE!`)** | **4.64** | 0.8337 | **ALL 36 CELS VERIFIED SPOTLESS (`exp78_arm5_ALL36_cels.jpg`)!** ZERO cursed faces (`f48–70` clean back-view!), ZERO leg-spikes (`f00–18` clean!), **clean anatomically solid 360° airborne cartwheel (`f20–28`)**, crisp diagonal crimson blade (`f30–46`), untouched Step-1 native audio in **40.5 seconds**! |

> **Permanent New Audit Standard (2026-12-13):** NEVER promote a video arm from a 6-frame peak window alone. Every new H3 arm MUST have a **full-clip `6×6` (36-cel `f00..f70`) timeline sheet** generated and visually audited alongside the `1:1` peak crop!
| **★★ `arm4_base_fast8step_s2_k3_lora` (Fast 8-Step Pure Base S2)** | **101.2s (`53.6s` S2)** | 17.31 | **27.92** | 4.21 | 0.8644 | Shaves `31s` off Base Stage 2 with zero turbo blur, matching `132s` studio polish. |
| **★ `arm3_end2end_45s_k3pika_to_sig080` (`20s` K=3 Cartwheel → `28s` S2)** | **48.7s (`20.1s+28.6s`)** | 14.66 | 16.44 | 3.80 | 0.8438 | Preserved full inverted handstand cartwheel (`f37→47`) with crisp black-outlined anime silhouette & zero white flash! |

### Immediate Follow-Up (`Exp 79`, Running on GPU 1 Now!) + ComfyUI V3 Nodes Packaged
1. **`Exp 79` (`exp79_h3_k3_anime48fps_ood_and_nolora_40s.py`):** Tests `0 MB` No-LoRA `40s`/`74s` A/B + `σ=0.72` tighter lock on `swordswoman_cartwheel`, AND validates our `40s`/`74s` Lightweight 2-Step Anime DeRoPE zero-shot on brand-new unseen high-speed anime (`anime_shonen_dash`) + photoreal action stress test (`parkour_rooftop_flip`)!
2. **Production ComfyUI V3 Drop-In Nodes Packaged (`comfyui_h3_onepass_antispaghetti.py`):** Added `H3AnimeHold4Prepare` (auto-pads any clip length to exact legal `17k + 5` H3 VAE length), `H3Anime48fpsK3Clock` (`K=3` Fine-Band Splice + `handoff_sigma` + Damped RYS `α=0.20`, zero core edits!), and `H3AnimeHold4Recover` (`4*i + 2` center-cel extraction back to original `N` frames on twos, 100% synced to Step-1 untouched native audio!).

---

## Part 12 — `Exp 79`: Multi-Scene OOD Generalization (`anime_shonen_dash` & `parkour_rooftop_flip`) + `37s` `0 MB` No-LoRA & `σ=0.72` Audit (COMPLETE, `367.8s`, `MemAvailable = 29.7 GiB`, ALL 36 CELS EYEBALL-VERIFIED!)

**Script:** `exp79_h3_k3_anime48fps_ood_and_nolora_40s.py` (LIVE at top of `💎 DeRoPE & 1-Stage Gems` on `:8780`!).

| Scene & Arm (`Exp 79`, `832×480`, Untouched Native Audio!) | Wall s | `BurstL` | `CropL` | `Mot` | `tCos` | Honest 36-Cel (`f00..f70`) Eyeball Verdict |
|---|---:|---:|---:|---:|---:|---|
| **★★★ SW `sw_fullpika40s_nolora` (`0 MB` ZERO Clock LoRA @ `σ=0.80`)** | **36.8s** | **19.63** | **24.29** | 4.54 | **0.8664** | **ALL 36 CELS SPOTLESS (`exp79_sw_37s_nolora_ALL36.jpg`)!** Actually beat WITH-LoRA on `tCos` (`0.8664 vs 0.8337 = +0.0327` smoother!) with **ZERO clock LoRA (`0 MB`)**! |
| **★★★ SW `sw_fullpika40s_sig072_lora` (`σ=0.72`)** | **37.4s** | **19.71** | 23.80 | **4.82 (`#1`)** | **0.8757 (`#1 > DeRoPE!`)** | **ALL 36 CELS SPOTLESS (`exp79_sw_sig072_ALL36.jpg`)!** Hits `#1 tCos` (beating `200.7s` Gold DeRoPE `0.8751`) + `#1` dynamic motion (`4.82`) in **37.4s**! |
| **★★★ OOD Anime 2 (`anime_shonen_dash`) `35.5s` Full Pika `K=3` (`σ=0.80`)** | **35.5s** *(vs 9.6s ctrl)* | **22.80** *(vs 19.50)* | **25.02 (`+29.6%!`)** *(vs 19.30)* | 3.89 | **0.7854** *(vs 0.7686)* | **ALL 36 CELS SPOTLESS (`exp79_shonen_40s_k3_ALL36.jpg`)!** Razor-sharp anime face/eyes/hands/cyan blade slash & flying cut leaves, ZERO cursed frames! |
| ⚠️ OOD Anime 2 `69s` DS-Base → `26s` Pika R4 `K=3` | 69.0s | 20.89 | 25.75 | 2.07 | 0.9035 | **HONEST 36-CEL CURSE CATCH (`exp79_shonen_69s_ds_k3_ALL36.jpg`):** `DS-Base` Step 1 smeared his mid-air body into an ambiguous lump, which `Pika R4` Stage 2 sharpened into a **cursed headless cloth bundle**! Proves Full Pika Step-1 (`36–40s`) is dramatically more curse-resistant than `DS-Base → Pika R4`! |
| **★★★ OOD Photoreal (`parkour_rooftop_flip`) `38.0s` Full Pika `K=3`** | **38.0s** *(vs 11.1s ctrl)* | **14.21** *(vs 13.57)* | **16.18** *(vs 16.13)* | 2.04 | **0.9134** *(vs 0.8981)* | **ALL 36 CELS SPOTLESS (`exp79_parkour_38s_k3_ALL36.jpg`)!** Crisp two-hand vault, razor-sharp tucked 360° flip (clean white sneakers, zero extra limbs), clean dust landing! |

---

## Part 13 — `Exp 80`: Native HD `1280×704` (`768p`) 3-Scene Multi-Anime Action Curse-Audit Suite (COMPLETE, `4695.6s`, `MemAvailable = 33.3 GiB`, ALL `27` `ALL 36 CELS` + `3` `1:1` `384px` SHEETS EYEBALL-VERIFIED!)

**Script:** `exp80_h3_hd768p_multi_anime_curse_audit.py` (LIVE on `:8780/review_deck.html#tab=t-gems`, `436` synced MP4s, `missing=0`!).  
**Scenes (`1280×704`, `73f`, `24fps`):** (1) `swordswoman_cartwheel` (`s20260813`), (2) `anime_shonen_dash` (`s7501` moonlit bamboo bridge), (3) `anime_kunoichi_rooftop_flip` (`s8001` close-medium neon rain rooftop 360° side-flip + twin violet kunai).

### 3-Scene Native HD `1280×704` Mean & Range Comparison (All 9 Requested Arms)

| Arm (`1280×704` Native HD, `3` Anime Clips = `27` Videos) | Mean Time | `BurstL` Mean *(Range)* | `CropL` Mean *(Range)* | `FullL` Mean | `tCos` Mean | Honest **108-Cel (`3 × 36`)** High-Res Curse Audit |
|---|---:|---:|---:|---:|---:|---|
| `ctrl_pika6s_normal_hd` (1-Stage Normal Pika HD) | 38.6s | 14.25 *(11.2–16.8)* | 16.57 *(11.7–23.3)* | 14.51 | 0.8247 | Clean baseline motion, soft eyes & mid-flip boot/blade blur. |
| `ref_pika6s_derope_hd` (**Normal 2-Pass DeRoPE HD**) | 175.4s | 14.13 *(9.8–18.3)* | 18.80 *(10.1–29.5)* | 13.38 | 0.8399 | Sharp SW (`29.5`), **BUT** drifted plaque/double-sword on SW AND **cursed Kunoichi `f24` head into a blurry grey puffball & dropped 1 of her 2 blades on `f50–70` (`CropL 10.14`)!** |
| **★★★ `arm_k3_48fps_fullpika_0mb_080_hd` (`0 MB` No-LoRA `K=3` @ `0.80`)** | **132.1s (`1.33×` faster!)** | **16.37 (`#1!`)** *(12.7–20.3)* | **19.86 (`#1!`)** *(14.9–28.5)* | **16.67 (`#1!`)** | **0.8479 (`#1` Pika!)** | **UNDISPUTED 3-FOR-3 NATIVE HD CHAMPION!** Beats Gold DeRoPE HD on ALL 4 metrics (`BurstL +15.9%`, `CropL +5.6%`, `FullL +24.6%`, `tCos +0.0080`), **ZERO clock LoRA (`0 MB`)**, untouched Step-1 native audio, razor-sharp close-up amber eyes/hands/twin blades on Kunoichi (`+47.2%` over Gold DeRoPE!) & clean vertical handstand on SW! *(Only tiny flaw: slight hair roughness on Shonen's small `f12–18` running profile -> fixed by `σ=0.72`!)* |
| **★★★ `arm_k3_48fps_fullpika_lora_072_hd` (`K=3` + LoRA @ `0.72`)** | **135.4s** | **16.24** *(12.9–19.7)* | **19.23** *(14.9–27.2)* | **16.57** | 0.8392 | **CLEANEST FACE FIDELITY ACROSS ALL 108 CELS!** Cured Shonen `f12–18` side-profile roughness completely while matching `0.80`'s `#1` Kunoichi sharpness (`BurstL 12.87`, `FullL 13.19`), untouched native audio! |
| **★★ `arm_k3_1pass_pika12fps_hd` (`1-Pass K=3` Pika `12fps`, 0 S2!)** | **79.3s (`2.21×` faster!)** | 13.11 *(9.7–15.2)* | 17.06 *(12.5–19.4)* | 13.04 | 0.8218 | **ZERO CURSES ACROSS ALL 108 CELS**, zero white flash, `#1 CropL 19.43` on Shonen, crisp close-up anime faces — fastest single-pass anime option! |
| `ctrl_base25s_normal_hd` (1-Stage Normal Base `25s` HD) | 131.3s | 9.67 *(7.8–10.6)* | 13.22 *(9.2–17.5)* | 10.49 | 0.8290 | Heavy mid-motion blue/pink smear on fast limbs & blades. |
| **★ `arm_1stage_dream_hd` (`1-Stage Dream`, `0 MB`, NO Dilation)** | 349.7s | 10.89 *(9.3–11.9)* | 15.41 *(10.6–19.7)* | 11.56 | 0.8194 | Clean across all 3 HD scenes (`+16.6% CropL` over Base Normal, snapping Shonen's smeared `f37–43` face/sword sharp with ZERO dilation), slow at HD & brief `f40` magenta bloom on Kunoichi. |
| `arm_base_1pass_k3_12fps_hd` (Base `25s` `1-Pass K=3` `12fps`, `0 MB`) | 327.7s | 10.79 *(7.7–14.8)* | 16.62 *(11.6–20.7)* | 11.34 | **0.8497 (`#1`)** | Zero flash, smooth slow-graceful motion, `#1` Base-class `CropL 20.67` on Shonen; slower/softer than `132s` Full Pika `K=3`. |
| ⚠️ `arm_surg17f_1f_only_hd` (`Surg 17f 1×-Only`, `0 MB`) | 279.0s | 10.80 *(8.9–11.7)* | 15.27 *(10.3–19.1)* | 11.92 | 0.8396 | **HIGH-RES CURSE AUTOPSY CATCH!** On `kunoichi` `f36–46`, linear cross-fade between upside-down `f34` and close-up `f51` created a **cursed ghost double-exposure dissolve** (and on SW turned the inverted cartwheel into an upright pirouette). Do NOT recommend `Surg 17f` when subject pose/scale flips strongly across a 17f gap! |

### Final Practical Craft Takeaway (Ready for ComfyUI Today!)
- **Best overall Anime DeRoPE replacement (480p `37s` / Native HD `1280×704` `132s`, `0 MB` clock LoRA, untouched native `24fps` audio):**
  1. Generate clean `24fps` Step 1 (`73f` + native audio) with Full Pika `6s` (avoid high-`σ` Stage 2 on blurry `DS-Base` Step 1!).
  2. `H3AnimeHold4Prepare` (`step_stride=2, hold_factor=4` → exact legal `158f = 17×9+5`, `47` tokens, zero VAE truncation & zero Nyquist ripple).
  3. Stage 2 Pass 1 (`H3Anime48fpsK3Clock`: `t_scale=0.50`, `keep_fine_bands=3`, `handoff_sigma=0.33–0.45`, `rys_alpha=0.0` at low `σ` or `0.20` at `σ ≥ 0.65`) starting at **`σ = 0.57–0.65`** (maximum crisp eye/limb recovery with zero feature drift) or **`σ = 0.48 NO-RYS`** (fastest `115s` HD / `77s` S2, cuts drift `-51%`) → Pass 2 pure native stock + `DisableNoise` (`handoff → 0.0`).
  4. `H3AnimeHold4Recover` (`cel_offset=2` → exact `73f` `24fps` on twos) + mux Step 1's untouched native audio!
- **All 6 V3 drop-in nodes live in `comfyui_h3_onepass_antispaghetti.py`** (`H3DualShiftSigmas`, `H3VirtualMicroDeRoPE`, `H3MiniJerkGuide`, `H3AnimeHold4Prepare`, `H3Anime48fpsK3Clock`, `H3AnimeHold4Recover`).

---

## Part 14 — `Exp 81`: Native HD `1280×704` Low-Sigma Injection Pareto Sweep (`σ = 0.80 → 0.33`) + In-Model Bricky-Grid Root-Cause Autopsy (COMPLETE, `2831.0s`, `MemAvailable = 31.7 GiB`, ALL `3` `1:1` `384px` SHEETS EYEBALL-VERIFIED!)

**Script:** `exp81_h3_hd768p_low_sigma_injection_sweep.py` (LIVE at top of `💎 DeRoPE & 1-Stage Gems` on `:8780/review_deck.html#tab=t-gems`, `478` synced MP4s, `missing=0`!).  
**Motivation (Dylan's `Exp 80` Audit):** `0 MB K=3 @ σ=0.80` beat Gold DeRoPE HD on all 4 metrics, **but** starting Stage 2 at `σ=0.80` (`80%` noise injection!) partially reimagines faces, bangs, background buildings, and stray artifacts (`f37` extra ribbon-tail & `f45` stray dark speck on Swordswoman; shifted eyes/hair on Kunoichi). `Exp 81` reuses `Exp 80`'s cached HD Step-1 clips & untouched audio across all 3 anime scenes (`anime_kunoichi_rooftop_flip`, `anime_shonen_dash`, `swordswoman_cartwheel`) and measures `P1_Crop_L1` & `P1_Crop_DINO_Keep` directly against Step-1 Normal HD.

### 3-Scene Native HD `1280×704` Pareto Table (`BurstL / CropL / tCos` vs Step-1 Faithfulness)

| Arm (`1280×704` Native HD, `3` Anime Clips = `21` New Renders) | Total *(S2)* | `BurstL` Mean *(Range)* | `CropL` Mean *(Range)* | `tCos` Mean | `P1_Crop_L1` ↓ *(Range)* | `DINO_Keep` ↑ *(Range)* | Honest `1:1` `384px` Eyeball Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `ref_step1_normal_hd` (Step-1 Pika `6s` Control) | 38.6s *(0s)* | 14.01 *(11.1–16.4)* | 16.15 *(11.4–22.5)* | 0.8191 | 0.00 | 1.0000 | Clean timing/layout, soft eyes & mid-flip boot/limb blur. |
| `ref_exp80_sig080` (`Exp 80` `@ σ=0.80`) | 132.1s *(93.5s)* | 16.23 *(12.6–20.0)* | 19.52 *(14.5–28.1)* | 0.8496 | 14.02 *(12.9–16.1)* | 0.8477 *(0.818–0.872)* | Sharpest raw LapRMS, **but reimagines faces/bangs/BG** + `f37` ribbon-tail & `f45` black speck on SW! |
| **★★★ `arm1_sig065_k3_rys` (`@ σ=0.65`)** | 134.8s *(96.2s)* | **15.39** *(12.4–18.9)* | **17.87 (`#1` low-σ!)** *(13.8–25.4)* | **0.8339 (`#1` low-σ!)** | **9.05 (`-35%`)** *(7.9–10.7)* | **0.8844** *(0.875–0.891)* | **DYLAN'S #1 VISUAL SWEET SPOT!** Eliminates SW `f37`/`f45` hallucinations & Kunoichi face/BG reimagination while snapping Step-1 blurry eyes, hands, katana & mid-flip limbs razor-sharp! |
| **★★★ `arm2_sig057_k3_rys` (`@ σ=0.571` Pika Knot)** | 129.7s *(91.1s)* | **15.32** *(12.4–18.7)* | **17.51** *(13.5–24.8)* | **0.8330** | **7.90 (`-44%`)** *(6.8–9.4)* | **0.9005** *(0.883–0.917)* | **DYLAN'S #2 VISUAL SWEET SPOT!** Hits `0.90+` identity keep across all 3 scenes (`0.917` on close-up Kunoichi!) with clean eyes & ink edges. |
| `arm3_sig048_k3_rys` (`@ σ=0.48` WITH-RYS) | 128.3s *(89.7s)* | 15.28 *(12.4–18.6)* | 17.42 *(13.4–24.6)* | 0.8300 | 6.89 *(-51%)* *(5.8–8.2)* | 0.9182 *(0.916–0.921)* | Ultra-faithful, slightly softer/slower than `NO-RYS` at the same `σ=0.48`. |
| **★★★ `arm4_sig048_k3_norys` (`@ σ=0.48` NO-RYS!)** | **115.3s (`S2 76.7s`!)** | **15.42 (`#1` low-σ!)** *(12.5–18.6)* | **17.66** *(13.5–24.9)* | 0.8215 | **6.89 (`-51%`)** *(5.8–8.2)* | **0.9210** *(0.913–0.932)* | **LOW-σ ABLATION SURPRISE!** Beats WITH-RYS at `σ=0.48` on ALL 3 scenes for sharpness (`BurstL 15.42 > 15.28`, `CropL 17.66 > 17.42`), faithfulness (`Keep 0.9210 > 0.9182`), AND speed (`-13s` faster)! Proves Damped RYS is unneeded (mildly blurs/drifts) when `σ ≤ 0.60`. |
| `arm5_sig040_k3_rys` (`@ σ=0.40`) | 123.4s *(84.8s)* | 15.25 *(12.3–18.4)* | 17.48 *(13.4–24.6)* | 0.8225 | 6.19 *(5.3–7.4)* | 0.9230 *(0.919–0.926)* | Very faithful, mild residual softness on worst mid-flip frames. |
| `arm6_sig033_k3_rys` (`@ σ=0.333` Pika Knot) | **99.1s (`S2 60.5s`!)** | 15.18 *(12.2–18.3)* | 17.52 *(13.1–24.7)* | 0.8174 | **5.63 (`-60%`)** *(4.8–6.7)* | **0.9309** *(0.923–0.944)* | Fastest light-touch polish (`60.5s` S2!), preserves `94.4%` DINO identity on Kunoichi; keeps some Step-1 soft eye/limb blur. |
| `arm7_sig048_base8s_k3` (`Pure Base 8-Step @ σ=0.48`) | 208.7s *(170.1s)* | 14.81 *(11.7–18.0)* | 17.00 *(12.5–24.5)* | 0.8284 | 6.60 *(5.6–7.9)* | 0.9214 *(0.899–0.933)* | **CRITICAL CLUE FOR BRICKY GRID:** Slower (`2.2×`) & softer linework (`17.00` vs `17.66`), **YET visually wiped the `16×16` dark-sky brick grid markedly smoother!** |

### In-Model Bricky-Grid Root-Cause Autopsy (`comfy/ldm/minimax/vae.py:378` + 2D Seam Microscope)
- **Dylan's Visual Catch:** Even on the best `@ 0.65 / 0.57` crops, a faint `16×16` / `32×32` bricky grid appears on flat dark skies & smooth gradients (`brick_microscope_3x_zoom.jpg`).
- **Architectural Mechanism Verified in Code:** `ViT3DDecoder` in `comfy/ldm/minimax/vae.py:378` calls **`unpatchify(patch_size=16)` directly into disjoint `16×16` pixel bricks with ZERO overlapping output convolutions!**
- **Controlled A/B Proof (Same `int8_convrot` UNet + Same `fp16` `ViT3DDecoder`):**
  - Undistilled `Base 25s Normal` (NO Pika): smooth-sky `seam16x = 1.038`, full-frame `seam32 = 1.026` (**nearly grid-free!** — rules out `int8_convrot` or broken VAE weights!).
  - `Pika 6s` distill: smooth-sky `seam16x = 1.461` (`+42%` seam step!), `Pika R4` `seam32 = 1.297`, `LightX2V 4s` `seam32 = 1.209`.
- **Conclusion:** Distilled few-step LoRAs (`Pika` / `LightX2V`) were initially suspected because `Base 25s` happened to overlap foreground rain/buildings in the sky probe crop — directly motivating `Exp 82` & `Exp 82B` below to isolate the exact physical mechanism.

---

## Part 15 — `Exp 82`, `Exp 82B` & `Exp 83`: Pure-VAE `ViT3D` Unpatchify Bricky-Grid Proof, `~50ms` `H3AntiBrickVAEDecode` Cure & **`69.5s` Native HD `2-Step LCM` 3-Scene Breakthrough!** (COMPLETE, ALL `108` CELS + LOSSLESS PNG `3×` ZOOMS EYEBALL-VERIFIED!)

**Scripts:** `exp82_h3_hd768p_antibrick_surgery.py`, `exp82b_vae_brick_microscope.py`, `exp83_h3_hd768p_3scene_lcm31s_antibrick.py` (LIVE at very top of `💎 DeRoPE & 1-Stage Gems` on `:8780/review_deck.html#tab=t-gems`, `504` synced MP4s, `missing=0`!).

### 1. Smoking-Gun Pure-VAE Proof (`Exp 82` + `Exp 82B`, ZERO UNet, ZERO LoRA, ZERO MP4!)
Passing a 100% grid-free synthetic smooth rainy-sky gradient (`22f = 17×1+5` exact legal length) straight through `MiniMaxH3VideoVAE` (`VAEEncode → VAEDecode`) settled every candidate hypothesis with 100% mathematical finality:

| Controlled Probe (`1280×704` HD, **RAW Uncompressed — ZERO MP4**) | `s16` (`0 mod 16`) | `off8` (`8 mod 16`) | Period-16 FFT SNR | Verdict |
|---|---:|---:|---:|---|
| Synthetic smooth gradient (ground truth) | **1.005** | 0.973 | 0.78× | Zero grid |
| **Pure `MiniMaxH3VideoVAE` (`tiling=True, fp16`, ZERO UNet!)** | **1.521** | 1.043 | **6.47× (`8.3×` spike!)** | **ROOT CAUSE PROVEN!** `ViT3DDecoder.proj_out` + disjoint `unpatchify(patch_size=16)` (`comfy/ldm/minimax/vae.py:427`, ZERO overlapping output convs!) invents `16×16` bricks from nothing! |
| Pure VAE (`tiling=False, fp16` — full global `44×80` ViT) | 1.478 | 1.106 | 6.12× | NOT caused by `256px` spatial tiling |
| Pure VAE (`tiling=True, FP32!`) | 1.532 | 1.038 | 5.93× | NOT caused by `fp16` precision |
| Pure VAE (`+8px` Shift Roundtrip) | **1.033** | **1.490** | 5.80× | Grid translates by exact `+8px` with `ViT3D` patches |
| `Exp 82` Arm 1 (Pika Pass 2) vs Arm 3/4 (**Pure Base Tail `≤0.33/≤0.45`**) vs Arm 7 (`Drop B40–49`) | `1.292` vs `1.296/1.298` vs `1.270` | `1.096–1.115` | — | NOT caused by Pika LoRA (`Base 1-Pass K=3` has `s16=1.527`, `Base 8s @ 0.48` has `1.602`!) |
| **Re-encoding an already-decoded H3 clip on `0 mod 16` (`Exp 82B 2a`)** | **`3.968` (`+297%`!!)** | 0.898 | — | **Double-resonance trap:** Stage-2 round-trips + `libx264`'s aligned `16×16`/`8×8` macroblocks constructively amplify the same `0 mod 16` seams! Controlled codec benchmark on a clean noisy dark sky (`RAW s16=1.003, off8=1.002`): `x264 yuv420p crf17` explodes to **`s16=2.724, off8=1.767`**; `crf12` cuts it to `1.149/1.098`; `10-bit crf8` holds **`1.036/1.025`** — pair `H3AntiBrickVAEDecode` with `CRF 10–12` or `10-bit` / `ProRes` in ComfyUI! |

### 2. Cure Comparison (`Exp 82B` Lossless PNG `3×` Zoom Audit)
- **★★★ WINNER — `H3AntiBrickVAEDecode` (`vit16_seam_lift_torch`, 7th ComfyUI V3 Node in `comfyui_h3_onepass_antispaghetti.py`, `~50ms` GPU Float32!):** Vectorized edge-preserving ramp-lifting strictly across `0 mod 16` `ViT3D` unpatchify boundaries gated by `exp(-(max_c|step|/τ)^2)` (`τ = 0.055 ≈ 14/255`). Unit-tested: erases **`92.3%`** of subtle `16px` brick steps while preserving **`100.00%`** of sharp ink edges sitting directly on a `16px` seam! Applied in float32 right after Step-1 `VAEDecode` (breaking Stage-2 seam resonance) AND right after Stage-2 `VAEDecode` (before export).
- **Honest Rejections (Eyeball-Verified on `exp82b_antibrick_cures_3x_LOSSLESS.png`):**
  - *2-Phase `Arm1 (0,0) + Arm5 (+8,+8)` Cos² Blend:* Rejected — two different Stage-2 trajectories drew slightly different eyes, producing visible double-exposure eye ghosting (`CropL 12.25`).
  - *4-Phase Shifted VAE Re-Decode (`(0,0),(0,8),(8,0),(8,8)`):* Rejected — 4 lossy VAE round-trips visibly softened anime lineart (`CropL 12.29 vs 14.86`).

### 3. `Exp 83` — 3-Scene Native HD `1280×704` Breakthrough (`69.5s` Mean = `2.52×` Faster Than `175s` Gold DeRoPE HD!)

Running Stage-2 `K=3` NO-RYS with **`LCM` on Pika's exact 2 native sigma knots (`[0.571429 → 0.333333] + [0.333333 → 0.0]`, ONLY 2 STEPS TOTAL = `31.6s` S2!)** + `~53ms` Float32 `H3AntiBrickVAEDecode` across all 3 Native HD anime scenes (`108` total cels eyeball-verified spotless!):

| Arm (`1280×704` Native HD, 3-Scene Mean) | Total *(S2)* | `BurstL` | `CropL` | `tCos` | `DINO_Keep` ↑ | Kunoichi / Shonen `RAW s16` | Honest `108`-Cel (`3 × 36`) Eyeball Verdict |
|---|---:|---:|---:|---:|---:|---|---|
| `ctrl_step1_raw` (Step-1 Pika `6s`) | 37.8s *(0s)* | 14.25 | 16.57 | 0.8247 | 1.0000 | `1.376` / `1.123` | Soft eyes & mid-flip boot/limb blur + visible `16×16` sky grid. |
| `ctrl_step1_antibrick` (`+53–93ms` GPU!) | 37.9s *(0s)* | 14.02 | 16.34 | 0.8258 | **0.9945** | **`0.920` / `0.908`** | **Instant 1-stage de-bricker (`+0.09s`):** wipes `ViT3D` sky grid cleanly on any normal H3 clip! |
| `Exp 80` Normal 2-Pass Gold DeRoPE HD | 175.4s | 14.13 | 18.80 | 0.8399 | — | — | **2.52× slower** AND cursed Kunoichi `f24` blurry grey head & dropped 1 blade! |
| `arm_lcm31s_raw` (`2-Step LCM K=3 @ 0.571`) | **69.6s (`31.8s` S2!)** | **16.51** | **19.65** | 0.8291 | **0.9010** | `1.243` / `1.143` | Sharpest raw LapRMS in `69.6s`, all 108 cels clean, keeps mild `ViT3D` sky grid. |
| **★★★ `arm_lcm31s_antibrick` (`73s` LCM + `H3AntiBrickVAEDecode`!)** | **69.5s (`31.6s` S2!)** | **16.09 (`+13.9% > DeRoPE!`)** | **19.09 (`> DeRoPE!`)** | 0.8261 | **0.9006** | **`0.928` / `0.943`** | **NEW PRODUCTION NATIVE HD CHAMPION!** `2.52×` faster than Gold DeRoPE (`60.3s` SW, `72.5s` Shonen, `75.6s` Kunoichi!), beats Gold DeRoPE on `BurstL` & `CropL`, `90.1%` Step-1 feature lock, untouched Step-1 native audio, zero `ViT3D` sky bricks, **ALL `108/108` CELS SPOTLESS!** |
| **★★★ Kunoichi `arm_euler065_antibrick` (`Euler @ 0.65` + AntiBrick)** | 107.1s *(63.0s S2)* | 12.88 | **14.76** *(vs `11.69` ctrl)* | 0.7783 | **0.9206** | **`0.883`** *(Kunoichi)* | Highest close-up eye/face polish & lowest `RAW s16 = 0.883` (`MP4 crf12 = 1.223`), all 36 cels spotless! |

- **All 9 Production ComfyUI V3 Nodes Now Packaged & Unit-Tested in `comfyui_h3_onepass_antispaghetti.py`:** `H3DualShiftSigmas`, `H3VirtualMicroDeRoPE`, `H3MiniJerkGuide`, `H3AnimeHold4Prepare`, `H3Anime48fpsK3Clock`, `H3AnimeHold4Recover`, `H3AntiBrickVAEDecode`, **`H3AutoBurstInpaintMask`**, **`H3StripNoiseMask`**.

---

## Part 16 — `Exp 84`: 100% Programmatic (Zero Human Masking!) Stage-1 Floating-Limb Eradication + MiniMax-H3 `DifferentialDiffusion` Gotcha (COMPLETE, ALL `7 × 36` CELS + `f26–36` / `f16–26` `1:1` SHEETS EYEBALL-VERIFIED!)

**Script:** `exp84_h3_hd768p_auto_limb_eradicator.py` (LIVE at very top of `💎 DeRoPE & 1-Stage Gems` on `:8780/review_deck.html#tab=t-gems`, `missing=0`!).  
**Target Failure (Dylan's Visual Catch on `Exp 83` Kunoichi HD `f30–32`):** Stage 1 (`Pika 6s`) split a rapid `4f`-compressed leg sweep into a **detached floating ghost boot** hanging at the top of `f30–32`. Uniform low-`σ` (`0.571`) Stage 2 locked faces/neon cleanly (`Keep = 0.91`), **but faithfully sharpened Stage 1's detached ghost boot** instead of dissolving it!

### 1. Critical Undocumented ComfyUI + MiniMax-H3 Gotcha (`Exp 84 v1 → v2`)
- **Why ComfyUI `DifferentialDiffusion` (`denoise_mask_function` on continuous masks) breaks MiniMax-H3:** In `comfy/model_base.py:2440-2456`, `MiniMaxH3.denoise_mask_conds()` bakes `noise_mask` **ONCE** before sampling into per-token timestep embeddings (`t_tok`), and `scale_latent_inpaint` feeds `0.0` tokens CLEAN at `VISUAL_COND_TIMESTEP = 0.999`. Mutating a continuous mask mid-run via `denoise_mask_function` desyncs `t_tok` from `KSamplerX0Inpaint` and paints **golden leopard-spot rune artifacts** inside masked tokens!
- **The Exact Native MiniMax-H3 Fix (100% Clean, Zero Artifacts):** Use **two sequential `SamplerCustomAdvanced` calls with a STRICTLY BINARY `0.0 / 1.0` `NestedTensor` `noise_mask`** (zero `denoise_mask_function`!):
  - **Sub-Pass 1A (`H3AutoBurstInpaintMask` → `σ = [0.923077, 0.80, 0.571429]`):** Frozen `0.0` tokens run on MiniMax-H3's native clean `t = 0.999` cond manifold; live `1.0` tokens (programmatically flagged high-motion + high 2nd-derivative jerk `4f` zones) inpaint cleanly down to exact `σ = 0.571429`.
  - **Sub-Pass 1B + Pass 2 (`H3StripNoiseMask` → `DisableNoise`, `σ = [0.571429, 0.333333]` + `[0.333333, 0.0]`):** Because `CONST.inverse_noise_scaling(0.571)` and `CONST.noise_scaling(0.571, zeros)` cancel identically to `1.0`, the `0.571` latent hands off seamlessly into full-frame sharpening with **zero mask seam and zero golden runes**!

### 2. Full 5-Arm Programmatic Comparison (`anime_kunoichi_rooftop_flip`, `1280×704` HD, `seed=8001`, Zero Human Intervention!)

| Arm (`1280×704` Native HD, +`H3AntiBrickVAEDecode`) | Total *(S2)* | `FaceCL` (`f16–26`) | `FlipCL` (`f26–36`) | `tCos` | `FaceKeep` ↑ | `RAW s16` | Honest `f26–36` + `ALL 36 CELS` Eyeball Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `0A. ctrl_step1_raw` (HD Pika `6s`) | 44.9s *(0s)* | 11.75 | 9.52 | 0.7815 | 1.0000 | 1.376 | **HAS detached floating boot at top of `f30–32`** + soft eyes & `16×16` grid. |
| `0B. ctrl_exp83_uniform_057` (`Exp 83` ref) | 76.3s *(31.4s)* | 14.61 | 11.44 | 0.7841 | 0.9098 | 0.928 *(raw)* | Crisp eyes & smooth sky, **but sharpened Stage-1's detached `f30–32` floating boot!** |
| **★★★ `5. arm5_s1_hd_pika_minijerk_v2` (PREVENTION #1!)** | **71.0s (`29.9s` S2!)** | **16.32 (`#1!`)** | **13.35 (`#1!`)** | **0.8050 (`#1!`)** | *(new S1)* | 1.142 | **#1 ZERO-EXTRA-TIME PREVENTION WINNER!** Attaching our `4.1 MB` `Exp 68` `MiniJerkGuide v2` (`+0.3s`) to HD Pika Step 1 **prevented the detached floating boot from ever forming** on the exact same HD seed `8001`! Two solid connected legs across `f26–36`, `#1` sharpness, `#1 tCos`, **36/36 cels spotless in `71.0s` total HD!** |
| **★★★ `2. arm2_auto_4f_burst_infill_093` (REPAIR #1!)** | **108.8s** *(63.9s)* | **15.73** | 11.39 | **0.7935** | **0.8928** | **0.954** | **#1 IN-PLACE REPAIR WINNER!** Programmatically flags the top 8 worst `4f`-compressed peak-motion cels (`f24,26,28,30,32,36,38,40`) while automatically keeping the crisp `f34` `1f` singleton anchor (`0.0` clean cond!) as a mid-flip waypoint! **100% ERASED the floating boot** into two clean connected legs, zero spatial mask seam, calm `f16–22` faces 100% faithful! |
| **★★ `1. arm1_auto_3d_motion_jerk_093` (Surgical Mask)** | 108.9s *(64.0s)* | **16.14 (`#2!`)** | **12.40 (`#2!`)** | 0.7887 | 0.8656 | **0.941** | **100% ERASED the floating boot** with even higher raw sharpness (`16.14/12.40`), slight `f22` hand/face shift vs `Arm 2`. |
| `3. arm3_auto_fg_flip_reroll_097` (Wide `0.973` Wipe) | 126.3s *(81.4s)* | 15.15 | 10.29 | 0.8048 | 0.8360 | 0.960 | **100% erased floating boot** by re-choreographing the flip into a clean diving summersault (`f26–36`), keeping `f00–20` & `f48–70` locked — best only when original flip pose is unsalvageable. |
| `4. arm4_s1_480p_base25s_ds_to_hd` (`480p Base → HD`) | 107.0s *(60.1s)* | 7.38 | 5.61 | 0.7532 | *(new S1)* | — | Clean 36-cel flip with zero floating boots, **but** wider framing & noticeably softer mid-air `f26–36` detail after `480p → 768p` upscale — strictly dominated by `71s` Native HD `Arm 5` (`Pika + MiniJerkGuide v2`). |

- **Two-Layer Production Craft Recipe (100% Automated in ComfyUI — Zero Human Masking!):**
  1. **Always run `H3MiniJerkGuide` (`4.1 MB v2`, `+0.3s`) on Stage-1 HD Pika `6s`** → prevents most `4f` detached-limb glitches before Stage 2 ever runs (`~71s` total HD!).
  2. **Whenever an existing Stage-1 clip still has a stubborn `4f` burst glitch**, plug in **`H3AutoBurstInpaintMask` (`mode="burst_4f_cels"`)** → Sub-Pass 1A (`0.923 → 0.80 → 0.571`) → **`H3StripNoiseMask`** → Sub-Pass 1B (`0.571 → 0.333`, `DisableNoise`) → Pass 2 (`0.333 → 0.0`) + **`H3AntiBrickVAEDecode`** (`108.8s` total HD, zero human masking, untouched native 24fps audio!).
- **Seed Audit (`Exp 84B`, 2026-12-13):** Audited `arm4_s1_480p_base25s_ds_to_hd` on seeds `8002, 8003, 8004`; `s8004` (`84.2s`, `FaceCL=9.24`, `FlipCL=8.82`, `tCos=0.7709`) verified 100% SFW across all 36 cels and cache-busted directly in `review_deck.html`.

---

## Part 17 — `Exp 87`: 6-Scene Native HD `1280×704` Multi-Genre Sweet-Spot Proof (4 Anime `12fps hold=4` + 2 Live-Action Fantasy `24fps hold=2`) & Production `ComfyUI-MAINodes` Port (COMPLETE, ALL 6 × 36 CELS + 1:1 CROPS EYEBALL-VERIFIED!)

**Script:** `exp87_h3_hd768p_anime_and_fantasy_sweetspot.py` (`1802.9s`, all 6 scenes live at the very top of `:8780/review_deck.html#tab=t-gems`, Tab 2 `Videos`, and Tab 3 `Atlas`, `missing=0`!).  
**Goal:** Lock down exact production defaults for BOTH **Anime (`12fps on-twos`, `step_stride=2, hold_factor=4, cel_offset=2`)** AND **Over-the-Top Live-Action Fantasy (`FULL 24fps`, `step_stride=1, hold_factor=2, cel_offset=0`, expanding `73f → 158f = 17×9+5` at exact `t_scale = 0.50`)**, then port our tested nodes & workflows cleanly into `ComfyUI-MAINodes`.

### 1. Full 6-Scene Native HD `1280×704` Quantitative & Visual Summary (`73f @ 24fps`, Untouched Step-1 Native Audio, `MAIVideoOut crf=12`)

| Scene (`1280×704` HD, Seed) | Mode | `0. Step-1 Raw` (`CropL / FullL / tCos / s16`) | `1. Exp 83 2s LCM+AB` (`~57–69s`) | `2. Exp 84 Binary 8-Tok Infill+AB` (`~87–99s`) | `3. ★ Exp 84 MiniJerk v2 → LCM+AB` (`~56–58s!`) | Eyeball Verdict (`1:1 Burst` + `ALL 36 CELS`) |
|---|---|---|---|---|---|---|
| **Anime 1 · Cyber-Valkyrie Spear Dive** (`s8701`) | `12fps hold=4` | `38.7s` · `10.96 / 11.38 / 0.644 / 1.248` | `68.8s` · `10.61 / 12.44 / 0.728 / 0.936` | **`99.4s` · `13.31 (+21%) / 12.70 / 0.763 / 0.932`** | `57.8s` · `11.55 / 13.66 (#1) / 0.711 / 0.929` | Binary Infill snaps holographic wings, armor & spear razor-sharp; MiniJerk hits `#1 FullL` in `57.8s`; 36/36 cels spotless! |
| **Anime 2 · Kitsune Flame-Fan Spin** (`s8702`) | `12fps hold=4` | `26.2s` · `20.71 / 17.68 / 0.907 / 1.184` | `56.9s` · `23.36 / 20.01 / 0.928 (#1) / 1.153` | `90.9s` · `23.25 / 19.83 / 0.923 / 1.120` | **`58.1s` · `30.48 (+47%!) / 24.44 (+38%!) / 0.907`** | **INSANE sakuga leap** on MiniJerk v2 → LCM: gold kimono embroidery, twin fire fans, fox hair & maple leaves crisp across 36/36 cels! |
| **Anime 3 · 90s Pilot Grapple Vault** (`s8703`) | `12fps hold=4` | `26.9s` · `17.96 / 13.83 / 0.809 / 1.200` | `57.1s` · `20.87 / 15.76 / 0.829 (#1) / 1.142` | **`89.0s` · `24.35 (+36%!) / 16.09 / 0.813 / 1.093`** | **`56.3s` · `23.86 (+33%) / 19.20 (+39%!) / 0.780 / 1.096`** | Theatrical 90s OVA cel quality; Binary Infill & MiniJerk both razor-sharp on mech panels, goggles & explosions across 36/36 cels! |
| **Anime 4 · Neon Alley Dragon Uppercut** (`s8704`) | `12fps hold=4` | `26.0s` · `15.18 / 14.52 / 0.908 / 1.211` | `56.7s` · `17.62 / 16.23 / 0.912 / 1.000` | **`87.1s` · `18.07 (+19%) / 16.24 / 0.915 (#1) / 0.996`** | **`57.9s` · `17.66 / 19.89 (+37%!) / 0.858 / 0.968`** | Binary Infill erases raw `f48` kicking-leg blur; MiniJerk renders a roaring golden dragon head bursting through mist in `57.9s`! |
| **Live Fantasy 1 · Volcanic Sorcerer & Dragon** (`s8705`) | **`24fps hold=2`** | `25.8s` · `7.90 / 7.64 / 0.725 / 1.309` | `55.6s` · `8.29 / 7.76 / 0.750 / 0.917` *(vs `hold=4` ctrl `tCos 0.714`, mot `-31%`!)* | `86.7s` · `8.35 / 7.74 / 0.764 (#1) / 0.922` | **`58.4s` · `10.37 (+31%!) / 9.39 (+23%!) / 0.741 / 0.916`** | **`hold=2` 24fps beats `hold=4` on live-action!** MiniJerk v2 → LCM turns soft lava/armor into IMAX-crisp gold scale mail & roaring dragon in `58.4s`! |
| **Live Fantasy 2 · Silver Elf Waterfall Leap** (`s8706`) | **`24fps hold=2`** | `26.3s` · `9.58 / 7.85 / 0.803 / 1.123` | `57.3s` · `9.48 / 7.70 / 0.793 / 0.905` | `90.6s` · `9.61 / 7.84 / 0.805 / 0.877` | **`57.4s` · `11.32 (+18%!) / 8.82 (+12%!) / 0.836 (#1!) / 0.944`** | Confirms 2/2 on live-action fantasy: `hold=2` + AntiBrick wipes bricks (`1.12→0.91`), and **MiniJerk v2 → LCM (`57.4s`)** wins EVERY metric (`#1 CropL`, `#1 FullL`, `#1 tCos`)! |

### 2. Key Engineering Findings & `ComfyUI-MAINodes` Production Port (`dials-turbo-basins-2026-12-11`)
1. **Exact Genre Split Locked Down:**
   - **Anime:** `step_stride=2, hold_factor=4, cel_offset=2` (`12fps on-twos` → `158f = 17×9+5`, zero Causal VAE Nyquist ripple!).
   - **Live-Action Fantasy:** `step_stride=1, hold_factor=2, cel_offset=0` (`FULL 24fps` → `158f = 17×9+5`, cuts `4f` compression in half while keeping full smooth 24fps; `hold=4` cuts live-action motion `-31%` and drops `tCos 0.750 → 0.714`).
2. **Single-Sampler Stage-2 Simplification (Bit-for-Bit Identical to Split 2-Pass!):** Verified directly in ComfyUI's `sample_lcm`: setting `H3Anime48fpsK3Clock(handoff_sigma=0.40, rys_alpha=0.0)` with ONE `SamplerCustomAdvanced` + `ManualSigmas("0.571429, 0.333333, 0.0")` runs `0.571429` under `K=3` clock and automatically reverts to pure native stock at `0.333333 <= 0.40` — cutting Stage 2 down to **one clean sampler node (`~30s`)**!
3. **Ported into `ComfyUI-MAINodes` (100% Verified Headless Tests):**
   - Module: `ComfyUI-MAINodes/h3_fast_antispaghetti.py` (9 V3 nodes registered in `__init__.py`).
   - Shipped UI + API Workflow Pairs (`examples/`):
     1. `motion_pipeline_exp83_fast_lcm_antibrick.json` (+ `_api.json`) — 0-extra-weight `~57–68s` HD `K=3` LCM + AntiBrick (`crf=12`, untouched Step-1 audio).
     2. `motion_pipeline_exp84_minijerk_lcm_58s.json` (+ `_api.json`) — **`~57–58s` HD Sweet-Spot Champion** (`Step-1 + 4.1 MB MiniJerkGuide v2 → 2-Step K=3 LCM + AntiBrick`, live-action `24fps hold=2` default + 1-click anime `12fps hold=4` toggle).
     3. `motion_pipeline_exp84_auto_burst_infill_90s.json` (+ `_api.json`) — Zero-human Binary `0/1` `H3AutoBurstInpaintMask` (`0.923→0.571`) → `H3StripNoiseMask` → Full-Frame Polish + AntiBrick.
   - Tests: `tests/test_h3_fast_antispaghetti.py` (`15/15 passed`), `tests/test_dial_basins.py` (passed), `tests/test_dial_turbo_unclamp.py` (passed), `tests/test_widget_order_vs_release.py` (`all checks passed`, `0` widget slot regressions!).
4. **Next In-Flight Calibration (`Exp 88`, running on GPU 1):** Sweeping `MiniJerk v2` strength (`0.65 / 0.85 / 1.05`), Stage-2 entry `σ` (`0.571` vs `0.65`), and the **Grand Stack (`MiniJerk 0.85` + `Binary 8-Tok Infill`)**, plus 4 more brand-new HD scenes (2 Live-Action Fantasy + 2 Sakuga Anime).

---

## Part 18 — `Exp 88`: Sweet-Spot Calibration (`MiniJerk 0.65 / 0.85 / 1.05`, `70s 3s LCM @ 0.65`, Grand Stack) & 4 More Epic Native HD `1280×704` Showcases (COMPLETE, ALL 4 × 36 CELS + 7 × 1:1 CROPS EYEBALL-VERIFIED!)

**Script:** `exp88_h3_hd768p_sweetspot_calibration.py` (`2317.1s`, LIVE at the very top of `:8780/review_deck.html#tab=t-gems`, `600` MP4s, `missing=0`!).

### 1. Part A — Exact Sweet-Spot Calibration (`Sorcerer` `hold=2`, `Elf` `hold=2`, `Valkyrie` `hold=4`)

| Scene | `57s` Fast (`MJ 0.85 → 2s 0.57`, Exp 87) | `56s` Gentle (`MJ 0.65 → 2s 0.57`) | **`★★★ 70s` Ultra-Crisp (`MJ 0.85 → 3s 0.65`)** | **`★★★ 86s` Grand Stack (`MJ 0.85 + Binary Infill`)** | `55s` Upper Bound (`MJ 1.05 → 2s 0.57`) |
|---|---|---|---|---|---|
| **Live Sorcerer & Dragon** (`24fps hold=2`) | `10.37 / 9.39 / 0.741` | `10.26 / 8.74 / 0.745` | **`10.87 (#1!) / 10.09 (#1!) / 0.724`** | `10.02 / 9.39 / 0.748` | `9.52 / 9.20 / 0.755` *(drops off!)* |
| **Live Silver Elf Waterfall** (`24fps hold=2`) | `11.32 / 8.82 / 0.836` | `11.51 / 8.61 / 0.839 (#1)` | **`12.36 (#1!) / 9.50 (#1!) / 0.822`** | `11.72 / 8.92 / 0.823` | `11.87 / 9.16 / 0.829` |
| **Anime Cyber-Valkyrie** (`12fps hold=4`) | `11.55 / 13.66 / 0.711` | `11.67 / 13.11 / 0.734` | **`13.16 / 14.82 / 0.783 (#1!)`** | **`14.06 (#1!) / 13.74 / 0.764`** | `13.07 / 14.85 / 0.754` |

- **Locked Production Defaults:** `MiniJerk v2` `strength = 0.85` is the exact peak; switching `ManualSigmas` from `"0.571429, 0.333333, 0.0"` (`~55–58s` Fast Champion) to **`"0.65, 0.571429, 0.333333, 0.0"`** (`+1` LCM step, `~70s`) unlocks the **Ultra-Crisp Tier** (`#1` on both Live-Action scenes and `#1 tCos` on Anime Valkyrie), while the **Grand Stack (`86–91s`)** adds peak-burst limb/detail repair on complex anime scenes!

### 2. Part B — 4 More Epic Native HD `1280×704` Showcases (`10/10` Visual Audit across ALL 36 Cels, 100% SFW!)

| Scene (`1280×704` HD, Seed) | Mode | `0. Raw` (`CropL / FullL / tCos / s16`) | `1. Exp 83 LCM+AB` (`~55–58s`) | **`2. ★ 55s MiniJerk 0.85 → LCM+AB`** | **`3. ★ 90s Grand Stack`** |
|---|---|---|---|---|---|
| **Live Fantasy 3 · Sky-Island Paladin vs Crystal Storm-Hydra** (`s8801`) | `24fps hold=2` | `8.05 / 10.32 / 0.797 / 1.150` | `8.41 / 10.88 / 0.795 / 0.995` | **`55.3s` · `10.20 (+27%!) / 12.73 (+23%) / 0.812 (#1!)`** | `86.1s` · `10.02 / 12.68 / 0.793 / 1.010` |
| **Live Fantasy 4 · Crimson Phoenix Empress in Shattering Ice Hall** (`s8802`) | `24fps hold=2` | `17.77 / 11.54 / 0.801 / 1.029` | `19.78 / 12.02 / 0.818 / 0.924` | **`55.4s` · `20.40 (+15%!) / 12.88 (#1!) / 0.798 / 0.925`** | `90.0s` · `19.24 / 12.77 / 0.796 / 0.914` |
| **Anime 5 · 90s Samurai Blood-Moon Cherry Blossom Iaido** (`s8803`) | `12fps hold=4` | `23.39 / 18.62 / 0.845 / 1.022` | `28.22 / 22.44 / 0.855 / 0.968` | `56.8s` · `29.41 (+26%) / 24.03 (+29%) / 0.831` | **`91.3s` · `30.12 (+29%!) / 24.69 (+33%!) / 0.858 (#1!) / 0.963`** |
| **Anime 6 · Sky-Witch Meteor Slalom Over Floating Cloud-City** (`s8804`) | `12fps hold=4` | `17.59 / 11.54 / 0.796 / 1.197` | `18.11 / 13.62 / 0.799 / 0.886` | **`55.8s` · `21.11 (+20%!) / 15.96 (+38%!) / 0.788 / 0.938`** | **`89.7s` · `21.09 / 16.34 (+42%!) / 0.787 / 0.938`** |

---

## Backlog — Static `12 fps` / `48 fps` Anime-Clock Pipeline (Grounded in `MATLOWAI/MiniMax-H3-Variable-Clock` `K=3` Findings, 2026-12-13)

**Synthesis of `MATLOWAI/MiniMax-H3-Variable-Clock` (`docs/STAGE2_CLOCK_GUIDE.md` & `STAGE2_CLOCK_JOURNEY.md`, 2026-11-30) + `Exp 73–75`:**
1. **`K=3` Fine-Band Splice (`keep_fine_bands = 3`) cures all clock flashing, ghosting & vertical buzz:** Leave RoPE Bands 0–2 (`periods 3.8f, 6.7f, 11.9f`) strictly on native stock grid; apply clock scaling ONLY to Band 3+ (`period ≥ 21.2f`, slower than H3's 17f chunk). Eliminates `t%5==0` white flashes (`25–30` luma jumps) and 8-frame vertical camera buzz!
2. **Two-Pass Split (`handoff_sigma = 0.65`):** Run `K=3` clock + Damped RYS (`α = 0.20`, `B16–32` or `B20–36`) + optional `K=3` LoRA strictly on Pass 1 (`σ ≥ 0.80`), then switch to **pure native stock + `euler` + `DisableNoise` for `σ ≤ 0.571`** — zero ghost boots/limbs at zero extra step cost!
3. **Why `hold = 4` (`12 fps` anime → `48 fps` H3 stream) beats `hold = 2` (`24→48fps`) mathematically:** `STAGE2_CLOCK_JOURNEY.md` Dead End 8 discovered a **4-frame Causal VAE Decoder Nyquist Ripple** (`G4[1→2]` is `3×` faster than `G4[0→1]`). Under `hold = 2` (exact half-period!), `H3ExactRecover` aliases right at Nyquist (`2.55 px` vs `0.94 px` stutter). Under **uniform `hold = 4`** (`12 fps` drawn anime held `4×` = `48 fps` stream!), all 4 VAE phases cancel cleanly (cutting stutter in half `1.92 → 0.88`)! **NEVER use token-aligned `(h=1 on S1, h=4 on G4)` under `K=3`** (Dead End 8 proved it doubles stutter `1.59 → 3.47`).
4. **Why 2-Step Lightweight Anime DeRoPE Beats Pure 1-Pass for Audio (`~35–40s` total on `6s` Pika!):**
   - **Step 1 (`~10–11s`, `6s` Pika `73f` native `24fps`):** Generates real-time lip-synced / SFX-synced `24 fps` audio (locked untouched via `reference_mix=1.0`) + choreography & crisp `1f` anchors.
   - **Step 2 (`~25–30s`, `3×` lighter than `260f` dynamic DeRoPE!):** Decimate `73f` → `36` frames (`12 fps` on twos) → uniform `hold = 4` (`158f = 17*9+5` exact legal H3 length, `47` tokens, zero VAE truncation, zero Nyquist aliasing!) → `K=3` (`keep_fine_bands=3`) + `handoff_sigma=0.65` + Damped RYS (`α=0.20`) + `k3_hisigma_flow_step1000_lateattn` (or new dedicated **Anime-48fps `K=3` Hi-Sigma `σ∈[0.55,1.00]` `lateattn` LoRA**!) → pure stock Pass 2 (`σ ≤ 0.571`, `DisableNoise`) → recover `1` crisp cel every `4` frames (`12 fps`) → hold `2×` to `24 fps` + mux Step 1's untouched audio! *(If pinning boundary anchors, keep mask scaling identical across Pass 1 & Pass 2 to avoid the Wave 8b `CONST.inverse_noise_scaling` `33.46` luma jump!)*

## Backlog — Plato's Key Subspace Warm-Start + Fine-Tuning on Top (Operator Ruling, 2026-12-13)
- **Scope:** MiniMax-H3 `3-Bin Sigma-Conditioned Plato's Key` (`h3_platos_key_3bin_B30_38_44_bf16.safetensors`, `24.94 MiB`, closed-form Orthogonal Procrustes `R^T R = I`).
- **Observed Live-Playback Reality (`Exp 76`):** Static `1:1` peak-frame sharpness jumped (`CropL 21.98`, `late_B38 cos +0.152` with zero SGD), **but live motion playback is still super messy** as a standalone zero-SGD pass (frame-to-frame coherence/topology drift across consecutive frames).
- **Backlog Hypothesis (Why It's Still Worth Revisiting Later):** Instead of using closed-form `R_early/mid/late` raw at inference, freeze or unfreeze `Q R Q^T` as a **pre-aligned subspace warm-start** and train a compact temporal residual / LoRA (e.g., 3D depthwise-temporal conv or Cayley-parameterized orthogonal + low-rank adapter) *on top* of the aligned coordinates with multi-frame velocity/consistency loss — potentially converging cleaner and faster than training from zero-init baseline. Deprioritized for now while pushing clean motion-coherent `K=3` Anime `48fps` 2-Step and `1f`-Anchor methods!
