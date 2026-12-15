# Turbo Shrink & Micro-LoRA Basins — Publication Summary Tables (`Exp 0`–`Exp 60+`)

Consolidated quantitative tables across **`60+` experiments (`Exp 0`–`Exp 60+`)**, **10 DiT architectures (`8` LIVE validated backbones, `10/10` live-verified ComfyUI workflows!)**, **`7` zero-hook DeTangle families**, **4 MiniMax-H3 distillation paradigms**, **2 22B Video DeRoPE families (`MiniMax-H3` & `LTX-2.5 AV`)**, and **3 spectral adapter regimes** (Turbo vs Style vs Anti-Distillation Training Adapter). Every value is computed directly from saved `exp*_metrics.json` / `exp*_summary.json` artifacts and eyeball-verified on rendered contact sheets and `1:1` pixel crops.

> **Honest Measurement Policy:** (1) **LoRA Shrink** ratios apply **ONLY** to apples-to-apples LoRA-to-LoRA pruning. For **Krea 2**, subtracting `(krea-2-turbo − krea-2-raw)` extracts a `9.1–31 MB` SVD LoRA delta that still requires loading the full `krea-2-raw` base checkpoint — NOT a checkpoint shrink, and unmerged BF16 (`3.16–3.45s`) is slower than standalone merged `int8` Turbo (`1.69s`). (2) **Latency:** once ComfyUI merges a LoRA into a **BF16** checkpoint (`LoraLoader`), steady per-step sampling speed is **`~1.00×`** regardless of LoRA file size (`820 KB` vs `847 MB` run the same dense GEMM). Real wall-clock speedups come specifically from **Step Reduction** (`12s→4s/5s`, `8s→4s`, `25s→4s/5s` — universal) or **Unmerged `int8_convrot` Dynamic Hooks** (`1.44×–1.82×` by cutting Rank-128 `B(A(x))` hook matmuls).

---

## Table 1 — Universal Eight-Family Distillation Collapse Law & Predictive MI Boundary (`Exp 4A, 6, 9, 16A, 18A, 37A, 40A, 43A`)

| DiT Architecture | Params / Blocks | Distill Form | Late Effective Rank (`PR`) | Late `E@r1` | Peak Step-1 Kick / Collapse (`%` Depth) | AdaLN `shift` Present? | Live Mechanism Winner |
|---|---:|---|---:|---:|---:|:---:|---|
| **Wan 2.1 / 2.2 MoE A14B** (`LightX2V 4s` / `3` Dual-Expert High+Low Pairs, `Exp 16A, 51A`) | `14B` / `40` | R256 & 6× R64/128 High+Low MoE | Wan 2.2 HIGH **`1.37–2.80`**, LOW **`2.17–2.65`** | **`65%–75.4%`** | `B28` (**`72%`** — matches ReDiverse `b*=28`) | Yes | **9th DiT Variant (`Exp 51A`)**: BOTH MoE experts collapse @ `B28`; split `v1` (`0.06–0.09`) → shared `u1` (`0.31–0.45`, **`32σ`!**) |
| **Ideogram 4.6** (`TurboTime 4s`) | `9.3B` / `34` | Rank-128 LoRA (`847 MB`) | `1.18–1.21` (`adaln/ffn.w2`) | **`91.2%–92.2%`** | `B26` (**`78.8%`**) | **No (Zero-Shift!)** | `5s Native Graft + 2D Spatial` (`2.30s`, TOP OOD `DINO 12.28`) |
| **MOSS-Image-SFT** (`akhaliq 4s`) | `5B` / `42` | Rank-128 LoRA (`1,134 MB`) | `1.12–1.35` | **`90%+`** | `B34` (**`81.0%`**) | Yes | `1.83 MB` R1 `M=0.25` (`0.98s`) / `5s Graft` (`1.61s`) |
| **Krea 2 Turbo** (Full-Weight) | `13B` / `28` | Weight Diff (`Turbo − Raw`) | `6.8–13.0` (`68%` at `r=1`) | **`68.0%`** | `B23` (**`82.1%`**) | Yes | `9.1 MB` R1 Delta (on `krea-2-raw`) + `529 KB` 0-Hook (`2.08×` OOD DINO) |
| **Qwen-Image / Qwen-Image 2.1** (`Lightning 4s` / `32-Blk` Live!) | `20B` (`60`-blk) / `32`-blk `int8` | Rank-64 MMDiT / Zero-Shift Single-Stream | **`1.27`** (`Q2.1` emp. `13.2→8.8` @ `B29–31`) | **`90.5%`** | `B51` (`86.4%`) / `Q2.1` **`B31` (`97%`)** | Yes / **No (`Q2.1`)** | **7th LIVE Family (`Exp 47`)**: `2D Spatial` (`4.77s`) lifts `CLIP 30.09`, `LumD +9.1%`, pier flip & `3.36×` Early/Late clockmaker! |
| **MiniMax-H3** (`LightX2V 4s`) | `22B` / `50` | Rank-128 LoRA (`1,866 MB`) | **`1.00–1.23`** (`B28–49`) | **`90.7%`** | `B43–44` (**`88.0%`** — matches ReDiverse `B45`) | Yes | `5s Graft -> 21 MB LX8s R4 + Basin` (`4.51s`, beats Full Pika!) |
| **LTX-2.5 / 2.3 AV** (`R450 / R384`) | `22B` / `48` | Rank-450/384 AV LoRA | `117.8 → 17.6` (**`6.69×` plunge!**) | Empirical **`B26`** cliff! | `B26–28→B47` (**`56%–98%`**; Audio `B42–47`) | Yes | Live 49f AV basins (`2.99s/clip`, `tCos 0.958`, `Exp 43`) |
| **Z-Image Turbo** (Full-Weight Zero-Shift!) | `6.15B` / `30` | Merged Diff (`12.3 GB`) | `adaLN 4.92`; **`qkv/mlp 889–1,676`** (Boundary!) | `adaLN 46%` (**`B28 83%`**) | `B28` (**`96.7%`**, `71.9%` scale; emp. `γ≈1 B03–29`) | **No (Zero-Shift!)** | `4s Turbo + 2D Spatial` (`1.19s`, beats `8s` Full on ALL metrics!) / `8s Native Graft` (`4.70s`, TOP `CLIP 30.57`!) |

---

## Table 2 — Three Distinct Spectral Adapter Regimes on the Same Backbone (`Exp 24A, 29A`)

| Adapter Class | Representative Checkpoint | Early → Late Effective Rank (`PR`) | Late `E@r1` | Late Input Detector `\|v1\|` vs Turbo | Late Signed `cos_F` vs Turbo | Physical Mechanism |
|---|---|---:|---:|---:|---:|---|
| **Few-Step Turbo LoRA** | `IG 4.6 TurboTime v1` / `H3 LightX2V 4s` | **`4.03 → 1.73`** / **`10.30 → 1.23`** | **`81.2%`** / **`90.7%`** | `1.000` (reference) | `+1.000` (`768p: +0.15..+0.50`) | Collapses late blocks to Rank 1; `S=1` buys sharpness, `M=1` locks clones |
| **Anti-Distill Training Adapter** (`Exp 29A, 51B`) | `H3 Training Adapter v1` (`155 MB` R16) & **`Z-Image TA v1` (Zero-Shift R32!)** | H3 **`3.08→1.69`**; Z-Img **`adaLN 1.40→1.27`**, **`lin 3.11→1.24`** | **`81.3%`** / **`88.5%`** | H3 **`0.242` (`18–31σ`)**; Z-Img **`0.341` (`6.6σ`) / `0.140` (`13σ`)** | H3 `+0.027`; Z-Img **`+0.001` (`|u1|=0.012`)** | **2-Family Universal Law:** Locks onto **exact same `v1` detector** with orthogonal `u1` (redirection, NOT negation)! |
| **Creator Style LoRA / LoKr** | `IG 4.6 Vintage R32` / `Realism V5 LoKr` | **`4.60 → 7.14`** / **`399 → 896`** | `35.1%` / **`6.1%`** | orthogonal | `~0.000` | **Expands** late-block dimensionality (`518×` higher rank than Turbo!) |

---

## Table 3 — Compression, Speedup & Unseen Out-of-Distribution (`CLIP-ViT-L/14` + `DINOv2`) (`Exp 17, 21, 23, 29B`)

| Model & Benchmark | Arm | Size (Compression) | Steady Latency | `CLIP-ViT-L/14` ↑ | `DINOv2` Div ↑ | `PatD` ↑ | Sharp (`lap`) ↑ | Temporal `tCos` ↑ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **MOSS-Image 5B**<br>(`20` Unseen OOD, `440` imgs, `int8` hooks) | `1,134 MB` Full 4s (`M=1.0`) | `1,134 MB` (`1×`) | `1.78 s` | `30.06` | `10.13` | `38.14` | `13.79` | — |
| | **★ `1.83 MiB` (`1.91 MB`) R1 + `M=0.25`** | **`1.83 MiB` (`620×`)** | **`0.98 s` (`1.82×` hook)** | **`30.04` (`Δ-0.02`)** | **`14.09` (`82%` gap)** | `45.92` | `14.23` | — |
| | **★ `5s` Quality Graft (`R1→8s R4`)** | `4.47 MiB + R4` | **`1.61 s` (`1.11×` hook)** | `29.83` | `14.16` (`83%` gap) | **`47.18`** | **`17.34` (`+26%`)** | — |
| | `25s` Teacher (`50` NFE, CFG 3) | `0 MB` | `8.74 s` | `30.39` | `14.97` | `51.92` | `25.16` | — |
| **Ideogram 4.6 (`9.3B`)**<br>(`8` Unseen OOD, `64` imgs; **`Exp 58` Sub-1MB `300` imgs!**) | `847 MB` Full 4s (`Exp 35` merged / `Exp 18` hook) | `846.8 MB` (`1×`) | `1.80 s` merged (`4.29s` hook) | `29.12` | `15.59` (`vsTea`) | `51.80` | — | — |
| | **★ `820 KB` R1 `B22–33 w1+w3` (`No-AdaLN`, `4s` / `5s Graft`, `Exp 58`)** | **`0.82 MB` (`1,033×`!)** | **`1.59 s` / `2.06 s`** (`~1.0×` vs 4s merged; `2.97×` vs 12s!) | **`29.34`** | **`14.53` / `10.24` (`#1 vsTea`!)** | — | **`17.20` — CURES `TurboTime` cloning & fixes `OPEE` typo!** | — |
| | **★ `383 KB` R1 `B24–33 AdaLN` (`5s Native Graft`, `Exp 58`)** | **`0.38 MB` (`2,213×`!)** | **`1.92 s`** (`2.46×` vs 12s Native!) | **`29.20`** | **`11.66` (`vsTea`)** | — | **`17.44` (exact 12s Native match, `12/12` spotless — Step 1 Graft ONLY!)** | — |
| | **★ `5s` Native Graft (`26.5 MB R4→Base`, `Exp 23A`)** | `26.5 MB` (`32×`) | `2.25–2.63 s` (`2.2×–2.7×` vs 12s) | `29.18` | `12.54` (`-20% vsTea`) | **`54.73`** | fixes `snow_owl` & `RARE BOOKS` | — |
| | `12s` Native Teacher | `0 MB` | `4.72–5.83 s` | `29.06` | `0.00` (`vsTea`) | `53.10` | reference | — |
| **MiniMax-H3 Video (`480p`)**<br>(`6` Unseen OOD 39f clips) | `1,866 MB` Full LightX2V 4s | `1,866 MB` (`1×`) | `5.97 s` | `28.70` | `9.90` | `42.90` | `13.23` | `0.820` |
| | `3.91 MB` R1 `B28–49` `M=0` | **`3.91 MB` (`478×`)** | **`4.10 s`** | `27.95` | **`13.72` (`+39%`)** | **`51.81`** | `12.60` | `0.840` |
| | **★ `5s` Graft (`R1→21 MB LX8s`)** | `25.3 MB` (`74×`) | **`5.11 s`** (`4.61s` Exp 21) | **`28.53`** | **`13.35` (`+35%`)** | `49.90` | **`13.43`** (`17.76` Exp 21) | **`0.890`** |
| **MiniMax-H3 HD (`1280×720`)**<br>(`30` HD 39f clips, `Exp 29B`) | `1,956 MB` Full `768p v1.0` | `1,956 MB` (`1×`) | `9.12 s` | — | `13.75` | `50.86` | `14.17` | `0.943` |
| | **★ `5s` HD Graft + `480p` Basin** | `63.5 MB` (`31×`) | `14.13 s` | — | **`24.18` (`+76%`)** | **`60.77`** | `13.57` | **`0.958`** |

---

## Table 4 — Zero-Hook Closed-Form DeTangle Kohya Basin LoRAs (**6 DiT Families** + 4 H3 Paradigms!) (`Exp 7, 10, 14, 22C, 25C, 28, 30, 40C, 41B, 45A, 49A`)

| Target Family / Paradigm | Exported File Size (`×3`) | Held-Out Step-1 `cos` | Late-Step Silencing (`SNR`) | Live 0-Hook Outcome (`load_lora_for_models`) |
|---|---:|---:|---:|---|
| **MOSS-Image (`5B`)** (`Exp 7`) | **`265 KB`** FP32 | `0.999` | **`10.3×`** quiet | Matches Step-1 hook; beats Residual sharpness; eliminates `OPEN 24H` ghosting |
| **Krea 2 (`13B`)** (`Exp 14, 39`) | **`529 KB`** FP32 | **`1.000`** | **`17.2×`** (`SNR 31.1×`) | **2.08× OOD DINO (`20.93` vs `10.08`)** on 20 unseen prompts (`3.16s`), 0 hooks |
| **Ideogram 4.6 (`9.3B`)** (`Exp 22C, 31B`) | **`397 KB`** FP32 | **`1.000`** | **`9.2×–37.9×`** (`SNR 80.4×`) | Beats Residual on Clockmaker (`9.98 vs 9.63`), `0/8` beach dups; exact Base steady speed at `16:9` & `2K` (`6.36s`) |
| **Z-Image (`6.15B` Sandwich-`RMSNorm`)** (`Exp 40C, 42, 45A`) | **`331.1 KB`** FP32 | **`0.997–0.999`** | **`5.8×–11.1×`** (`SNR 25.6×`) | **5th zero-hook family:** TOP OOD `CLIP 29.39` (`Exp 42`); early `w2` saturates (`DINO 0.8`) due to `NextDiT` post-MLP `ffn_norm2` RMSNorm self-clamping (`Exp 45A`)! |
| **Qwen-Image 2.1 (`32-Blk` Pre-Norm)** (`Exp 49, 53`) | **`385.1 KB`** FP32 | **`0.991–0.999`** (`R² 0.996`) | **`4.9×–7.7×`** (`SNR 15.8×`) | **★ 6th zero-hook family (No post-MLP norm!):** **BEATS explicit hooks at `1024px` (`1.4×–6.0×`), `16:9` (`DINO 6.73 vs 5.16`), & `2K` (`2.05×` DINO `5.80 vs 2.83`, `4.9×` LumD `3.29`)** + **TOP OOD `CLIP 29.81`**! |
| **FLUX.2-Klein-9B (`8D+24S` Pre-Norm)** (`Exp 54C`) | **`481.0 KB`** FP32 | **`0.983–0.998`** (`R² 0.999`) | **`1.7×–3.3×`** (`SNR 6.87×`) | **★ 7th zero-hook family (No post-MLP norm!):** **BEATS explicit `MAIDialBasinRack Single` `1.6×–6.6×`** (`beach DINO 1.06 vs 0.66`, `clockmaker DINO 6.10 vs 2.00 [3.05×]`, `LumD 2.06 vs 0.31 [6.65×]`!), confirming Pre-Norm vs Sandwich-`RMSNorm` law! |
| **H3 Video — LightX2V 4s DMD** (`Exp 10`) | **`463 KB`** FP32 | `0.993` | **`53.6×`** quiet | Pixel-matches explicit Step-1 gating & fixes `-14%` unreg motion freeze |
| **H3 Video — FastVideo VSA Data-Free 4s** (`Exp 25C`) | *same `463 KB`* (0-shot!) | — | *0 retraining* | **`32/32` clips**; beats explicit hooks (`DINO 19.29 vs 18.67`, `tCos 0.950 > 0.947` Base) |
| **H3 Video — HyperFlow 14B (`47`-Blk Pruned)** (`Exp 30A, 41A`) | *same `463 KB`* (remapped `36→33,40→37,44→41`) | — | *0 retraining* | **Remapped = `DINO 25.11` (`3.61×`) @ `3.79s`**; calibrated `s=0.8/1.1` hits full inverted cartwheel DeRoPE **`+20.0%` bLap, `tCos 0.945` (`50.5s`)**! |
| **H3 Video — FastH3 8-Step v2 Data-Free** (`Exp 30B`) | *same `463 KB`* (all 8 steps!) | — | *0 retraining* | Exact Base steady speed (`5.57s` vs `5.61s`), `DINO 20.76`, `PatD 58.59`, `tCos 0.931 > 0.927` |
| **H3-Image Native `4 MP` / `9.44 MP`** (`Exp 28, 36, 41B`) | **`463.2 KB`** (`gate_mlp`-cal.) | `0.970–0.993` | `4.1×–8.8×` (`SNR 6.78`) | **TOP 4MP OOD `CLIP 29.37`** (`1:1 lap 37.44` vs Base `37.16`) & **`100%` spotless `1:1` crops across ALL 6 unseen `9.44 MP` scenes (`8.3s`)**! |

---

## Table 5 — Style Coexistence, Triple-Stack & Ultra-High-Res Resolution-Agnostic Scaling (`Exp 24, 26, 27, 28D, 31, 45, 46B, 53`)

| Study / Regime | Winner Configuration | Steady Speed | Key Quantitative Win | Eyeball / `1:1` Pixel Verification |
|---|---|---:|---|---|
| **IG 4.6 + `Realism V5` LoKr** (`Exp 24B, 27B`) | `5s Native Graft` (Style ON all 5s, Turbo S1 only) | **`2.57 s`** (`2.60×` vs 12s) | `vsOracle` **`-28%`** (`14.76 → 10.61`), `StyleMargin +1.09` | Restores creamy film shadows & `ESPRESSO €1.50` sign; beats Step-1 Style gating (`14.38s`, `12.49`) |
| **IG 4.6 + `Vintage Beauties` R32** (`Exp 27A`) | `5s Native Graft` (Style ON all 5s, Turbo S1 only) | **`2.55 s`** (`2.45×` vs 12s) | `vsOracle` **`-22%`** (`14.41 → 11.21`), top `DINO 16.55` | `12/12` flawless (avoids even 12s Oracle's 3rd foot on `beach s5002`) |
| **IG 4.6 Creator Triple-Stack** (`Exp 31A1`) | `5s Graft + Style + 2D Spatial Basins` | **`2.49–2.54 s`** (`+0.01–0.06s`) | Vintage `LumD +56%` (`43.12`, `vsOracle 12.21` zero dilution!); Realism `PatD 50.27` | `16/16` spotless renders (`0` dups on BOTH Vintage & Realism!) |
| **IG 4.6 `16:9` & `2K`** (`Exp 31B`) | `1024px` Early Spatial (`s=1.2`) & `397 KB` LoRAs | `2.5s` (`16:9`) / `6.4–6.9s` (`2K`) | `16:9 PatD 46.27`; `2K DINO 17.80, PatD 43.16` | `20/20` spotless; flips pier across `16:9`; `10/10` razor-sharp `2K` `1:1` crops |
| **H3-Image `4 MP` & `9.44 MP`** (`Exp 26, 28D, 46B`) | `18.4s` Native-4MP Basin, **`space="spatial"` (`s=1.20–1.60`)** | `3.55 s` (`4 MP`) / **`8.05 s` (`9.44 MP`)** | `4 MP`: `2.87×` DINO vs Video Basin; **`9.44 MP` (`s=1.20` unseen-6): `DINO 20.73, PatD 60.76, LumD 96.51`** (`s=1.60` `beach/clk`: `30.23`) | Dropping `basis_ch` kills **100%** of `c0` stippling (`1:1 lap 102.7 → 14.5`); museum-grade linen, ironwork & hair! |
| **Z-Image Triple-Stack & `16:9`/`2K`** (`Exp 45B–C`) | `8s Graft + Style + 2D Basins` / `1024px` Early Spatial | **`3.87–3.94 s`** (Style) / `2.5s` (`16:9`) / `5.8s` (`2K`) | `1NK` `DINO +80.6%` (`21.67`), `Grainscape` `vsOra -23.5%`; `2K` `PatD 51.59, LumD 43.75` | `100%` photographic `1:1` sharpness at `16:9` & `2K`; crisp `OPEN 24H / FLAT WHITE $4.50`! |
| **Qwen-Image 2.1 `16:9` & `2K`** (`Exp 53`) | **`385.1 KB` 0-Hook LoRAs** & `1024px` 2D Spatial | `4.1s` (`16:9`) / **`12.1s` (`2K`, `0.00s` steady)** | **`16:9` 0-Hook `DINO 6.73, PatD 10.50`; `2K` 0-Hook `DINO 5.80 (2.05×)`, `PatD 12.47`, `LumD 3.29 (4.9×)`!** | **`20/20` spotless `1:1` 512px crops** (`2K c0 lap 21.81 > Base 20.33`): turns beach woman 180° back→front & raises watchmaker gaze! |
| **FLUX.2-Klein-9B `16:9` & `2K`** (`Exp 55C`) | `1024px` 2D Spatial (`gate_steps=3`) & **`481 KB` 0-Hook** | `16.2s` (`16:9`) / `42.0s` (`2K`) | **`16:9` `PatD 28.29`; `2K` 2D Spatial `DINO 22.07, PatD 53.19, LumD 62.15` (`0-Hook DINO 13.22`)!** | **`20/20` spotless `1:1` crops** (`2K c7 lap 25.20 / 0-Hook 22.31 > Base 21.67`): flips Pacific pier & sea stacks left↔right + pulls studio zoom-out! |

---

## Table 6: MiniMax-H3 Temporal DeRoPE × Turbo Unclamp, `5s` Quality Graft & Spatial Basins (`Exp 33`, `832×480`, `73f` 24fps)

Real `ComfyUI-MAINodes` Motion Lab pipeline (`H3JerkOracle` → `H3TimeSmear` + `H3AudioSmear` → `H3V2VInit` → `H3DeropeSigmas` → `H3ExactRecover` + `H3AudioRecover`) across 2 bursty prompts (`swordswoman_cartwheel` `s20260813` & `knight_sword_arc` `s6001`):

| Arm | Size | Pass 1 (`s`) | Total DeRoPE (`s`) | Cartwheel BurstLap (`N → D`) | Knight BurstLap (`N → D`) | `tCos` (`SW / KN`) | Key Takeaway |
|---|---:|---:|---:|---:|---:|---:|---|
| `Base 25s` Reference | `0 MB` | `42.7 / 44.8` | `200.7 / 240.8` | `14.0 → 14.4` (`+3%`) | `13.6 → 15.9` (`+16%`) | `0.875 / 0.905` | Gold-standard reference (`3–4 min` per 3s clip) |
| `Normal Pika Full 6s` | `1,956 MB` | `23.7 / 23.6` | `55.1 / 56.0` | `16.7 → 18.7` (`+12%`) | `23.2 → 27.0` (`+16%`) | `0.857 / 0.932` | Shipped Motion Lab standard (`mot 4.74 / 3.25`) |
| `Normal LightX2V 4s` | `1,866 MB` | `10.1 / 8.7` | `43.6 / 39.6` | `14.9 → 17.1` (`+15%`) | `15.2 → 17.0` (`+12%`) | `0.898 / 0.934` | Reproduces `MOTION_LAB.md` melt on anime limbs |
| **★ NEW A: `21.4 MB` Pika R4 `M=0`** | **`21.4 MB` (`91×`)** | **`16.9 / 16.2`** | `64.0 / 64.1` | **`17.4 → 20.2` (`+16%`)** | `21.7 → 23.5` (`+8%`) | `0.859 / 0.917` | **`1.4×` faster P1, `+24%` anime motion, TOP BurstLap `20.2` & FullLap `21.1`!** |
| **★ NEW B: `5s` Graft → `21 MB` LX8s R4** | **`25.3 MB` (`74×`)** | **`11.4 / 10.3`** | `73.4 / 68.8` | `16.3 → 15.6` (`-4%`) | **`14.0 → 16.2` (`+16%`)** | **`0.928 / 0.938`** | **`2.2×` faster P1, cures LX4s melt, `+51%` knight slash motion, TOP `tCos` & `Keep 0.92`!** |
| **★ NEW C: Same-Seed Basins `c0` / `c7`** | **`28.0 MB`** | **`12.0–14.5`** | **`52.0–71.5`** | `16.4→18.3` / `17.0→18.2` | `23.9→25.6` / `22.3→23.2` | `0.905 / 0.934` | **Same-seed `c0↔c7` basins survive DeRoPE (`1.17×` DINO cartwheel, `97%` PatD knight)!** |
| **★ Exp 34A: `21.4 MB` 0-Hook P2** | **`21.4 MB` (`91×`)** | `27.6 / 20.8` | `85.4 / 75.8` | **`17.4 → 20.4` (`+17.2%`)** | **`21.7 → 23.9` (`+10.0%`)** | `0.888 / 0.917` | `10.49 s/it` zero-hook P2; TOP `FullLap 21.1 / 24.5` (avoid patcher switches on `int8_convrot`) |
| **★ Exp 34B: HyperFlow 14B (`47`-Blk)** | **`0 MB` (Pruned)** | **`8.3 / 8.0`** | **`55.4 / 44.3`** | `16.0 → 16.2` (`+1.5%`) | `12.4 → 13.2` (`+6.7%`) | **`0.933 / 0.935`** | **`5.4×` faster than Base 25s & faster than Full Pika (`44.3s`)!** (`s=2.0` LoRAs rescued `+41–59%` -> use `s=0.8–1.2`) |
| **★ Exp 34C: Native HD `1280×704` (`768p`)** | `1,956 / 21.4 / 25.3 / 35.6 MB` | `39.0 / 39.6 / 37.8 / 35.3` | `172.6 / 221.8 / 178.3 / 209.3` | **`+20.8% / +30.9%! / +10.0% / +18.6%`** | *(73f HD anime)* | `0.889 / 0.888 / 0.909 / 0.918` | **`21.4 MB` Pika R4 hits `+30.9%` HD un-smear; `35.6 MB 768p R4` hits fastest P1 (`35.3s`), top mot (`7.21`) & ONLY true inverted cartwheel!** |
| **★ Exp 41A: Calibrated HyperFlow `s=0.8 / 1.1` Remapped `463 KB` LoRAs** | **`1.4 MB` (0 hooks)** | **`8.5 / 8.5`** | **`50.5 / 50.5`** | **`c7: +20.0% / +18.8%`** | **`c7: +18.8% / +25.5%`** | **`0.945 / 0.938`** | **100% eliminates `s=2.0` grain! `c7` executes full inverted cartwheel under Torii gate faster than Full Pika (`50.5s`); `knight` `s=1.1` DINO survival `1.10×`!** |
| **★ Exp 46A: Native HD `1280×704` (`768p`) Same-Seed Basins `c0`/`c7` × DeRoPE** | **`35.6 MB`** | **`27.9–38.5`** | **`120.0–185.6`** | **`+22.3% / +19.2%`** | **`+11.6% / +15.6%`** | **`0.932 / 0.918`** | **First HD `768p` Basin DeRoPE! Same-seed `c0↔c7` flips survive HD DeRoPE (`PatD 1.043× / 1.083×`, `DINO 0.784× / 0.941×`; `c7` inverted high-kick flip!)** |
| **★ Exp 50: 2nd 22B AV Family `LTX-2.5` Oracle DeRoPE × Pre-Cliff Basins `c0`/`c7`** | **`1.6 MB`** (Basin) | **`5.0–6.3`** | **`12.8–25.1`** (`241–585f`!) | `13.7→11.4` / `14.6→12.2` (`-17%` same-res VAE) | `22.1→19.4` / `19.3→17.7` (`-12% / -8%`) | `0.847 / 0.829` (`tCos ↑` 4/6) | **`8–10×` faster than H3 HD (`12.8–25.1s`!), massive Basin Survival (`DINO 0.941× / 0.920×`, `PatD 1.155× / 1.013×`, `Keep 0.87–0.90`)!** |
| **★ Exp 52: `LTX-2.5` Joint `2×` Upscaled HD (`1280×768`) DeRoPE × Pre-Cliff Basins** | **`1.6 MB`** (`x2` Up!) | **`9.8–16.6`** (Norm HD) | **`14.8–20.6`** (`+4s` vs Norm HD!) | Shimmer-free HD arcs (`tCos 0.872`) | Crisp broadsword (`tCos +0.075`!) | **`0.872 / 0.799`** (`tCos ↑` 5/6!) | **`10×` faster than H3 HD (`14.8–20.6s`!), kills HD shimmer, AMPLIFIES cartwheel Basin `DINO 1.051×` / `PatD 1.125×`!** |

---

## Table 7 — Flagship `3×3` Nine-Panel Master Unseen OOD Pareto Benchmarks (`Exp 17, 35, 36, 38, 39, 41B, 42, 43, 44, 49, 55` — **`2,864`** Unseen OOD Renders & AV Clips Across ALL `8` LIVE DiT Backbones, `CLIP-ViT-L/14` + `DINOv2` 95% CIs)

| Family & Scale | Winner vs Baseline | `s/item` | `CLIP-L/14` ↑ | `DINOv2 Div` ↑ | `PatD` ↑ | `LumD` ↑ | Key Takeaway |
|---|---|---:|---:|---:|---:|---:|---|
| **Ideogram 4.6 (`9.3B`)**<br>(`20` OOD, `440` imgs, `Exp 35`) | `847 MB` Full 4s → **★ `5s Graft + 2D Spatial`** | `1.80` → **`2.30`** (`2.65×` vs 12s) | `29.12` → **`29.06`** (flat!) | `11.58` → **`12.28`** (TOP!) | `43.95` → **`46.06`** | `38.15` → **`45.04` (`+18%`)** | `vsTeacher -15%` (`11.40` Graft / `12.06` +Basin vs `13.40`); letter-perfect `BOULANGERIE 1924` |
| **H3-Image Native `4 MP` & `9.44 MP`**<br>(`20` OOD `4 MP` `320` imgs + `6` OOD `9.44 MP` `30` imgs, `Exp 36, 41B`) | `4 MP` Base → **★ `SPATIAL s=1.6`** / **★ `463 KB 0-Hook`** | `3.28` (`4 MP`) / **`8.3`** (`9.44 MP`) | `29.16` → `28.99` / **`29.37`** (TOP!) | `18.26` → **`20.72` (`+13.5%`)** (`9.44 MP c0↔c7: 26.97!`) | `54.65` → **`58.33`** (`9.44 MP: 63.47!`) | `62.31` → **`81.93` (`+31.5%`!)** (`9.44 MP: 108.06!`) | `BOTH` spikes `1:1` stipple **`2.01×` (`74.63`)**; `463 KB` 0-Hook hits **TOP CLIP + spotless `1:1` cleanliness at BOTH `4 MP` (`37.44` vs `37.16`) AND `9.44 MP` (`20.96–26.72` vs `24.73`)**! |
| **H3 Video (`22B` 39f)**<br>(`12` OOD, `192` clips, `Exp 38`) | `1,956 MB` Full Pika (`4.10s`) → **★ `5s Graft -> 21 MB LX8s R4 + Basin`** (`77×`) | `4.10` → **`4.51`** (`LX4s merged: 3.03`) | `28.05` → **`28.21`** | `16.33` → **`18.62` (`+14%`)** | `52.76` → **`55.62`** | `49.70` → `47.28` | **Beats `1.96 GB` Pika on CLIP, DINO, PatD, TOP `lap 15.48` & `+29%` motion (`7.00` vs `5.45`)** (`LumD 47.28 vs 49.70`); `21 MiB` Pika R4 hits `+44%` DINO (`23.44`)! |
| **H3 Video Style Coexist.**<br>(`MysticX @ 0.80`, `48` clips, `Exp 37B`) | `1,866 MB` Full LX4s → **★ `H3 Triple-Stack (5s Graft+MysticX+Basin)`** | `4.59` (`4.44×` vs 25s) | — | `vsOracle` **`34.89 → 27.29 (-22%)`** | `63.6` | **`64.53`** (`+12%` vs Pika) | Beats Full Pika (`28.58`) with `+51%` motion (`7.75`) & smooth `tCos 0.929` |
| **13B `Krea 2`**<br>(`20` OOD, `400` imgs, `Exp 39`) | Standalone Turbo (`int8`) vs **`9.1 MB R1 + 529 KB 0-Hook`** (SVD delta on `krea-2-raw`) | `1.69` (`int8`) → `3.16` (unmerged BF16) | `30.26` → `29.72 ± 1.03` | `10.08` → **`20.93` (`2.08×`)** | `43.20` → **`51.87`** | `38.65` → **`47.02`** (`R4 M=0.25: 54.26, +40%`) | SVD delta on full `krea-2-raw` base (NOT a checkpoint shrink); **2.08× OOD DINO** (`0` hooks), trade-off `CLIP -0.54`, `lap 16.61 vs 18.54` (`31 MB R4 M=0.25` recovers `lap 18.21`) |
| **6B `Z-Image` (Zero-Shift)**<br>(`20` OOD, `400` imgs, `Exp 42`) | `12.3 GB` Full 8s → **★ `4s + 2D Spatial`** / **★ `8s + 2D Spatial`** | `2.43` → **`1.19` (`2.04×`!)** / **`2.37`** | `29.28` → **`29.38`** / `29.26` (`0-Hook: 29.39`!) | `8.61` → **`8.63`** / **`9.23`** | `41.36` → **`41.81`** / **`44.37`** | `37.01` → **`43.45`** / **`49.64` (`+34%`!)** | **`4s + 2D Spatial` (`1.19s`) beats `8s` Full (`2.43s`) on EVERY SINGLE METRIC at HALF the runtime** (TOP `lap 24.00`); letter-perfect `BOULANGERIE 1924`! |
| **22B `LTX-2.5` AV (49f)**<br>(`12` OOD `192` AV clips, `Exp 43, 44`) | Distilled 8s Base → **★ `+ Pre-Cliff B10/16/22`** / **★ `+ 2D Depth (Early+Late)`** | `2.99` → **`3.08–3.11`** | `29.39` → **`29.51` (TOP!)** | `24.37` → **`26.06` (`+6.9%`!)** | `59.68` → **`59.81`** | `60.30` → **`60.53`** | **2nd 22B Video OOD12**: `+2D Depth` hits TOP CLIP `29.51` & TOP `tCos 0.9250`; `+Audio Joint AV` hits TOP `lap 11.96` & `Audio SpecDiv 11.85` (`3.52 dB` locked-seed acoustic dial)! |
| **`Qwen-Image 2.1` (32-Blk)**<br>(`20` OOD `240` imgs, `Exp 47, 49`) | `20s` Base → **★ `+2D Spatial (Shipped)`** / **★ `+385 KiB 0-Hook`** | `4.32` → **`4.32`** (fixed `0-Hook`: `4.32`; per-seed repatch `8.54`) | `29.76` → `29.75` / **`29.81` (TOP!)** | `20.16` → **`20.44`** (`0-Hook`: `19.93`) | `51.57` | `43.79` | `0.00s` overhead `+2D Spatial` fixes Base `BOULANGEERIE` typo to `BOULANGERIE 1924`; on **locked-seed 8-corners**, `385 KiB` 0-Hook beats explicit hooks `1.4×–6.0×`! |
| **`FLUX.2-Klein-9B` (`8D+24S`)**<br>(`20` OOD `240` imgs, `Exp 54, 55`) | `20s` Base → **★ `+2D Spatial (g=3)`** / **★ `+481 KiB 0-Hook`** | `16.22` → `16.69` (`0-Hook`: `17.72`) | `29.81` → `29.80` / **`29.83` (TOP!)** | `15.54` / `15.33` (`0-Hook`: `15.52`) | `50.38` → **`50.50`** | `47.68` → **`49.20`** (`lap 27.10`!) | **9th Panel (`2,864` total unseen items across ALL 8 LIVE Backbones!)**: fixes Base `BOLLANGERIE` typo to `BOULANGERIE 1924` (2nd straight family!); on **locked-seed 8-corners**, `481 KiB` 0-Hook beats hooks `1.6×–6.6×` & tops OOD CLIP! |
