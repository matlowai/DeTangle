# Turbo Basins: White-Box Step-1 Disentanglement & Permutable Local Minima

**Study directory:** `research/studies/2026-12-10-turbo-basins/`  
**Branch:** `research/turbo-basins` (branched cleanly off `main` at `cfd31ac`)  
**Status:** Gates 0, 1, 2, and 3 complete with full eyeball contact-sheet verification. See [`FINDINGS_AND_ROADMAP.md`](FINDINGS_AND_ROADMAP.md) for the complete empirical dossier, negative results, AdaLN Rank-1 mechanistic decomposition, and Exp 3–6 paper-track blueprint.

---

## 1. Research Question & Motivation

Few-step distilled diffusion adapters (DMD / DMD2 / TDM / eDMD+LADD) buy 4–8× sampling speed by collapsing cross-seed trajectory diversity during Step 1. Two late-2026 papers confirmed the diagnosis on black-box merged students:

* **ReSeed** (Tang et al., Oct 2026, arXiv:2610.37110): almost all diversity loss happens on Step 1; a tiny Step-1-only constant per-channel residual bias $\beta_b \in \mathbb{R}^D$ aligned to the teacher's first-interval secant restores diversity (+48.3% DINO on SenseFlow-FLUX), while Steps 2–N remain frozen.
* **ReDiverse** (Horoz et al., Nov 2026, arXiv:2611.18550): distilled students keep near-normal total activation variance on Step 1, but suffer a participation-ratio ($PR$) cliff at a single deep intermediate block $\ell$ (Wan 2.1 block 28/40, MiniMax-H3 block 45/50, Krea 2 block 26/28). `ReDiverse-FT` trains a rank-32 LoRA on blocks $0..\ell$ (200 steps of SGD on cached teacher activations; 414–612 MB; measurable HPSv2/ImageReward trade-off). `ReDiverse-TF` injects per-prompt flattened `[8, N_tokens * D]` teacher PCA vectors (~400 MB/prompt, ~1 min/prompt on Krea 2, ~1 GPU-hour/prompt on MiniMax-H3, and only +1.0 DINO alone on Krea 2).

Both papers stop at **passive random-seed recovery** on **black-box merged students**.

Community Turbo adapters for MOSS-Image and MiniMax-H3, however, are **explicit low-rank additive deltas ($\Delta W = B A$) on top of the frozen teacher**. Furthermore, PotatoForge's plain SVD truncation of MOSS Turbo LoRAs down to Rank 1 (~9 MB FP32 / 4.7 MB BF16) revealed that the core distillation operator is wildly low-rank.

### Initial Empirical Anchor (Spectral Audit, 2026-12-10)

An exact QR+SVD audit of real Turbo LoRAs immediately exposed a sharp **mid-network phase transition** across depth:

| Adapter | Early Blocks | Late Blocks |
|---|---|---|
| **MOSS 8-step DMD2** (42 blocks, FP32 r128) | `B00–17`: small norm (`0.045`), high rank (`E@r1 = 0.18–0.34`, `PR = 9.5–24.8`) | `B25–41`: **5× larger norm** (`0.106–0.263`), collapses to **Rank 1** (`E@r1 = 0.79–0.95`, `PR = 1.14–2.33`); `v1` of `ffn_up_gate` & `q` align (`cos = 0.679`) and read `shared_block_modulation.bias` (`cos = 0.384`) |
| **MiniMax-H3 4-step Ref2V Turbo** (52 blocks, BF16 r128/384) | `B00–25`: small norm (`1.1–2.3`), mid/high rank (`E@r1 = 0.30–0.73`, `PR = 4.6–15.7`) | `B26–49`: **18× larger norm** (`5.0–24.6`), razor cliff to **Rank 1** (`E@r1 = 0.88–0.99`, `E@r4 = 0.998`, `PR = 1.03–1.31`) |

**Consequence:** Both ReDiverse's collapsed-block depths (70–93% of DiT depth) and this spectral cliff predict that MOSS's collapsed block $b^*$ sits **inside `B21–41`** — overlapping the DeBand vertical-striping zone rather than safely upstream of it. Any Step-1 intervention must track both **diversity** and **stripe/banding artifacts** alongside **sharpness/quality**.

---

## 2. Core Hypotheses (Falsifiable)

* **H1 (White-Box Step-1 Block/Rank Separation):** Because Turbo is an additive LoRA on the frozen teacher, attenuating or rank-filtering the Turbo LoRA **on Step 1 only** (specifically separating `B00–20` vs `B21–41` and `R1` vs `R2..128`) recovers a large fraction of Step-1 diversity at zero training cost, bounded above by the Teacher-Step-1 + Turbo-Steps-2..N oracle.
* **H2 (MOSS PR Cliff & Counterfactual Contraction):** Probing Base vs Turbo on identical initial noises at Step 1 (and comparing against Base rolled to early commitment step $\tau$) exposes a localized participation-ratio drop $PR_{\text{turbo}}(b) / PR_{\text{base}}(b)$ in `B21–41` and measurable per-axis seed contraction $\gamma_k \to 1$.
* **H3 (Analytical / Steerable ReSeed — Zero-Training Multi-Block Residual Steering):** ReSeed's constant per-channel Step-1 bias works by moving the residual stream off Turbo's saturated Rank-1 operating point. Subtracting a fraction of the measured Step-1 mean shift ($-\alpha \mu_b$) across blocks $0..b^*$ tests a zero-training analytical analogue of ReSeed; adding prompt-general orthogonal channel and coarse $4\times 4$ spatial bases across blocks $0..b^*$ tests whether multi-block residual steering beats single-block `ReDiverse-TF` with zero teacher runs at inference.
* **H4 (Active Basin Permutation vs Passive RNG):** Factoring suppressed counterfactual axes (or cross-Turbo activation differences across multiple distilled checkpoints) into $K$ orthogonal Step-1 steering directions — either as KB-scale multi-block residual Dials or closed-form DeTangle-refitted Rank-1/2 LoRAs with Steps 2–N null-space preservation — allows deterministic fixed-seed traversal across $2^K$ sharp, distinct local minima without re-introducing banding.

---

## 3. Experimental Arc & Gates

Every experiment uses matched seeds, pre-declared prompt panels (including smooth-sky / solid-color banding sentinels), and automated metrics (pairwise DINOv2 cosine distance, LPIPS/pixel diversity, orientation-free HF chroma stripe power in dB, sharpness/high-freq preservation, and contact sheets for visual inspection).

### Stage 0 — In-Process MOSS Parity & Baseline Harness (`moss_turbo_pipe.py`)
* Clean, self-contained in-process MOSS-Image runner using ComfyUI's native `MOSSImage` model (`("single_block", i)` hooks, dynamic sigma-based Step-1 gating — never relying on stock `HookKeyframe` on quantized weights).
* All paths resolved via environment variables (`DETANGLE_COMFYUI`, `DETANGLE_MODELS_ROOT`, `DETANGLE_TURBO_OUT`); zero hardcoded local paths; all outputs written under `$DETANGLE_TURBO_OUT`.
* **Gate 0:** Parity smoke test confirming deterministic warm-run reproduction, working Base (25-step) and Turbo (8-step CFG 1.0) renders, and verified Step-1-only LoRA/hook gating.

### Stage 1 — Exp 0: White-Box Step-1 Block & Rank Gating Sweep (`exp0_step1_gate.py`)
* Prompt panel: 4 diverse prompts × 8 fixed seeds (plus 1 solid-sky banding sentinel × 2 seeds).
* Arms:
  1. `teacher_25`: Base/DeBand/Kromoss 25-step CFG 2.5 (diversity ceiling)
  2. `turbo_vanilla`: Full 8-step DMD2 Turbo @ 1.0, CFG 1.0 (collapsed baseline)
  3. `turbo_r1`: Rank-1 SVD Turbo (all steps, all blocks) — replicates PotatoForge mini-turbo
  4. `oracle_base_step1_cfg1`: Base on Step 1 (CFG 1.0) → Turbo on Steps 2–8
  5. `oracle_base_step1_cfg25`: Base on Step 1 (CFG 2.5, 1 extra NFE) → Turbo on Steps 2–8 (ReSeed-style upper bound)
  6. `s1_scale_05` / `s1_scale_025`: Scalar Step-1 Turbo attenuation (0.5 / 0.25) across all blocks (mandatory scalar control!)
  7. `s1_drop_late`: Step 1 removes `B21–41` Turbo (keeps `B00–20` @ 1.0); Steps 2–8 full Turbo
  8. `s1_drop_early`: Step 1 removes `B00–20` Turbo (keeps `B21–41` @ 1.0); Steps 2–8 full Turbo
  9. `s1_drop_r1_late`: Step 1 strips ONLY Rank 1 from `B21–41` (keeps `R2..128` + full `B00–20`); Steps 2–8 full Turbo
  10. `s1_only_r1_late`: Inverse control — Step 1 keeps ONLY Rank 1 of `B21–41` (strips `R2..128` and `B00–20`)
  11. `s1_flip_r24_early`: Tests the naive Rank-4 split (R1 locked, R2–4 flipped on Step 1 in `B00–20`)
* **Gate 1:** Establish exact DINOv2 diversity vs visual fidelity vs HF-chroma banding frontier across all 11 arms before designing any learned or fitted solver.

### Stage 2 — Exp 1: MOSS 42-Block PR Cliff & Counterfactual Contraction Atlas (`exp1_pr_atlas.py`)
* Streaming exact $N \times N$ Gram probe (`rediverse/probe.py` algebra, chunked FP64 on GPU, low host RAM) across all 42 MOSS blocks for $N = 64$ matched seeds × 4 prompts:
  * Base Step 1 ($\sigma = 1.0$)
  * Base Early-Commitment Step $\tau$ ($\sigma \approx 0.78\text{–}0.88$, teacher steps 4–8 of 25)
  * Turbo Step 1 ($\sigma = 1.0$)
  * **Local counterfactual probe:** single-layer $\Delta W_b$ applied to Base activations to isolate which blocks actively contract seed variance ($\gamma_k \to 1$) vs simply inheriting upstream collapse.
* Output: `pr_atlas.json`, diagnostic plot (`PR_turbo / PR_base`, total variance, concentration, top-16 $\gamma_k$, mean shift norm $\|\mu_b\|$), and compact streaming channel covariance $\Sigma_b^{\text{ch}} \in \mathbb{R}^{3072\times 3072}$ + coarse $4\times 4$ spatial covariance at key blocks.
* **Gate 2:** Identify exact collapsed block $b^*$ and determine whether contraction is concentrated at one cliff or spread across `B18–41`.

### Stage 3 — Exp 2: Zero-Training Multi-Block Residual Steering & Basin Permutation (`exp2_basin_steer.py`)
* Test three zero-training Step-1 residual interventions on held-out prompts/seeds:
  1. **Analytical ReSeed (`-α μ_b`):** Subtract fraction $\alpha$ of the measured Step-1 Turbo mean shift across blocks $0..b^*$ (and `B21..b*`).
  2. **Prompt-General Orthogonal Channel + 4×4 Spatial Basis:** Extract top-$K$ suppressed directions ($\gamma_k$ weighted, Gram-Schmidt orthogonalized against $\mu_b$ or CFG direction), compare **single-block ($b^*$)** vs **multi-block ($0..b^*$)** injection.
  3. **Fixed-Seed Basin Permutation Grid ($2^3 = 8$ corners):** Lock one seed and sweep signs $(\pm 1, \pm 1, \pm 1)$ of the top 3 orthogonal basin vectors; verify distinct sharp local minima, zero banding regression, and resolution transfer (1024² → 832×1216).

### Stage 4 — Exp 3: Closed-Form DeTangle Basin LoRAs & Cross-Turbo Activation PCA (Follow-on)
* Extend DeTangle's `core.py` solver cleanly for Kohya `lora_down`/`lora_up` + MOSS `layers.N.proj.*`.
* Compare two basin-compiler paths:
  * **Path A (Cross-Turbo Activation PCA):** Pool 3–4 community MOSS Turbo LoRAs (`akhaliq`, `lodestones`, `lvladikov`, `HaDeS`) into one shared `Turbo_Core` + orthogonal Rank-1/2 `Basin_1..K` LoRAs.
  * **Path B (Counterfactual DeTangle Refit):** Closed-form A-side refit on blocks $0..b^*$ preserving prompt-CFG shift & Steps 2–N null-space while restoring seed sensitivity / encoding basin directions.

### Stage 5 — ComfyUI Integration (Extending `ComfyUI-Dials`, Not Reinventing It)
* Add a **residual-stream (image-token) dial mode** to `ComfyUI-Dials`'s existing `MAIDialRack` + `WrappersMP.SAMPLER_SAMPLE` / `EnvelopeForward` architecture (handling MOSS `("single_block", i)` and H3 `("double_block", i)` cleanly, resolution-agnostic 4×4 spatial interpolation, dynamic Step-1 sigma gating, `Auto-Spread` seed sampling, and `Permute Grid` batch expansion).

---

## 4. Invariants & Hygiene

* Never modify `src/delta_surgery_seed/core.py` numerical behavior (`python -m unittest discover -s tests -v` must stay green).
* Never commit weights, latents, captures, rendered images, or absolute local paths into this repository.
* Record wall-clock timings, exact checkpoint/LoRA hashes, sampler sigmas, and full (untruncated) metrics in every run's JSON manifest.
