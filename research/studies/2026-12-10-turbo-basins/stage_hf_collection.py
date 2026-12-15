#!/usr/bin/env python3
"""Stage the complete 'Turbo Shrink' Hugging Face Collection locally (ZERO automatic upload!).

Creates a self-contained local staging tree under `$DETANGLE_TURBO_OUT/hf_collection_staging/` containing:
  1. `space-turbo-shrink/` — Full Hugging Face Static Space (`sdk: static`) with ALL methodologies,
     interactive A/B Wipe sliders, synced slow-mo video DeRoPE, speedup tables, MI plots, and the
     embedded Tab 5 Methodology & Story guide (honors `--curation hf_curation.json` if provided).
  2. Eight per-family Model Repos (all sharing the unified Turbo Shrink Collection Card banner,
     deep-links directly into the Interactive Space `#suite=...`, complete `METHODOLOGY.md`,
     file-by-file ComfyUI recipes, upstream attribution, and verified ComfyUI-Dials JSON workflows):
       - ideogram-4.6-turbo-shrink
       - minimax-h3-turbo-shrink
       - moss-image-turbo-shrink
       - krea-2-turbo-shrink
       - z-image-turbo-shrink
       - ltx-2.5-turbo-shrink
       - qwen-image-2.1-turbo-shrink
       - flux2-klein-9b-turbo-shrink
  3. `COLLECTION_OVERVIEW.md` & `UPLOAD_COMMANDS.sh` (dry-run commands ready whenever you approve!).

Usage:
  DETANGLE_COMFYUI=/path/to/ComfyUI \\
  DETANGLE_MODELS_ROOT=/path/to/comfyui/models \\
  DETANGLE_TURBO_OUT=/path/to/detangle-turbo-basins \\
  python stage_hf_collection.py --namespace matlod --hardlink
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from moss_turbo_pipe import env_path

STUDY_DIR = Path(__file__).resolve().parent


def dials_examples_dir() -> Path:
    return env_path("DETANGLE_COMFYUI") / "custom_nodes/ComfyUI-Dials/examples/dials"


def mainodes_examples_dir() -> Path:
    return env_path("DETANGLE_COMFYUI") / "custom_nodes/ComfyUI-MAINodes/examples"


@dataclass
class FileSpec:
    rel_dst: str
    src: Path
    note: str
    recipe: str
    star: bool = False
    optional: bool = False


@dataclass
class RepoSpec:
    slug: str
    title: str
    family_short: str
    base_model_label: str
    pipeline_tag: str
    tags: list[str]
    eyeballed_pick: str
    deep_links: list[tuple[str, str]]  # (label, hash_fragment)
    summary_bullets: list[str]
    upstream_credits: str
    files: list[FileSpec] = field(default_factory=list)
    workflows: list[str] = field(default_factory=list)
    script_keywords: list[str] = field(default_factory=list)


SHARED_CORE_SCRIPTS = [
    "moss_turbo_pipe.py",
    "metrics.py",
    "turbo_basin_cli.py",
    "plot_atlas.py",
]


def fmt_size(nbytes: int) -> str:
    # Show both decimal KB/MB (matching filenames like 820kb / 383kb) and exact binary KiB/MiB when helpful,
    # or clean binary KiB/MiB for consistency with ls -lh & paper tables:
    if nbytes >= 1024 * 1024:
        return f"{nbytes / (1024 * 1024):.2f} MiB"
    return f"{nbytes / 1024:.1f} KiB"


def build_repo_specs(models_root: Path, turbo_out: Path) -> list[RepoSpec]:
    loras = models_root / "loras"
    basins = loras / "dials" / "basins"
    moss_loras = loras / "moss_image"

    return [
        RepoSpec(
            slug="ideogram-4.6-turbo-shrink",
            title="Ideogram 4.6 — Turbo Shrink (Sub-1 MB LoRAs, Native 2s/3s & Zero-Hook Basins)",
            family_short="Ideogram 4.6 (`9.3B` Zero-Shift)",
            base_model_label="Ideogram 4.6 (`9.3B` Zero-Shift NextDiT)",
            pipeline_tag="text-to-image",
            tags=["lora", "comfyui", "turbo-shrink", "detangle", "ideogram-4.6", "sub-1mb"],
            eyeballed_pick="`820 KB` `B22–33 w1+w3` R1 (`1,033×` smaller — cures cloning & fixes `OPEE` typo!), `5.69 MB` `B26–33 AdaLN` `0.76s` 2-Step single-file winner (`Exp 64/66C`) & `383 KB` `B24–33 AdaLN` 5s Native Graft (`2,213×`)",
            deep_links=[
                ("★ 0.76s Single-File 2-Step Miracle: BOULANGERIE 1924 (Exp 64)", "#suite=ig46_exp64_2s_loop_ood3"),
                ("Sub-1 MB 4s Pure A/B Wipe (Exp 58A)", "#suite=ig46_exp58_sub1mb_4s"),
                ("Sub-1 MB 5s Native Graft A/B Wipe (Exp 58B)", "#suite=ig46_exp58_sub1mb_5s_graft"),
                ("Unseen OOD-3: 820 KB 4s/3s Spotless vs L1 Haze (Exp 61)", "#suite=ig46_exp61_unseen_ood3"),
                ("Layered-Ref 3-Stage Curriculum Frame Cleaner (Exp 85B/86B)", "#suite=ig46_exp86b_frame_cleaner_f32"),
                ("20 Unseen OOD Prompts Pareto (Exp 35)", "#suite=ig46_exp35_ood20"),
                ("Zero-Hook 397 KiB DeTangle Basins (Exp 22C)", "#suite=ig46_exp22c_detangle"),
                ("Creator Style Triple-Stack (Exp 31A)", "#suite=ig46_exp31a1_triple_stack"),
            ],
            summary_bullets=[
                "**Sub-1 MB Breakthrough (`Exp 58`):** Weight-norm MI ranked `adaln_modulation` `4×–20×` above SwiGLU, *yet* unbalanced `adaln` causes RMSNorm gain cloning on 4s Pure! Dropping `adaln` and keeping **24 Rank-1 SwiGLU layers (`B22–33 w1+w3`, `819.6 KB`, `1,033×` smaller than `846.8 MB` Full)** hits `12/12` spotless renders in `1.59s` (`2.97×` faster than 12s Native; same `~1.00×` steady speed as merged 4s BF16), **cures `TurboTime`'s headless beach-clone bug**, fixes `Native 4s`'s `OPEE 1244H` typo to crisp `OPEN 24H / FLAT WHITE $4.50`, and scores `#1` closest to 12s Teacher (`vsTea 14.53` 4s / `10.24` 5s Graft)!",
                "**Sub-400 KB Step-1 Graft (`382.6 KB`, `2,213×` smaller!):** Confining `B24–33 Pure AdaLN` (`10` Rank-1 layers) strictly to Step 1 of a `5s Native Graft` (`1.92s`, `2.46×` faster than 12s Native) eliminates all cloning (`12/12` spotless, `CLIP 29.20 > 12s Native 28.97`, `lap 17.44` vs `17.47`).",
                "**Zero-Hook 397 KB DeTangle Basins (`Exp 22C, 31B`):** Plain FP32 Kohya LoRAs (`SNR -> 80.4×` late-step silencing), zero custom nodes, `0/8` beach duplicates, scaling cleanly to `16:9` & `2K` (`6.36s`).",
                "**2D Orthogonal Depth Basins + Creator Style Coexistence (`Exp 24B, 31A, 35`):** `5s Graft + 2D Spatial` hits TOP 20-OOD `DINO 12.28` & `LumD +18%` (`2.30s`), and stacks with Realism LoKr / Vintage R32 with zero style dilution.",
            ],
            upstream_credits="Pruned from `TurboTime` (`Ideogram 4.0/4.6` Rank-128 LoRA) and evaluated on Ideogram 4.6 (`9.3B` Zero-Shift NextDiT). Native `2s/3s` secant LoRAs (`Exp 61`, when present) are distilled directly from Ideogram 4.6's own 12-step Native Teacher with zero external Turbo weights.",
            files=[
                FileSpec(
                    "sub1mb/ideogram_4_6_turbo_sub1mb_B22_33_w1w3_r1_820kb_bf16.safetensors",
                    loras / "ig4/minimal_r1/ideogram_4_6_turbo_sub1mb_B22_33_w1w3_r1_820kb_bf16.safetensors",
                    "★ #1 Eyeballed Sub-1 MB Winner (`1,033×` smaller than `847 MB`). 24 Rank-1 SwiGLU layers, ZERO AdaLN. Cures cloning + fixes `OPEE` typo (`1.59s` 4s / `2.06s` 5s Graft, `#1 vsTea 10.24`).",
                    "Stock `LoraLoaderModelOnly` @ `1.0` for 4s Pure (`euler` / `ideogram4_sigmas`, CFG 1.0), OR Step 1 only for `5s Native Graft`!",
                    star=True,
                ),
                FileSpec(
                    "sub1mb/ideogram_4_6_turbo_sub1mb_B24_33_adaln_r1_383kb_bf16.safetensors",
                    loras / "ig4/minimal_r1/ideogram_4_6_turbo_sub1mb_B24_33_adaln_r1_383kb_bf16.safetensors",
                    "★ #1 Sub-400 KB Winner (`2,213×` smaller!). 10 Rank-1 AdaLN layers. **Use on Step 1 ONLY (`5s Native Graft`)** — `1.92s`, `12/12` spotless, exact 12s sharpness!",
                    "`MAIDialTurboUnclamp` (`graft_lora=(native_base)`, Step 1 only, 5 steps) or ComfyUI `HookKeyframe` sigma-gated to Step 1.",
                    star=True,
                ),
                FileSpec(
                    "2s_singlefile/ig46_2s_B26_33_adaln_5690kb_bf16.safetensors",
                    turbo_out / "exp66c_ig46_2s_fine_adaln/pruned_loras/ig46_2s_b26_10_bf16.safetensors",
                    "★ #1 Single-File **2-Step (`0.76s`!)** Miracle (`Exp 64/66C`): pinpoints cloning to `B22–25 AdaLN` and keeps ONLY `B26–33 AdaLN` (`5.69 MB`) -> letter-perfect `BOULANGERIE 1924`, `4/4` single beach woman, `CLIP6 27.47 (>12s)` & exact 12s sharpness (`18.99`)!",
                    "Stock `LoraLoaderModelOnly` @ `1.0`, 2 steps `[0.9999, 0.8880, 0.0]`, `euler`, CFG 1.0.",
                    star=True,
                    optional=True,
                ),
                FileSpec(
                    "2s_singlefile/ig46_2s_no_adaln_5390kb_bf16.safetensors",
                    turbo_out / "exp64_ig46_2s_loop_and_late_adaln/pruned_loras/no_adaln_bf16.safetensors",
                    "Zero-AdaLN 2-Step baseline (`5.39 MB`, `0.80s`, `Exp 62/64`): `0%` cloning on all OOD prompts (cures 3-headed fox; stacks cleanly with Yan 2026 inner block looping).",
                    "Stock `LoraLoaderModelOnly` @ `1.0`, 2 steps `[0.9999, 0.8880, 0.0]`, `euler`, CFG 1.0.",
                    optional=True,
                ),
                FileSpec(
                    "native_2s_3s/ig46_native_3s_sub1mb_w1w3_r1_bf16.safetensors",
                    loras / "ig4/minimal_r1/ig46_native_3s_sub1mb_w1w3_r1_bf16.safetensors",
                    "★ Native IG 4.6 3-Step Secant Micro-LoRA (`Exp 61`, distilled from IG 4.6's OWN 12s Teacher — zero TurboTime!). `B22–33 w1+w3` Rank 1.",
                    "Stock `LoraLoaderModelOnly` @ `1.0`, 3 steps `ideogram4_sigmas` (`[0.9999, 0.9286, 0.6519, 0.0]`), CFG 1.0.",
                    star=True,
                    optional=True,
                ),
                FileSpec(
                    "native_2s_3s/ig46_native_3s_plato_ffn_r2_bf16.safetensors",
                    loras / "ig4/minimal_r1/ig46_native_3s_plato_ffn_r2_bf16.safetensors",
                    "★ Native IG 4.6 3-Step Plato's-Key FFN Rank-2 Secant LoRA (`Exp 61`, `B17–33 w1+w2+w3`, distilled from 12s Native Teacher).",
                    "Stock `LoraLoaderModelOnly` @ `1.0`, 3 steps `ideogram4_sigmas`, CFG 1.0.",
                    star=True,
                    optional=True,
                ),
                FileSpec(
                    "native_2s_3s/ig46_native_2s_plato_ffn_r2_bf16.safetensors",
                    loras / "ig4/minimal_r1/ig46_native_2s_plato_ffn_r2_bf16.safetensors",
                    "Native IG 4.6 2-Step Upper-Manifold Secant LoRA (`Exp 61`, exact nested `[0.9999, 0.8880, 0.0]`).",
                    "Stock `LoraLoaderModelOnly` @ `1.0`, 2 steps `[0.9999, 0.8880, 0.0]`, CFG 1.0.",
                    optional=True,
                ),
                FileSpec(
                    "native_2s_3s/ig46_native_2s_split_s1_r2_bf16.safetensors",
                    loras / "ig4/minimal_r1/ig46_native_2s_split_s1_r2_bf16.safetensors",
                    "Native IG 4.6 2-Step Split Stage-1 LoRA (`Exp 61`, Step 1 `0.9999 -> 0.8880`). Pair with `split_s2`.",
                    "Gated to Step 1 (`sigma > 0.90`) of 2-step schedule `[0.9999, 0.8880, 0.0]`.",
                    optional=True,
                ),
                FileSpec(
                    "native_2s_3s/ig46_native_2s_split_s2_r2_bf16.safetensors",
                    loras / "ig4/minimal_r1/ig46_native_2s_split_s2_r2_bf16.safetensors",
                    "Native IG 4.6 2-Step Split Stage-2 LoRA (`Exp 61`, Step 2 `0.8880 -> 0.0`, conditioned on Stage-1 output).",
                    "Gated to Step 2 (`sigma <= 0.90`) of 2-step schedule `[0.9999, 0.8880, 0.0]`.",
                    optional=True,
                ),
                FileSpec(
                    "micro_turbo/ideogram_4_6_turbotime_transfer_r1_all_bf16.safetensors",
                    loras / "ig4/minimal_r1/ideogram_4_6_turbotime_transfer_r1_all_bf16.safetensors",
                    "Full-depth Rank-1 BF16 TurboTime (`128×` smaller; `2.02×` faster in unmerged dynamic-hook mode, `~1.00×` merged BF16).",
                    "Stock `LoraLoaderModelOnly` @ `1.0` (4 steps or Step-1 `5s Native Graft`).",
                ),
                FileSpec(
                    "micro_turbo/ideogram_4_6_turbotime_transfer_r4_all_bf16.safetensors",
                    loras / "ig4/minimal_r1/ideogram_4_6_turbotime_transfer_r4_all_bf16.safetensors",
                    "Full-depth Rank-4 BF16 TurboTime (`32×` smaller; `Exp 18/35` `5s Native Graft` reference, `~1.00×` merged BF16).",
                    "Stock `LoraLoaderModelOnly` @ `1.0` (4s or Step-1 `5s Native Graft`).",
                    star=True,
                ),
                FileSpec(
                    "micro_turbo/ideogram_4_turbotime_r4_B17_33_bf16.safetensors",
                    loras / "ig4/minimal_r1/ideogram_4_turbotime_r4_B17_33_bf16.safetensors",
                    "Late-half `B17–33` Rank-4 BF16 ablation (`Exp 18`).",
                    "Stock `LoraLoaderModelOnly` @ `1.0`.",
                ),
                FileSpec(
                    "zero_hook_detangle_basins/ig46_detangle_basin_1_r2_fp32.safetensors",
                    loras / "ig4/basin_loras/ig46_detangle_basin_1_r2_fp32.safetensors",
                    "★ Zero-Hook DeTangle Basin 1 (`SNR -> 80.4×` late-step quiet!). Flip strength `-1.0 / +1.0`.",
                    "Stock `LoraLoaderModelOnly` @ `-1.5 .. +1.5` (ZERO custom hooks!).",
                    star=True,
                ),
                FileSpec(
                    "zero_hook_detangle_basins/ig46_detangle_basin_2_r2_fp32.safetensors",
                    loras / "ig4/basin_loras/ig46_detangle_basin_2_r2_fp32.safetensors",
                    "★ Zero-Hook DeTangle Basin 2 (orthogonal to Basin 1 & 3).",
                    "Stock `LoraLoaderModelOnly` @ `-1.5 .. +1.5` (combine signs `±, ±, ±` for 8 basins!).",
                    star=True,
                ),
                FileSpec(
                    "zero_hook_detangle_basins/ig46_detangle_basin_3_r2_fp32.safetensors",
                    loras / "ig4/basin_loras/ig46_detangle_basin_3_r2_fp32.safetensors",
                    "★ Zero-Hook DeTangle Basin 3.",
                    "Stock `LoraLoaderModelOnly` @ `-1.5 .. +1.5`.",
                    star=True,
                ),
                FileSpec(
                    "dials_basins/ig46_early_spatial_counterfactual.basin.safetensors",
                    basins / "ig46_early_spatial_counterfactual.basin.safetensors",
                    "★ Early-Depth `4×4` Spatial Basin Atlas (`B04+05+08`) — steers global camera, framing & coastline (`1024px → 2K`).",
                    "`MAIDialBasinRack` (`space=spatial`, `strength=1.2`, `gate_steps=1`).",
                    star=True,
                ),
                FileSpec(
                    "dials_basins/ig46_late_style_counterfactual.basin.safetensors",
                    basins / "ig46_late_style_counterfactual.basin.safetensors",
                    "Late-Depth Style/Lighting Basin Atlas (`B25–28`) — stack after Early for 2D Camera × Lighting grids!",
                    "`MAIDialBasinRack` (`strength=1.2`, `gate_steps=1`).",
                ),
            ],
            workflows=["dials_ig46_native_graft_5s_basins.json", "dials_ig46_native_graft_5s_basins_api.json"],
            script_keywords=["ig46"],
        ),
        RepoSpec(
            slug="minimax-h3-turbo-shrink",
            title="MiniMax-H3 — Turbo Shrink (22B Video, Pika Flex, HyperFlow 14B & 4MP/9.44MP Image)",
            family_short="MiniMax-H3 (`22B` Video + Image)",
            base_model_label="MiniMax-H3 (`22B` 50-Block AV Video & Native 6s PDD Image)",
            pipeline_tag="text-to-video",
            tags=["lora", "comfyui", "turbo-shrink", "detangle", "minimax-h3", "video", "derope"],
            eyeballed_pick="`4.0 MB` `MiniJerkGuide v2` (`55–58s` Fast & `70s` Ultra-Crisp HD Anime `12fps hold=4` + Live Fantasy `24fps hold=2` w/ `+15%..+47%` sharpness & AntiBrick!), `3.91 MB` R1 `B28–49` (`478×`), `21.4 MB` Pika R4 (`91×`) & `463 KB` Zero-Hook Basins!",
            deep_links=[
                ("★★★ Curated DeRoPE & Exp 83/84/87/88 Native HD Gems (10 New Anime & Live Fantasy Scenes!)", "#tab=t-gems"),
                ("Synced Slow-Mo Native HD 768p Video Player", "#tab=t-derope&derope=hd768"),
                ("Synced 3-Way Pika 21 MB DeRoPE Video Player", "#tab=t-derope&derope=pika3"),
                ("Synced HyperFlow 14B Calibrated c0/c7 Video Player", "#tab=t-derope&derope=hfcal"),
                ("H3 22B Video 12-Unseen OOD Pareto (Exp 38)", "#suite=h3_exp38_vid_ood12"),
                ("H3 5-Step Quality Graft Showdown (Exp 21)", "#suite=h3_exp21_vid_graft"),
                ("H3-Image Native 4MP 20-Unseen OOD Pareto (Exp 36)", "#suite=h3img_exp36_4mp_ood20"),
                ("H3-Image 9.44 MP Spotless 1:1 Crops (Exp 46B)", "#suite=h3img_exp46b_9mp_calibrated"),
            ],
            summary_bullets=[
                "**★★★ Fast `55–70s` Native HD `1280×704` De-Smearing & Anti-Brick (`Exp 65–88`):** Combining our **`4.0 MiB` `MiniJerkGuide v2`** (`B30+38+44`, `strength=0.85`, `+0.1s` on Step 1!) with lightweight `158f` (`17×9+5`) `K=3` LCM Stage 2 (`hold=4` `12fps` for Anime / `hold=2` **FULL `24fps`** for Live-Action Fantasy, untouched Step-1 native audio!) and our `~15ms` GPU float32 `H3AntiBrickVAEDecode` (curing MiniMax-H3 `ViT3DDecoder`'s disjoint `16×16` unpatchify grid `s16: 1.52 → 1.00`, paired with `MAIVideoOut crf=12`) lifts sharpness **`+15%..+47%`** across 10 unseen HD Anime & Live-Action Fantasy scenes in **`55–58s`** (or **`70s`** Ultra-Crisp with `ManualSigmas='0.65, 0.571429, 0.333333, 0.0'`), plus `86–91s` zero-human Binary `0/1` `H3AutoBurstInpaintMask` limb repair!",
                "**99.8% Late-Block Rank-1 Collapse (`Exp 6`):** Six of eight `1.87 GB` MiniMax-H3 Turbo LoRAs hit literal `PR = 1.00` past `B26` with zero-sampling AdaLN kick peaking at `B43–44`. Pruning `ref2v_4s` to `B28–49` R1 shrinks **`1,866 MB → 3.94 MiB` (`477×`)** and runs `1.66×` faster in `int8_convrot` dynamic-hook mode.",
                "**Pika Flex `1,956 MB → 21.4 MiB` (`91×`) & Native HD `768p` DeRoPE (`Exp 8, 33, 34C`):** `pika_h3_flex_fl2va_r4_B20_49_bf16` beats the `1.96 GB` full checkpoint on motion & diversity (`1.44×` faster in `int8` dynamic-hook mode) and hits **`+30.9%` peak burst un-smearing** in Native HD `1280×704` (`768p`) Temporal DeRoPE!",
                "**One `463 KiB` Zero-Hook DeTangle Trio Transfers Across 4 Distillation Paradigms (`Exp 10, 25C, 30, 41A`):** Compiled once on LightX2V (`53.6×` late-step quiet), the exact same `463 KiB` LoRAs transfer zero-shot to FastVideo VSA, FastH3 8s v2, AND remapped HyperFlow 14B (`47`-blk) — plus `h3img_4mp_detangle_basin_{1..3}` hits TOP `4 MP` OOD CLIP `29.37` & `100%` spotless `9.44 MP` `1:1` crops!",
            ],
            upstream_credits="Pruned from MiniMax-H3 LightX2V (`4s`/`8s`) and Pika H3 Flex (`fl2va`) LoRAs on MiniMax-H3 (`22B` Video & Native 6s PDD Image). Temporal DeRoPE pipelines built on `ComfyUI-MAINodes` Motion Lab.",
            files=[
                FileSpec(
                    "jerk_guides/h3_mini_jerk_guide_v2_B30_38_44_multidomain_bf16.safetensors",
                    loras / "dials/jerk_guides/h3_mini_jerk_guide_v2_B30_38_44_multidomain_bf16.safetensors",
                    "★★★ **#1 Multi-Domain Motion De-Smear Champion (`4.00 MiB` BF16, `Exp 68/84/87/88`)!** 3D spatiotemporal residual guide (`B30+38+44`, `+0.1s` Step-1 overhead) — lifts Native HD sharpness `+15%..+47%` across BOTH Anime (`12fps hold=4`) & Live-Action Fantasy (`24fps hold=2`) in `55–58s` (or `70s` Ultra-Crisp w/ `0.65, 0.571, 0.333, 0`)!",
                    "Place in `ComfyUI/models/loras/dials/jerk_guides/` and load with `H3MiniJerkGuide` (`strength=0.85`, `bell_anneal=False`, `max_rel_norm=0.40`) on Stage 1 (see `workflows/motion_pipeline_exp84_minijerk_lcm_58s.json`).",
                    star=True,
                ),
                FileSpec(
                    "jerk_guides/h3_mini_jerk_guide_v1_B38_44_sharp_bf16.safetensors",
                    loras / "dials/jerk_guides/h3_mini_jerk_guide_v1_B38_44_sharp_bf16.safetensors",
                    "Original `Exp 65/67` `5.39 MiB` late-block (`B38+44`) 3D spatiotemporal jerk-guide (`+21%` OOD anime Base 25s sharpness).",
                    "`H3MiniJerkGuide` (`strength=0.85–1.00`).",
                    optional=True,
                ),
                FileSpec(
                    "micro_turbo/minimax_h3_ref2v_4step_r1_B28_49_bf16.safetensors",
                    loras / "minimax_h3-lightx2v/minimal_r1/minimax_h3_ref2v_4step_r1_B28_49_bf16.safetensors",
                    "★ `477×` smaller (`1,866 MB → 3.94 MiB` BF16)! Late-block `B28–49` R1 4-step engine (`1.66×` faster in `int8` dynamic-hook mode; ideal Step 1–2 driver for `5s Graft`!).",
                    "`MAIDialTurboUnclamp` (`mean_clamp=0.0`, `gate_steps=2`, `shift_video=12.0`) or stock `LoraLoaderModelOnly` @ `1.0`.",
                    star=True,
                ),
                FileSpec(
                    "micro_turbo/minimax_h3_ref2v_4step_r1_B28_49_fp32.safetensors",
                    loras / "minimax_h3-lightx2v/minimal_r1/minimax_h3_ref2v_4step_r1_B28_49_fp32.safetensors",
                    "FP32 precision twin (`7.85 MiB`) of the `B28–49` R1 4-step H3 engine.",
                    "`MAIDialTurboUnclamp` or stock `LoraLoaderModelOnly` @ `1.0`.",
                ),
                FileSpec(
                    "micro_turbo/pika_h3_flex_fl2va_r4_B20_49_bf16.safetensors",
                    loras / "minimax_h3-lightx2v/minimal_r1/pika_h3_flex_fl2va_r4_B20_49_bf16.safetensors",
                    "★ `91×` smaller (`1,956 MB → 21.4 MiB` BF16)! Matches Pika Flex's spectral rank (`B20–49` R4), `1.44×` faster in `int8` dynamic-hook mode, `+30.9%` HD `768p` DeRoPE un-smear!",
                    "Stock `LoraLoaderModelOnly` @ `1.0` (6s Pika / DeRoPE P2 zero-hook!) or `MAIDialTurboUnclamp` (`mean_clamp=0`, `gate_steps=2`).",
                    star=True,
                ),
                FileSpec(
                    "zero_hook_detangle_basins/h3_detangle_basin_1_r2_fp32.safetensors",
                    loras / "minimax_h3-lightx2v/basin_loras/h3_detangle_basin_1_r2_fp32.safetensors",
                    "★ Zero-Hook H3 Video DeTangle Basin 1 (`53.6×` late-step quiet! 0-shot transfers across LightX2V, FastVideo VSA, HyperFlow 14B, FastH3 8s!).",
                    "Stock `LoraLoaderModelOnly` @ `-1.5 .. +1.5` (use `±0.8..1.1` on HyperFlow 14B!).",
                    star=True,
                ),
                FileSpec(
                    "zero_hook_detangle_basins/h3_detangle_basin_2_r2_fp32.safetensors",
                    loras / "minimax_h3-lightx2v/basin_loras/h3_detangle_basin_2_r2_fp32.safetensors",
                    "★ Zero-Hook H3 Video DeTangle Basin 2.",
                    "Stock `LoraLoaderModelOnly` @ `-1.5 .. +1.5`.",
                    star=True,
                ),
                FileSpec(
                    "zero_hook_detangle_basins/h3_detangle_basin_3_r2_fp32.safetensors",
                    loras / "minimax_h3-lightx2v/basin_loras/h3_detangle_basin_3_r2_fp32.safetensors",
                    "★ Zero-Hook H3 Video DeTangle Basin 3.",
                    "Stock `LoraLoaderModelOnly` @ `-1.5 .. +1.5`.",
                    star=True,
                ),
                FileSpec(
                    "zero_hook_detangle_basins/h3img_4mp_detangle_basin_1_r2_fp32.safetensors",
                    loras / "minimax_h3/basin_loras/h3img_4mp_detangle_basin_1_r2_fp32.safetensors",
                    "★ Zero-Hook H3-Image Native `4 MP` / `9.44 MP` DeTangle Basin 1 (TOP OOD CLIP `29.37`, `100%` spotless `1:1` crops!).",
                    "Stock `LoraLoaderModelOnly` @ `-1.5 .. +1.5` on `MiniMax-H3-Image` (`2048×2048` or `3072×3072`).",
                    star=True,
                ),
                FileSpec(
                    "zero_hook_detangle_basins/h3img_4mp_detangle_basin_2_r2_fp32.safetensors",
                    loras / "minimax_h3/basin_loras/h3img_4mp_detangle_basin_2_r2_fp32.safetensors",
                    "★ Zero-Hook H3-Image Native `4 MP` / `9.44 MP` DeTangle Basin 2.",
                    "Stock `LoraLoaderModelOnly` @ `-1.5 .. +1.5`.",
                    star=True,
                ),
                FileSpec(
                    "zero_hook_detangle_basins/h3img_4mp_detangle_basin_3_r2_fp32.safetensors",
                    loras / "minimax_h3/basin_loras/h3img_4mp_detangle_basin_3_r2_fp32.safetensors",
                    "★ Zero-Hook H3-Image Native `4 MP` / `9.44 MP` DeTangle Basin 3.",
                    "Stock `LoraLoaderModelOnly` @ `-1.5 .. +1.5`.",
                    star=True,
                ),
                FileSpec(
                    "dials_basins/h3_b36_40_44_cross_turbo_pca.basin.safetensors",
                    basins / "h3_b36_40_44_cross_turbo_pca.basin.safetensors",
                    "★ Cross-Turbo PCA Video Basin Atlas (`B36+40+44`, zero base rollouts! Survives Temporal DeRoPE `0.92×–1.17×`).",
                    "`MAIDialBasinRack` (`strength=2.0–2.5`, `gate_steps=2`).",
                    star=True,
                ),
                FileSpec(
                    "dials_basins/h3_early_spatial_counterfactual.basin.safetensors",
                    basins / "h3_early_spatial_counterfactual.basin.safetensors",
                    "Early-Depth Video Camera/Framing Spatial Atlas (`B23+27+28`) — stack before `B36+40+44` for 2D Video grids!",
                    "`MAIDialBasinRack` (`space=spatial`, `strength=1.25`, `gate_steps=2`).",
                ),
                FileSpec(
                    "dials_basins/h3_b44_cross_turbo_pca.basin.safetensors",
                    basins / "h3_b44_cross_turbo_pca.basin.safetensors",
                    "Single-Block `B44` Cross-Turbo PCA Basin Atlas (`2.19 MB`).",
                    "`MAIDialBasinRack` (`strength=2.5`, `gate_steps=2`).",
                ),
                FileSpec(
                    "dials_basins/h3_b33_37_41_hyperflow_remapped.basin.safetensors",
                    basins / "h3_b33_37_41_hyperflow_remapped.basin.safetensors",
                    "Block-remapped `B33+37+41` Basin Atlas for 47-block pruned **HyperFlow 14B** (`3.61×` DINO!).",
                    "`MAIDialBasinRack` (`strength=1.2–2.0`, `gate_steps=2`) on HyperFlow 14B.",
                ),
                FileSpec(
                    "dials_basins/h3img_4mp_native_b36_40_44.basin.safetensors",
                    basins / "h3img_4mp_native_b36_40_44.basin.safetensors",
                    "★ Native `4 MP` / `9.44 MP` H3-Image Spatial Basin Atlas (**use `space=spatial`** — kills `100%` of `c0` stippling!).",
                    "`MAIDialBasinRack` (`space=spatial`, `strength=1.2–1.6`, `gate_steps=2`) on `MiniMax-H3-Image`.",
                    star=True,
                ),
            ],
            workflows=[
                "motion_pipeline_exp84_minijerk_lcm_58s.json",
                "motion_pipeline_exp84_minijerk_lcm_58s_api.json",
                "motion_pipeline_exp83_fast_lcm_antibrick.json",
                "motion_pipeline_exp83_fast_lcm_antibrick_api.json",
                "motion_pipeline_exp84_auto_burst_infill_90s.json",
                "motion_pipeline_exp84_auto_burst_infill_90s_api.json",
                "dials_h3_turbo_unclamp_video_basins.json",
                "dials_h3_turbo_unclamp_video_basins_api.json",
                "dials_h3_image_4mp_9mp_basins.json",
                "dials_h3_image_4mp_9mp_basins_api.json",
            ],
            script_keywords=["_h3", "pika", "hyperflow", "exp41_", "exp46_", "comfyui_h3_onepass"],
        ),
        RepoSpec(
            slug="moss-image-turbo-shrink",
            title="MOSS-Image-SFT — Turbo Shrink (1.83 MB Micro-Turbo, Single-Scalar M-Unclamp & 265 KB Basins)",
            family_short="MOSS-Image (`5B` DiT)",
            base_model_label="MOSS-Image-SFT / MOSS-Image-SFT-DeBand (`5B` 42-Block DiT)",
            pipeline_tag="text-to-image",
            tags=["lora", "comfyui", "turbo-shrink", "detangle", "moss-image", "micro-lora"],
            eyeballed_pick="`1.91 MB` (`1.83 MiB`) `B25–41` R1 + `M=0.25` (`621×` smaller, `0.98s`, recovers `82%` of 25s Teacher DINO!) & `265 KB` Zero-Hook DeTangle Basins",
            deep_links=[
                ("20 Unseen OOD Prompts Pareto (Exp 17)", "#suite=moss_exp17_ood20"),
                ("2³ Exact Boolean AdaLN Truth Table (Exp 4C)", "#suite=moss_exp4c_truth_table"),
                ("1.83 MB Pruning & FFN-Only Causality (Exp 3B)", "#suite=moss_exp3b_4s_speedup"),
                ("265 KB Zero-Hook DeTangle Basins (Exp 7)", "#suite=moss_exp7_detangle_265kb"),
                ("89-Word Sunset Beach Woman Showdown", "#suite=moss_beach_8arm"),
            ],
            summary_bullets=[
                "**Where the Whole Arc Started (`Exp 0–4C`):** Inspired by PotatoForge's Rank-1 SVD cut (`1.2 GB → 4.7 MB`), pruning `B00–24` shrinks akhaliq's `1,134 MB` 4-step LoRA down to **`1.83 MiB` (`1.91 MB`, `621×` smaller)** while proving late FFN (`1.06 MB`) is the entire 4-step engine (`Attention-only` melts to mush!).",
                "**The Exact Single-Scalar `M`-Unclamp Discovery (`Exp 4C`):** Complete `2³ = 8` AdaLN truth table (`rel_L2 = 0.000000` exact identity) proves ONE scalar per layer (`M = v1ᵀ mean(h_inp)`) is necessary and sufficient for 100% of Turbo mode collapse. Dialing `M = 0.25` on `1.83 MiB` R1 runs in **`0.98s` (`1.82×` faster in `int8_convrot` dynamic-hook mode; `8.9×` vs 25s Teacher)** and recovers **`82%` of the 25-step Teacher DINO gap** across 20 unseen OOD prompts (`CLIP 30.04` vs `30.06`, `Δ-0.02`)!",
                "**Zero-Hook `265 KiB` DeTangle Basins (`Exp 7`):** First proof of closed-form Step-1 self-gating Kohya LoRAs (`10.3×` quieter on Steps 2–4, zero hooks, eliminates double-chalkboard ghosting).",
            ],
            upstream_credits="Pruned from `akhaliq` 4-step & `lodestones` 8-step DMD/DMD2 MOSS-Image-SFT Turbo LoRAs (building on PotatoForge's Mini Turbo insight and `MOSS-Image-SFT-DeBand` block analysis).",
            files=[
                FileSpec(
                    "micro_turbo/moss_sft_4step_akhaliq_r1_B25_41_bf16.safetensors",
                    moss_loras / "minimal_r1/moss_sft_4step_akhaliq_r1_B25_41_bf16.safetensors",
                    "★ #1 MOSS Daily Driver (`620×` smaller than `1,134 MiB`!). `0.98 s/img` (`1.82×` faster in `int8` hook-mode) + `82%` Teacher diversity with `M=0.25`!",
                    "`MAIDialTurboUnclamp` (`mean_clamp=0.25`, `gate_steps=1`, 4 steps) or stock `LoraLoaderModelOnly` @ `1.0`.",
                    star=True,
                ),
                FileSpec(
                    "micro_turbo/moss_sft_4step_akhaliq_r1_B25_41_ffn_only_bf16.safetensors",
                    moss_loras / "minimal_r1/moss_sft_4step_akhaliq_r1_B25_41_ffn_only_bf16.safetensors",
                    "`1.06 MB` FFN-Only Causal Proof (`Exp 3B`) — crisp 4-step renders + ~2× native diversity with ZERO attention weights!",
                    "Stock `LoraLoaderModelOnly` @ `1.0` (4 steps, CFG 1.0).",
                ),
                FileSpec(
                    "micro_turbo/moss_sft_4step_akhaliq_r1_B21_41_fp32.safetensors",
                    moss_loras / "minimal_r1/moss_sft_4step_akhaliq_r1_B21_41_fp32.safetensors",
                    "FP32 `B21–41` Rank-1 (`4.69 MB`, `254×` smaller) — ideal Step 1–2 driver for `5s Quality Graft → 8s R4` (`1.61s`, `+26%` sharper!).",
                    "`MAIDialTurboUnclamp` (`mean_clamp=0.25`) or stock `LoraLoaderModelOnly` @ `1.0`.",
                    star=True,
                ),
                FileSpec(
                    "zero_hook_detangle_basins/moss_detangle_basin_1_r2_fp32.safetensors",
                    moss_loras / "basin_loras/moss_detangle_basin_1_r2_fp32.safetensors",
                    "★ Zero-Hook MOSS DeTangle Basin 1 (`265 KB`, `10.3×` quiet on Steps 2–4).",
                    "Stock `LoraLoaderModelOnly` @ `-1.5 .. +1.5` (ZERO hooks!).",
                    star=True,
                ),
                FileSpec(
                    "zero_hook_detangle_basins/moss_detangle_basin_2_r2_fp32.safetensors",
                    moss_loras / "basin_loras/moss_detangle_basin_2_r2_fp32.safetensors",
                    "★ Zero-Hook MOSS DeTangle Basin 2.",
                    "Stock `LoraLoaderModelOnly` @ `-1.5 .. +1.5`.",
                    star=True,
                ),
                FileSpec(
                    "zero_hook_detangle_basins/moss_detangle_basin_3_r2_fp32.safetensors",
                    moss_loras / "basin_loras/moss_detangle_basin_3_r2_fp32.safetensors",
                    "★ Zero-Hook MOSS DeTangle Basin 3.",
                    "Stock `LoraLoaderModelOnly` @ `-1.5 .. +1.5`.",
                    star=True,
                ),
                FileSpec(
                    "dials_basins/moss_b26_30_34_counterfactual.basin.safetensors",
                    basins / "moss_b26_30_34_counterfactual.basin.safetensors",
                    "Multi-Block `B26+30+34` Counterfactual Spatial Basin Atlas (`4×4` resolution-agnostic).",
                    "`MAIDialBasinRack` (`strength=1.5–2.5`, `gate_steps=1`).",
                ),
                FileSpec(
                    "dials_basins/moss_b34_cross_turbo_pca.basin.safetensors",
                    basins / "moss_b34_cross_turbo_pca.basin.safetensors",
                    "Zero-Base-Rollout `B34` Cross-Turbo PCA Basin Atlas (`1.18 MB`, mined across 6 community MOSS Turbos!).",
                    "`MAIDialBasinRack` (`strength=1.5–2.5`, `gate_steps=1`).",
                ),
            ],
            workflows=[
                "dials_moss_turbo_unclamp_winner_4s.json",
                "dials_moss_turbo_unclamp_winner_4s_api.json",
                "dials_moss_turbo_quality_graft_5s.json",
                "dials_moss_turbo_quality_graft_5s_api.json",
            ],
            script_keywords=["exp0_", "exp1_", "exp2_", "exp3", "exp4", "exp5_", "exp7_", "exp17_", "q1_", "beach_showcase"],
        ),
        RepoSpec(
            slug="krea-2-turbo-shrink",
            title="Krea 2 (13B) — Turbo Shrink (Full-Weight Delta Extraction, 2D Coastline-Mirror Basins & 529 KB Zero-Hook)",
            family_short="Krea 2 (`13B` Full-Weight)",
            base_model_label="Krea 2 (`13B` 28-Block DiT — Additive LoRA Delta Extracted from Full-Weight Turbo Diff)",
            pipeline_tag="text-to-image",
            tags=["lora", "comfyui", "turbo-shrink", "detangle", "krea-2", "full-weight-extraction"],
            eyeballed_pick="`9.1–31 MB` SVD LoRA Deltas for `krea-2-raw` + `529 KB` Zero-Hook Basins (`2.08×` OOD DINO!) & `B06–14 × B17–23` 2D Coastline-Mirror Grid",
            deep_links=[
                ("20 Unseen OOD Prompts Pareto (Exp 39 — 2.08× DINO!)", "#suite=krea2_exp39_ood20"),
                ("Live 4×4 2D Camera × Lighting Grid (Exp 16B — Mirror Coastline!)", "#suite=krea2_exp16b_2d_grid"),
                ("Depth-Factorized 2×2 Double Dissociation (Exp 15)", "#suite=krea2_exp15_depth_dissoc"),
                ("529 KB Zero-Hook DeTangle Basins (Exp 14)", "#suite=krea2_exp14_detangle_529kb"),
            ],
            summary_bullets=[
                "**Weight-Diff LoRA Extraction (`Exp 9, 11, 39`):** Because Krea 2 Turbo ships only as a standalone merged checkpoint (never a LoRA), subtracting `(krea-2-turbo − krea-2-raw)` and running SVD extracts a **`9.10 MB` Rank-1 / `31.03 MB` Rank-4 BF16 LoRA** for use on top of `krea-2-raw`. *Honest note:* this is **NOT** a checkpoint shrink (you still load the full `krea-2-raw` base checkpoint), and unmerged BF16 hooks run slower (`3.16–3.45s`) than standalone merged `int8` Turbo (`1.69s`) — the value here is unlocking controllable `M`-unclamping and diversity on `krea-2-raw`.",
                "**2.08× Unseen OOD Diversity with Zero Hooks (`Exp 39`, `400` renders):** Stacking `9.10 MB` R1 + `529 KB × 3` Zero-Hook DeTangle LoRAs (`SNR 31.1×`, `17.2×` quiet) **more than doubles OOD DINO (`20.93` vs `10.08`)** with crisp `BOULANGERIE 1924` signage (honest trade-off: slightly softer `lap 16.61` vs `18.54` & `CLIP 29.72` vs `30.26`; **`31.0 MB` R4 `M=0.25`** recovers sharpness to `lap 18.21` while still hitting `+70%` DINO & `+40%` LumD!).",
                "**First 2×2 Depth Double Dissociation (`Exp 15 & 16B`):** Early-Mid `B06+10+14` owns global landscape geometry (`c7` mirrors the entire Pacific coastline & pier left↔right!), while Late `B17+20+23` independently controls studio lighting & props (`sunlit ivory ↔ moody chiaroscuro`).",
            ],
            upstream_credits="Extracted via white-box weight diff `(Krea-2-Turbo − Krea-2-Raw)` and counterfactual activation analysis on Krea 2 (`13B`).",
            files=[
                FileSpec(
                    "micro_turbo/krea2_turbo_s71_r1_bf16.safetensors",
                    loras / "krea2/minimal_r1/krea2_turbo_s71_r1_bf16.safetensors",
                    "★ Extracted Rank-1 SVD Turbo LoRA (`9.10 MB` BF16) for `krea-2-raw` (requires full `krea-2-raw` base; `2.08×` OOD DINO with `529 KB` 0-Hook; slight softness trade-off vs R4).",
                    "`MAIDialTurboUnclamp` or stock `LoraLoaderModelOnly` @ `1.0` on `krea-2-raw` (4 steps, CFG 1.0).",
                    star=True,
                ),
                FileSpec(
                    "micro_turbo/krea2_turbo_s71_r4_bf16.safetensors",
                    loras / "krea2/minimal_r1/krea2_turbo_s71_r4_bf16.safetensors",
                    "★ Extracted Rank-4 BF16 (`31.03 MB`) — matches Full sharpness on 20-OOD (`lap 18.21` vs `18.54`) + `+70%` DINO & `+40%` LumD with `M=0.25`!",
                    "`MAIDialTurboUnclamp` (`mean_clamp=0.25`, `gate_steps=1`) on `krea-2-raw`.",
                    star=True,
                ),
                FileSpec(
                    "zero_hook_detangle_basins/krea2_detangle_basin_1_r2_fp32.safetensors",
                    loras / "krea2/basin_loras/krea2_detangle_basin_1_r2_fp32.safetensors",
                    "★ Zero-Hook Krea 2 DeTangle Basin 1 (`529 KB`, `17.2×` quiet, `SNR 31.1×`!). Works on both `krea-2-raw + R1` and merged Turbo!",
                    "Stock `LoraLoaderModelOnly` @ `-1.5 .. +1.5` (ZERO hooks!).",
                    star=True,
                ),
                FileSpec(
                    "zero_hook_detangle_basins/krea2_detangle_basin_2_r2_fp32.safetensors",
                    loras / "krea2/basin_loras/krea2_detangle_basin_2_r2_fp32.safetensors",
                    "★ Zero-Hook Krea 2 DeTangle Basin 2.",
                    "Stock `LoraLoaderModelOnly` @ `-1.5 .. +1.5`.",
                    star=True,
                ),
                FileSpec(
                    "zero_hook_detangle_basins/krea2_detangle_basin_3_r2_fp32.safetensors",
                    loras / "krea2/basin_loras/krea2_detangle_basin_3_r2_fp32.safetensors",
                    "★ Zero-Hook Krea 2 DeTangle Basin 3.",
                    "Stock `LoraLoaderModelOnly` @ `-1.5 .. +1.5`.",
                    star=True,
                ),
                FileSpec(
                    "dials_basins/krea2_b6_10_14_counterfactual.basin.safetensors",
                    basins / "krea2_b6_10_14_counterfactual.basin.safetensors",
                    "★ Early-Mid `B06+10+14` Global Camera/Coastline Basin Atlas (mirrors entire beach coastline left↔right!).",
                    "`MAIDialBasinRack` (`strength=2.0–2.5`, `gate_steps=1`).",
                    star=True,
                ),
                FileSpec(
                    "dials_basins/krea2_b17_20_23_counterfactual.basin.safetensors",
                    basins / "krea2_b17_20_23_counterfactual.basin.safetensors",
                    "★ Late `B17+20+23` Studio Lighting & Props Basin Atlas (also works standalone on merged `int8_convrot` Krea 2 Turbo!).",
                    "`MAIDialBasinRack` (`strength=2.0–2.5`, `gate_steps=1`).",
                    star=True,
                ),
                FileSpec(
                    "dials_basins/krea2_b8_14_20_counterfactual.basin.safetensors",
                    basins / "krea2_b8_14_20_counterfactual.basin.safetensors",
                    "Hybrid Mid-Span `B08+14+20` Basin Atlas.",
                    "`MAIDialBasinRack` (`strength=2.0`, `gate_steps=1`).",
                ),
            ],
            workflows=["dials_krea2_turbo_unclamp_micro_basins.json", "dials_krea2_turbo_unclamp_micro_basins_api.json"],
            script_keywords=["krea2", "exp16_"],
        ),
        RepoSpec(
            slug="z-image-turbo-shrink",
            title="Z-Image (6.15B) — Turbo Shrink (4s Beats 8s Full, 2D Spatial Basins & 331 KB Zero-Hook)",
            family_short="Z-Image (`6.15B` Zero-Shift)",
            base_model_label="Z-Image / Z-Image-Turbo (`6.15B` 30-Block Zero-Shift NextDiT)",
            pipeline_tag="text-to-image",
            tags=["lora", "comfyui", "turbo-shrink", "detangle", "z-image", "zero-shift"],
            eyeballed_pick="4s Turbo + 2D Spatial (`1.19s` — beats `8s` Full `2.43s` on EVERY OOD metric at HALF runtime!) & `331 KB` Zero-Hook Basins (TOP CLIP `29.39`)",
            deep_links=[
                ("20 Unseen OOD Prompts Pareto (Exp 42 — 4s Beats 8s!)", "#suite=zimage_exp42_ood20"),
                ("Live 4×4 2D Depth Grid (Exp 40C)", "#suite=zimage_exp40c_2d_grid"),
                ("Creator Style Triple-Stack (Exp 45B)", "#suite=zimage_exp45b_style_triple_stack"),
                ("16:9 & 2K Resolution-Agnostic Scaling (Exp 45C)", "#suite=zimage_exp45c_16x9_2k"),
            ],
            summary_bullets=[
                "**4 Steps Beats 8 Steps on EVERY Metric (`Exp 42`, `400` unseen OOD renders):** Adding our `4.70 MB` 2D Spatial Basins to 4-step Z-Image Turbo (`1.19 s/img`) beats stock 8-step Z-Image Turbo (`2.43 s/img`) on CLIP (`29.38` vs `29.28`), DINO, PatD, LumD (`+17%`), AND sharpness (`lap 24.00`) — at **HALF the runtime**!",
                "**Sandwich-`RMSNorm` Architectural Discovery (`Exp 40A, 45A`):** Z-Image's full-weight diff stays high-rank inside `qkv/mlp` (`PR 889–1,676`) while concentrating collapse into `adaLN` (`83%` at `B28`), AND its post-MLP `ffn_norm2` RMSNorm self-clamps early `w2` LoRAs — explaining why `MAIDialBasinRack` early hooks beat early LoRAs while late `331 KB` Zero-Hook DeTangle LoRAs hit **TOP OOD CLIP `29.39`**!",
                "**Anti-Distill Training Adapter Law Confirmed on a 2nd Family (`Exp 51B`):** Z-Image's Training Adapter locks onto the exact same late input detector `v1` (`13σ`) with an orthogonal output `u1` (`cos = +0.001`) — pure redirection, not negation!",
            ],
            upstream_credits="Extracted and calibrated on Tongyi-MAI `Z-Image` (`6.15B` Base & Turbo).",
            files=[
                FileSpec(
                    "dials_basins/zimage_early_spatial_counterfactual.basin.safetensors",
                    basins / "zimage_early_spatial_counterfactual.basin.safetensors",
                    "★ Early-Depth `4×4` Spatial Basin Atlas (`1.19s` 4s Winner beats `8s` Full on every metric; scales `1024px → 2K`!).",
                    "`MAIDialBasinRack` (`space=spatial`, `strength=1.5`, `gate_steps=1`).",
                    star=True,
                ),
                FileSpec(
                    "dials_basins/zimage_late_style_counterfactual.basin.safetensors",
                    basins / "zimage_late_style_counterfactual.basin.safetensors",
                    "★ Late-Depth Style/Lighting Basin Atlas — chain after Early for 2D grids & `+34%` OOD LumD!",
                    "`MAIDialBasinRack` (`strength=1.5`, `gate_steps=1`).",
                    star=True,
                ),
                FileSpec(
                    "zero_hook_detangle_basins/zimage_detangle_basin_1_r2_fp32.safetensors",
                    loras / "z-image/basin_loras/zimage_detangle_basin_1_r2_fp32.safetensors",
                    "★ Zero-Hook Z-Image Late DeTangle Basin 1 (`331 KB`, `SNR 25.6×`, TOP OOD CLIP `29.39`!).",
                    "Stock `LoraLoaderModelOnly` @ `-1.5 .. +1.5` (ZERO hooks!).",
                    star=True,
                ),
                FileSpec(
                    "zero_hook_detangle_basins/zimage_detangle_basin_2_r2_fp32.safetensors",
                    loras / "z-image/basin_loras/zimage_detangle_basin_2_r2_fp32.safetensors",
                    "★ Zero-Hook Z-Image Late DeTangle Basin 2.",
                    "Stock `LoraLoaderModelOnly` @ `-1.5 .. +1.5`.",
                    star=True,
                ),
                FileSpec(
                    "zero_hook_detangle_basins/zimage_detangle_basin_3_r2_fp32.safetensors",
                    loras / "z-image/basin_loras/zimage_detangle_basin_3_r2_fp32.safetensors",
                    "★ Zero-Hook Z-Image Late DeTangle Basin 3.",
                    "Stock `LoraLoaderModelOnly` @ `-1.5 .. +1.5`.",
                    star=True,
                ),
                FileSpec(
                    "zero_hook_detangle_basins/zimage_early_detangle_basin_1_r2_fp32.safetensors",
                    loras / "z-image/basin_loras/zimage_early_detangle_basin_1_r2_fp32.safetensors",
                    "Research ablation (`Exp 45A`): Early `w2` DeTangle LoRA demonstrating `ffn_norm2` Sandwich-`RMSNorm` self-clamping.",
                    "Research comparison vs `zimage_early_spatial_counterfactual.basin.safetensors`.",
                ),
                FileSpec(
                    "zero_hook_detangle_basins/zimage_early_detangle_basin_2_r2_fp32.safetensors",
                    loras / "z-image/basin_loras/zimage_early_detangle_basin_2_r2_fp32.safetensors",
                    "Research ablation (`Exp 45A`): Early `w2` DeTangle Basin 2.",
                    "Research comparison.",
                ),
                FileSpec(
                    "zero_hook_detangle_basins/zimage_early_detangle_basin_3_r2_fp32.safetensors",
                    loras / "z-image/basin_loras/zimage_early_detangle_basin_3_r2_fp32.safetensors",
                    "Research ablation (`Exp 45A`): Early `w2` DeTangle Basin 3.",
                    "Research comparison.",
                ),
                FileSpec(
                    "micro_turbo/zimage_turbo_extracted_r1_bf16.safetensors",
                    loras / "z-image/minimal_r1/zimage_turbo_extracted_r1_bf16.safetensors",
                    "Full-weight extracted Rank-1 BF16 (`31.3 MB`) — documents high-rank full-weight boundary (`Exp 40B`).",
                    "Stock `LoraLoaderModelOnly` on `Z-Image` Base.",
                ),
                FileSpec(
                    "micro_turbo/zimage_turbo_extracted_r4_bf16.safetensors",
                    loras / "z-image/minimal_r1/zimage_turbo_extracted_r4_bf16.safetensors",
                    "Full-weight extracted Rank-4 BF16 (`47.6 MB`).",
                    "Stock `LoraLoaderModelOnly` on `Z-Image` Base.",
                ),
                FileSpec(
                    "micro_turbo/zimage_turbo_extracted_r16_bf16.safetensors",
                    loras / "z-image/minimal_r1/zimage_turbo_extracted_r16_bf16.safetensors",
                    "Full-weight extracted Rank-16 BF16 (`112.9 MB`).",
                    "Stock `LoraLoaderModelOnly` on `Z-Image` Base.",
                ),
            ],
            workflows=["dials_zimage_2d_spatial_basins.json", "dials_zimage_2d_spatial_basins_api.json"],
            script_keywords=["zimage"],
        ),
        RepoSpec(
            slug="ltx-2.5-turbo-shrink",
            title="LTX-2.5 (22B AV) — Turbo Shrink (Pre-Cliff Spatial Basins, 148 KB Acoustic Dial & 14.8s 2× HD DeRoPE)",
            family_short="LTX-2.5 (`22B` Audio-Visual)",
            base_model_label="LTX-2.5 (`22B` 48-Block Joint Audio-Visual DiT)",
            pipeline_tag="text-to-video",
            tags=["lora", "comfyui", "turbo-shrink", "detangle", "ltx-2.5", "audio-video", "derope"],
            eyeballed_pick="Pre-Cliff `B10/16/22` Spatial Basin (`+6.9%` OOD12 DINO, `14.8s` Joint `2×` HD DeRoPE!) + `148 KB` **Acoustic Dial** (`3.52 dB` locked-seed audio steering!)",
            deep_links=[
                ("Synced Slow-Mo 2× HD (1280×768) AV DeRoPE in 14.8s!", "#tab=t-derope&derope=ltx25hd"),
                ("Synced 49f→585f AV DeRoPE Player (Exp 50)", "#tab=t-derope&derope=ltx25"),
                ("12-Unseen OOD AV Clips Pareto (Exp 44B)", "#suite=ltx25_exp44b_ood12"),
                ("Live 4×4 2D Video Depth Grid (Exp 44A)", "#suite=ltx25_exp44a_2d_grid"),
            ],
            summary_bullets=[
                "**6.69× Spectral Plunge & Pre-Cliff Discovery (`Exp 37A, 43`):** LTX-2.5's Rank-450/384 AV distillation plunges `PR 117.8 → 17.6` past `B26` (and Audio `B42–47`). Placing our `5.01 MB` Spatial Basin *ahead* of the cliff (`B10/16/22`) yields `+6.9%` unseen OOD12 DINO (`26.06`) and TOP CLIP `29.51` & `tCos 0.9250` in `3.08s/clip`!",
                "**First Locked-Seed Joint Audio-Visual Acoustic Dial (`148 KB`!):** `ltx25_audio_b36_40_44.basin.safetensors` steers audio timbre/ambience (`3.52 dB` spectral spread, `SpecDiv 11.85`) on a frozen seed while keeping video crisp (`TOP lap 11.96`)!",
                "**Joint 2× Upscaled HD (`1280×768`) DeRoPE in `14.8s` (`Exp 52`):** `10×` faster than MiniMax-H3 HD DeRoPE, kills HD shimmer (`tCos +0.075`), AND *amplifies* cartwheel same-seed basin separation (`DINO 1.051×`, `PatD 1.125×`)!",
            ],
            upstream_credits="Calibrated on Lightricks `LTX-2.5` (`22B` Joint Audio-Visual DiT). Temporal DeRoPE integration built with `ComfyUI-MAINodes`.",
            files=[
                FileSpec(
                    "dials_basins/ltx25_early_b10_16_22_spatial.basin.safetensors",
                    basins / "ltx25_early_b10_16_22_spatial.basin.safetensors",
                    "★ Pre-Cliff `B10+16+22` Spatial Basin Atlas (`+6.9%` OOD12 DINO; amplifies `2×` HD DeRoPE basin separation to `1.051×`!).",
                    "`MAIDialBasinRack` (`space=spatial`, `strength=1.5`, `gate_steps=1`).",
                    star=True,
                ),
                FileSpec(
                    "dials_basins/ltx25_b32_36_40_spatial.basin.safetensors",
                    basins / "ltx25_b32_36_40_spatial.basin.safetensors",
                    "Late `B32+36+40` Detail/Lighting Spatial Atlas — stack after Pre-Cliff for 2D Video Depth Grids (`TOP CLIP 29.51`!).",
                    "`MAIDialBasinRack` (`space=spatial`, `strength=1.2`, `gate_steps=1`).",
                ),
                FileSpec(
                    "dials_basins/ltx25_audio_b36_40_44.basin.safetensors",
                    basins / "ltx25_audio_b36_40_44.basin.safetensors",
                    "★ `148 KB` Joint AV **Acoustic Dial** (`B36+40+44` Audio Stream) — `3.52 dB` locked-seed audio steering + TOP video sharpness!",
                    "`MAIDialBasinRack` (`strength=1.5`, `gate_steps=1`) stacked alongside video basin.",
                    star=True,
                ),
            ],
            workflows=["dials_ltx25_joint_av_basins.json", "dials_ltx25_joint_av_basins_api.json"],
            script_keywords=["ltx25"],
        ),
        RepoSpec(
            slug="qwen-image-2.1-turbo-shrink",
            title="Qwen-Image 2.1 — Turbo Shrink (385 KB Zero-Hook Basins Beat Hooks 1.4×–6.0× & 2D Spatial)",
            family_short="Qwen-Image 2.1 (`32-Blk` Pre-Norm)",
            base_model_label="Qwen-Image 2.1 (`32-Block` Pre-Norm Zero-Shift DiT)",
            pipeline_tag="text-to-image",
            tags=["lora", "comfyui", "turbo-shrink", "detangle", "qwen-image", "zero-hook"],
            eyeballed_pick="`385 KB` Zero-Hook DeTangle Basins (BEATS explicit hooks `1.4×–6.0×` at `1K`, `16:9` & `2K` + TOP OOD CLIP `29.81`!)",
            deep_links=[
                ("20 Unseen OOD Prompts Pareto (Exp 49B — Fixes BOULANGEERIE Typo!)", "#suite=qwen21_exp49b_ood20"),
                ("385 KB Zero-Hook DeTangle 8-Corners (Exp 49A)", "#suite=qwen21_exp49a_detangle_0hook"),
                ("16:9 & 2K Scaling — 0-Hook Beats Hooks 2.05×–4.9× (Exp 53)", "#suite=qwen21_exp53_16x9_2k"),
                ("Live 4×4 2D Depth Grid (Exp 47B)", "#suite=qwen21_exp47b_2d_grid"),
            ],
            summary_bullets=[
                "**Pre-Norm vs Sandwich-`RMSNorm` Architectural Proof (`Exp 49, 53`):** Because Qwen-Image 2.1 uses clean Pre-Norm blocks (no post-MLP `ffn_norm2` RMSNorm clamp!), on **locked-seed 8-corner steering** our **`385 KiB` Zero-Hook DeTangle Kohya LoRAs** (`R² 0.996`, `SNR 15.8×`) **BEAT explicit `MAIDialBasinRack` hooks `1.4×–6.0×`** across `1024px`, `16:9` (`DINO 6.73 vs 5.16`), AND `2K` (`2.05×` DINO, `4.9×` LumD, `20/20` spotless `1:1` crops)! *(Practical tip: keep LoRA strengths fixed across seeds for `1.00×` steady speed `4.32s`; randomizing LoRA strengths every seed triggers ComfyUI full-model re-patching!)*",
                "**Fixes Base Typography Typos:** On 20 unseen OOD prompts (`Exp 49B`, 20s non-collapsed base), `+2D Spatial` (`0.00s` overhead) fixes Base `BOULANGEERIE` typo to crisp `BOULANGERIE 1924`, while `385 KiB` 0-Hook hits **TOP OOD CLIP `29.81`**!",
            ],
            upstream_credits="Calibrated on Alibaba / Qwen `Qwen-Image 2.1` (`32-Block` Pre-Norm DiT).",
            files=[
                FileSpec(
                    "zero_hook_detangle_basins/qwen21_detangle_basin_1_r2_fp32.safetensors",
                    loras / "qwen-image-2.1/basin_loras/qwen21_detangle_basin_1_r2_fp32.safetensors",
                    "★ Zero-Hook Qwen 2.1 DeTangle Basin 1 (`385 KB`, BEATS explicit hooks `1.4×–6.0×` at `1K/16:9/2K`, TOP CLIP `29.81`!).",
                    "Stock `LoraLoaderModelOnly` @ `-1.5 .. +1.5` (ZERO custom hooks!).",
                    star=True,
                ),
                FileSpec(
                    "zero_hook_detangle_basins/qwen21_detangle_basin_2_r2_fp32.safetensors",
                    loras / "qwen-image-2.1/basin_loras/qwen21_detangle_basin_2_r2_fp32.safetensors",
                    "★ Zero-Hook Qwen 2.1 DeTangle Basin 2.",
                    "Stock `LoraLoaderModelOnly` @ `-1.5 .. +1.5`.",
                    star=True,
                ),
                FileSpec(
                    "zero_hook_detangle_basins/qwen21_detangle_basin_3_r2_fp32.safetensors",
                    loras / "qwen-image-2.1/basin_loras/qwen21_detangle_basin_3_r2_fp32.safetensors",
                    "★ Zero-Hook Qwen 2.1 DeTangle Basin 3.",
                    "Stock `LoraLoaderModelOnly` @ `-1.5 .. +1.5`.",
                    star=True,
                ),
                FileSpec(
                    "dials_basins/qwen21_early_spatial.basin.safetensors",
                    basins / "qwen21_early_spatial.basin.safetensors",
                    "Early-Depth `4×4` Spatial Basin Atlas (`3.36×` Early/Late clockmaker separation, `0.00s` overhead).",
                    "`MAIDialBasinRack` (`space=spatial`, `strength=1.5`, `gate_steps=1`).",
                ),
                FileSpec(
                    "dials_basins/qwen21_late_spatial.basin.safetensors",
                    basins / "qwen21_late_spatial.basin.safetensors",
                    "Late-Depth `4×4` Spatial Basin Atlas — stack after Early for 2D grids & typo-fixing OOD steering!",
                    "`MAIDialBasinRack` (`space=spatial`, `strength=1.5`, `gate_steps=1`).",
                ),
            ],
            workflows=["dials_qwen21_2d_spatial_basins.json", "dials_qwen21_2d_spatial_basins_api.json"],
            script_keywords=["qwen21"],
        ),
        RepoSpec(
            slug="flux2-klein-9b-turbo-shrink",
            title="FLUX.2-Klein-9B — Turbo Shrink (481 KB Zero-Hook Basins Beat Hooks 1.6×–6.6× & Hybrid 2D Spatial)",
            family_short="FLUX.2-Klein (`9B` 8D+24S)",
            base_model_label="FLUX.2-Klein-9B (`8` Double-Stream + `24` Single-Stream Hybrid Pre-Norm DiT)",
            pipeline_tag="text-to-image",
            tags=["lora", "comfyui", "turbo-shrink", "detangle", "flux2", "zero-hook"],
            eyeballed_pick="`481 KB` Zero-Hook DeTangle Basins (BEATS explicit hooks `1.6×–6.6×` + TOP OOD CLIP `29.83`!) & Hybrid Double+Single 2D Spatial (`2K` DINO `22.07`!)",
            deep_links=[
                ("9th Master OOD Panel — 20 Unseen Prompts Pareto (Exp 55B)", "#suite=flux2_exp55b_ood20"),
                ("481 KB Zero-Hook DeTangle 8-Corners (Exp 54C)", "#suite=flux2_exp54c_detangle_0hook"),
                ("16:9 & 2K Spotless 1:1 Crops (Exp 55C)", "#suite=flux2_exp55c_16x9_2k"),
                ("Hybrid Double × Single 4×4 2D Grid (Exp 54B2)", "#suite=flux2_exp54b2_2d_grid"),
            ],
            summary_bullets=[
                "**9th Master OOD Panel — Completes ALL 8 LIVE DiT Backbones (`Exp 54–55`, `2,864` total unseen items!):** Confirms the Pre-Norm law on a 2nd independent family: on **locked-seed 8-corner steering**, our **`481 KiB` Zero-Hook DeTangle Kohya LoRAs** (`R² 0.999`) **BEAT explicit `MAIDialBasinRack Single` hooks `1.6×–6.6×`** (`clockmaker DINO 6.10 vs 2.00`, `LumD 2.06 vs 0.31`), and on 20 unseen OOD prompts hit **TOP OOD CLIP `29.83`** (4th straight family where 0-Hook tops CLIP!).",
                "**Fixes Base Typography & Scales to `2K` (`Exp 55B–C`):** `+2D Spatial (g=3)` fixes Base `BOLLANGERIE` typo to crisp `BOULANGERIE 1924` (2nd straight family!), hits `2K DINO 22.07 / PatD 53.19 / LumD 62.15`, and flips the Pacific pier & sea stacks cleanly left↔right with `20/20` spotless `1:1` crops (`lap 25.20 > Base 21.67`)!",
            ],
            upstream_credits="Calibrated on Black Forest Labs `FLUX.2-Klein-9B` (`8D+24S` Hybrid DiT).",
            files=[
                FileSpec(
                    "zero_hook_detangle_basins/flux2_klein_detangle_basin_1_r2_fp32.safetensors",
                    loras / "flux2-klein-9b-basin-loras/flux2_klein_detangle_basin_1_r2_fp32.safetensors",
                    "★ Zero-Hook FLUX.2-Klein DeTangle Basin 1 (`481 KB`, BEATS explicit hooks `1.6×–6.6×`, TOP OOD CLIP `29.83`!).",
                    "Stock `LoraLoaderModelOnly` @ `-1.5 .. +1.5` (ZERO custom hooks!).",
                    star=True,
                ),
                FileSpec(
                    "zero_hook_detangle_basins/flux2_klein_detangle_basin_2_r2_fp32.safetensors",
                    loras / "flux2-klein-9b-basin-loras/flux2_klein_detangle_basin_2_r2_fp32.safetensors",
                    "★ Zero-Hook FLUX.2-Klein DeTangle Basin 2.",
                    "Stock `LoraLoaderModelOnly` @ `-1.5 .. +1.5`.",
                    star=True,
                ),
                FileSpec(
                    "zero_hook_detangle_basins/flux2_klein_detangle_basin_3_r2_fp32.safetensors",
                    loras / "flux2-klein-9b-basin-loras/flux2_klein_detangle_basin_3_r2_fp32.safetensors",
                    "★ Zero-Hook FLUX.2-Klein DeTangle Basin 3.",
                    "Stock `LoraLoaderModelOnly` @ `-1.5 .. +1.5`.",
                    star=True,
                ),
                FileSpec(
                    "dials_basins/flux2_klein_double_spatial.basin.safetensors",
                    basins / "flux2_klein_double_spatial.basin.safetensors",
                    "★ Double-Stream `4×4` Spatial Basin Atlas — global framing, pier flip & zoom (`2K DINO 22.07`!).",
                    "`MAIDialBasinRack` (`space=spatial`, `strength=1.5`, `gate_steps=3`).",
                    star=True,
                ),
                FileSpec(
                    "dials_basins/flux2_klein_single_spatial.basin.safetensors",
                    basins / "flux2_klein_single_spatial.basin.safetensors",
                    "Single-Stream `4×4` Spatial Basin Atlas — stack after Double-Stream for Hybrid 2D grids!",
                    "`MAIDialBasinRack` (`space=spatial`, `strength=1.5`, `gate_steps=3`).",
                ),
            ],
            workflows=["dials_flux2_klein_hybrid_2d_basins.json", "dials_flux2_klein_hybrid_2d_basins_api.json"],
            script_keywords=["flux2"],
        ),
    ]


def build_methodology_md(namespace: str, space_slug: str) -> str:
    space_url = f"https://huggingface.co/spaces/{namespace}/{space_slug}"
    paper_tables = (STUDY_DIR / "PAPER_SUMMARY_TABLES.md").read_text(encoding="utf-8")
    return f"""# ⚡ Turbo Shrink — Complete White-Box Methodology, Story & Quantitative Ledger

> **Interactive Visual Proof:** Every single claim, contact sheet, 1:1 crop, and slow-motion HD video clip below can be wiped side-by-side in the **[Turbo Shrink Interactive A/B Space]({space_url})** (click Tab 5 `📖 Methodology, Story & Recipes` or any `#suite=...` deep link).

## 1. Origin Story: How a 9 MB SVD Trick Cracked Few-Step Diffusion

This research arc started from **PotatoForge's** observation that blindly SVD-truncating a `1.2 GB` Rank-128 MOSS-Image Turbo LoRA down to Rank 1 (`~4.7 MB` BF16 / `~9 MB` FP32) with zero retraining still generates sharp 4-step images.

Why does a single rank-1 vector per layer turn a 50-step flow-matching DiT into a 4-step generator — and why does it simultaneously collapse visual variety?

1. **Few-step distillation is ultra-low-rank vector-field surgery, not visual knowledge storage.** The base DiT already knows how to draw everything. To collapse 50 steps down to 4 steps at CFG 1.0, the adapter only needs to bake in the prompt-conditioned CFG gain and recalibrate step velocity into giant secant leaps.
2. **Mode collapse is the geometric cheat code.** You cannot take 4 straight leaps across a curved, branching probability tree without averaging branches into blurry mush. Reverse-KL distillation (DMD/DMD2/eDMD) prunes low-probability branches and funnels every seed down the steepest canonical mode — which is a **Rank-1 late-block projection problem**!
3. **White-Box Surgery vs Black-Box Papers (`ReSeed` & `ReDiverse`):** Late-2026 papers (`ReSeed`, `ReDiverse`) diagnosed the Step-1 intermediate participation-ratio cliff on black-box merged models, but required either 25 slow teacher runs per prompt (`ReDiverse-TF`), backprop fine-tuning that hurts sharpness (`ReDiverse-FT`), or 8,000 prompt-noise pairs (`ReSeed`) — and only restored passive RNG. By dissecting the explicit low-rank weight deltas (`ΔW = B A`) directly, we solve all four bottlenecks with **zero backprop, zero teacher passes at inference, sub-1 MB to 22 MB weights, and active fixed-seed basin navigation**.

## 2. The 9 Core Methodologies Included in This Collection

1. **Late-Block Rank-1 Pruning ("Plato's Key"):** Across all 10 DiT families, early blocks remain high-rank while late blocks (`72%–97%` depth) plunge to `PR ≈ 1.0–1.8`. Pruning early blocks + excess rank shrinks standalone `847 MB – 1.96 GB` Turbo LoRAs `32×–2,213×` down to **`383 KB – 22 MB`** (and on full-weight checkpoints like Krea 2, SVD extracts a `9.1–31 MB` LoRA delta for `krea-2-raw`, which still requires loading the full `krea-2-raw` base checkpoint). *Honest Latency Note:* once ComfyUI merges a LoRA into a BF16 checkpoint (`LoraLoader`), steady per-step sampling speed is `~1.00×` regardless of LoRA size (the wins are disk/download footprint, instant switching, and quality/diversity); live wall-clock speedups come from **step reduction** (`12s→4s/5s`, `8s→4s`, `25s→5s`) or avoiding Rank-128 unmerged dynamic hooks on quantized `int8_convrot` models (`1.44×–1.82×`).
2. **Exact Single-Scalar `M`-Unclamp (`Exp 4C`, `rel_L2 = 0.000000`):** Decomposing Step-1 AdaLN input into `h = S [shift(σ)] + M [global spatial mean] + D [per-token deviation]` proves ONE single scalar per layer (`M`) is both necessary and sufficient for 100% of Turbo mode collapse on shift-AdaLN DiTs (`MOSS`, `MiniMax-H3`, `Pika`, `Krea 2`). Dialing `M ∈ [0, 0.25]` recovers 82% of Teacher diversity with **0 extra NFEs**.
3. **Zero-Shift Architecture Boundary & SwiGLU-Only Sub-1 MB Discovery (`Exp 18, 58`):** Zero-shift NextDiTs (`Ideogram 4.6`, `Z-Image`, `Qwen-Image 2.1`) have no AdaLN shift vector. On Ideogram 4.6, keeping unbalanced `adaln_modulation` causes RMSNorm gain cloning on 4s Pure; dropping `adaln` and keeping **24 Rank-1 SwiGLU layers (`B22–33 w1+w3`, `819.6 KB`, `1,033×` smaller)** **cures cloning**, fixes `Native 4s`'s `OPEE` typo, and beats the `847 MB` full LoRA on Teacher fidelity (`vsTea 14.53` 4s / `10.24` 5s Graft) at `1.59s` (`2.97×` faster than 12s Native, `~1.00×` same speed as merged 4s BF16)!
4. **Step-1 Quality Grafting (`4s R1 → 8s R4 / Native Base`):** Run the tiny 4-step micro-LoRA on Step 1 only, then hand off Steps 2–5 to a crisp 8-step R4 LoRA or the untouched Native Base. Runs `~2.0–2.5×` faster than 12s Native (just +1 step over merged 4s), sharper than 4s Full & 6s Pika, eliminates anatomy/text errors, and preserves 100% of Creator Style LoRAs/LoKrs (`0%` dilution!).
5. **Counterfactual & Cross-Turbo 2D Depth-Factorized Basins:** Extract μ-orthogonalized `4×4` resolution-agnostic spatial subspaces at two separate depths: **Early blocks = Camera, Pose & Coastline Geometry**; **Late blocks = Studio Lighting, Wardrobe & Finish**. Flipping `(±1, ±1, ±1)` on a locked seed deterministically visits 8–16 sharp local minima from `1024px` up to `9.44 MP` & `22B` AV video.
6. **Closed-Form Zero-Hook Self-Gating DeTangle Kohya LoRAs (`265–529 KB`):** Solve `min_A ‖(B A) X_step1 − Y_basin‖² + λ_null ‖(B A) X_steps2..N‖² + λ_ridge ‖A‖²` in closed form (zero backprop!). Exports plain FP32 Rank-2 Kohya `.safetensors` files that fire on Step 1 and self-silence `5×–80×` on Steps 2–N inside stock `LoraLoaderModelOnly`. On Pre-Norm DiTs (`Qwen-Image 2.1`, `FLUX.2-Klein-9B`), they even beat explicit hooks `1.4×–6.6×`!
7. **Three Spectral Adapter Regimes (`Exp 24A, 29A, 51B`):** On the same backbone, Turbo LoRAs collapse late blocks (`PR ≈ 1.2`), Anti-Distill Training Adapters lock onto the **exact same `v1` detector (`13–31σ`)** with an **orthogonal `u1`** (redirection, not negation), and Creator Style LoRAs/LoKrs expand late rank up to `PR = 896` (`518×` higher).
8. **Temporal DeRoPE × Micro-Turbo & Same-Seed Basins (`Exp 33, 34, 41A, 46A, 50, 52`):** Adaptive high-jerk temporal dilation & recovery paired with `21–35 MB` micro-LoRAs, HyperFlow 14B, and same-seed basins un-smears mid-air cartwheels & sword arcs up to `+30.9%` in native HD `1280×704` (H3) and `1280×768` Joint 2× AV HD in `14.8s` (LTX-2.5) while keeping `0.92×–1.15×` basin separation.
9. **Extreme `2s / 3s` Curvature Solvers & L1-Regression-vs-DMD Proof (`Exp 59, 60, 61`):** On exact-nested flow schedules (`IG 4.6`), pushing 2s `σ_mid` UP (`0.83 → 0.888`) + Flow Adams–Bashforth + Plato's-Key circuit splits beats 847 MB Full at 3s zero-train; Path 2 (`Exp 61`) empirically confirms why reverse-KL/DMD is necessary for crisp textures: pure L1/Charbonnier secant regression matches 12s lighting/layout (`3s CLIP 30.03, vsTea 14.85`) but averages fine details into matte haze (`lap 13.5–14.5`) and foggy 2s pastels (intentionally excluded from recommended download weights, kept in the Space as an interactive proof!).

---

{paper_tables}
"""


def build_shared_collection_banner(
    namespace: str,
    space_slug: str,
    all_repos: list[RepoSpec],
    current_slug: str,
) -> str:
    space_url = f"https://huggingface.co/spaces/{namespace}/{space_slug}"
    rows = []
    for r in all_repos:
        marker = "**👉 THIS REPO**" if r.slug == current_slug else f"[{r.slug}](https://huggingface.co/{namespace}/{r.slug})"
        rows.append(f"| {r.family_short} | {marker} | {r.eyeballed_pick} |")
    table = "\n".join(rows)
    return f"""> ## ⚡ Part of the **Turbo Shrink** Hugging Face Collection
>
> **Interactive Visual Proof (Wipe Sliders + Slow-Mo HD Video + Full Methodology):**
> 👉 **[Open the Turbo Shrink Interactive A/B Space]({space_url})** · 📖 **[Read Full Methodology Tab]({space_url}#tab=t-method)** · 🛠️ **[ComfyUI-Dials](https://github.com/matlowai/ComfyUI-Dials)** · 🔬 **[DeTangle Research Code](https://github.com/matlowai/DeTangle)**

| Model Family | Collection Repo | ★ Most Promising Eyeballed Picks |
|---|---|---|
{table}
"""


def build_repo_readme(
    repo: RepoSpec,
    all_repos: list[RepoSpec],
    namespace: str,
    space_slug: str,
    staged_files: list[tuple[FileSpec, int]],
    staged_workflows: list[str],
    staged_scripts: list[str],
) -> str:
    space_url = f"https://huggingface.co/spaces/{namespace}/{space_slug}"
    tags_yaml = "\n".join(f"- {t}" for t in repo.tags)
    banner = build_shared_collection_banner(namespace, space_slug, all_repos, repo.slug)

    deep_link_lines = "\n".join(
        f"- **[{lbl}]({space_url}{frag})**" for lbl, frag in repo.deep_links
    )
    bullet_lines = "\n".join(f"- {b}" for b in repo.summary_bullets)

    file_rows = []
    for fs, sz in staged_files:
        star_badge = "★ " if fs.star else ""
        file_rows.append(f"| {star_badge}`{fs.rel_dst}` | **{fmt_size(sz)}** | {fs.note} | {fs.recipe} |")
    file_table = "\n".join(file_rows)

    wf_block = ""
    if staged_workflows:
        wf_list = "\n".join(f"- `workflows/{w}`" for w in staged_workflows)
        wf_block = f"""
## Ready-to-Drop ComfyUI Workflows

Drop any of the included JSON graphs straight into ComfyUI (requires [`ComfyUI-Dials`](https://github.com/matlowai/ComfyUI-Dials) & `ComfyUI-MAINodes` for `MAIDialTurboUnclamp` / `MAIDialBasinRack`; **Zero-Hook DeTangle** & **Sub-1 MB / Micro-Turbo** `.safetensors` files also load directly in vanilla `LoraLoaderModelOnly` with zero custom nodes!):

{wf_list}
"""

    sc_block = ""
    if staged_scripts:
        sc_list = "\n".join(f"- `scripts/{s}`" for s in staged_scripts)
        sc_block = f"""
## Reproducible Research & Extraction Scripts (`{len(staged_scripts)}` Files)

All Python scripts used to inspect, prune/extract, compile, and benchmark the weights in this repository are included directly under `scripts/` (full `83`-script study archive also lives inside the companion Space's `scripts/` folder and [`matlowai/DeTangle`](https://github.com/matlowai/DeTangle)):

{sc_list}
"""

    return f"""---
license: other
license_name: inherits-upstream-base-and-adapter-license
pipeline_tag: {repo.pipeline_tag}
tags:
{tags_yaml}
---

# {repo.title}

{banner}

## 🔍 Inspect Pixels Before Downloading (Direct Interactive Space Links)

{deep_link_lines}

## Highlights & Eyeball-Verified Findings

{bullet_lines}

## Included Weights & Recipes (`{len(staged_files)}` Verified Files)

| File | Size | What It Is & Eyeball Verdict | ComfyUI Usage Recipe |
|---|---:|---|---|
{file_table}
{wf_block}{sc_block}
## Complete Methodology & Quantitative Tables

Every weight in this repo was produced via deterministic white-box SVD pruning, closed-form `DeTangle` activation refitting, or exact-nested secant distillation — **zero black-box guesswork**.
- Read the complete study writeup, equations, and cross-family quantitative tables right in **[`METHODOLOGY.md`](./METHODOLOGY.md)** or interactively in **[Tab 5 of the Turbo Shrink Space]({space_url}#tab=t-method)**.

## Upstream Attribution & License

- **Target Base Architecture:** {repo.base_model_label}
- **Provenance:** {repo.upstream_credits}
- **License Note:** All pruned/extracted micro-LoRAs and calibrated basin files are research derivatives and inherit the license terms of their respective upstream base models and source distillation adapters.
"""


def stage_file(src: Path, dst: Path, hardlink: bool) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if hardlink:
        try:
            dst.hardlink_to(src)
        except OSError:
            shutil.copy2(src, dst)
    else:
        shutil.copy2(src, dst)
    return src.stat().st_size


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage the complete 'Turbo Shrink' Hugging Face Collection locally.")
    parser.add_argument("--namespace", type=str, default="MATLOWAI", help="Hugging Face username or org for Collection links (default: MATLOWAI)")
    parser.add_argument("--space-slug", type=str, default="turbo-shrink", help="Hugging Face Static Space repo name (default: turbo-shrink)")
    parser.add_argument("--curation", type=str, default="", help="Optional hf_curation.json to hide any flagged arms/suites from the Space")
    parser.add_argument("--out", type=str, default="", help="Output staging directory (defaults to $DETANGLE_TURBO_OUT/hf_collection_staging)")
    parser.add_argument("--hardlink", action="store_true", help="Hardlink media & weights on same filesystem (instant, zero extra disk space!)")
    parser.add_argument("--skip-space", action="store_true", help="Only stage model repos (skip rebuilding Static Space)")
    args = parser.parse_args()

    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    stage_root = Path(args.out) if args.out else (turbo_out / "hf_collection_staging")

    if stage_root.exists():
        shutil.rmtree(stage_root)
    stage_root.mkdir(parents=True, exist_ok=True)

    # 1. Stage Interactive Static Space (ALL models + ALL methodologies + ALL clean research scripts!)
    space_dir = stage_root / f"space-{args.space_slug}"
    space_bytes = 0
    all_study_scripts = sorted(STUDY_DIR.glob("*.py"))
    if not args.skip_space:
        cmd = [sys.executable, str(STUDY_DIR / "export_hf_space.py"), "--out", str(space_dir)]
        if args.curation:
            cmd += ["--curation", args.curation]
        if args.hardlink:
            cmd += ["--hardlink"]
        print(f"[STAGE 1/2] Building Interactive Static Space -> {space_dir}")
        subprocess.run(cmd, check=True)
        # Copy all clean Python study/tooling scripts into space/scripts/
        sp_scripts = space_dir / "scripts"
        sp_scripts.mkdir(parents=True, exist_ok=True)
        sc_idx = ["# Turbo Shrink — Complete Research & Tooling Scripts\n",
                  f"All `{len(all_study_scripts)}` Python scripts used across the 88-experiment Turbo Shrink, Micro-LoRA Basins & Fast HD Motion De-Smear study:\n"]
        for sp in all_study_scripts:
            stage_file(sp, sp_scripts / sp.name, hardlink=False)
            sc_idx.append(f"- [`{sp.name}`](./{sp.name}) ({fmt_size(sp.stat().st_size)})")
        (sp_scripts / "README.md").write_text("\n".join(sc_idx) + "\n", encoding="utf-8")
        (space_dir / "METHODOLOGY.md").write_text(build_methodology_md(args.namespace, args.space_slug), encoding="utf-8")
        for doc_nm in ("MOTION_XRAY_AND_ROUNDTRIP_LAB_NOTES.md", "AGENTIC_REF_CLEANER_ROADMAP.md"):
            doc_p = STUDY_DIR / doc_nm
            if doc_p.is_file():
                stage_file(doc_p, space_dir / doc_nm, hardlink=False)
        space_bytes = sum(p.stat().st_size for p in space_dir.rglob("*") if p.is_file())

    # 2. Stage all 8 per-family Model Repos
    print(f"\n[STAGE 2/2] Staging ALL 8 Turbo Shrink Model Repos -> {stage_root}")
    repos = build_repo_specs(models_root, turbo_out)
    methodology_md = build_methodology_md(args.namespace, args.space_slug)

    summary_rows = []
    total_weight_files = 0
    total_weight_bytes = 0
    missing_required: list[str] = []

    for repo in repos:
        rdir = stage_root / repo.slug
        rdir.mkdir(parents=True, exist_ok=True)
        staged_files: list[tuple[FileSpec, int]] = []
        r_bytes = 0

        for fs in repo.files:
            if not fs.src.is_file():
                if fs.optional:
                    continue
                missing_required.append(f"{repo.slug}: {fs.src}")
                continue
            sz = stage_file(fs.src, rdir / fs.rel_dst, args.hardlink)
            staged_files.append((fs, sz))
            r_bytes += sz
            total_weight_files += 1
            total_weight_bytes += sz

        staged_wfs: list[str] = []
        wf_roots = (dials_examples_dir(), mainodes_examples_dir(), mainodes_examples_dir() / "dials")
        for wf in repo.workflows:
            wsrc = next((r / wf for r in wf_roots if (r / wf).is_file()), None)
            if wsrc is not None:
                stage_file(wsrc, rdir / "workflows" / wf, hardlink=False)
                staged_wfs.append(wf)

        staged_scripts: list[str] = []
        for sp in all_study_scripts:
            nm = sp.name
            if nm in SHARED_CORE_SCRIPTS or any(kw in nm for kw in repo.script_keywords):
                stage_file(sp, rdir / "scripts" / nm, hardlink=False)
                staged_scripts.append(nm)

        (rdir / "METHODOLOGY.md").write_text(methodology_md, encoding="utf-8")
        if repo.slug == "minimax-h3-turbo-shrink":
            for doc_nm in ("MOTION_XRAY_AND_ROUNDTRIP_LAB_NOTES.md", "AGENTIC_REF_CLEANER_ROADMAP.md"):
                doc_p = STUDY_DIR / doc_nm
                if doc_p.is_file():
                    stage_file(doc_p, rdir / doc_nm, hardlink=False)
        readme = build_repo_readme(repo, repos, args.namespace, args.space_slug, staged_files, staged_wfs, staged_scripts)
        (rdir / "README.md").write_text(readme, encoding="utf-8")

        summary_rows.append({
            "slug": repo.slug,
            "family": repo.family_short,
            "weights": len(staged_files),
            "workflows": len(staged_wfs),
            "scripts": len(staged_scripts),
            "bytes": r_bytes,
            "eyeballed_pick": repo.eyeballed_pick,
        })
        print(f"  ✓ {repo.slug:32s} | {len(staged_files):2d} weights ({fmt_size(r_bytes):>9s}) | {len(staged_wfs)} workflows | {len(staged_scripts):2d} scripts")

    assert not missing_required, f"Missing required weight files:\n" + "\n".join(missing_required)

    # 3. Write Collection Overview + Dry-Run Upload Script (NEVER auto-run!)
    space_url = f"https://huggingface.co/spaces/{args.namespace}/{args.space_slug}"
    ov_lines = [
        "# ⚡ Turbo Shrink — Hugging Face Collection Overview (LOCAL STAGING)",
        "",
        f"**Staged Path:** `{stage_root}`",
        f"**Target Namespace:** `{args.namespace}` (change anytime via `--namespace <org_or_user>`)",
        f"**Interactive Static Space:** `{space_dir.name}` (`{fmt_size(space_bytes)}`) → `{space_url}`",
        f"**Total Staged Model Weights:** `{total_weight_files}` `.safetensors` files across `{len(repos)}` model repos (`{fmt_size(total_weight_bytes)}`)",
        f"**Grand Total (Space + All 8 Repos):** `{fmt_size(space_bytes + total_weight_bytes)}`",
        "",
        "## Suggested Hugging Face Collection Blurb (Paste into HF Collection UI)",
        "",
        "> **Turbo Shrink** — Sub-1 MB to 22 MB micro-pruned Turbo LoRAs, single-scalar `M`-unclamping, Step-1 Quality Grafts, 2D Depth-Factorized Spatial Basins, `265–529 KB` Zero-Hook DeTangle Kohya LoRAs, and HD Temporal DeRoPE video recipes across **10 DiT families** (Ideogram 4.6, MiniMax-H3, MOSS-Image, Krea 2, Z-Image, LTX-2.5 AV, Qwen-Image 2.1, FLUX.2-Klein-9B). Explore every A/B wipe slider, slow-mo video, and the full white-box methodology live in the companion Interactive Space!",
        "",
        "## Staged Repositories",
        "",
        "| Repo Slug | Family | Weights | Workflows | Size | ★ Eyeballed Highlights |",
        "|---|---|---:|---:|---:|---|",
    ]
    for sr in summary_rows:
        ov_lines.append(
            f"| `{sr['slug']}` | {sr['family']} | {sr['weights']} | {sr['workflows']} | {fmt_size(sr['bytes'])} | {sr['eyeballed_pick']} |"
        )
    (stage_root / "COLLECTION_OVERVIEW.md").write_text("\n".join(ov_lines) + "\n", encoding="utf-8")

    # Dry-run upload script (requires explicit user approval before running!)
    sh_lines = [
        "#!/usr/bin/env bash",
        "# DRY-RUN UPLOAD TEMPLATE — Review carefully before executing!",
        f"# Namespace: {args.namespace} | Space: {args.space_slug}",
        "set -euo pipefail",
        f'STAGE="{stage_root}"',
        f'NS="{args.namespace}"',
        "",
        "# 1. Create & upload Interactive Static Space:",
        f'hf repo create "$NS/{args.space_slug}" --repo-type space --space-sdk static --exist-ok',
        f'hf upload "$NS/{args.space_slug}" "$STAGE/space-{args.space_slug}" . --repo-type space',
        "",
        "# 2. Create & upload all 8 Turbo Shrink Model Repos:",
    ]
    for repo in repos:
        sh_lines += [
            f'hf repo create "$NS/{repo.slug}" --repo-type model --exist-ok',
            f'hf upload "$NS/{repo.slug}" "$STAGE/{repo.slug}" . --repo-type model',
        ]
    sh_lines += [
        "",
        "# 3. Then group the Space + all 8 model repos into one 'Turbo Shrink' Collection in the HF UI (or via HfApi.create_collection)!",
    ]
    up_sh = stage_root / "UPLOAD_COMMANDS.sh"
    up_sh.write_text("\n".join(sh_lines) + "\n", encoding="utf-8")
    up_sh.chmod(0o755)

    (stage_root / "manifest.json").write_text(
        json.dumps(
            {
                "namespace": args.namespace,
                "space_slug": args.space_slug,
                "space_bytes": space_bytes,
                "total_weight_files": total_weight_files,
                "total_weight_bytes": total_weight_bytes,
                "repos": summary_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        f"\n[TURBO SHRINK COLLECTION STAGED] {stage_root}\n"
        f"  Interactive Space : {fmt_size(space_bytes)} (`space-{args.space_slug}`)\n"
        f"  8 Model Repos     : {total_weight_files} weights ({fmt_size(total_weight_bytes)})\n"
        f"  Grand Total       : {fmt_size(space_bytes + total_weight_bytes)} (ZERO uploaded — local staging only!)\n"
        f"  Preview Space     : python -m http.server 8782 --bind 127.0.0.1 --directory {space_dir}"
    )


if __name__ == "__main__":
    main()
