#!/usr/bin/env python3
"""Exp 3B: True Minimum-Size Rank-1 Block & Projection Pruning + Step-1 Diversity Tricks.

Runs the exact same minimum-size circuit sweep on BOTH:
  - 8-step DMD2 (`lodestones_kromoss_8step_dmd2_lora` on `kromoss_int8_convrot`, 8 steps)
  - 4-step Euler DMD (`akhaliq/moss_image_sft_4step_v2.0` on `moss_image_sft_deband_int8_convrot`, 4 steps)

Tests:
  1. Block pruning at Rank 1: B00-41 (9.4/4.7 MB) -> B18-41 (5.4/2.7 MB) -> B21-41 (4.7/2.35 MB)
     -> B25-41 (3.8/1.9 MB) -> B28-41 (3.1/1.55 MB) -> B30-41 (2.7/1.35 MB) -> B33-41 (2.0/1.0 MB).
  2. Projection pruning inside B21-41 at Rank 1:
     `ffn_only` (~2.5/1.25 MB), `ffn_q` (~3.1/1.55 MB), `attn_only` (~2.2/1.1 MB).
  3. Dream minimal combos: `r1_B21_41 + s1_scale_05` and `r1_B25_41 + s1_scale_05` (exact 0 extra NFEs).

Evaluates on 4 diagnostic prompts including ultra-detailed `clockmaker` and text sentinel `cafe_sign`,
plus `sky` banding sentinel (4 seeds `5001..5004` + 2 sky seeds), and writes full contact sheets.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import metrics
from moss_turbo_pipe import FactoredMossLora, LoraPolicy, MossTurboPipe, env_path

PROMPTS: List[Tuple[str, str]] = [
    ("knight", "An ornate medieval knight standing in a misty pine forest at dawn, cinematic film still."),
    ("cat_cafe", "A tabby cat sleeping on a stack of vintage books beside a sunlit cafe window, shallow depth of field photograph."),
    ("clockmaker", "A medium-wide 35mm film photograph of an elderly bearded horologist wearing brass magnifying loupes and a worn leather apron, carefully adjusting a tiny golden escapement gear inside an open antique pocket watch at a cluttered mahogany workbench; warm tungsten banker's lamp on the left casting dramatic chiaroscuro shadows across scattered brass calipers, glass domes, blueprints, and dozens of wall pendulum clocks ticking in a dim dust-mote-filled European workshop, shallow depth of field, crisp film grain."),
    ("cafe_sign", "A sunlit street-level photograph of a cozy corner coffee shop storefront with a dark green wooden chalkboard sign outside clearly reading 'OPEN 24H' and 'FLAT WHITE $4.50' in crisp white chalk lettering, warm interior glow visible through tall glass windows, potted olive tree by the brass doorway."),
]
SENTINELS: List[Tuple[str, str]] = [
    ("sky", "A vast, calm cloudless sky fading smoothly from pale gold near the horizon to deep cerulean blue at the top, minimalist landscape."),
]

# Exact per-projection parameter counts at Rank 1 in MOSS (D=3072, ffn_dim=8192, ffn_up_gate=16384):
PROJ_R1_PARAMS = {
    "q": 3072 + 3072,
    "k": 3072 + 3072,
    "v": 3072 + 3072,
    "o": 3072 + 3072,
    "ffn_up_gate": 3072 + 16384,
    "ffn_down": 8192 + 3072,
}


def footprint_mb(min_blk: int, projs: Set[str], rank: int = 1, n_blocks: int = 42) -> Tuple[float, float]:
    n_blk = max(0, n_blocks - min_blk)
    params = n_blk * rank * sum(PROJ_R1_PARAMS[p] for p in projs)
    return params * 4 / (1024 * 1024), params * 2 / (1024 * 1024)


def make_pruned_policy(
    name: str,
    min_blk: int,
    projs: Set[str],
    rank_mode: str = "r1",
    s1_scale: float = 1.0,
) -> LoraPolicy:
    def cfn(step_idx: int, blk: int, proj: str) -> Tuple[float, str]:
        if blk < min_blk or proj not in projs:
            return 0.0, "none"
        sc = s1_scale if step_idx == 0 else 1.0
        return sc, rank_mode
    return LoraPolicy(name=name, gate_steps=1, custom_fn=cfn)


def run_suite(
    tag: str,
    unet_rel: str,
    lora_rel: str,
    steps: int,
    out_dir: Path,
    seeds: Sequence[int],
) -> Dict:
    t0 = time.time()
    all_projs = {"q", "k", "v", "o", "ffn_up_gate", "ffn_down"}
    ffn_only = {"ffn_up_gate", "ffn_down"}
    ffn_q = {"ffn_up_gate", "ffn_down", "q"}
    attn_only = {"q", "k", "v", "o"}

    pipe = MossTurboPipe(unet_rel=unet_rel, lora_rel=lora_rel)
    full_rank = max(pipe.lora.ranks.values()) if pipe.lora else 128
    pipe.encode_prompts([p for _, p in PROMPTS + SENTINELS] + [""], unload_after=True)

    arms = [
        ("full_orig",          steps, 1.0, LoraPolicy(name="full"),                                    footprint_mb(0, all_projs, full_rank)),
        ("r1_B00_41",          steps, 1.0, make_pruned_policy("r1_00", 0, all_projs),                  footprint_mb(0, all_projs, 1)),
        ("r1_B18_41",          steps, 1.0, make_pruned_policy("r1_18", 18, all_projs),                 footprint_mb(18, all_projs, 1)),
        ("r1_B21_41",          steps, 1.0, make_pruned_policy("r1_21", 21, all_projs),                 footprint_mb(21, all_projs, 1)),
        ("r1_B25_41",          steps, 1.0, make_pruned_policy("r1_25", 25, all_projs),                 footprint_mb(25, all_projs, 1)),
        ("r1_B28_41",          steps, 1.0, make_pruned_policy("r1_28", 28, all_projs),                 footprint_mb(28, all_projs, 1)),
        ("r1_B30_41",          steps, 1.0, make_pruned_policy("r1_30", 30, all_projs),                 footprint_mb(30, all_projs, 1)),
        ("r1_B33_41",          steps, 1.0, make_pruned_policy("r1_33", 33, all_projs),                 footprint_mb(33, all_projs, 1)),
        ("r1_B21_ffn_only",    steps, 1.0, make_pruned_policy("r1_ffn", 21, ffn_only),                 footprint_mb(21, ffn_only, 1)),
        ("r1_B21_ffn_q",       steps, 1.0, make_pruned_policy("r1_ffnq", 21, ffn_q),                   footprint_mb(21, ffn_q, 1)),
        ("r1_B21_attn_only",   steps, 1.0, make_pruned_policy("r1_attn", 21, attn_only),               footprint_mb(21, attn_only, 1)),
        ("r1_B21_s1_050",      steps, 1.0, make_pruned_policy("r1_21_s05", 21, all_projs, s1_scale=0.5), footprint_mb(21, all_projs, 1)),
        ("r1_B25_s1_050",      steps, 1.0, make_pruned_policy("r1_25_s05", 25, all_projs, s1_scale=0.5), footprint_mb(25, all_projs, 1)),
    ]

    rendered: Dict[str, Dict[str, List]] = {}
    timings: Dict[str, float] = {}
    sizes: Dict[str, Tuple[float, float]] = {}

    for arm_name, stp, cfg, pol, (fp32_mb, bf16_mb) in arms:
        rendered[arm_name] = {}
        sizes[arm_name] = (fp32_mb, bf16_mb)
        ts = []
        for pname, ptext in PROMPTS + SENTINELS:
            slist = seeds[:2] if pname == "sky" else seeds
            imgs = []
            for sd in slist:
                t1 = time.time()
                lat = pipe.sample_euler(ptext, sd, steps=stp, cfg=cfg, policy=pol)
                img = pipe.decode(lat)
                ts.append(time.time() - t1)
                imgs.append(img)
            rendered[arm_name][pname] = imgs
        timings[arm_name] = float(np.mean(ts))
        print(f"[exp3b:{tag}] arm={arm_name:18s} fp32={fp32_mb:6.1f}MB bf16={bf16_mb:5.1f}MB mean={timings[arm_name]:.2f}s/img", flush=True)

    del pipe
    torch.cuda.empty_cache()

    scorer = metrics.DinoScorer(device="cuda:0")
    ref_cls = {p: scorer.embed(rendered["full_orig"][p]) for p, _ in PROMPTS}
    sky_hf_ref = float(np.mean([metrics.hf_chroma_power(im) for im in rendered["full_orig"]["sky"]]))

    res: Dict = {"tag": tag, "steps": steps, "unet": unet_rel, "lora": lora_rel, "arms": {}, "elapsed_seconds": 0.0}
    arm_names = [a[0] for a in arms]

    for arm_name in arm_names:
        d_by_p, pat_by_p, lum_by_p, laps, bands, vs_full = {}, {}, {}, [], [], []
        for pname, _ in PROMPTS:
            imgs = rendered[arm_name][pname]
            cls_e, pat_e = scorer.embed_cls_and_patches(imgs)
            d_by_p[pname] = metrics.pairwise_cosine_div(cls_e)
            pat_by_p[pname] = metrics.pairwise_patch_layout_div(pat_e)
            ld, _ = metrics.structural_and_color_div(imgs)
            lum_by_p[pname] = ld
            vs_full.append(metrics.mean_cosine_drift(cls_e, ref_cls[pname]))
            for im in imgs:
                laps.append(metrics.sharpness_metrics(im)["laplacian_rms"])
                bands.append(metrics.banding_local_score(im))
        sky_b = float(np.mean([metrics.banding_local_score(im) for im in rendered[arm_name]["sky"]]))
        sky_hf = float(np.mean([metrics.hf_chroma_power(im) for im in rendered[arm_name]["sky"]]))
        fp32_mb, bf16_mb = sizes[arm_name]
        res["arms"][arm_name] = {
            "fp32_mb": round(fp32_mb, 2),
            "bf16_mb": round(bf16_mb, 2),
            "sec_per_img": timings[arm_name],
            "dino_div_mean": float(np.mean(list(d_by_p.values()))),
            "dino_div_by_prompt": d_by_p,
            "patch_layout_div_mean": float(np.mean(list(pat_by_p.values()))),
            "lum_struct_div_mean": float(np.mean(list(lum_by_p.values()))),
            "lap_rms_mean": float(np.mean(laps)),
            "content_band_mean": float(np.mean(bands)),
            "sky_band_mean": sky_b,
            "sky_hf_db_vs_full": float(10.0 * math.log10(max(sky_hf, 1e-12) / max(sky_hf_ref, 1e-12))),
            "drift_vs_full_orig": float(np.mean(vs_full)),
        }

    sheets_dir = out_dir / "sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    for pname, _ in PROMPTS:
        rows = [rendered[a][pname] for a in arm_names]
        rlabels = [
            f"{a}\n{sizes[a][1]:.2f}MB(bf16) D={res['arms'][a]['dino_div_by_prompt'][pname]:.1f} vsF={res['arms'][a]['drift_vs_full_orig']:.1f}"
            for a in arm_names
        ]
        clabels = [f"s{s}" for s in seeds]
        metrics.make_contact_sheet(
            rows, rlabels, clabels,
            sheets_dir / f"exp3b_{tag}_{pname}.jpg",
            title=f"Exp 3B Minimum-Size Rank-1 Pruning ({tag}, {steps} steps) | {pname}",
            thumb=256,
        )

    del scorer
    torch.cuda.empty_cache()

    res["elapsed_seconds"] = time.time() - t0
    print(f"\n=== EXP 3B ({tag}, {steps} steps) SUMMARY ===", flush=True)
    print(f"{'arm':18s} | FP32MB | BF16MB | s/im |  DINO |  PatD |  LumD |   lap | band | skyB | vsFull")
    print("-" * 96)
    for a in arm_names:
        m = res["arms"][a]
        print(
            f"{a:18s} | {m['fp32_mb']:6.1f} | {m['bf16_mb']:6.2f} | {m['sec_per_img']:4.2f} | "
            f"{m['dino_div_mean']:5.2f} | {m['patch_layout_div_mean']:5.2f} | {m['lum_struct_div_mean']:5.2f} | "
            f"{m['lap_rms_mean']:5.1f} | {m['content_band_mean']:4.2f} | {m['sky_band_mean']:4.2f} | {m['drift_vs_full_orig']:6.2f}"
        )
    return res


def main():
    out_dir = env_path("DETANGLE_TURBO_OUT") / "exp3b_minrank"
    out_dir.mkdir(parents=True, exist_ok=True)
    models_root = env_path("DETANGLE_MODELS_ROOT")
    seeds = [5001, 5002, 5003, 5004]

    results = {}
    # 1. 8-step on Kromoss
    results["8step_kromoss"] = run_suite(
        tag="8step_kromoss",
        unet_rel="moss_image/kromoss_int8_convrot.safetensors",
        lora_rel="moss_image/lodestones_kromoss_8step_dmd2_lora.safetensors",
        steps=8,
        out_dir=out_dir,
        seeds=seeds,
    )

    # 2. 4-step on MOSS-Image-SFT-DeBand
    ak4 = models_root / "loras/moss_image/community_turbo/akhaliq_4step/moss_image_sft_4step_v2.0.safetensors"
    if ak4.exists():
        results["4step_sft_akhaliq"] = run_suite(
            tag="4step_sft_akhaliq",
            unet_rel="moss_image/moss_image_sft_deband_int8_convrot.safetensors",
            lora_rel=str(ak4),
            steps=4,
            out_dir=out_dir,
            seeds=seeds,
        )
    else:
        print(f"[exp3b] [WARN] 4-step LoRA not found at {ak4}, skipping 4-step suite.", flush=True)

    (out_dir / "exp3b_summary.json").write_text(json.dumps(results, indent=2))
    print(f"[exp3b] All results saved -> {out_dir / 'exp3b_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
