#!/usr/bin/env python3
"""Exp 0: White-box Step-1 (and Step-1-2) block & rank gating sweep on MOSS-Image Turbo.

Tests Hypothesis H1 before fitting any solver or steering basis:
  - Establishes the Teacher 25-step diversity ceiling vs 8-step DMD2 Turbo collapse baseline
  - Replicates PotatoForge Rank-1 truncation (`turbo_r1`)
  - Measures Teacher-Step-1 / Step-1-2 oracles (CFG 1.0 and CFG 3.0)
  - Compares scalar Step-1 attenuation against depth-split (`B00-20` vs `B21-41`) and
    spectral-split (stripping ONLY Rank-1 in `B21-41` on Step 1 or Steps 1-2)
  - Scores DINOv2 pairwise diversity, Vendi score, sharpness (Laplacian RMS), and MOSS banding.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import metrics
from moss_turbo_pipe import LoraPolicy, MossTurboPipe, env_path


PROMPTS: List[Tuple[str, str]] = [
    ("fox", "A red fox sitting in fresh snow at golden hour, crisp wildlife photograph."),
    ("wizard", "A wizard casting a glowing spell inside an ancient cluttered stone workshop, dramatic cinematic lighting."),
    ("portrait", "A candid medium photograph of a young woman standing on a rainy city street at night, neon reflections."),
    ("ramen", "A steaming ceramic bowl of tonkotsu ramen on a wooden counter in a cozy Tokyo shop, editorial food photography."),
]
SENTINEL_PROMPTS: List[Tuple[str, str]] = [
    ("sky", "A vast, calm cloudless sky fading smoothly from pale gold near the horizon to deep cerulean blue at the top, minimalist landscape."),
]


def build_arms() -> List[Tuple[str, dict]]:
    """Return ordered list of (arm_name, config_dict)."""
    return [
        ("teacher_25", dict(steps=25, cfg=3.0, policy=None)),
        ("turbo_full", dict(steps=8, cfg=1.0, policy=LoraPolicy(name="turbo_full", gate_steps=0))),
        ("turbo_r1", dict(steps=8, cfg=1.0, policy=LoraPolicy(name="turbo_r1", gate_steps=0, late_rank_max=1))),
        ("oracle_s1_base_cfg1", dict(steps=8, cfg=1.0, policy=LoraPolicy(
            name="oracle_s1_base_cfg1", gate_steps=1, early_scale_front=0.0, early_scale_back=0.0))),
        ("oracle_s1_base_cfg3", dict(steps=8, cfg=1.0, policy=LoraPolicy(
            name="oracle_s1_base_cfg3", gate_steps=1, early_scale_front=0.0, early_scale_back=0.0, early_cfg=3.0))),
        ("oracle_s12_base_cfg3", dict(steps=8, cfg=1.0, policy=LoraPolicy(
            name="oracle_s12_base_cfg3", gate_steps=2, early_scale_front=0.0, early_scale_back=0.0, early_cfg=3.0))),
        ("s1_scale_025", dict(steps=8, cfg=1.0, policy=LoraPolicy(
            name="s1_scale_025", gate_steps=1, early_scale_front=0.25, early_scale_back=0.25))),
        ("s12_scale_025", dict(steps=8, cfg=1.0, policy=LoraPolicy(
            name="s12_scale_025", gate_steps=2, early_scale_front=0.25, early_scale_back=0.25))),
        ("s1_drop_late", dict(steps=8, cfg=1.0, policy=LoraPolicy(
            name="s1_drop_late", gate_steps=1, early_scale_front=1.0, early_scale_back=0.0))),
        ("s1_drop_early", dict(steps=8, cfg=1.0, policy=LoraPolicy(
            name="s1_drop_early", gate_steps=1, early_scale_front=0.0, early_scale_back=1.0))),
        ("s1_drop_r1_late", dict(steps=8, cfg=1.0, policy=LoraPolicy(
            name="s1_drop_r1_late", gate_steps=1, early_scale_front=1.0, early_scale_back=1.0,
            early_rank_mode_front="all", early_rank_mode_back="drop_r1"))),
        ("s12_drop_r1_late", dict(steps=8, cfg=1.0, policy=LoraPolicy(
            name="s12_drop_r1_late", gate_steps=2, early_scale_front=1.0, early_scale_back=1.0,
            early_rank_mode_front="all", early_rank_mode_back="drop_r1"))),
        ("s1_flip_r24_early", dict(steps=8, cfg=1.0, policy=LoraPolicy(
            name="s1_flip_r24_early", gate_steps=1, early_scale_front=1.0, early_scale_back=1.0,
            early_rank_mode_front="flip_r24", early_rank_mode_back="r1", late_rank_max=1))),
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=6, help="Seeds per content prompt (default 6: 1001..1006)")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--arms", default="all", help="Comma-separated arm names or 'all'")
    ap.add_argument("--tag", default="exp0")
    args = ap.parse_args()

    out_root = env_path("DETANGLE_TURBO_OUT") / args.tag
    out_root.mkdir(parents=True, exist_ok=True)

    all_arms = build_arms()
    if args.arms != "all":
        want = {x.strip() for x in args.arms.split(",") if x.strip()}
        arms = [(n, c) for n, c in all_arms if n in want]
    else:
        arms = all_arms

    content_seeds = [1001 + i for i in range(args.n_seeds)]
    sentinel_seeds = [1001, 1002]

    pipe = MossTurboPipe()
    print(f"[exp0] pipe init={pipe.init_seconds:.2f}s, lora QR+SVD={pipe.lora.load_seconds:.2f}s, arms={len(arms)}", flush=True)
    all_prompt_texts = [p for _, p in PROMPTS + SENTINEL_PROMPTS] + [""]
    pipe.encode_prompts(all_prompt_texts, unload_after=True)
    print(f"[exp0] encoded {len(all_prompt_texts)} prompts and unloaded text encoder", flush=True)

    # Precompute noises on CPU so every arm sees byte-identical initial latents
    noises = {s: pipe.prepare_noise(s, args.size, args.size) for s in sorted(set(content_seeds + sentinel_seeds))}

    timings: Dict[str, List[float]] = {}
    for arm_name, cfg in arms:
        arm_dir = out_root / "images" / arm_name
        arm_dir.mkdir(parents=True, exist_ok=True)
        arm_times = []
        jobs = [(pid, ptxt, s) for pid, ptxt in PROMPTS for s in content_seeds] + [
            (pid, ptxt, s) for pid, ptxt in SENTINEL_PROMPTS for s in sentinel_seeds
        ]
        for pid, ptxt, s in jobs:
            img_path = arm_dir / f"{pid}_s{s}.png"
            if img_path.exists():
                continue
            t0 = time.time()
            lat = pipe.sample_euler(
                ptxt,
                seed=s,
                steps=cfg["steps"],
                cfg=cfg["cfg"],
                width=args.size,
                height=args.size,
                policy=cfg["policy"],
                initial_noise=noises[s],
            )
            im = pipe.decode(lat)
            im.save(img_path)
            arm_times.append(time.time() - t0)
        timings[arm_name] = arm_times
        mean_t = float(np.mean(arm_times)) if arm_times else 0.0
        print(f"[exp0] arm={arm_name:22s} rendered={len(arm_times):2d} mean={mean_t:.2f}s/img", flush=True)

    # Free diffusion model & VAE before loading DINOv2 scorer on GPU
    del pipe
    torch.cuda.empty_cache()

    scorer = metrics.DinoScorer(device="cuda:0")
    summary: Dict[str, dict] = {}

    # Embed reference arms (turbo_full & teacher_25) first for matched-seed drift comparisons
    ref_embs: Dict[str, Dict[Tuple[str, int], torch.Tensor]] = {}
    for arm_name, _ in arms:
        arm_dir = out_root / "images" / arm_name
        paths = [arm_dir / f"{pid}_s{s}.png" for pid, _ in PROMPTS for s in content_seeds]
        embs = scorer.embed_paths(paths, batch_size=16)
        idx_map = {}
        k = 0
        per_prompt_div = {}
        per_prompt_vendi = {}
        sharp_list = []
        band_list = []
        for pid, _ in PROMPTS:
            sub = embs[k:k + len(content_seeds)]
            div, ven = metrics.pairwise_dino_diversity(sub)
            per_prompt_div[pid] = div
            per_prompt_vendi[pid] = ven
            for j, s in enumerate(content_seeds):
                idx_map[(pid, s)] = sub[j]
                p = arm_dir / f"{pid}_s{s}.png"
                sharp_list.append(metrics.sharpness_metrics(p))
                band_list.append(metrics.banding_local_score(p))
            k += len(content_seeds)
        if arm_name in ("turbo_full", "teacher_25"):
            ref_embs[arm_name] = idx_map

        sky_hf = []
        sky_band = []
        for pid, _ in SENTINEL_PROMPTS:
            for s in sentinel_seeds:
                p = arm_dir / f"{pid}_s{s}.png"
                sky_hf.append(metrics.hf_chroma_power(p))
                sky_band.append(metrics.banding_local_score(p))

        summary[arm_name] = {
            "dino_div_mean": float(np.mean(list(per_prompt_div.values()))),
            "dino_div_by_prompt": per_prompt_div,
            "vendi_mean": float(np.mean(list(per_prompt_vendi.values()))),
            "vendi_by_prompt": per_prompt_vendi,
            "lap_rms_mean": float(np.mean([x["lap_rms"] for x in sharp_list])),
            "rgb_std_mean": float(np.mean([x["rgb_std"] for x in sharp_list])),
            "content_band_mean": float(np.mean(band_list)),
            "sky_band_mean": float(np.mean(sky_band)),
            "sky_hf_power_mean": float(np.mean(sky_hf)),
            "sec_per_img": float(np.mean(timings[arm_name])) if timings[arm_name] else None,
            "_embs": idx_map,
        }

    # Add matched-seed drift vs turbo_full and sky HF dB vs turbo_full
    ref_sky = summary.get("turbo_full", {}).get("sky_hf_power_mean", 1.0)
    for arm_name, rec in summary.items():
        idx_map = rec.pop("_embs")
        rec["sky_hf_db_vs_turbo"] = float(10.0 * np.log10(max(rec["sky_hf_power_mean"], 1.0) / max(ref_sky, 1.0)))
        for ref_name in ("turbo_full", "teacher_25"):
            if ref_name in ref_embs:
                dists = [float(1.0 - (idx_map[k] @ ref_embs[ref_name][k]).item()) * 100.0 for k in idx_map]
                rec[f"drift_vs_{ref_name}"] = float(np.mean(dists))

    report = {
        "tag": args.tag,
        "size": args.size,
        "content_seeds": content_seeds,
        "sentinel_seeds": sentinel_seeds,
        "prompts": dict(PROMPTS),
        "arms": summary,
    }
    (out_root / "exp0_summary.json").write_text(json.dumps(report, indent=2) + "\n")

    # Build visual contact sheets per prompt (rows = arms, cols = seeds)
    sheets_dir = out_root / "sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    for pid, _ in PROMPTS:
        rows = []
        for arm_name, _ in arms:
            arm_dir = out_root / "images" / arm_name
            r = summary[arm_name]
            lbl = f"{arm_name}\ndiv={r['dino_div_by_prompt'][pid]:.1f} ven={r['vendi_by_prompt'][pid]:.2f} lap={r['lap_rms_mean']:.1f}"
            rows.append((lbl, [arm_dir / f"{pid}_s{s}.png" for s in content_seeds]))
        metrics.make_contact_sheet(
            rows,
            [f"seed {s}" for s in content_seeds],
            sheets_dir / f"exp0_{pid}.jpg",
            tile_size=224,
            title=f"Exp 0 Step-1 Gate Sweep — prompt: {pid}",
        )

    # Print full untruncated summary table
    print("\n=== EXP 0 SUMMARY TABLE ===")
    hdr = f"{'arm':22s} | {'DINOdiv':>7s} | {'Vendi':>5s} | {'lapRMS':>6s} | {'rgbStd':>6s} | {'band':>5s} | {'sky_dB':>6s} | {'vsTurbo':>7s} | {'vsTeach':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for arm_name, _ in arms:
        r = summary[arm_name]
        print(
            f"{arm_name:22s} | {r['dino_div_mean']:7.2f} | {r['vendi_mean']:5.2f} | "
            f"{r['lap_rms_mean']:6.2f} | {r['rgb_std_mean']:6.2f} | {r['content_band_mean']:5.2f} | "
            f"{r['sky_hf_db_vs_turbo']:+6.1f} | {r.get('drift_vs_turbo_full', 0.0):7.2f} | "
            f"{r.get('drift_vs_teacher_25', 0.0):7.2f}"
        )


if __name__ == "__main__":
    main()
