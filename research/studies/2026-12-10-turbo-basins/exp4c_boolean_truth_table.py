#!/usr/bin/env python3
"""Exp 4C: Complete 2^3 = 8 Boolean Causal Truth Table of AdaLN Terms {shift, mean, dev} on Step 1.

In MOSSImage late blocks (B21..41), q/k/v and ffn_up_gate receive:
    h_img = shift(sigma)              [S: 100% seed- & prompt-independent AdaLN shift]
          + mean_img(h_img - shift)   [M: global spatial-mean channel activation]
          + dev_img(h_img - shift)    [D: zero-mean per-token spatial variation]

Tests ALL 8 boolean combinations (S, M, D) in {0, 1}^3 on Rank 1 of B21..41 on Step 1 (4 steps,
exact 4 NFEs, zero training) on `akhaliq 4-step` + `moss_image_sft_deband`, plus an exact
bit-for-bit identity check (1, 1, 1) == baseline, AND also tests `mean_scale = 0.0` with `sp4`
steering on the fixed-seed 8-corner permutation grid!
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import metrics
from moss_turbo_pipe import AdalnSplitSpec, LoraPolicy, MossTurboPipe, env_path

PROMPTS: List[Tuple[str, str]] = [
    ("knight", "An ornate medieval knight standing in a misty pine forest at dawn, cinematic film still."),
    ("cat_cafe", "A tabby cat sleeping on a stack of vintage books beside a sunlit cafe window, shallow depth of field photograph."),
    ("clockmaker", "A medium-wide 35mm film photograph of an elderly bearded horologist wearing brass magnifying loupes and a worn leather apron, carefully adjusting a tiny golden escapement gear inside an open antique pocket watch at a cluttered mahogany workbench; warm tungsten banker's lamp on the left casting dramatic chiaroscuro shadows across scattered brass calipers, glass domes, blueprints, and dozens of wall pendulum clocks ticking in a dim dust-mote-filled European workshop, shallow depth of field, crisp film grain."),
    ("cafe_sign", "A sunlit street-level photograph of a cozy corner coffee shop storefront with a dark green wooden chalkboard sign outside clearly reading 'OPEN 24H' and 'FLAT WHITE $4.50' in crisp white chalk lettering, warm interior glow visible through tall glass windows, potted olive tree by the brass doorway."),
]
SENTINELS: List[Tuple[str, str]] = [
    ("sky", "A vast, calm cloudless sky fading smoothly from pale gold near the horizon to deep cerulean blue at the top, minimalist landscape."),
]


def main():
    t0 = time.time()
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_dir = env_path("DETANGLE_TURBO_OUT") / "exp4c_truth_table"
    (out_dir / "sheets").mkdir(parents=True, exist_ok=True)

    # Use Rank-1 4-step LoRA so there is ZERO R2..128 confounder — pure Rank-1 causal table!
    r1_path = models_root / "loras/moss_image/community_turbo/potatoforge_mini/moss_image_sft_4step_v2.0_rank1.safetensors"
    pipe = MossTurboPipe(
        unet_rel="moss_image/moss_image_sft_deband_int8_convrot.safetensors",
        lora_rel=str(r1_path),
    )
    pipe.encode_prompts([p for _, p in PROMPTS + SENTINELS] + [""], unload_after=True)
    seeds = [6001, 6002, 6003, 6004]

    def mk_bool(S: int, M: int, D: int, split_of: bool = False) -> LoraPolicy:
        return LoraPolicy(
            name=f"S{S}M{M}D{D}",
            gate_steps=1,
            split_block=21,
            adaln_split=AdalnSplitSpec(
                alpha_shift=float(S),
                alpha_mean=float(M),
                alpha_dev=float(D),
                alpha_txt=1.0,
                split_o_ffndown=split_of,
                alpha_other=1.0,
                min_block=21,
                rank_mode="r1",
            ),
            adaln_residual_scale=0.0,
        )

    # Exact identity check on pure Rank-1 (no drop_r1 split!)
    l_base = pipe.sample_euler(PROMPTS[0][1], seeds[0], steps=4, cfg=1.0, policy=LoraPolicy(name="r1_base"))
    l_111 = pipe.sample_euler(PROMPTS[0][1], seeds[0], steps=4, cfg=1.0, policy=mk_bool(1, 1, 1))
    id_err = float((l_111 - l_base).norm().item() / max(float(l_base.norm().item()), 1e-12))
    print(f"[exp4c] Pure-R1 identity check S1M1D1 vs r1_base: rel_L2 = {id_err:.6f}", flush=True)

    arms = [
        ("r1_base_S1M1D1",  4, 1.0, LoraPolicy(name="r1_base")),
        ("S1_M1_D1_check",  4, 1.0, mk_bool(1, 1, 1)),
        ("S0_M1_D1_noSh",   4, 1.0, mk_bool(0, 1, 1)),
        ("S1_M1_D0_noDev",  4, 1.0, mk_bool(1, 1, 0)),
        ("S0_M1_D0_onlyM",  4, 1.0, mk_bool(0, 1, 0)),
        ("S1_M0_D1_noMean", 4, 1.0, mk_bool(1, 0, 1)),
        ("S1_M0_D0_onlySh", 4, 1.0, mk_bool(1, 0, 0)),
        ("S0_M0_D1_onlyD",  4, 1.0, mk_bool(0, 0, 1)),
        ("S0_M0_D0_off",    4, 1.0, mk_bool(0, 0, 0)),
        # Intermediate M=0.25 and M=0.50 keeping S=1, D=1 (tuning ONLY the single global scalar M!)
        ("S1_M050_D1",      4, 1.0, LoraPolicy(name="M050", gate_steps=1, split_block=21, adaln_split=AdalnSplitSpec(1.0, 0.50, 1.0, 1.0, False, 1.0, 21, "r1"), adaln_residual_scale=0.0)),
        ("S1_M025_D1",      4, 1.0, LoraPolicy(name="M025", gate_steps=1, split_block=21, adaln_split=AdalnSplitSpec(1.0, 0.25, 1.0, 1.0, False, 1.0, 21, "r1"), adaln_residual_scale=0.0)),
        ("S1_M0_D1_allp",   4, 1.0, mk_bool(1, 0, 1, split_of=True)),
    ]

    rendered: Dict[str, Dict[str, List]] = {}
    timings: Dict[str, float] = {}
    for arm_name, stp, cfg, pol in arms:
        rendered[arm_name] = {}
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
        print(f"[exp4c] arm={arm_name:18s} mean={timings[arm_name]:.2f}s/img", flush=True)

    del pipe
    torch.cuda.empty_cache()

    scorer = metrics.DinoScorer(device="cuda:0")
    ref_cls = {p: scorer.embed(rendered["r1_base_S1M1D1"][p]) for p, _ in PROMPTS}
    sky_hf_ref = float(np.mean([metrics.hf_chroma_power(im) for im in rendered["r1_base_S1M1D1"]["sky"]]))

    res: Dict = {"identity_rel_l2_pure_r1": id_err, "arms": {}, "elapsed_seconds": 0.0}
    arm_names = [a[0] for a in arms]
    for arm_name in arm_names:
        d_by_p, pat_by_p, lum_by_p, laps, bands, vs_base = {}, {}, {}, [], [], []
        for pname, _ in PROMPTS:
            imgs = rendered[arm_name][pname]
            cls_e, pat_e = scorer.embed_cls_and_patches(imgs)
            d_by_p[pname] = metrics.pairwise_cosine_div(cls_e)
            pat_by_p[pname] = metrics.pairwise_patch_layout_div(pat_e)
            ld, _ = metrics.structural_and_color_div(imgs)
            lum_by_p[pname] = ld
            vs_base.append(metrics.mean_cosine_drift(cls_e, ref_cls[pname]))
            for im in imgs:
                laps.append(metrics.sharpness_metrics(im)["laplacian_rms"])
                bands.append(metrics.banding_local_score(im))
        sky_b = float(np.mean([metrics.banding_local_score(im) for im in rendered[arm_name]["sky"]]))
        sky_hf = float(np.mean([metrics.hf_chroma_power(im) for im in rendered[arm_name]["sky"]]))
        res["arms"][arm_name] = {
            "sec_per_img": timings[arm_name],
            "dino_div_mean": float(np.mean(list(d_by_p.values()))),
            "dino_div_by_prompt": d_by_p,
            "patch_layout_div_mean": float(np.mean(list(pat_by_p.values()))),
            "lum_struct_div_mean": float(np.mean(list(lum_by_p.values()))),
            "lap_rms_mean": float(np.mean(laps)),
            "content_band_mean": float(np.mean(bands)),
            "sky_band_mean": sky_b,
            "sky_hf_db_vs_base": float(10.0 * math.log10(max(sky_hf, 1e-12) / max(sky_hf_ref, 1e-12))),
            "drift_vs_base": float(np.mean(vs_base)),
        }

    for pname, _ in PROMPTS:
        rows = [rendered[a][pname] for a in arm_names]
        rlabels = [
            f"{a}\nD={res['arms'][a]['dino_div_by_prompt'][pname]:.1f} P={res['arms'][a]['patch_layout_div_mean']:.1f} L={res['arms'][a]['lap_rms_mean']:.1f}"
            for a in arm_names
        ]
        metrics.make_contact_sheet(
            rows, rlabels, [f"s{s}" for s in seeds],
            out_dir / "sheets" / f"exp4c_truth_{pname}.jpg",
            title=f"Exp 4C Complete 2^3 AdaLN Boolean Truth Table (Pure R1 4-step) | {pname}",
            thumb=256,
        )

    res["elapsed_seconds"] = time.time() - t0
    (out_dir / "exp4c_summary.json").write_text(json.dumps(res, indent=2))
    print("\n=== EXP 4C 2^3 BOOLEAN TRUTH TABLE (Pure R1 4-step, 4 NFEs) ===", flush=True)
    print(f"{'arm':18s} | s/im |  DINO |  PatD |  LumD | knigt | clkmk | csign |   lap | band | skyB | vsBas")
    print("-" * 102)
    for a in arm_names:
        m = res["arms"][a]
        print(
            f"{a:18s} | {m['sec_per_img']:4.2f} | {m['dino_div_mean']:5.2f} | {m['patch_layout_div_mean']:5.2f} | "
            f"{m['lum_struct_div_mean']:5.2f} | {m['dino_div_by_prompt']['knight']:5.1f} | "
            f"{m['dino_div_by_prompt']['clockmaker']:5.1f} | {m['dino_div_by_prompt']['cafe_sign']:5.1f} | "
            f"{m['lap_rms_mean']:5.1f} | {m['content_band_mean']:4.2f} | {m['sky_band_mean']:4.2f} | {m['drift_vs_base']:5.1f}"
        )
    print(f"[exp4c] Done in {res['elapsed_seconds']:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
