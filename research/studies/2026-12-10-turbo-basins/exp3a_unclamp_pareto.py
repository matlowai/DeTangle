#!/usr/bin/env python3
"""Exp 3A: Clean r1_scale Pareto Curve, Multi-Block 4x4 Spatial Steering, & Ultra-Detailed Prompt Test.

Addresses every open question from Exp 2:
  1. Isolates `r1soft05_alone` (missing Exp 2 control) alongside a full `r1_scale` sweep:
     `{1.0, 0.75, 0.50, 0.35, 0.25}` WITH and WITHOUT 4x4 spatial steering.
  2. Tests single-block (`B34`) vs multi-block (`B26 + B30 + B34`) resolution-agnostic 4x4 spatial
     steering to break tight focal seeds like `cat_cafe`.
  3. Replaces `"editorial"` wording in `lighthouse` and adds an ultra-detailed multi-constraint
     prompt (`clockmaker`, 60+ words) + text-fidelity sentinel (`cafe_sign`) + `sky` sentinel.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import metrics
from exp2_basin_steer import extract_sp4_basis, make_residual_patches, sample_coeffs
from moss_turbo_pipe import LoraPolicy, MossTurboPipe, env_path

CLEAN_PROMPTS: List[Tuple[str, str]] = [
    ("lighthouse", "A weathered stone lighthouse on a rocky cliff during a dramatic sunset storm, crashing waves, dramatic coastal photograph."),
    ("cat_cafe", "A tabby cat sleeping on a stack of vintage books beside a sunlit cafe window, shallow depth of field photograph."),
    ("knight", "An ornate medieval knight standing in a misty pine forest at dawn, cinematic film still."),
    ("clockmaker", "A medium-wide 35mm film photograph of an elderly bearded horologist wearing brass magnifying loupes and a worn leather apron, carefully adjusting a tiny golden escapement gear inside an open antique pocket watch at a cluttered mahogany workbench; warm tungsten banker's lamp on the left casting dramatic chiaroscuro shadows across scattered brass calipers, glass domes, blueprints, and dozens of wall pendulum clocks ticking in a dim dust-mote-filled European workshop, shallow depth of field, crisp film grain."),
    ("cafe_sign", "A sunlit street-level photograph of a cozy corner coffee shop storefront with a dark green wooden chalkboard sign outside clearly reading 'OPEN 24H' and 'FLAT WHITE $4.50' in crisp white chalk lettering, warm interior glow visible through tall glass windows, potted olive tree by the brass doorway."),
]
SENTINEL_PROMPTS: List[Tuple[str, str]] = [
    ("sky", "A vast, calm cloudless sky fading smoothly from pale gold near the horizon to deep cerulean blue at the top, minimalist landscape."),
]


def make_r1_soft_policy(name: str, r1_scale: float, split_block: int = 21, early_cfg: Optional[float] = None) -> LoraPolicy:
    if r1_scale == 0.0:
        return LoraPolicy(
            name=name, gate_steps=1, split_block=split_block,
            early_scale_front=1.0, early_scale_back=1.0,
            early_rank_mode_front="all", early_rank_mode_back="drop_r1",
            early_cfg=early_cfg,
        )
    return LoraPolicy(
        name=name, gate_steps=1, split_block=split_block,
        early_scale_front=1.0, early_scale_back=r1_scale,
        early_rank_mode_front="all", early_rank_mode_back="all",
        early_cfg=early_cfg,
    )


def main():
    t0 = time.time()
    out_root = env_path("DETANGLE_TURBO_OUT")
    atlas_path = out_root / "exp1" / "atlas_stats.safetensors"
    out_dir = out_root / "exp3a_pareto"
    (out_dir / "sheets").mkdir(parents=True, exist_ok=True)
    (out_dir / "imgs").mkdir(parents=True, exist_ok=True)

    stats = load_file(str(atlas_path))
    mu_ch = stats["mu_ch"].float()  # [42, 3072]

    # Build mu-orthogonal 4x4 spatial bases at B26, B30, B34
    sp4_bases: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    for b in (26, 30, 34):
        sp4_bases[b] = extract_sp4_basis(stats[f"sp4_tau_b{b:02d}"], mu_ch[b], k=8, orthogonalize_mu=True)
        print(f"[exp3a] sp4 basis B{b}: shape={tuple(sp4_bases[b][0].shape)}, std[:4]={sp4_bases[b][1][:4].tolist()}", flush=True)

    pipe = MossTurboPipe(
        unet_rel="moss_image/kromoss_int8_convrot.safetensors",
        lora_rel="moss_image/lodestones_kromoss_8step_dmd2_lora.safetensors",
    )
    all_texts = [p for _, p in CLEAN_PROMPTS + SENTINEL_PROMPTS] + [""]
    pipe.encode_prompts(all_texts, unload_after=True)

    seeds = [4001 + i for i in range(6)]
    sentinel_seeds = [4001, 4002]

    H, W = 64, 64

    def single_sp4_fn(seed: int, blk: int, radius: float):
        B, S = sp4_bases[blk]
        c = sample_coeffs(seed, B.shape[0], radius)
        delta = torch.einsum("k,ksd->sd", c * S, B)
        return make_residual_patches(H, W, pipe.dev, gate_steps=1, sp4_shifts={blk: delta})

    def multi_sp4_fn(seed: int, blks: Tuple[int, ...], radius: float):
        deltas = {}
        per_r = radius / math.sqrt(len(blks))
        for blk in blks:
            B, S = sp4_bases[blk]
            c = sample_coeffs(seed, B.shape[0], per_r, salt=7000001 + blk * 97)
            deltas[blk] = torch.einsum("k,ksd->sd", c * S, B)
        return make_residual_patches(H, W, pipe.dev, gate_steps=1, sp4_shifts=deltas)

    arms = [
        ("teacher_25",           25, 3.0, None,                                                  None),
        ("turbo_full",            8, 1.0, LoraPolicy(name="turbo_full"),                         None),
        ("r1_s1_075_alone",       8, 1.0, make_r1_soft_policy("r1_075", 0.75),                   None),
        ("r1_s1_050_alone",       8, 1.0, make_r1_soft_policy("r1_050", 0.50),                   None),
        ("r1_s1_035_alone",       8, 1.0, make_r1_soft_policy("r1_035", 0.35),                   None),
        ("r1_s1_025_alone",       8, 1.0, make_r1_soft_policy("r1_025", 0.25),                   None),
        ("r1_s1_050_sp4_b34",     8, 1.0, make_r1_soft_policy("r1_050_sp4", 0.50),               lambda s: single_sp4_fn(s, 34, 2.5)),
        ("r1_s1_035_sp4_b34",     8, 1.0, make_r1_soft_policy("r1_035_sp4", 0.35),               lambda s: single_sp4_fn(s, 34, 2.5)),
        ("r1_s1_050_sp4_multi",   8, 1.0, make_r1_soft_policy("r1_050_multi", 0.50),             lambda s: multi_sp4_fn(s, (26, 30, 34), 3.0)),
        ("r1_s1_000_cfg25",       8, 1.0, make_r1_soft_policy("r1_0_cfg25", 0.0, early_cfg=2.5), None),
    ]

    rendered: Dict[str, Dict[str, List]] = {}
    timings: Dict[str, float] = {}
    nfes_map: Dict[str, int] = {}

    for arm_name, steps, cfg, pol, bp_factory in arms:
        rendered[arm_name] = {}
        t_arm = []
        nfe = steps * 2 if cfg != 1.0 else (steps + (1 if (pol and pol.early_cfg and pol.early_cfg != 1.0) else 0))
        nfes_map[arm_name] = nfe
        for pname, ptext in CLEAN_PROMPTS + SENTINEL_PROMPTS:
            slist = sentinel_seeds if pname == "sky" else seeds
            imgs = []
            for sd in slist:
                t1 = time.time()
                bp = bp_factory(sd) if bp_factory is not None else None
                lat = pipe.sample_euler(ptext, sd, steps=steps, cfg=cfg, policy=pol, block_patches_fn=bp)
                img = pipe.decode(lat)
                t_arm.append(time.time() - t1)
                imgs.append(img)
                if sd in (4001, 4002):
                    img.save(out_dir / "imgs" / f"{arm_name}_{pname}_s{sd}.jpg", quality=92)
            rendered[arm_name][pname] = imgs
        timings[arm_name] = float(np.mean(t_arm))
        print(f"[exp3a] arm={arm_name:22s} nfes={nfe:2d} mean={timings[arm_name]:.2f}s/img", flush=True)

    # Fixed-seed 2^3=8 corner comparison: single-block B34 (r1=0.50) vs multi-block B26+30+34 (r1=0.35)
    corners = list(itertools.product([-1.0, 1.0], repeat=3))
    corner_labels = ["".join("+" if v > 0 else "-" for v in c) for c in corners]
    perm_configs = [
        ("single_b34_r1_050", make_r1_soft_policy("p_s", 0.50), (34,), 2.0),
        ("multi_b263034_r1_035", make_r1_soft_policy("p_m", 0.35), (26, 30, 34), 2.5),
    ]
    perm_imgs: Dict[str, Dict[str, List]] = {}
    for cfg_name, pol, blks, r_val in perm_configs:
        perm_imgs[cfg_name] = {}
        per_r = r_val / math.sqrt(len(blks))
        for pname, ptext in CLEAN_PROMPTS:
            imgs = []
            for c_vec in corners:
                deltas = {}
                for blk in blks:
                    B, S = sp4_bases[blk]
                    cv = torch.tensor(c_vec, dtype=torch.float32) * per_r
                    deltas[blk] = torch.einsum("k,ksd->sd", cv * S[:3], B[:3])
                bp = make_residual_patches(H, W, pipe.dev, gate_steps=1, sp4_shifts=deltas)
                lat = pipe.sample_euler(ptext, 4001, steps=8, cfg=1.0, policy=pol, block_patches_fn=bp)
                imgs.append(pipe.decode(lat))
            perm_imgs[cfg_name][pname] = imgs

    # Free diffusion model before loading DINOv2 for metrics
    del pipe
    torch.cuda.empty_cache()

    scorer = metrics.DinoScorer(device="cuda:0")
    summary: Dict = {"arms": {}, "permute_grids": {}, "elapsed_seconds": 0.0}

    # Precompute DINO embeddings for turbo_full & teacher_25
    cls_ref = {}
    for ref_arm in ("turbo_full", "teacher_25"):
        cls_ref[ref_arm] = {p: scorer.embed(rendered[ref_arm][p]) for p, _ in CLEAN_PROMPTS}
    sky_hf_turbo = float(np.mean([metrics.hf_chroma_power(im) for im in rendered["turbo_full"]["sky"]]))

    for arm_name, _, _, _, _ in arms:
        d_by_p, v_by_p, pat_by_p, lum_by_p, col_by_p = {}, {}, {}, {}, {}
        laps, bands, vs_tur, vs_tea = [], [], [], []
        for pname, _ in CLEAN_PROMPTS:
            imgs = rendered[arm_name][pname]
            cls_e, pat_e = scorer.embed_cls_and_patches(imgs)
            d_by_p[pname] = metrics.pairwise_cosine_div(cls_e)
            v_by_p[pname] = metrics.vendi_score(cls_e)
            pat_by_p[pname] = metrics.pairwise_patch_layout_div(pat_e)
            ld, cd = metrics.structural_and_color_div(imgs)
            lum_by_p[pname] = ld
            col_by_p[pname] = cd
            vs_tur.append(metrics.mean_cosine_drift(cls_e, cls_ref["turbo_full"][pname]))
            vs_tea.append(metrics.mean_cosine_drift(cls_e, cls_ref["teacher_25"][pname]))
            for im in imgs:
                laps.append(metrics.sharpness_metrics(im)["laplacian_rms"])
                bands.append(metrics.banding_local_score(im))
        sky_b = float(np.mean([metrics.banding_local_score(im) for im in rendered[arm_name]["sky"]]))
        sky_hf = float(np.mean([metrics.hf_chroma_power(im) for im in rendered[arm_name]["sky"]]))
        summary["arms"][arm_name] = {
            "nfes": nfes_map[arm_name],
            "sec_per_img": timings[arm_name],
            "dino_div_mean": float(np.mean(list(d_by_p.values()))),
            "dino_div_by_prompt": d_by_p,
            "vendi_mean": float(np.mean(list(v_by_p.values()))),
            "patch_layout_div_mean": float(np.mean(list(pat_by_p.values()))),
            "patch_layout_by_prompt": pat_by_p,
            "lum_struct_div_mean": float(np.mean(list(lum_by_p.values()))),
            "color_div_mean": float(np.mean(list(col_by_p.values()))),
            "lap_rms_mean": float(np.mean(laps)),
            "content_band_mean": float(np.mean(bands)),
            "sky_band_mean": sky_b,
            "sky_hf_db_vs_turbo": float(10.0 * math.log10(max(sky_hf, 1e-12) / max(sky_hf_turbo, 1e-12))),
            "drift_vs_turbo_full": float(np.mean(vs_tur)),
            "drift_vs_teacher_25": float(np.mean(vs_tea)),
        }

    # Contact sheets per prompt
    arm_names = [a[0] for a in arms]
    for pname, _ in CLEAN_PROMPTS:
        rows = [rendered[a][pname] for a in arm_names]
        rlabels = [
            f"{a}\nNFE={nfes_map[a]} D={summary['arms'][a]['dino_div_by_prompt'][pname]:.1f} P={summary['arms'][a]['patch_layout_by_prompt'][pname]:.1f}"
            for a in arm_names
        ]
        clabels = [f"s{s}" for s in seeds]
        metrics.make_contact_sheet(
            rows, rlabels, clabels,
            out_dir / "sheets" / f"exp3a_{pname}.jpg",
            title=f"Exp 3A Unclamping Pareto | {pname}",
            thumb=256,
        )

    # Permute grid sheets & metrics
    for cfg_name, _, _, _ in perm_configs:
        summary["permute_grids"][cfg_name] = {}
        rows, rlabels = [], []
        for pname, _ in CLEAN_PROMPTS:
            imgs = perm_imgs[cfg_name][pname]
            cls_e, pat_e = scorer.embed_cls_and_patches(imgs)
            dd = metrics.pairwise_cosine_div(cls_e)
            pd = metrics.pairwise_patch_layout_div(pat_e)
            ld, cd = metrics.structural_and_color_div(imgs)
            lp = float(np.mean([metrics.sharpness_metrics(im)["laplacian_rms"] for im in imgs]))
            summary["permute_grids"][cfg_name][pname] = {
                "dino_div": dd, "patch_div": pd, "lum_div": ld, "col_div": cd, "lap_rms": lp
            }
            rows.append(imgs)
            rlabels.append(f"{pname}\nD={dd:.1f} P={pd:.1f} L={ld:.1f}")
        metrics.make_contact_sheet(
            rows, rlabels, corner_labels,
            out_dir / "sheets" / f"exp3a_permute_{cfg_name}.jpg",
            title=f"Exp 3A Fixed-Seed 2^3 Permute ({cfg_name}, s=4001)",
            thumb=256,
        )

    summary["elapsed_seconds"] = time.time() - t0
    (out_dir / "exp3a_summary.json").write_text(json.dumps(summary, indent=2))

    print("\n=== EXP 3A PARETO SUMMARY ===", flush=True)
    print(f"{'arm':22s} | NFE | s/im |  DINO |  Ven |  PatD |  LumD |  ColD | clkmk | csign |   lap | band | skyB | vsTur")
    print("-" * 116)
    for a in arm_names:
        m = summary["arms"][a]
        print(
            f"{a:22s} | {m['nfes']:3d} | {m['sec_per_img']:4.2f} | {m['dino_div_mean']:5.2f} | "
            f"{m['vendi_mean']:4.2f} | {m['patch_layout_div_mean']:5.2f} | {m['lum_struct_div_mean']:5.2f} | "
            f"{m['color_div_mean']:5.2f} | {m['dino_div_by_prompt']['clockmaker']:5.1f} | "
            f"{m['dino_div_by_prompt']['cafe_sign']:5.1f} | {m['lap_rms_mean']:5.1f} | "
            f"{m['content_band_mean']:4.2f} | {m['sky_band_mean']:4.2f} | {m['drift_vs_turbo_full']:5.1f}"
        )
    print(f"\n[exp3a] Done in {summary['elapsed_seconds']:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
