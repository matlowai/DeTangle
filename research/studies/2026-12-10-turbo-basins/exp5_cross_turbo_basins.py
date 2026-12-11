#!/usr/bin/env python3
"""Exp 5: Cross-Turbo Local Minima Comparison & Zero-Base-Rollout Activation PCA Basin Permutation.

Demonstrates Strategy A directly on MOSS-Image-SFT-DeBand across independently distilled community
Turbo adapters (`akhaliq 4-step`, `lvladikov 4-step 15k/30k/39k/60k`, `pf 8-step SFT`):
  1. Head-to-head render comparison of all 6 local minima on identical seeds (respecting lvladikov's
     exact `[1.0, 0.91, 0.717, 0.024, 0.0]` sigma schedule vs akhaliq's stock Euler `simple`).
  2. Captures Step-1 `4x4` spatial residuals at `b*` across all 6 Turbo models (ZERO 50-step base
     rollouts!), centers around the cross-Turbo mean (shared Velocity Core), extracts top-3
     orthogonal Cross-Turbo Basin vectors, saves `cross_turbo_basins.safetensors`.
  3. Renders a fixed-seed `2^3 = 8` corner Active Basin Permutation Grid on 4-step `akhaliq`
     (exact 4 NFEs, zero teacher passes!) across `knight, cat_cafe, clockmaker, cafe_sign`.
"""

from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import metrics
from exp2_basin_steer import make_residual_patches
from moss_turbo_pipe import LoraPolicy, MossTurboPipe, env_path

LVL_SIGMAS = [1.0, 0.91, 0.717, 0.024, 0.0]

PROMPTS: List[Tuple[str, str]] = [
    ("knight", "An ornate medieval knight standing in a misty pine forest at dawn, cinematic film still."),
    ("cat_cafe", "A tabby cat sleeping on a stack of vintage books beside a sunlit cafe window, shallow depth of field photograph."),
    ("clockmaker", "A medium-wide 35mm film photograph of an elderly bearded horologist wearing brass magnifying loupes and a worn leather apron, carefully adjusting a tiny golden escapement gear inside an open antique pocket watch at a cluttered mahogany workbench; warm tungsten banker's lamp on the left casting dramatic chiaroscuro shadows across scattered brass calipers, glass domes, blueprints, and dozens of wall pendulum clocks ticking in a dim dust-mote-filled European workshop, shallow depth of field, crisp film grain."),
    ("cafe_sign", "A sunlit street-level photograph of a cozy corner coffee shop storefront with a dark green wooden chalkboard sign outside clearly reading 'OPEN 24H' and 'FLAT WHITE $4.50' in crisp white chalk lettering, warm interior glow visible through tall glass windows, potted olive tree by the brass doorway."),
]


def main():
    t0 = time.time()
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT")
    out_dir = out_root / "exp5_cross_turbo"
    (out_dir / "sheets").mkdir(parents=True, exist_ok=True)
    ct = models_root / "loras/moss_image/community_turbo"

    # Use auto-detected b*_4step from Exp 4B if available, else B34
    b_star = 34
    p4_atlas = out_root / "exp4b_adaln_and_4step/pr_atlas_4step.json"
    if p4_atlas.exists():
        b_star = int(json.loads(p4_atlas.read_text()).get("b_star_4step", 34))
    print(f"[exp5] Using collapsed block b* = B{b_star}", flush=True)

    adapter_specs = [
        ("akhaliq_4step",  ct / "akhaliq_4step/moss_image_sft_4step_v2.0.safetensors",                                     4, None),
        ("lvl_15k_4step",  ct / "lvladikov_4step/_archive/checkpoints/moss_sft_4step_rank_64_lora_chk00015000_comfyui.safetensors", 4, LVL_SIGMAS),
        ("lvl_30k_4step",  ct / "lvladikov_4step/_archive/checkpoints/moss_sft_4step_rank_64_lora_chk00030000_comfyui.safetensors", 4, LVL_SIGMAS),
        ("lvl_39k_4step",  ct / "lvladikov_4step/_archive/checkpoints/moss_sft_4step_rank_64_lora_chk00039000_comfyui.safetensors", 4, LVL_SIGMAS),
        ("lvl_60k_4step",  ct / "lvladikov_4step/_archive/checkpoints/moss_sft_4step_rank_64_lora_chk00060000_comfyui.safetensors", 4, LVL_SIGMAS),
        ("pf_8step_r4",    ct / "potatoforge_mini/rank4/moss_image_sft_8step_dmd_rank4.safetensors",                       8, None),
    ]
    adapter_specs = [s for s in adapter_specs if s[1].exists()]
    if len(adapter_specs) < 3:
        print(f"[exp5] Need >=3 adapters, found {len(adapter_specs)}. Exiting cleanly.", flush=True)
        return

    pipe = MossTurboPipe(
        unet_rel="moss_image/moss_image_sft_deband_int8_convrot.safetensors",
        lora_rel=None,
    )
    pipe.encode_prompts([p for _, p in PROMPTS] + [""], unload_after=True)

    # 1. Render head-to-head comparison of all M Turbo local minima on 4 matched seeds + capture Step-1 sp4 @ b*
    seeds = [8001, 8002, 8003, 8004]
    M = len(adapter_specs)
    P = len(PROMPTS)
    D = 3072
    img_tokens = 64 * 64
    sp4_all = torch.zeros((M, P, len(seeds), 16, D), dtype=torch.float32)
    head_imgs: Dict[str, Dict[str, List]] = {}

    for mi, (aname, apath, stp, csigs) in enumerate(adapter_specs):
        lora = pipe.load_lora(apath)
        pipe.set_lora(lora)
        head_imgs[aname] = {}
        t_a = time.time()
        for pi, (pname, ptext) in enumerate(PROMPTS):
            imgs = []
            for si, sd in enumerate(seeds):
                captured = {}
                def bp(step_idx: int, _sigma: float):
                    if step_idx == 0:
                        def fn(args, extra):
                            out = extra["original_block"](args)
                            h = out["img"][:, :img_tokens].float()
                            g = h.view(1, 64, 64, D).view(1, 4, 16, 4, 16, D).mean(dim=(2, 4)).reshape(16, D)
                            captured["sp4"] = g.cpu()
                            return out
                        return {("single_block", b_star): fn}
                    return {}
                lat = pipe.sample_euler(
                    ptext, sd, steps=stp, cfg=1.0,
                    policy=LoraPolicy(name=aname),
                    block_patches_fn=bp,
                    custom_sigmas=csigs,
                )
                sp4_all[mi, pi, si] = captured["sp4"]
                imgs.append(pipe.decode(lat))
            head_imgs[aname][pname] = imgs
        print(f"[exp5] Rendered & probed {aname:16s} ({P*len(seeds)} imgs in {time.time()-t_a:.1f}s)", flush=True)
        pipe.set_lora(None)
        del lora
        torch.cuda.empty_cache()

    # 2. Cross-Turbo Activation PCA (center across the M Turbo models for each (prompt, seed)!)
    # Residuals R[m, p, s] = sp4[m, p, s] - mean_m(sp4[:, p, s])
    mean_m = sp4_all.mean(dim=0, keepdim=True)
    R = (sp4_all - mean_m).reshape(M * P * len(seeds), 16 * D).double()
    G = R @ R.T
    evals, evecs = torch.linalg.eigh(G)
    order = torch.argsort(evals, descending=True)
    evals = evals[order].clamp_min(1e-12)
    evecs = evecs[:, order]
    K = min(6, R.shape[0] - 1)
    # Recover principal directions in 16*D space
    V_pca = (R.T @ evecs[:, :K]) / evals[:K].sqrt().unsqueeze(0)  # [16*D, K]
    V_pca = V_pca.T.reshape(K, 16, D).float().contiguous()
    stds = (evals[:K] / max(R.shape[0] - 1, 1)).sqrt().float().contiguous()
    ev_ratio = (evals[:K] / evals.sum()).tolist()
    print(f"[exp5] Cross-Turbo PCA explained variance top-6: {[round(x, 3) for x in ev_ratio]} | stds[:3]={[round(x, 1) for x in stds[:3].tolist()]}", flush=True)

    save_file(
        {"basis_sp4": V_pca, "stds_sp4": stds, "b_star": torch.tensor([b_star], dtype=torch.int64)},
        str(out_dir / "cross_turbo_basins.safetensors"),
    )

    # 3. Render Fixed-Seed 2^3=8 Corner Permutation Grid on 4-step akhaliq (4 NFEs!) using Cross-Turbo PCA basins
    ak_path = adapter_specs[0][1]
    l_ak = pipe.load_lora(ak_path)
    pipe.set_lora(l_ak)
    pol_unclamp = LoraPolicy(name="4s_r1_05", gate_steps=1, split_block=21, early_scale_back=0.5, early_rank_mode_back="r1")
    corners = list(itertools.product([-1.0, 1.0], repeat=3))
    corner_labels = ["".join("+" if v > 0 else "-" for v in c) for c in corners]

    perm_imgs: Dict[str, List] = {}
    for pname, ptext in PROMPTS:
        imgs = []
        for c_vec in corners:
            cv = torch.tensor(c_vec, dtype=torch.float32) * 2.5
            delta = torch.einsum("k,ksd->sd", cv * stds[:3], V_pca[:3])
            bp = make_residual_patches(64, 64, pipe.dev, gate_steps=1, sp4_shifts={b_star: delta})
            lat = pipe.sample_euler(ptext, 8001, steps=4, cfg=1.0, policy=pol_unclamp, block_patches_fn=bp)
            imgs.append(pipe.decode(lat))
        perm_imgs[pname] = imgs

    pipe.set_lora(None)
    del l_ak, pipe
    torch.cuda.empty_cache()

    # Metrics + contact sheets
    scorer = metrics.DinoScorer(device="cuda:0")
    summary: Dict = {
        "b_star": b_star,
        "adapters": [s[0] for s in adapter_specs],
        "pca_explained_variance_top6": ev_ratio,
        "pca_stds_top6": stds.tolist(),
        "cross_model_div_on_same_seed": {},
        "permute_grid_4step_8corners": {},
        "elapsed_seconds": 0.0,
    }

    # Head-to-head contact sheets per prompt (rows = M adapters, cols = 4 seeds)
    anames = [s[0] for s in adapter_specs]
    for pname, _ in PROMPTS:
        # Measure cross-model diversity on fixed seed 8001
        same_seed_imgs = [head_imgs[a][pname][0] for a in anames]
        c_e, p_e = scorer.embed_cls_and_patches(same_seed_imgs)
        summary["cross_model_div_on_same_seed"][pname] = {
            "dino_div": metrics.pairwise_cosine_div(c_e),
            "patch_div": metrics.pairwise_patch_layout_div(p_e),
        }
        rows = [head_imgs[a][pname] for a in anames]
        metrics.make_contact_sheet(
            rows, anames, [f"s{s}" for s in seeds],
            out_dir / "sheets" / f"exp5_models_{pname}.jpg",
            title=f"Exp 5 Independent Turbo Local Minima (MOSS-SFT) | {pname}",
            thumb=256,
        )

    # 8-corner Cross-Turbo PCA permutation sheet
    p_rows, p_labels = [], []
    for pname, _ in PROMPTS:
        imgs = perm_imgs[pname]
        c_e, p_e = scorer.embed_cls_and_patches(imgs)
        dd = metrics.pairwise_cosine_div(c_e)
        pd = metrics.pairwise_patch_layout_div(p_e)
        ld, cd = metrics.structural_and_color_div(imgs)
        lp = float(np.mean([metrics.sharpness_metrics(im)["laplacian_rms"] for im in imgs]))
        summary["permute_grid_4step_8corners"][pname] = {
            "dino_div": dd, "patch_div": pd, "lum_div": ld, "col_div": cd, "lap_rms": lp
        }
        p_rows.append(imgs)
        p_labels.append(f"{pname}\nD={dd:.1f} P={pd:.1f} lap={lp:.1f}")
    metrics.make_contact_sheet(
        p_rows, p_labels, corner_labels,
        out_dir / "sheets" / "exp5_cross_turbo_permute_8corners.jpg",
        title=f"Exp 5 Cross-Turbo PCA 2^3 Basin Permute (4-step akhaliq, 4 NFEs, zero base rollouts, b*=B{b_star})",
        thumb=256,
    )

    summary["elapsed_seconds"] = time.time() - t0
    (out_dir / "exp5_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== EXP 5 CROSS-TURBO PCA SUMMARY ===", flush=True)
    for pname, _ in PROMPTS:
        cm = summary["cross_model_div_on_same_seed"][pname]
        pg = summary["permute_grid_4step_8corners"][pname]
        print(f"  {pname:12s} | Across {M} Turbo ckpts (s8001): D={cm['dino_div']:5.2f} P={cm['patch_div']:5.2f} | 4-step 8-Corner PCA: D={pg['dino_div']:5.2f} P={pg['patch_div']:5.2f} lap={pg['lap_rms']:4.1f}")
    print(f"[exp5] Done in {summary['elapsed_seconds']:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
