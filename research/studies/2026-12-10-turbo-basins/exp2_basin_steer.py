#!/usr/bin/env python3
"""Exp 2: Zero-training Step-1 steering, white-box R1+CFG hybrid, & fixed-seed basin permutation.

Reads Exp 1's `atlas_stats.safetensors` and `pr_atlas.json`, then tests on 4 HELD-OUT UNSEEN
prompts (never used in Exp 1 calibration) plus the sky banding sentinel:
  1. `teacher_25`            : 25-step CFG 3.0 ceiling (50 NFEs)
  2. `turbo_full`            : 8-step CFG 1.0 collapsed baseline (8 NFEs)
  3. `s1_drop_r1_late_cfg25` : Exp-0 white-box 9-NFE fix (strip R1 of B21-41 + CFG 2.5 on Step 1)
  4. `reseed_mutau_05`       : Analytical ReSeed (-0.5 * mu_ch_tau across B20..b* on Step 1, 8 NFEs)
  5. `ch_single_orth_r25`    : Prompt-general mu-orthogonal channel basis at b* (8 NFEs)
  6. `sp4_orth_r25`          : Prompt-general resolution-agnostic 4x4 spatial basis at b_sp4 (8 NFEs)
  7. `sp4_orth_r40`          : Stronger 4x4 spatial basis (radius 4.0) at b_sp4 (8 NFEs)
  8. `r1soft05_plus_sp4`     : Softened R1 (0.5 in B21-41 on Step 1) + 4x4 spatial steering (8 NFEs)
  9. `reseed_plus_sp4`       : Analytical ReSeed (-0.35 * mu_ch_tau) + 4x4 spatial steering (8 NFEs)

Also renders a Fixed-Seed 2^3 = 8 sign-corner Active Basin Permutation Grid (on 1024^2 AND
cross-resolution 832x1216) using the top 3 orthogonal 4x4 spatial basin vectors with zero teacher
passes at inference.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import metrics
from moss_turbo_pipe import LoraPolicy, MossTurboPipe, env_path

# Strict held-out prompts — NEVER used in Exp 1 calibration!
HELDOUT_PROMPTS: List[Tuple[str, str]] = [
    ("lighthouse", "A weathered stone lighthouse on a rocky cliff during a dramatic sunset storm, crashing waves, editorial landscape photograph."),
    ("cat_cafe", "A tabby cat sleeping on a stack of vintage books beside a sunlit cafe window, shallow depth of field photograph."),
    ("knight", "An ornate medieval knight standing in a misty pine forest at dawn, cinematic film still."),
    ("market", "A bustling narrow alleyway night market in Kyoto with warm paper lanterns and steam rising from street stalls, 35mm photography."),
]
SENTINEL_PROMPTS: List[Tuple[str, str]] = [
    ("sky", "A vast, calm cloudless sky fading smoothly from pale gold near the horizon to deep cerulean blue at the top, minimalist landscape."),
]


def gram_schmidt_orth(vecs: torch.Tensor, ref: Optional[torch.Tensor]) -> torch.Tensor:
    out = []
    r = (ref.double() / ref.double().norm()) if (ref is not None and float(ref.norm()) > 1e-12) else None
    for row in vecs.double():
        v = row.clone()
        if r is not None:
            v = v - (v @ r) * r
        for u in out:
            v = v - (v @ u) * u
        nrm = float(v.norm())
        if nrm > 1e-12:
            out.append(v / nrm)
    return torch.stack(out, dim=0) if out else torch.zeros((0, vecs.shape[1]), dtype=torch.float64)


def extract_channel_basis(
    cov_teacher: torch.Tensor,
    cov_turbo: torch.Tensor,
    cov_tb: Optional[torch.Tensor],
    mu: torch.Tensor,
    k: int = 8,
    orthogonalize_mu: bool = True,
    device: str = "cuda:0",
) -> Tuple[torch.Tensor, torch.Tensor, List[float]]:
    S_t = 0.5 * (cov_teacher.to(device, torch.float64) + cov_teacher.to(device, torch.float64).T)
    S_s = 0.5 * (cov_turbo.to(device, torch.float64) + cov_turbo.to(device, torch.float64).T)
    evals, evecs = torch.linalg.eigh(S_t)
    evals, evecs = evals.cpu(), evecs.cpu()
    S_s = S_s.cpu()
    order = torch.argsort(evals, descending=True)
    evals = evals[order].clamp_min(0.0)
    evecs = evecs[:, order]

    scored = []
    for i in range(min(32, evecs.shape[1])):
        v = evecs[:, i]
        vt = float(evals[i].item())
        if vt <= 1e-12:
            continue
        vs = float((v @ (S_s @ v)).item())
        gamma = (1.0 - float((v @ (cov_tb.double() @ v)).item()) / vt) if cov_tb is not None else (1.0 - vs / vt)
        lost = max(vt - vs, 0.0)
        score = lost if lost > 0 else vt * max(gamma, 0.0)
        scored.append((score, gamma, math.sqrt(vt), v))
    scored.sort(key=lambda x: -x[0])
    chosen = scored[:k]
    raw_vecs = torch.stack([c[3] for c in chosen], dim=0)
    stds = torch.tensor([c[2] for c in chosen], dtype=torch.float64)
    gammas = [c[1] for c in chosen]
    basis = gram_schmidt_orth(raw_vecs, mu if orthogonalize_mu else None)
    return basis.float(), stds[:basis.shape[0]].float(), gammas[:basis.shape[0]]


def extract_sp4_basis(
    sp4_teacher: torch.Tensor,
    mu_ch: Optional[torch.Tensor],
    k: int = 8,
    orthogonalize_mu: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    M, S, D = sp4_teacher.shape
    X = sp4_teacher.reshape(M, S * D).double()
    if orthogonalize_mu and mu_ch is not None and float(mu_ch.norm()) > 1e-12:
        r = mu_ch.double() / mu_ch.double().norm()
        X3 = X.view(M, S, D)
        X = (X3 - (X3 @ r).unsqueeze(-1) * r.view(1, 1, D)).reshape(M, S * D)
    G = X @ X.T
    evals, evecs = torch.linalg.eigh(G)
    order = torch.argsort(evals, descending=True)
    evals = evals[order].clamp_min(0.0)
    evecs = evecs[:, order]
    U, stds = [], []
    for i in range(min(k, M - 1)):
        lam = float(evals[i].item())
        if lam <= 1e-12:
            continue
        u = evecs[:, i] @ X
        u = u / u.norm().clamp_min(1e-12)
        U.append(u.view(S, D).float())
        stds.append(math.sqrt(lam / M))
    return torch.stack(U, dim=0), torch.tensor(stds, dtype=torch.float32)


def make_residual_patches(
    H: int,
    W: int,
    device: torch.device,
    gate_steps: int = 1,
    const_shifts: Optional[Dict[int, torch.Tensor]] = None,
    sp4_shifts: Optional[Dict[int, torch.Tensor]] = None,
):
    hw = H * W
    compiled: Dict[int, torch.Tensor] = {}
    for b in sorted(set(const_shifts or {}) | set(sp4_shifts or {})):
        acc = None
        if sp4_shifts and b in sp4_shifts:
            sp = sp4_shifts[b].to(device=device, dtype=torch.float32)
            D = sp.shape[-1]
            g = sp.view(4, 4, D).permute(2, 0, 1).unsqueeze(0)
            up = torch.nn.functional.interpolate(g, size=(H, W), mode="bilinear", align_corners=False)
            acc = up.squeeze(0).permute(1, 2, 0).reshape(1, hw, D)
        if const_shifts and b in const_shifts:
            cs = const_shifts[b].to(device=device, dtype=torch.float32).view(1, 1, -1)
            acc = cs if acc is None else (acc + cs)
        if acc is not None:
            compiled[b] = acc

    def fn(step_idx: int, sigma: float):
        if step_idx >= gate_steps or not compiled:
            return {}
        dit = {}
        for b, delta in compiled.items():
            def mk(d_t: torch.Tensor):
                def wrap(args, extra):
                    out = extra["original_block"](args)
                    img = out["img"]
                    img[:, :hw] = img[:, :hw] + d_t.to(device=img.device, dtype=img.dtype)
                    return out
                return wrap
            dit[("single_block", b)] = mk(delta)
        return dit

    return fn


def sample_coeffs(seed: int, k: int, radius: float, salt: int = 7000001) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(salt + seed * 1009)
    return (torch.rand(k, generator=g) * 2.0 - 1.0) * radius


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp1-dir", default="")
    ap.add_argument("--b-star", type=int, default=-1, help="Collapsed block override (-1 = auto)")
    ap.add_argument("--b-sp4", type=int, default=-1, help="Spatial 4x4 block override (-1 = auto closest to b*)")
    ap.add_argument("--n-seeds", type=int, default=6)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--tag", default="exp2")
    args = ap.parse_args()

    out_base = env_path("DETANGLE_TURBO_OUT")
    exp1_dir = Path(args.exp1_dir) if args.exp1_dir else (out_base / "exp1")
    out_root = out_base / args.tag
    out_root.mkdir(parents=True, exist_ok=True)

    atlas_meta = json.loads((exp1_dir / "pr_atlas.json").read_text())
    stats = load_file(str(exp1_dir / "atlas_stats.safetensors"), device="cpu")

    if args.b_star >= 0:
        b_star = args.b_star
    else:
        rows = atlas_meta["agg_vs_teacher_tau"]
        b_star = min(rows, key=lambda r: r["pr_ratio"])["block"]
    sp4_avail = sorted(int(k.split("_b")[1]) for k in stats if k.startswith("sp4_tau_b"))
    b_sp4 = args.b_sp4 if args.b_sp4 in sp4_avail else min(sp4_avail, key=lambda b: abs(b - b_star))
    print(f"[exp2] b_star={b_star}, b_sp4={b_sp4} (available sp4={sp4_avail})", flush=True)

    mu_ch = stats["mu_ch"]
    mu_ch_tau = stats["mu_ch_tau"]
    cov_tau = stats["cov_ch_tau"]
    cov_tur = stats["cov_ch_turbo"]
    cov_tb = stats["cov_ch_tb"]

    ch_basis_orth, ch_stds_orth, ch_gammas = extract_channel_basis(
        cov_tau[b_star], cov_tur[b_star], cov_tb[b_star], mu_ch[b_star], k=8, orthogonalize_mu=True
    )
    sp4_basis_orth, sp4_stds_orth = extract_sp4_basis(stats[f"sp4_tau_b{b_sp4:02d}"], mu_ch[b_sp4], k=8, orthogonalize_mu=True)

    save_file(
        {
            "mu_ch": mu_ch.float(),
            "mu_ch_tau": mu_ch_tau.float(),
            "ch_basis_orth": ch_basis_orth.float(),
            "ch_stds_orth": ch_stds_orth.float(),
            "sp4_basis_orth": sp4_basis_orth.float(),
            "sp4_stds_orth": sp4_stds_orth.float(),
        },
        str(out_root / f"moss_b{b_star:02d}.basin.safetensors"),
        metadata={"model_family": "MOSS-Image", "b_star": str(b_star), "b_sp4": str(b_sp4)},
    )

    pipe = MossTurboPipe()
    all_texts = [p for _, p in HELDOUT_PROMPTS + SENTINEL_PROMPTS] + [""]
    pipe.encode_prompts(all_texts, unload_after=True)
    H = W = args.size // 16
    turbo_pol = LoraPolicy(name="turbo_full", gate_steps=0)
    r1_drop_cfg25_pol = LoraPolicy(
        name="s1_drop_r1_late_cfg25",
        gate_steps=1,
        early_scale_front=1.0,
        early_scale_back=1.0,
        early_rank_mode_front="all",
        early_rank_mode_back="drop_r1",
        early_cfg=2.5,
    )
    r1_soft05_pol = LoraPolicy(
        name="s1_soft05_late",
        gate_steps=1,
        early_scale_front=1.0,
        early_scale_back=0.5,
        early_rank_mode_front="all",
        early_rank_mode_back="all",
    )

    seeds = [3001 + i for i in range(args.n_seeds)]
    sentinel_seeds = [3001, 3002]
    noises = {s: pipe.prepare_noise(s, args.size, args.size) for s in sorted(set(seeds + sentinel_seeds))}

    # Per-block incremental shift (delta_mu[b] = mu[b] - mu[b-1]) so cumulative multi-block
    # injection across reseed_blocks sums to exactly -alpha * (mu[b_star] - mu[reseed_blocks[0]-1])!
    reseed_lo = max(21, b_star - 10)
    reseed_blocks = list(range(reseed_lo, b_star + 1))
    dmu_tau = {b: (mu_ch_tau[b] - (mu_ch_tau[b - 1] if b > reseed_lo else torch.zeros_like(mu_ch_tau[b]))) for b in reseed_blocks}
    dmu_b1 = {b: (mu_ch[b] - (mu_ch[b - 1] if b > reseed_lo else torch.zeros_like(mu_ch[b]))) for b in reseed_blocks}

    def arm_specs():
        return [
            ("teacher_25", 50, lambda s: (25, 3.0, None, None)),
            ("turbo_full", 8, lambda s: (8, 1.0, turbo_pol, None)),
            ("s1_drop_r1_late_cfg25", 9, lambda s: (8, 1.0, r1_drop_cfg25_pol, None)),
            ("reseed_mu_05_inc", 8, lambda s: (
                8, 1.0, turbo_pol,
                make_residual_patches(H, W, pipe.dev, gate_steps=1, const_shifts={b: -0.5 * dmu_b1[b] for b in reseed_blocks}),
            )),
            ("reseed_mutau_05_inc", 8, lambda s: (
                8, 1.0, turbo_pol,
                make_residual_patches(H, W, pipe.dev, gate_steps=1, const_shifts={b: -0.5 * dmu_tau[b] for b in reseed_blocks}),
            )),
            ("ch_single_orth_r25", 8, lambda s: (
                8, 1.0, turbo_pol,
                make_residual_patches(
                    H, W, pipe.dev, gate_steps=1,
                    const_shifts={b_star: (sample_coeffs(s, ch_basis_orth.shape[0], 2.5) * ch_stds_orth) @ ch_basis_orth},
                ),
            )),
            ("sp4_orth_r25", 8, lambda s: (
                8, 1.0, turbo_pol,
                make_residual_patches(
                    H, W, pipe.dev, gate_steps=1,
                    sp4_shifts={b_sp4: torch.einsum("k,ksd->sd", sample_coeffs(s, sp4_basis_orth.shape[0], 2.5) * sp4_stds_orth, sp4_basis_orth)},
                ),
            )),
            ("r1soft05_plus_sp4", 8, lambda s: (
                8, 1.0, r1_soft05_pol,
                make_residual_patches(
                    H, W, pipe.dev, gate_steps=1,
                    sp4_shifts={b_sp4: torch.einsum("k,ksd->sd", sample_coeffs(s, sp4_basis_orth.shape[0], 2.5) * sp4_stds_orth, sp4_basis_orth)},
                ),
            )),
            ("reseed_plus_sp4", 8, lambda s: (
                8, 1.0, turbo_pol,
                make_residual_patches(
                    H, W, pipe.dev, gate_steps=1,
                    const_shifts={b: -0.5 * dmu_b1[b] for b in reseed_blocks},
                    sp4_shifts={b_sp4: torch.einsum("k,ksd->sd", sample_coeffs(s, sp4_basis_orth.shape[0], 2.5) * sp4_stds_orth, sp4_basis_orth)},
                ),
            )),
        ]

    arms = arm_specs()
    timings: Dict[str, List[float]] = {}
    for arm_name, _nfes, mk_fn in arms:
        arm_dir = out_root / "images" / arm_name
        arm_dir.mkdir(parents=True, exist_ok=True)
        times = []
        jobs = [(pid, ptxt, s) for pid, ptxt in HELDOUT_PROMPTS for s in seeds] + [
            (pid, ptxt, s) for pid, ptxt in SENTINEL_PROMPTS for s in sentinel_seeds
        ]
        for pid, ptxt, s in jobs:
            p_out = arm_dir / f"{pid}_s{s}.png"
            if p_out.exists():
                continue
            steps, cfg, pol, bp_fn = mk_fn(s)
            t0 = time.time()
            lat = pipe.sample_euler(ptxt, seed=s, steps=steps, cfg=cfg, width=args.size, height=args.size,
                                    policy=pol, block_patches_fn=bp_fn, initial_noise=noises[s])
            pipe.decode(lat).save(p_out)
            times.append(time.time() - t0)
        timings[arm_name] = times
        print(f"[exp2] arm={arm_name:22s} rendered={len(times):2d} mean={(float(np.mean(times)) if times else 0.0):.2f}s/img", flush=True)

    # Fixed-seed 2^3 = 8 sign-corner Active Basin Permutation Grid (both full Turbo + r1_soft05)
    corners = list(itertools.product((-1.0, 1.0), repeat=3))
    corner_labels = ["".join("+" if c > 0 else "-" for c in cr) for cr in corners]
    perm_dir = out_root / "permute_grid"
    perm_dir.mkdir(parents=True, exist_ok=True)
    fixed_seed = 3001
    perm_rows = []
    for pid, ptxt in HELDOUT_PROMPTS:
        imgs = []
        for lbl, cr in zip(corner_labels, corners):
            p_out = perm_dir / f"{pid}_s{fixed_seed}_{lbl}.png"
            if not p_out.exists():
                c_vec = torch.tensor(cr, dtype=torch.float32) * 3.0
                sp_shift = torch.einsum("k,ksd->sd", c_vec * sp4_stds_orth[:3], sp4_basis_orth[:3])
                bp_fn = make_residual_patches(H, W, pipe.dev, gate_steps=1, sp4_shifts={b_sp4: sp_shift})
                lat = pipe.sample_euler(ptxt, seed=fixed_seed, steps=8, cfg=1.0, width=args.size, height=args.size,
                                        policy=r1_soft05_pol, block_patches_fn=bp_fn, initial_noise=noises[fixed_seed])
                pipe.decode(lat).save(p_out)
            imgs.append(p_out)
        perm_rows.append((f"{pid}\nfixed s={fixed_seed}", imgs))

    # Cross-resolution transfer (832x1216) on `knight`
    W_rect, H_rect = 832, 1216
    n_rect = pipe.prepare_noise(fixed_seed, W_rect, H_rect)
    rect_imgs = []
    for lbl, cr in zip(corner_labels, corners):
        p_out = perm_dir / f"knight_832x1216_s{fixed_seed}_{lbl}.png"
        if not p_out.exists():
            c_vec = torch.tensor(cr, dtype=torch.float32) * 3.0
            sp_shift = torch.einsum("k,ksd->sd", c_vec * sp4_stds_orth[:3], sp4_basis_orth[:3])
            bp_fn = make_residual_patches(H_rect // 16, W_rect // 16, pipe.dev, gate_steps=1, sp4_shifts={b_sp4: sp_shift})
            lat = pipe.sample_euler(HELDOUT_PROMPTS[2][1], seed=fixed_seed, steps=8, cfg=1.0, width=W_rect, height=H_rect,
                                    policy=r1_soft05_pol, block_patches_fn=bp_fn, initial_noise=n_rect)
            pipe.decode(lat).save(p_out)
        rect_imgs.append(p_out)

    del pipe
    torch.cuda.empty_cache()

    scorer = metrics.DinoScorer(device="cuda:0")
    summary: Dict[str, dict] = {}
    ref_embs: Dict[str, Dict[Tuple[str, int], torch.Tensor]] = {}
    for arm_name, nfes, _ in arms:
        arm_dir = out_root / "images" / arm_name
        paths = [arm_dir / f"{pid}_s{s}.png" for pid, _ in HELDOUT_PROMPTS for s in seeds]
        embs, patches = scorer.embed_paths(paths, batch_size=16, return_patches=True)
        idx_map, per_div, per_ven, per_pdiv, per_ldiv, per_cdiv, sharps, bands = {}, {}, {}, {}, {}, {}, [], []
        k = 0
        for pid, _ in HELDOUT_PROMPTS:
            sub = embs[k:k + len(seeds)]
            sub_p = patches[k:k + len(seeds)]
            p_paths = [arm_dir / f"{pid}_s{s}.png" for s in seeds]
            d, v = metrics.pairwise_dino_diversity(sub)
            pd = metrics.pairwise_patch_layout_div(sub_p)
            ld, cd = metrics.structural_and_color_div(p_paths)
            per_div[pid], per_ven[pid], per_pdiv[pid], per_ldiv[pid], per_cdiv[pid] = d, v, pd, ld, cd
            for j, s in enumerate(seeds):
                idx_map[(pid, s)] = sub[j]
                p = arm_dir / f"{pid}_s{s}.png"
                sharps.append(metrics.sharpness_metrics(p))
                bands.append(metrics.banding_local_score(p))
            k += len(seeds)
        if arm_name in ("turbo_full", "teacher_25"):
            ref_embs[arm_name] = idx_map
        sky_hf = [metrics.hf_chroma_power(arm_dir / f"{pid}_s{s}.png") for pid, _ in SENTINEL_PROMPTS for s in sentinel_seeds]
        sky_b = [metrics.banding_local_score(arm_dir / f"{pid}_s{s}.png") for pid, _ in SENTINEL_PROMPTS for s in sentinel_seeds]
        summary[arm_name] = {
            "nfes": nfes,
            "sec_per_img": float(np.mean(timings[arm_name])) if timings[arm_name] else None,
            "dino_div_mean": float(np.mean(list(per_div.values()))),
            "dino_div_by_prompt": per_div,
            "vendi_mean": float(np.mean(list(per_ven.values()))),
            "patch_layout_div_mean": float(np.mean(list(per_pdiv.values()))),
            "lum_struct_div_mean": float(np.mean(list(per_ldiv.values()))),
            "color_div_mean": float(np.mean(list(per_cdiv.values()))),
            "lap_rms_mean": float(np.mean([x["lap_rms"] for x in sharps])),
            "rgb_std_mean": float(np.mean([x["rgb_std"] for x in sharps])),
            "content_band_mean": float(np.mean(bands)),
            "sky_band_mean": float(np.mean(sky_b)),
            "sky_hf_power_mean": float(np.mean(sky_hf)),
            "_embs": idx_map,
        }

    ref_sky = summary["turbo_full"]["sky_hf_power_mean"]
    for arm_name, rec in summary.items():
        idx_map = rec.pop("_embs")
        rec["sky_hf_db_vs_turbo"] = float(10.0 * np.log10(max(rec["sky_hf_power_mean"], 1.0) / max(ref_sky, 1.0)))
        for rn in ("turbo_full", "teacher_25"):
            rec[f"drift_vs_{rn}"] = float(np.mean([float(1.0 - (idx_map[k] @ ref_embs[rn][k]).item()) * 100.0 for k in idx_map]))

    perm_stats = {}
    for pid, _ in HELDOUT_PROMPTS:
        ps = [perm_dir / f"{pid}_s{fixed_seed}_{lbl}.png" for lbl in corner_labels]
        e, pt = scorer.embed_paths(ps, return_patches=True)
        d, v = metrics.pairwise_dino_diversity(e)
        pd = metrics.pairwise_patch_layout_div(pt)
        ld, cd = metrics.structural_and_color_div(ps)
        lap = float(np.mean([metrics.sharpness_metrics(p)["lap_rms"] for p in ps]))
        perm_stats[pid] = {"dino_div": d, "vendi": v, "patch_div": pd, "lum_div": ld, "col_div": cd, "lap_rms": lap}
    e_r, pt_r = scorer.embed_paths(rect_imgs, return_patches=True)
    d_r, v_r = metrics.pairwise_dino_diversity(e_r)
    pd_r = metrics.pairwise_patch_layout_div(pt_r)
    ld_r, cd_r = metrics.structural_and_color_div(rect_imgs)
    perm_stats["knight_832x1216"] = {
        "dino_div": d_r, "vendi": v_r, "patch_div": pd_r, "lum_div": ld_r, "col_div": cd_r,
        "lap_rms": float(np.mean([metrics.sharpness_metrics(p)["lap_rms"] for p in rect_imgs])),
    }

    report = {"b_star": b_star, "b_sp4": b_sp4, "ch_gammas_top8": ch_gammas, "arms": summary, "permute_grid_8corners": perm_stats}
    (out_root / "exp2_summary.json").write_text(json.dumps(report, indent=2) + "\n")

    sheets_dir = out_root / "sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    for pid, _ in HELDOUT_PROMPTS:
        rows = []
        for arm_name, _, _ in arms:
            r = summary[arm_name]
            lbl = f"{arm_name}\ndiv={r['dino_div_by_prompt'][pid]:.1f} pat={r['patch_layout_div_mean']:.1f} lap={r['lap_rms_mean']:.1f}"
            rows.append((lbl, [out_root / "images" / arm_name / f"{pid}_s{s}.png" for s in seeds]))
        metrics.make_contact_sheet(rows, [f"seed {s}" for s in seeds], sheets_dir / f"exp2_{pid}.jpg", tile_size=224,
                                   title=f"Exp 2 Held-Out Steering (b*={b_star}, b_sp4={b_sp4}) — {pid}")

    metrics.make_contact_sheet(
        perm_rows + [("knight 832x1216\nfixed s=3001", rect_imgs)],
        corner_labels,
        sheets_dir / "exp2_permute_8corners.jpg",
        tile_size=224,
        title=f"Exp 2 Fixed-Seed 2^3 Basin Permutation (r1_soft05 + sp4_orth @ b={b_sp4}, zero teacher passes)",
    )

    print(f"\n=== EXP 2 HELD-OUT STEERING SUMMARY (b*={b_star}, b_sp4={b_sp4}) ===")
    hdr = f"{'arm':22s} | {'NFE':>3s} | {'s/im':>4s} | {'DINO':>5s} | {'Ven':>4s} | {'PatD':>5s} | {'LumD':>5s} | {'ColD':>5s} | {'lap':>5s} | {'band':>4s} | {'skyB':>4s} | {'vsTur':>5s}"
    print(hdr)
    print("-" * len(hdr))
    for arm_name, _, _ in arms:
        r = summary[arm_name]
        st = f"{r['sec_per_img']:.2f}" if r["sec_per_img"] is not None else "n/a"
        print(
            f"{arm_name:22s} | {r['nfes']:3d} | {st:>4s} | {r['dino_div_mean']:5.2f} | {r['vendi_mean']:4.2f} | "
            f"{r['patch_layout_div_mean']:5.2f} | {r['lum_struct_div_mean']:5.2f} | {r['color_div_mean']:5.2f} | "
            f"{r['lap_rms_mean']:5.1f} | {r['content_band_mean']:4.2f} | {r['sky_band_mean']:4.2f} | {r['drift_vs_turbo_full']:5.1f}"
        )
    print("\n=== EXP 2 FIXED-SEED 8-CORNER BASIN PERMUTATION ===")
    for k, v in perm_stats.items():
        print(f"  {k:18s}: DINO={v['dino_div']:5.2f} Vendi={v['vendi']:4.2f} PatchD={v['patch_div']:5.2f} LumD={v['lum_div']:5.2f} ColD={v['col_div']:5.2f} lap={v['lap_rms']:4.1f}")


if __name__ == "__main__":
    main()
