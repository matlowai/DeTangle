#!/usr/bin/env python3
"""Exp 1: MOSS-Image 42-block Participation-Ratio (PR) cliff & counterfactual contraction atlas.

Uses the exact streaming N x N centred Gram algebra (chunked FP64 on GPU, zero large host-RAM
staging) to measure, across all 42 MOSS transformer blocks:
  - Base Step 1 (sigma=1.0) vs Turbo Step 1 (sigma=1.0) on identical initial noises
  - Optional Base early-commitment anchor (Teacher rolled tau steps with CFG 3.0)
  - Exact full-tensor (4096 x 3072 = 12.6M dim) Total Variance (TV), Participation Ratio (PR),
    Concentration (TV/PR), and counterfactual suppression scores gamma_k on the top-16 Base PCs
  - Prompt-aggregated channel-space mean shift mu_b [42, 3072], channel covariance & contraction
    matrices [42, 3072, 3072], and coarse 4x4 spatial mean/contraction tensors for Exp 2 steering.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from moss_turbo_pipe import LoraPolicy, MossTurboPipe, env_path

PROMPTS: List[Tuple[str, str]] = [
    ("fox", "A red fox sitting in fresh snow at golden hour, crisp wildlife photograph."),
    ("wizard", "A wizard casting a glowing spell inside an ancient cluttered stone workshop, dramatic cinematic lighting."),
    ("portrait", "A candid medium photograph of a young woman standing on a rainy city street at night, neon reflections."),
    ("ramen", "A steaming ceramic bowl of tonkotsu ramen on a wooden counter in a cozy Tokyo shop, editorial food photography."),
]


class _StopAfterGroup(Exception):
    pass


def gram_stats(G_bb: torch.Tensor, G_tt: torch.Tensor, G_tb: torch.Tensor, n: int, top_k: int = 16) -> dict:
    """Exact TV, PR, Conc, and top-k counterfactual suppression gamma_k from N x N centred Grams.

    G_bb = X_b X_b^T, G_tt = X_t X_t^T, G_tb = X_t X_b^T (all FP64, centred over N samples).
    Delta = X_t - X_b => G_db = G_tb - G_bb.
    Along base eigenvector u_k = X_b^T v_k / sqrt(N lam_k):
      gamma_k = -Cov(u_k^T r_b, u_k^T delta) / Var(u_k^T r_b) = -(v_k^T G_db v_k) / (N lam_k)
              = 1 - (v_k^T G_tb v_k) / (N lam_k).
    Also compute projected turbo variance ratio along u_k:
      ret_k = Var(u_k^T r_t) / Var(u_k^T r_b) = (v_k^T (G_tb^T ...)) wait:
      (X_t u_k) = G_tb v_k / sqrt(N lam_k) => ||X_t u_k||^2 / (N lam_k) = ||G_tb v_k||^2 / (N lam_k)^2!
    """
    evals_b, evecs_b = torch.linalg.eigh(G_bb)
    evals_t = torch.linalg.eigvalsh(G_tt)
    evals_b = evals_b.clamp_min(0.0)
    evals_t = evals_t.clamp_min(0.0)

    lam_b = evals_b / n
    lam_t = evals_t / n
    tv_b = float(lam_b.sum().item())
    tv_t = float(lam_t.sum().item())
    pr_b = float((tv_b ** 2) / max(float((lam_b ** 2).sum().item()), 1e-300))
    pr_t = float((tv_t ** 2) / max(float((lam_t ** 2).sum().item()), 1e-300))

    # Descending order for base PCs
    order = torch.argsort(evals_b, descending=True)
    eb = evals_b[order]
    vb = evecs_b[:, order]
    k_use = min(top_k, n - 1)
    gammas = []
    ret_var = []
    pc_shares_b = []
    for k in range(k_use):
        denom = float(eb[k].item())
        if denom <= 1e-12:
            gammas.append(0.0)
            ret_var.append(0.0)
            pc_shares_b.append(0.0)
            continue
        vk = vb[:, k]
        tb_proj = float((vk @ (G_tb @ vk)).item())
        gamma_k = 1.0 - tb_proj / denom
        xt_u = G_tb @ vk
        ret_k = float((xt_u @ xt_u).item()) / (denom * denom)
        gammas.append(gamma_k)
        ret_var.append(ret_k)
        pc_shares_b.append(float(denom / max(tv_b * n, 1e-300)))

    # Overall mean variance-weighted suppression across top_k base PCs
    w_sum = sum(pc_shares_b)
    w_gamma = sum(g * w for g, w in zip(gammas, pc_shares_b)) / max(w_sum, 1e-12)
    return {
        "tv_base": tv_b,
        "tv_turbo": tv_t,
        "tv_ratio": tv_t / max(tv_b, 1e-300),
        "pr_base": pr_b,
        "pr_turbo": pr_t,
        "pr_ratio": pr_t / max(pr_b, 1e-300),
        "conc_base": tv_b / max(pr_b, 1e-300),
        "conc_turbo": tv_t / max(pr_t, 1e-300),
        "conc_ratio": (tv_t / max(pr_t, 1e-300)) / max(tv_b / max(pr_b, 1e-300), 1e-300),
        "pc1_share_base": float(eb[0].item() / max(tv_b * n, 1e-300)),
        "pc1_share_turbo": float(evals_t.max().item() / max(tv_t * n, 1e-300)),
        "gamma_top16": gammas,
        "ret_var_top16": ret_var,
        "gamma_weighted_top16": w_gamma,
    }


def _pool_4x4(h: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """h: [HW, D] -> [16, D] average-pooled onto a 4x4 spatial grid."""
    D = h.shape[-1]
    g = h.view(H, W, D).permute(2, 0, 1).unsqueeze(0)  # [1, D, H, W]
    p = torch.nn.functional.adaptive_avg_pool2d(g, (4, 4))  # [1, D, 4, 4]
    return p.squeeze(0).permute(1, 2, 0).reshape(16, D)


@torch.inference_mode()
def capture_group(
    pipe: MossTurboPipe,
    blocks: List[int],
    latents: List[torch.Tensor],
    sigma: float,
    ctx: torch.Tensor,
    policy: LoraPolicy | None,
    H: int,
    W: int,
    batch_size: int = 4,
) -> Dict[int, torch.Tensor]:
    """Run batched forward passes stopping after `blocks[-1]`, returning {b: [N, HW, D] bf16 on GPU}."""
    n = len(latents)
    hw = H * W
    D = pipe.dm.layers[0].norm1.weight.shape[0]
    bufs = {b: torch.empty((n, hw, D), device=pipe.dev, dtype=torch.bfloat16) for b in blocks}
    last_b = blocks[-1]
    step_box = {"step": 0, "disable_lora": False}
    lora_handles = pipe._attach_lora_hooks(policy, step_box) if policy is not None else []
    try:
        for i0 in range(0, n, batch_size):
            i1 = min(i0 + batch_size, n)
            x_b = torch.cat(latents[i0:i1], dim=0).to(pipe.dev, torch.float32)
            dit = {}
            for b in blocks:
                def mk(bi: int, s0: int, s1: int):
                    def wrap(args, extra):
                        out = extra["original_block"](args)
                        bufs[bi][s0:s1].copy_(out["img"][:, :hw].to(torch.bfloat16))
                        if bi == last_b:
                            raise _StopAfterGroup
                        return out
                    return wrap
                dit[("single_block", b)] = mk(b, i0, i1)
            try:
                pipe.forward_denoised(x_b, sigma, ctx, {"patches_replace": {"dit": dit}})
            except _StopAfterGroup:
                pass
    finally:
        for h in lora_handles:
            h.remove()
    return bufs


@torch.inference_mode()
def rollout_teacher_to_step(
    pipe: MossTurboPipe,
    prompt: str,
    noises: List[torch.Tensor],
    total_steps: int,
    target_step: int,
    cfg: float = 3.0,
    batch_size: int = 4,
) -> Tuple[List[torch.Tensor], float]:
    """Roll base teacher `target_step` Euler steps in batches and return latents + sigma at target_step."""
    pos_ctx = pipe._cond_cache[prompt][0]
    neg_ctx = pipe._cond_cache[""][0]
    sigs = pipe.sigmas(total_steps, "simple")
    out_lats: List[torch.Tensor] = []
    for i0 in range(0, len(noises), batch_size):
        x = torch.cat(noises[i0:i0 + batch_size], dim=0).to(pipe.dev, torch.float32) * float(sigs[0])
        for i in range(target_step):
            s_cur = float(sigs[i])
            s_next = float(sigs[i + 1])
            d_pos = pipe.forward_denoised(x, s_cur, pos_ctx)
            d_neg = pipe.forward_denoised(x, s_cur, neg_ctx)
            denoised = d_neg + cfg * (d_pos - d_neg)
            x = x + ((x - denoised) / s_cur) * (s_next - s_cur)
        for j in range(x.shape[0]):
            out_lats.append(x[j:j + 1].detach().cpu())
    return out_lats, float(sigs[target_step])


def centred_cross_grams(Xb: torch.Tensor, Xt: torch.Tensor, chunk_cols: int = 131072):
    """Exact FP64 centred Grams (G_bb, G_tt, G_tb) on GPU from [N, HW, D] bf16 tensors."""
    n = Xb.shape[0]
    fb = Xb.reshape(n, -1)
    ft = Xt.reshape(n, -1)
    dim = fb.shape[1]
    G_bb = torch.zeros((n, n), device=Xb.device, dtype=torch.float64)
    G_tt = torch.zeros((n, n), device=Xb.device, dtype=torch.float64)
    G_tb = torch.zeros((n, n), device=Xb.device, dtype=torch.float64)
    for s in range(0, dim, chunk_cols):
        cb = fb[:, s:s + chunk_cols].double()
        ct = ft[:, s:s + chunk_cols].double()
        cb -= cb.mean(0, keepdim=True)
        ct -= ct.mean(0, keepdim=True)
        G_bb.addmm_(cb, cb.T)
        G_tt.addmm_(ct, ct.T)
        G_tb.addmm_(ct, cb.T)
        del cb, ct
    return G_bb, G_tt, G_tb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=32, help="Matched noises per prompt (default 32)")
    ap.add_argument("--batch-size", type=int, default=4, help="Batch size on GPU (default 4)")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--group-size", type=int, default=14, help="Blocks staged per pass on GPU (14 -> ~11 GB VRAM at N=32)")
    ap.add_argument("--teacher-tau", type=int, default=6, help="Teacher step index (of 25) for early-commitment anchor (step 6 -> sigma=0.9406)")
    ap.add_argument("--tag", default="exp1")
    args = ap.parse_args()

    out_root = env_path("DETANGLE_TURBO_OUT") / args.tag
    out_root.mkdir(parents=True, exist_ok=True)
    H = W = args.size // 16

    pipe = MossTurboPipe()
    D = pipe.dm.layers[0].norm1.weight.shape[0]
    n_blocks = pipe.n_blocks
    pipe.encode_prompts([p for _, p in PROMPTS] + [""], unload_after=True)
    turbo_policy = LoraPolicy(name="turbo_full", gate_steps=0)

    # Prompt-aggregated tensors saved for Exp 2 steering:
    #   mu_ch[b]        : [D] mean channel shift E[h_turbo - h_base] at Step 1 (sigma=1.0)
    #   mu_ch_tau[b]    : [D] mean channel shift E[h_turbo_s1 - h_teacher_tau]
    #   cov_ch_base[b]  : [D, D] within-prompt centred channel covariance of Base Step 1 (averaged over prompts)
    #   cov_ch_tau[b]   : [D, D] within-prompt centred channel covariance of Teacher step tau
    #   cov_ch_turbo[b] : [D, D] within-prompt centred channel covariance of Turbo Step 1
    #   cov_ch_tb[b]    : [D, D] within-prompt cross-covariance E[h_turbo_c h_base_c^T]
    #   mu_sp4[b]       : [16, D] 4x4 spatially pooled mean shift at Step 1
    #   sp4_base_diff   : list of per-prompt centred [N, 16, D] residuals at top blocks (saved compactly for selected blocks)
    mu_ch = torch.zeros((n_blocks, D), dtype=torch.float64)
    mu_ch_tau = torch.zeros((n_blocks, D), dtype=torch.float64)
    mu_sp4 = torch.zeros((n_blocks, 16, D), dtype=torch.float64)
    cov_ch_base = torch.zeros((n_blocks, D, D), dtype=torch.float64)
    cov_ch_tau = torch.zeros((n_blocks, D, D), dtype=torch.float64)
    cov_ch_turbo = torch.zeros((n_blocks, D, D), dtype=torch.float64)
    cov_ch_tb = torch.zeros((n_blocks, D, D), dtype=torch.float64)
    # Also store compact [n_prompts * N, 16, 64] or full [16, D] spatial covariance for key blocks later;
    # here store exact per-block 4x4 spatial delta stats across prompts for selected blocks via streaming!
    sp4_samples_base: Dict[int, List[torch.Tensor]] = {}
    sp4_samples_tau: Dict[int, List[torch.Tensor]] = {}
    sp4_samples_turbo: Dict[int, List[torch.Tensor]] = {}
    sp4_keep_blocks = {18, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40}

    per_prompt_records: Dict[str, dict] = {}
    groups = [list(range(i, min(i + args.group_size, n_blocks))) for i in range(0, n_blocks, args.group_size)]
    t_all = time.time()

    for p_idx, (pid, ptxt) in enumerate(PROMPTS):
        tp0 = time.time()
        ctx = pipe._cond_cache[pid if pid in pipe._cond_cache else ptxt][0]
        noises = [pipe.prepare_noise(2000 + p_idx * 1000 + i, args.size, args.size) for i in range(args.n_seeds)]
        print(f"[exp1] prompt={pid} rolling Teacher tau={args.teacher_tau}/25 for N={args.n_seeds} noises...", flush=True)
        tau_lats, sigma_tau = rollout_teacher_to_step(pipe, ptxt, noises, total_steps=25, target_step=args.teacher_tau, cfg=3.0, batch_size=args.batch_size)
        print(f"[exp1] prompt={pid} teacher rollout done in {time.time()-tp0:.1f}s (sigma_tau={sigma_tau:.4f})", flush=True)

        blk_s1_stats = {}
        blk_tau_stats = {}
        for g in groups:
            Xb = capture_group(pipe, g, noises, 1.0, ctx, policy=None, H=H, W=W, batch_size=args.batch_size)
            Xt = capture_group(pipe, g, noises, 1.0, ctx, policy=turbo_policy, H=H, W=W, batch_size=args.batch_size)
            Xtau = capture_group(pipe, g, tau_lats, sigma_tau, ctx, policy=None, H=H, W=W, batch_size=args.batch_size)
            for b in g:
                # 1. Exact full-tensor N x N Gram stats: Turbo Step 1 vs Base Step 1
                G_bb, G_tt, G_tb = centred_cross_grams(Xb[b], Xt[b])
                st_s1 = gram_stats(G_bb, G_tt, G_tb, args.n_seeds)
                # Also mean shift L2 relative to base norm
                mb = Xb[b].float().mean(0)
                mt = Xt[b].float().mean(0)
                mtau = Xtau[b].float().mean(0)
                st_s1["mu_l2_rel"] = float((mt - mb).norm().item() / max(mb.norm().item(), 1e-12))
                blk_s1_stats[b] = st_s1

                # 2. Exact full-tensor N x N Gram stats: Turbo Step 1 vs Teacher step tau
                G_uu, _, G_tu = centred_cross_grams(Xtau[b], Xt[b])
                st_tau = gram_stats(G_uu, G_tt, G_tu, args.n_seeds)
                st_tau["mu_l2_rel"] = float((mt - mtau).norm().item() / max(mtau.norm().item(), 1e-12))
                blk_tau_stats[b] = st_tau

                # 3. Channel-pooled stats [N, D]
                cb = Xb[b].float().mean(1).double()     # [N, D]
                ct = Xt[b].float().mean(1).double()     # [N, D]
                cu = Xtau[b].float().mean(1).double()   # [N, D]
                mu_ch[b] += (ct - cb).mean(0).cpu() / len(PROMPTS)
                mu_ch_tau[b] += (ct - cu).mean(0).cpu() / len(PROMPTS)
                cb_c = cb - cb.mean(0, keepdim=True)
                ct_c = ct - ct.mean(0, keepdim=True)
                cu_c = cu - cu.mean(0, keepdim=True)
                cov_ch_base[b] += ((cb_c.T @ cb_c) / args.n_seeds).cpu() / len(PROMPTS)
                cov_ch_turbo[b] += ((ct_c.T @ ct_c) / args.n_seeds).cpu() / len(PROMPTS)
                cov_ch_tau[b] += ((cu_c.T @ cu_c) / args.n_seeds).cpu() / len(PROMPTS)
                cov_ch_tb[b] += ((ct_c.T @ cb_c) / args.n_seeds).cpu() / len(PROMPTS)

                # 4. 4x4 spatial mean shift
                sb = torch.stack([_pool_4x4(Xb[b][i].float(), H, W) for i in range(args.n_seeds)], dim=0)  # [N, 16, D]
                st_sp = torch.stack([_pool_4x4(Xt[b][i].float(), H, W) for i in range(args.n_seeds)], dim=0)
                mu_sp4[b] += (st_sp - sb).mean(0).double().cpu() / len(PROMPTS)
                if b in sp4_keep_blocks:
                    su = torch.stack([_pool_4x4(Xtau[b][i].float(), H, W) for i in range(args.n_seeds)], dim=0)
                    sp4_samples_base.setdefault(b, []).append((sb - sb.mean(0, keepdim=True)).to(torch.float16).cpu())
                    sp4_samples_tau.setdefault(b, []).append((su - su.mean(0, keepdim=True)).to(torch.float16).cpu())
                    sp4_samples_turbo.setdefault(b, []).append((st_sp - st_sp.mean(0, keepdim=True)).to(torch.float16).cpu())
            del Xb, Xt, Xtau
            torch.cuda.empty_cache()

        per_prompt_records[pid] = {
            "prompt": ptxt,
            "sigma_tau": sigma_tau,
            "vs_base_s1": [blk_s1_stats[b] for b in range(n_blocks)],
            "vs_teacher_tau": [blk_tau_stats[b] for b in range(n_blocks)],
        }
        print(f"[exp1] prompt={pid} all 42 blocks done in {time.time()-tp0:.1f}s", flush=True)

    # Aggregate mean curves across prompts
    agg_s1 = []
    agg_tau = []
    for b in range(n_blocks):
        def agg(key_group):
            recs = [per_prompt_records[pid][key_group][b] for pid, _ in PROMPTS]
            return {
                "block": b,
                "pr_base": float(np.mean([r["pr_base"] for r in recs])),
                "pr_turbo": float(np.mean([r["pr_turbo"] for r in recs])),
                "pr_ratio": float(np.mean([r["pr_ratio"] for r in recs])),
                "tv_ratio": float(np.mean([r["tv_ratio"] for r in recs])),
                "conc_ratio": float(np.mean([r["conc_ratio"] for r in recs])),
                "pc1_base": float(np.mean([r["pc1_share_base"] for r in recs])),
                "pc1_turbo": float(np.mean([r["pc1_share_turbo"] for r in recs])),
                "gamma_w16": float(np.mean([r["gamma_weighted_top16"] for r in recs])),
                "gamma_pc1": float(np.mean([r["gamma_top16"][0] for r in recs])),
                "ret_pc1": float(np.mean([r["ret_var_top16"][0] for r in recs])),
                "mu_l2_rel": float(np.mean([r["mu_l2_rel"] for r in recs])),
            }
        agg_s1.append(agg("vs_base_s1"))
        agg_tau.append(agg("vs_teacher_tau"))

    atlas_json = {
        "n_seeds": args.n_seeds,
        "size": args.size,
        "teacher_tau": args.teacher_tau,
        "elapsed_seconds": time.time() - t_all,
        "agg_vs_base_s1": agg_s1,
        "agg_vs_teacher_tau": agg_tau,
        "per_prompt": per_prompt_records,
    }
    (out_root / "pr_atlas.json").write_text(json.dumps(atlas_json, indent=2) + "\n")

    # Save channel & 4x4 spatial tensors for Exp 2 (safetensors only — never pickles!)
    tensors = {
        "mu_ch": mu_ch.float(),
        "mu_ch_tau": mu_ch_tau.float(),
        "mu_sp4": mu_sp4.float(),
        "cov_ch_base": cov_ch_base.float(),
        "cov_ch_tau": cov_ch_tau.float(),
        "cov_ch_turbo": cov_ch_turbo.float(),
        "cov_ch_tb": cov_ch_tb.float(),
    }
    for b in sorted(sp4_keep_blocks):
        tensors[f"sp4_base_b{b:02d}"] = torch.cat(sp4_samples_base[b], dim=0)
        tensors[f"sp4_tau_b{b:02d}"] = torch.cat(sp4_samples_tau[b], dim=0)
        tensors[f"sp4_turbo_b{b:02d}"] = torch.cat(sp4_samples_turbo[b], dim=0)
    save_file(tensors, str(out_root / "atlas_stats.safetensors"))

    # Print full 42-block table (no truncation!)
    print(f"\n=== EXP 1: 42-BLOCK PR & CONTRACTION ATLAS (N={args.n_seeds} x {len(PROMPTS)} prompts, {time.time()-t_all:.1f}s) ===")
    print("blk | PR_b1  PR_t1  PRt/b1 | TVt/b1 Conct/b | gamW16 gamPC1 | PR_tau PRt/tau Conct/tau | mu_rel_b1")
    for s1, tu in zip(agg_s1, agg_tau):
        b = s1["block"]
        print(
            f"B{b:02d} | {s1['pr_base']:5.2f}  {s1['pr_turbo']:5.2f}  {s1['pr_ratio']:6.3f} | "
            f"{s1['tv_ratio']:6.2f} {s1['conc_ratio']:7.2f} | {s1['gamma_w16']:+6.3f} {s1['gamma_pc1']:+6.3f} | "
            f"{tu['pr_base']:6.2f} {tu['pr_ratio']:7.3f} {tu['conc_ratio']:9.2f} | {s1['mu_l2_rel']:8.3f}"
        )


if __name__ == "__main__":
    main()
