#!/usr/bin/env python3
"""Exp 4B: Surgical AdaLN Term-1 vs Term-2 Split, 4-Step PR Atlas, & Manual Step Alignment / Quality Grafting.

Three tightly linked mechanistic causal tests:
  Part 1 — Exact AdaLN Term-1 vs Term-2 Rank-1 Decomposition on Step 1 (BOTH 8-step & 4-step!):
    Inside q/k/v (shift1) and ffn_up_gate (shift2) on B21..41, algebraically splits:
      h_img = shift(sigma) [Term 1: pure seed-independent kick]
            + mean_img(h_img - shift) [Term 2a: global prompt tone/CFG]
            + dev_img(h_img - shift)  [Term 2b: per-token spatial variance clamp]
    Verifies exact identity at (1,1,1), then tests:
      `only_shift (1,0,0)`, `shift_mean (1,1,0)`, `shift_mean_dev025 (1,1,0.25)`,
      `shift_mean_allprojs (1,1,0 + split o/ffn_down)`, `no_shift_keep_inp (0,1,1)`,
      and `uniform_r1_05 (0.5,0.5,0.5)` at 0 extra NFEs!
  Part 2 — Exact 42-Block 4-Step PR Cliff Atlas (`akhaliq 4-step` on `moss_image_sft_deband`):
    Compares Base SFT vs 4-step Turbo on N=24 matched noises x 4 prompts to find whether 4-step
    collapses at B34 or earlier, saves `pr_atlas_4step.json`, `pr_atlas_4step_plot.png`, and
    `atlas_4step_stats.safetensors`.
  Part 3 — Manual Step Alignment (8->5->4 step compression via Exp 4A MI gain ratios) &
    Quality-Grafted 4-Step (4-step R1 early steps -> 8-step SFT / 4-step R4 late steps) + 3-step!
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import metrics
from moss_turbo_pipe import AdalnSplitSpec, FactoredMossLora, LoraPolicy, MossTurboPipe, env_path

EVAL_PROMPTS: List[Tuple[str, str]] = [
    ("knight", "An ornate medieval knight standing in a misty pine forest at dawn, cinematic film still."),
    ("cat_cafe", "A tabby cat sleeping on a stack of vintage books beside a sunlit cafe window, shallow depth of field photograph."),
    ("clockmaker", "A medium-wide 35mm film photograph of an elderly bearded horologist wearing brass magnifying loupes and a worn leather apron, carefully adjusting a tiny golden escapement gear inside an open antique pocket watch at a cluttered mahogany workbench; warm tungsten banker's lamp on the left casting dramatic chiaroscuro shadows across scattered brass calipers, glass domes, blueprints, and dozens of wall pendulum clocks ticking in a dim dust-mote-filled European workshop, shallow depth of field, crisp film grain."),
    ("cafe_sign", "A sunlit street-level photograph of a cozy corner coffee shop storefront with a dark green wooden chalkboard sign outside clearly reading 'OPEN 24H' and 'FLAT WHITE $4.50' in crisp white chalk lettering, warm interior glow visible through tall glass windows, potted olive tree by the brass doorway."),
]
SENTINELS: List[Tuple[str, str]] = [
    ("sky", "A vast, calm cloudless sky fading smoothly from pale gold near the horizon to deep cerulean blue at the top, minimalist landscape."),
]
ATLAS_PROMPTS: List[Tuple[str, str]] = [
    ("fox", "A red fox sitting in fresh snow at golden hour, crisp wildlife photograph."),
    ("wizard", "A wizard casting a glowing spell inside an ancient cluttered stone workshop, dramatic cinematic lighting."),
    ("portrait", "A candid medium photograph of a young woman standing on a rainy city street at night, neon reflections."),
    ("ramen", "A steaming ceramic bowl of tonkotsu ramen on a wooden counter in a cozy Tokyo shop, detailed food photography."),
]


def run_adaln_split_suite(
    tag: str,
    unet_rel: str,
    lora_rel: str,
    steps: int,
    out_dir: Path,
    seeds: Sequence[int],
) -> Dict:
    t0 = time.time()
    pipe = MossTurboPipe(unet_rel=unet_rel, lora_rel=lora_rel)
    pipe.encode_prompts([p for _, p in EVAL_PROMPTS + SENTINELS] + [""], unload_after=True)

    # First verify algebraic identity: AdalnSplitSpec(1,1,1,1) == baseline to ~1e-3!
    p_base = LoraPolicy(name="base_check")
    p_id = LoraPolicy(
        name="id_check", gate_steps=1, split_block=21,
        adaln_split=AdalnSplitSpec(1.0, 1.0, 1.0, 1.0, split_o_ffndown=False, alpha_other=1.0, min_block=21, rank_mode="r1"),
        adaln_residual_scale=1.0,
    )
    l0 = pipe.sample_euler(EVAL_PROMPTS[0][1], seeds[0], steps=steps, cfg=1.0, policy=p_base)
    l1 = pipe.sample_euler(EVAL_PROMPTS[0][1], seeds[0], steps=steps, cfg=1.0, policy=p_id)
    id_rel_err = float((l1 - l0).norm().item() / max(float(l0.norm().item()), 1e-12))
    print(f"[exp4b:{tag}] AdaLN algebraic identity check rel_L2 = {id_rel_err:.6f}", flush=True)

    def mk_split(name: str, a_sh: float, a_mn: float, a_dv: float, split_of: bool = False, a_oth: float = 1.0, res_sc: float = 1.0):
        return LoraPolicy(
            name=name,
            gate_steps=1,
            split_block=21,
            adaln_split=AdalnSplitSpec(
                alpha_shift=a_sh, alpha_mean=a_mn, alpha_dev=a_dv, alpha_txt=1.0,
                split_o_ffndown=split_of, alpha_other=a_oth, min_block=21, rank_mode="r1",
            ),
            adaln_residual_scale=res_sc,
        )

    arms = [
        ("teacher_25",          25, 3.0, None),
        ("turbo_full",       steps, 1.0, LoraPolicy(name="turbo_full")),
        ("only_shift_100",   steps, 1.0, mk_split("only_shift", 1.0, 0.0, 0.0, split_of=False, a_oth=1.0)),
        ("shift_mean_110",   steps, 1.0, mk_split("shift_mean", 1.0, 1.0, 0.0, split_of=False, a_oth=1.0)),
        ("shift_mean_d025",  steps, 1.0, mk_split("sh_mn_025",  1.0, 1.0, 0.25, split_of=False, a_oth=1.0)),
        ("shift_mean_allp",  steps, 1.0, mk_split("sh_mn_allp", 1.0, 1.0, 0.0, split_of=True, a_oth=1.0)),
        ("only_shift_allp",  steps, 1.0, mk_split("sh_only_ap", 1.0, 0.0, 0.0, split_of=True, a_oth=0.0)),
        ("no_shift_011",     steps, 1.0, mk_split("no_shift",   0.0, 1.0, 1.0, split_of=False, a_oth=1.0)),
        ("uniform_r1_050",   steps, 1.0, mk_split("unif_050",   0.5, 0.5, 0.5, split_of=False, a_oth=0.5)),
        ("s1_drop_r1_cfg25", steps, 1.0, LoraPolicy(name="cfg25", gate_steps=1, split_block=21, early_rank_mode_back="drop_r1", early_cfg=2.5)),
    ]

    rendered: Dict[str, Dict[str, List]] = {}
    timings: Dict[str, float] = {}
    for arm_name, stp, cfg, pol in arms:
        rendered[arm_name] = {}
        ts = []
        for pname, ptext in EVAL_PROMPTS + SENTINELS:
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
        print(f"[exp4b:{tag}] arm={arm_name:18s} mean={timings[arm_name]:.2f}s/img", flush=True)

    del pipe
    torch.cuda.empty_cache()

    scorer = metrics.DinoScorer(device="cuda:0")
    ref_tur = {p: scorer.embed(rendered["turbo_full"][p]) for p, _ in EVAL_PROMPTS}
    ref_tea = {p: scorer.embed(rendered["teacher_25"][p]) for p, _ in EVAL_PROMPTS}
    sky_hf_tur = float(np.mean([metrics.hf_chroma_power(im) for im in rendered["turbo_full"]["sky"]]))

    res: Dict = {"tag": tag, "steps": steps, "identity_rel_l2": id_rel_err, "arms": {}, "elapsed_seconds": 0.0}
    arm_names = [a[0] for a in arms]
    for arm_name in arm_names:
        d_by_p, pat_by_p, lum_by_p, col_by_p, laps, bands, vs_tur, vs_tea = {}, {}, {}, {}, [], [], [], []
        for pname, _ in EVAL_PROMPTS:
            imgs = rendered[arm_name][pname]
            cls_e, pat_e = scorer.embed_cls_and_patches(imgs)
            d_by_p[pname] = metrics.pairwise_cosine_div(cls_e)
            pat_by_p[pname] = metrics.pairwise_patch_layout_div(pat_e)
            ld, cd = metrics.structural_and_color_div(imgs)
            lum_by_p[pname] = ld
            col_by_p[pname] = cd
            vs_tur.append(metrics.mean_cosine_drift(cls_e, ref_tur[pname]))
            vs_tea.append(metrics.mean_cosine_drift(cls_e, ref_tea[pname]))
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
            "color_div_mean": float(np.mean(list(col_by_p.values()))),
            "lap_rms_mean": float(np.mean(laps)),
            "content_band_mean": float(np.mean(bands)),
            "sky_band_mean": sky_b,
            "sky_hf_db_vs_turbo": float(10.0 * math.log10(max(sky_hf, 1e-12) / max(sky_hf_tur, 1e-12))),
            "drift_vs_turbo": float(np.mean(vs_tur)),
            "drift_vs_teacher": float(np.mean(vs_tea)),
        }

    sheets_dir = out_dir / "sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    for pname, _ in EVAL_PROMPTS:
        rows = [rendered[a][pname] for a in arm_names]
        rlabels = [
            f"{a}\nD={res['arms'][a]['dino_div_by_prompt'][pname]:.1f} P={res['arms'][a]['patch_layout_div_mean']:.1f} L={res['arms'][a]['lap_rms_mean']:.1f}"
            for a in arm_names
        ]
        metrics.make_contact_sheet(
            rows, rlabels, [f"s{s}" for s in seeds],
            sheets_dir / f"exp4b_adaln_{tag}_{pname}.jpg",
            title=f"Exp 4B AdaLN Term-1/Term-2 Split ({tag}, {steps} steps) | {pname}",
            thumb=256,
        )

    del scorer
    torch.cuda.empty_cache()
    res["elapsed_seconds"] = time.time() - t0
    print(f"\n=== EXP 4B ADALN SPLIT ({tag}) SUMMARY ===", flush=True)
    print(f"{'arm':18s} | s/im |  DINO |  PatD |  LumD |  ColD | clkmk | csign |   lap | band | skyB | vsTur")
    print("-" * 104)
    for a in arm_names:
        m = res["arms"][a]
        print(
            f"{a:18s} | {m['sec_per_img']:4.2f} | {m['dino_div_mean']:5.2f} | {m['patch_layout_div_mean']:5.2f} | "
            f"{m['lum_struct_div_mean']:5.2f} | {m['color_div_mean']:5.2f} | {m['dino_div_by_prompt']['clockmaker']:5.1f} | "
            f"{m['dino_div_by_prompt']['cafe_sign']:5.1f} | {m['lap_rms_mean']:5.1f} | {m['content_band_mean']:4.2f} | "
            f"{m['sky_band_mean']:4.2f} | {m['drift_vs_turbo']:5.1f}"
        )
    return res


def run_4step_pr_atlas(lora_path: Path, out_dir: Path, n_seeds: int = 24) -> Dict:
    """Compact exact 42-block channel + 4x4 spatial PR cliff atlas for 4-step MOSS-SFT Turbo."""
    t0 = time.time()
    pipe = MossTurboPipe(
        unet_rel="moss_image/moss_image_sft_deband_int8_convrot.safetensors",
        lora_rel=str(lora_path),
    )
    pipe.encode_prompts([p for _, p in ATLAS_PROMPTS], unload_after=True)
    n_blk = pipe.n_blocks
    D = 3072
    sp4_blks = (18, 22, 26, 30, 32, 34, 36, 38)
    seeds = [7001 + i for i in range(n_seeds)]

    # Capture per-block channel means [P, N, D] and sp4 [P, N, 16, D] on Base S1 vs Turbo S1
    ch_base = torch.zeros((len(ATLAS_PROMPTS), n_blk, n_seeds, D), dtype=torch.float32)
    ch_tur = torch.zeros((len(ATLAS_PROMPTS), n_blk, n_seeds, D), dtype=torch.float32)
    sp4_base = {b: torch.zeros((len(ATLAS_PROMPTS), n_seeds, 16, D), dtype=torch.float32) for b in sp4_blks}
    sp4_tur = {b: torch.zeros((len(ATLAS_PROMPTS), n_seeds, 16, D), dtype=torch.float32) for b in sp4_blks}

    batch = 4
    img_tokens = 64 * 64

    def capture_pass(use_lora: bool, ch_dst: torch.Tensor, sp4_dst: Dict[int, torch.Tensor]):
        step_box = {"step": 0, "disable_lora": not use_lora, "img_tokens": img_tokens, "shift1": None, "shift2": None}
        pol = LoraPolicy(name="all") if use_lora else None
        handles = pipe._attach_lora_hooks(pol, step_box)
        try:
            for pi, (pname, ptext) in enumerate(ATLAS_PROMPTS):
                ctx = pipe._cond_cache[ptext][0]
                for s0 in range(0, n_seeds, batch):
                    s1 = min(n_seeds, s0 + batch)
                    xs = torch.cat([pipe.prepare_noise(seeds[i], 1024, 1024) for i in range(s0, s1)], dim=0).to(pipe.dev, torch.float32)
                    bp = {}
                    for b in range(n_blk):
                        def mk_hook(blk_idx: int, pi_v=pi, a0=s0, a1=s1):
                            def fn(args, extra):
                                out = extra["original_block"](args)
                                h = out["img"][:, :img_tokens].float()  # [B, 4096, D]
                                ch_dst[pi_v, blk_idx, a0:a1] = h.mean(dim=1).cpu()
                                if blk_idx in sp4_dst:
                                    # [B, 64, 64, D] -> 4x4 avg pool -> [B, 16, D]
                                    g = h.view(h.shape[0], 64, 64, D).view(h.shape[0], 4, 16, 4, 16, D).mean(dim=(2, 4)).reshape(h.shape[0], 16, D)
                                    sp4_dst[blk_idx][pi_v, a0:a1] = g.cpu()
                                return out
                            return fn
                        bp[("single_block", b)] = mk_hook(b)
                    pipe.forward_denoised(xs, 1.0, ctx, {"patches_replace": {"dit": bp}})
        finally:
            for h in handles:
                h.remove()

    print(f"[exp4b:4step_atlas] Capturing Base S1 ({len(ATLAS_PROMPTS)}x{n_seeds})...", flush=True)
    capture_pass(False, ch_base, sp4_base)
    print(f"[exp4b:4step_atlas] Capturing 4-Step Turbo S1 ({len(ATLAS_PROMPTS)}x{n_seeds})...", flush=True)
    capture_pass(True, ch_tur, sp4_tur)

    del pipe
    torch.cuda.empty_cache()

    def gram_pr(X: torch.Tensor) -> Tuple[float, float]:
        # X: [N, F] centered
        Xc = X.double() - X.double().mean(dim=0, keepdim=True)
        G = Xc @ Xc.T
        tr = float(torch.diagonal(G).sum().item())
        tr2 = float((G * G).sum().item())
        return (tr * tr) / max(tr2, 1e-30), tr

    ch_rows = []
    mu_ch = torch.zeros((n_blk, D), dtype=torch.float32)
    for b in range(n_blk):
        pbs, pts, tvs, mus = [], [], [], []
        for pi in range(len(ATLAS_PROMPTS)):
            pb, tb = gram_pr(ch_base[pi, b])
            pt, tt = gram_pr(ch_tur[pi, b])
            pbs.append(pb)
            pts.append(pt)
            tvs.append(tt / max(tb, 1e-30))
            mus.append((ch_tur[pi, b] - ch_base[pi, b]).mean(dim=0))
        mu_b = torch.stack(mus, dim=0).mean(dim=0)
        mu_ch[b] = mu_b
        ch_rows.append({
            "block": b,
            "ch_pr_base": float(np.mean(pbs)),
            "ch_pr_turbo": float(np.mean(pts)),
            "ch_pr_ratio": float(np.mean(pts) / max(np.mean(pbs), 1e-12)),
            "ch_tv_ratio": float(np.mean(tvs)),
            "mu_ch_norm": float(mu_b.norm().item()),
        })

    sp4_rows = []
    save_tensors = {"mu_ch": mu_ch}
    for b in sp4_blks:
        pbs, pts = [], []
        centered_base = []
        for pi in range(len(ATLAS_PROMPTS)):
            Xb = sp4_base[b][pi].reshape(n_seeds, -1)
            Xt = sp4_tur[b][pi].reshape(n_seeds, -1)
            pb, _ = gram_pr(Xb)
            pt, _ = gram_pr(Xt)
            pbs.append(pb)
            pts.append(pt)
            centered_base.append(sp4_base[b][pi] - sp4_base[b][pi].mean(dim=0, keepdim=True))
        sp4_rows.append({
            "block": b,
            "sp4_pr_base": float(np.mean(pbs)),
            "sp4_pr_turbo": float(np.mean(pts)),
            "sp4_pr_ratio": float(np.mean(pts) / max(np.mean(pbs), 1e-12)),
        })
        save_tensors[f"sp4_base_b{b:02d}"] = torch.cat(centered_base, dim=0)

    b_star_4 = min(ch_rows, key=lambda r: r["ch_pr_ratio"])["block"]
    save_file(save_tensors, str(out_dir / "atlas_4step_stats.safetensors"))

    # Plot 4-step PR cliff
    blks = np.arange(n_blk)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=140)
    axes[0].plot(blks, [r["ch_pr_ratio"] for r in ch_rows], "o-", lw=2, label="4-step Channel PR_tur/PR_base")
    axes[0].axvline(b_star_4, color="crimson", ls="--", label=f"b*={b_star_4}")
    axes[0].axhline(1.0, color="gray", ls=":")
    axes[0].set_title("4-Step Channel PR Cliff")
    axes[0].legend()
    axes[1].plot(blks, [r["mu_ch_norm"] for r in ch_rows], "o-", lw=2, color="darkorange")
    axes[1].set_title("4-Step ||μ_ch(b)||")
    axes[2].plot([r["block"] for r in sp4_rows], [r["sp4_pr_ratio"] for r in sp4_rows], "s-", lw=2, color="teal")
    axes[2].axhline(1.0, color="gray", ls=":")
    axes[2].set_title("4-Step 4×4 Spatial PR_tur/PR_base")
    for ax in axes:
        ax.set_xlabel("MOSS Block Index")
        ax.grid(alpha=0.25)
    fig.suptitle(f"Exp 4B: 4-Step MOSS-SFT (akhaliq v2.0) PR Cliff Atlas (b* = B{b_star_4}, {b_star_4/42*100:.0f}% depth)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "pr_atlas_4step_plot.png")
    plt.close(fig)

    atlas_out = {
        "n_seeds": n_seeds,
        "b_star_4step": b_star_4,
        "depth_pct": round(b_star_4 / 42.0 * 100.0, 1),
        "channel_rows": ch_rows,
        "sp4_rows": sp4_rows,
        "elapsed_seconds": time.time() - t0,
    }
    (out_dir / "pr_atlas_4step.json").write_text(json.dumps(atlas_out, indent=2))
    print(f"[exp4b:4step_atlas] b*_4step = B{b_star_4} ({b_star_4/42*100:.1f}% depth), min chPR_ratio={ch_rows[b_star_4]['ch_pr_ratio']:.3f} in {atlas_out['elapsed_seconds']:.1f}s", flush=True)
    return atlas_out


def run_step_align_and_graft(out_dir: Path, seeds: Sequence[int]) -> Dict:
    """Part 3: Manual 8->5/4-step compression using Exp 4A gain ratios + Quality-Grafted 4/5-step + 3-step!"""
    t0 = time.time()
    models_root = env_path("DETANGLE_MODELS_ROOT")
    ct = models_root / "loras/moss_image/community_turbo"
    out_root = env_path("DETANGLE_TURBO_OUT")

    p_8r4 = ct / "potatoforge_mini/rank4/moss_image_sft_8step_dmd_rank4.safetensors"
    p_4full = ct / "akhaliq_4step/moss_image_sft_4step_v2.0.safetensors"
    p_4r1 = ct / "potatoforge_mini/moss_image_sft_4step_v2.0_rank1.safetensors"
    p_3full = ct / "akhaliq_4step/moss_image_sft_3step_v1.0.safetensors"
    p_3r1 = ct / "potatoforge_mini/moss_image_sft_3step_v1.0_rank1.safetensors"
    gain_path = out_root / "exp4a_weight_mi/mi_gain_ratios.safetensors"

    if not (p_8r4.exists() and p_4full.exists()):
        print("[exp4b:step_align] Missing required SFT LoRAs, skipping Part 3.", flush=True)
        return {"skipped": True}

    pipe = MossTurboPipe(
        unet_rel="moss_image/moss_image_sft_deband_int8_convrot.safetensors",
        lora_rel=None,
    )
    pipe.encode_prompts([p for _, p in EVAL_PROMPTS + SENTINELS] + [""], unload_after=True)

    l_8r4 = pipe.load_lora(p_8r4)
    l_4full = pipe.load_lora(p_4full)
    l_4r1 = pipe.load_lora(p_4r1) if p_4r1.exists() else l_4full
    l_3full = pipe.load_lora(p_3full) if p_3full.exists() else None
    l_3r1 = pipe.load_lora(p_3r1) if p_3r1.exists() else None

    # Load MI-extracted 4step/8step per-block gain ratios from Exp 4A (fallback to 1.25x if missing)
    ratio_4_8 = {p: torch.full((42,), 1.25) for p in FactoredMossLora.PROJS}
    if gain_path.exists():
        gt = load_file(str(gain_path))
        for p in FactoredMossLora.PROJS:
            k = f"ratio_4_over_8_{p}"
            if k in gt:
                ratio_4_8[p] = gt[k].float().clamp(0.5, 2.5)
        print(f"[exp4b:step_align] Loaded MI gain ratios from {gain_path.name} (B25-41 ffn_up_gate mean={ratio_4_8['ffn_up_gate'][25:].mean():.2f}x)", flush=True)

    def mk_gain_aligned_policy(name: str, mult: float = 1.0, s1_unclamp: float = 1.0):
        def cfn(step_idx: int, blk: int, proj: str) -> Tuple[float, str]:
            g = float(ratio_4_8[proj][blk].item()) * mult
            if step_idx == 0 and blk >= 21:
                g *= s1_unclamp
            return g, "r1"
        return LoraPolicy(name=name, gate_steps=1, custom_fn=cfn)

    arms = [
        # (name, steps, cfg, policy, step_lora_fn)
        ("sft_8step_r4_8s",          8, 1.0, LoraPolicy(name="8s"),                                lambda st: l_8r4),
        ("sft_4step_full_4s",        4, 1.0, LoraPolicy(name="4s_full"),                           lambda st: l_4full),
        ("sft_4step_r1_4s",          4, 1.0, LoraPolicy(name="4s_r1", late_rank_max=1, early_rank_mode_front="r1", early_rank_mode_back="r1"), lambda st: l_4r1),
        ("sft_8r4_at_5s_raw",        5, 1.0, LoraPolicy(name="8at5_raw"),                          lambda st: l_8r4),
        ("sft_8r4_at_5s_mi_gain",    5, 1.0, mk_gain_aligned_policy("8at5_mi", 1.0),               lambda st: l_8r4),
        ("sft_8r4_at_4s_raw",        4, 1.0, LoraPolicy(name="8at4_raw"),                          lambda st: l_8r4),
        ("sft_8r4_at_4s_mi_gain",    4, 1.0, mk_gain_aligned_policy("8at4_mi", 1.0),               lambda st: l_8r4),
        # Quality grafting: 4-step R1 jump on Steps 1-2 -> 8-step R4 cleaner detail on Steps 3-4 (or 3-5)
        ("graft_4r1_to_8r4_4s",      4, 1.0, LoraPolicy(name="g4"),                                lambda st: l_4r1 if st < 2 else l_8r4),
        ("graft_4r1_to_8r4_5s",      5, 1.0, LoraPolicy(name="g5"),                                lambda st: l_4r1 if st < 2 else l_8r4),
        ("graft_4r1s05_to_8r4_5s",   5, 1.0, LoraPolicy(name="g5_u", gate_steps=1, split_block=21, early_scale_back=0.5), lambda st: l_4r1 if st < 2 else l_8r4),
        ("sft_4step_r1_s1_050_5s",   5, 1.0, LoraPolicy(name="4r1_5s_u", gate_steps=1, split_block=21, early_scale_back=0.5), lambda st: l_4r1),
    ]
    if l_3full is not None and l_3r1 is not None:
        arms.extend([
            ("sft_3step_full_3s",        3, 1.0, LoraPolicy(name="3s_full"), lambda st: l_3full),
            ("sft_3step_r1_3s",          3, 1.0, LoraPolicy(name="3s_r1"),   lambda st: l_3r1),
            ("sft_3step_r1_s1_050_3s",   3, 1.0, LoraPolicy(name="3s_r1_u", gate_steps=1, split_block=21, early_scale_back=0.5), lambda st: l_3r1),
        ])

    rendered: Dict[str, Dict[str, List]] = {}
    timings: Dict[str, float] = {}
    for arm_name, stp, cfg, pol, sl_fn in arms:
        rendered[arm_name] = {}
        ts = []
        for pname, ptext in EVAL_PROMPTS + SENTINELS:
            slist = seeds[:2] if pname == "sky" else seeds
            imgs = []
            for sd in slist:
                t1 = time.time()
                lat = pipe.sample_euler(ptext, sd, steps=stp, cfg=cfg, policy=pol, step_lora_fn=sl_fn)
                img = pipe.decode(lat)
                ts.append(time.time() - t1)
                imgs.append(img)
            rendered[arm_name][pname] = imgs
        timings[arm_name] = float(np.mean(ts))
        print(f"[exp4b:step_align] arm={arm_name:24s} steps={stp} mean={timings[arm_name]:.2f}s/img", flush=True)

    del l_8r4, l_4full, l_4r1, l_3full, l_3r1, pipe
    torch.cuda.empty_cache()

    scorer = metrics.DinoScorer(device="cuda:0")
    ref_4 = {p: scorer.embed(rendered["sft_4step_full_4s"][p]) for p, _ in EVAL_PROMPTS}
    ref_8 = {p: scorer.embed(rendered["sft_8step_r4_8s"][p]) for p, _ in EVAL_PROMPTS}
    sky_hf_4 = float(np.mean([metrics.hf_chroma_power(im) for im in rendered["sft_4step_full_4s"]["sky"]]))

    res: Dict = {"arms": {}, "elapsed_seconds": 0.0}
    arm_names = [a[0] for a in arms]
    for arm_name, stp, _, _, _ in arms:
        d_by_p, pat_by_p, lum_by_p, laps, bands, vs4, vs8 = {}, {}, {}, [], [], [], []
        for pname, _ in EVAL_PROMPTS:
            imgs = rendered[arm_name][pname]
            cls_e, pat_e = scorer.embed_cls_and_patches(imgs)
            d_by_p[pname] = metrics.pairwise_cosine_div(cls_e)
            pat_by_p[pname] = metrics.pairwise_patch_layout_div(pat_e)
            ld, _ = metrics.structural_and_color_div(imgs)
            lum_by_p[pname] = ld
            vs4.append(metrics.mean_cosine_drift(cls_e, ref_4[pname]))
            vs8.append(metrics.mean_cosine_drift(cls_e, ref_8[pname]))
            for im in imgs:
                laps.append(metrics.sharpness_metrics(im)["laplacian_rms"])
                bands.append(metrics.banding_local_score(im))
        sky_b = float(np.mean([metrics.banding_local_score(im) for im in rendered[arm_name]["sky"]]))
        sky_hf = float(np.mean([metrics.hf_chroma_power(im) for im in rendered[arm_name]["sky"]]))
        res["arms"][arm_name] = {
            "steps": stp,
            "sec_per_img": timings[arm_name],
            "dino_div_mean": float(np.mean(list(d_by_p.values()))),
            "dino_div_by_prompt": d_by_p,
            "patch_layout_div_mean": float(np.mean(list(pat_by_p.values()))),
            "lum_struct_div_mean": float(np.mean(list(lum_by_p.values()))),
            "lap_rms_mean": float(np.mean(laps)),
            "content_band_mean": float(np.mean(bands)),
            "sky_band_mean": sky_b,
            "sky_hf_db_vs_4s": float(10.0 * math.log10(max(sky_hf, 1e-12) / max(sky_hf_4, 1e-12))),
            "drift_vs_4step": float(np.mean(vs4)),
            "drift_vs_8step": float(np.mean(vs8)),
        }

    sheets_dir = out_dir / "sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    for pname, _ in EVAL_PROMPTS:
        rows = [rendered[a][pname] for a in arm_names]
        rlabels = [
            f"{a}\nD={res['arms'][a]['dino_div_by_prompt'][pname]:.1f} lap={res['arms'][a]['lap_rms_mean']:.1f}"
            for a in arm_names
        ]
        metrics.make_contact_sheet(
            rows, rlabels, [f"s{s}" for s in seeds],
            sheets_dir / f"exp4b_stepalign_{pname}.jpg",
            title=f"Exp 4B Step Compression & Quality Grafting (MOSS-SFT) | {pname}",
            thumb=256,
        )

    del scorer
    torch.cuda.empty_cache()
    res["elapsed_seconds"] = time.time() - t0
    print("\n=== EXP 4B STEP ALIGNMENT & GRAFTING SUMMARY ===", flush=True)
    print(f"{'arm':24s} | stp | s/im |  DINO |  PatD |  LumD |   lap | band | skyB | vs4s | vs8s")
    print("-" * 98)
    for a in arm_names:
        m = res["arms"][a]
        print(
            f"{a:24s} | {m['steps']:3d} | {m['sec_per_img']:4.2f} | {m['dino_div_mean']:5.2f} | "
            f"{m['patch_layout_div_mean']:5.2f} | {m['lum_struct_div_mean']:5.2f} | {m['lap_rms_mean']:5.1f} | "
            f"{m['content_band_mean']:4.2f} | {m['sky_band_mean']:4.2f} | {m['drift_vs_4step']:4.1f} | {m['drift_vs_8step']:4.1f}"
        )
    return res


def main():
    out_dir = env_path("DETANGLE_TURBO_OUT") / "exp4b_adaln_and_4step"
    out_dir.mkdir(parents=True, exist_ok=True)
    models_root = env_path("DETANGLE_MODELS_ROOT")
    ak4 = models_root / "loras/moss_image/community_turbo/akhaliq_4step/moss_image_sft_4step_v2.0.safetensors"

    seeds = [6001, 6002, 6003, 6004]
    all_res = {}

    # Part 1A: AdaLN Term-1/Term-2 split on 8-step Kromoss
    all_res["adaln_8step_kromoss"] = run_adaln_split_suite(
        tag="8step_kromoss",
        unet_rel="moss_image/kromoss_int8_convrot.safetensors",
        lora_rel="moss_image/lodestones_kromoss_8step_dmd2_lora.safetensors",
        steps=8,
        out_dir=out_dir,
        seeds=seeds,
    )

    # Part 1B: AdaLN Term-1/Term-2 split on 4-step MOSS-SFT
    if ak4.exists():
        all_res["adaln_4step_sft"] = run_adaln_split_suite(
            tag="4step_sft",
            unet_rel="moss_image/moss_image_sft_deband_int8_convrot.safetensors",
            lora_rel=str(ak4),
            steps=4,
            out_dir=out_dir,
            seeds=seeds,
        )
        # Part 2: Exact 4-step PR cliff atlas
        all_res["pr_atlas_4step"] = run_4step_pr_atlas(ak4, out_dir, n_seeds=24)

    # Part 3: Manual step compression & quality grafting
    all_res["step_align_and_graft"] = run_step_align_and_graft(out_dir, seeds=seeds)

    (out_dir / "exp4b_summary.json").write_text(json.dumps(all_res, indent=2))
    print(f"[exp4b] All done -> {out_dir / 'exp4b_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
