#!/usr/bin/env python3
"""Q34 / Exp 35: Ideogram 4.6 (9.3B Zero-Shift NextDiT) — 20-Prompt Completely Unseen OOD Pareto Benchmark (440 Renders).

Uses the EXACT same 20 completely unseen OOD prompts as Exp 17 (MOSS-Image) with local CLIP-ViT-L/14 + DINOv2
+ 95% bootstrap CIs across 6 arms (1024x1024, Ideogram4Scheduler):
  1. `full_847MB_4s`        : 846.8 MB Full TurboTime 4-step (baseline)
  2. `r1_6.6MB_4s`          : 6.62 MB BF16 R1 TurboTime 4-step (128x smaller!)
  3. `graft_5s_native`      : ★ 5s Native Graft (26.5 MB R4 Step 1 -> Native IG 4.6 Steps 2-5)
  4. `graft_5s_2d_spatial`  : ★ 5s Native Graft + 2D Spatial Basins Auto-Spread (B4/5/8 + B24/27/30, space='spatial')
  5. `graft_5s_detangle397` : ★ 5s Native Graft + 397 KB Zero-Hook DeTangle LoRAs (seed-keyed sign corners, 0 hooks!)
  6. `teacher_12s_native`   : Pure 12-Step Native IG 4.6 Oracle (2 seeds/prompt)
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from exp17_unseen20_clip_pareto import (
    SEEDS_FAST,
    SEEDS_TEACHER,
    SHOWCASE_IDXS,
    UNSEEN_PROMPTS,
    bootstrap_ci95,
    load_mainodes_dials,
)
from metrics import (
    DinoScorer,
    make_contact_sheet,
    pairwise_dino_diversity,
    pairwise_patch_layout_div,
    sharpness_metrics,
    structural_and_color_div,
)
from moss_turbo_pipe import env_path


CORNERS_8 = [
    (-1.0, -1.0, -1.0), (-1.0, -1.0, +1.0), (-1.0, +1.0, -1.0), (-1.0, +1.0, +1.0),
    (+1.0, -1.0, -1.0), (+1.0, -1.0, +1.0), (+1.0, +1.0, -1.0), (+1.0, +1.0, +1.0),
]


def plot_pareto_ig46(summary: dict, out_path: Path):
    arms = [
        ("full_847MB_4s", "847 MB Full 4s TurboTime", "#94a3b8", "o", 110),
        ("r1_6.6MB_4s", "6.62 MB R1 (128x, 4s)", "#fb7185", "D", 110),
        ("graft_5s_native", "5s Native Graft (26.5 MB S1)", "#facc15", "*", 240),
        ("graft_5s_2d_spatial", "5s Native Graft + 2D Spatial Basins", "#34d399", "*", 250),
        ("graft_5s_detangle397", "5s Native Graft + 397KB 0-Hook LoRAs", "#38bdf8", "^", 140),
        ("teacher_12s_native", "12s Native IG 4.6 Teacher", "#c084fc", "s", 110),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=160)
    fig.patch.set_facecolor("#111318")
    for ax in axes:
        ax.set_facecolor("#171a21")
        ax.tick_params(colors="#cfd6e3", labelsize=9)
        ax.xaxis.label.set_color("#e5ebf5")
        ax.yaxis.label.set_color("#e5ebf5")
        ax.title.set_color("#f7f9fc")
        ax.grid(color="#2a303d", linestyle="--", linewidth=0.6, alpha=0.7)
        for sp in ax.spines.values():
            sp.set_color("#363d4d")

    for akey, lbl, col, mk, sz in arms:
        r = summary[akey]
        axes[0].errorbar(
            r["dino_div"], r["clip_score"], xerr=r["dino_div_ci95"], yerr=r["clip_score_ci95"],
            fmt="none", ecolor=col, elinewidth=1.3, capsize=3, alpha=0.7,
        )
        axes[0].scatter([r["dino_div"]], [r["clip_score"]], c=col, marker=mk, s=sz, edgecolors="#111318", linewidths=0.8, label=lbl, zorder=5)
        axes[1].errorbar(
            r["patch_div"], r["lap_rms"], xerr=r["patch_div_ci95"], yerr=r["lap_rms_ci95"],
            fmt="none", ecolor=col, elinewidth=1.3, capsize=3, alpha=0.7,
        )
        axes[1].scatter([r["patch_div"]], [r["lap_rms"]], c=col, marker=mk, s=sz, edgecolors="#111318", linewidths=0.8, label=lbl, zorder=5)

    axes[0].set_title("Ideogram 4.6 · Prompt Alignment (CLIP-L/14) vs Diversity (20 Unseen OOD)")
    axes[0].set_xlabel("DINOv2 CLS Pairwise Diversity (higher = more diverse)")
    axes[0].set_ylabel("CLIP-ViT-L/14 Score (higher = better)")
    axes[0].legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=8, loc="lower right")

    axes[1].set_title("Ideogram 4.6 · Sharpness (lapRMS) vs Patch Layout Diversity (20 Unseen OOD)")
    axes[1].set_xlabel("DINOv2 Patch Layout Diversity (higher = more variety)")
    axes[1].set_ylabel("Laplacian RMS Sharpness (higher = crisper)")
    axes[1].legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=8, loc="lower right")

    fig.suptitle("Exp 35: Ideogram 4.6 (9.3B Zero-Shift) — 20 Unseen OOD Prompts (440 Renders, 95% Bootstrap CI)", color="#f8fafc", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp35_ig46_ood20_pareto"
    img_dir = out_root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True

    import comfy.model_management as mm
    import comfy.sample
    import comfy.samplers
    import comfy.sd
    import comfy.utils
    import comfy_extras.nodes_ideogram4 as n_ig4
    import folder_paths

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    nodes = load_mainodes_dials(comfy_root)
    dev = torch.device("cuda:0")

    # 1. Encode all 20 unseen prompts with Qwen3-VL-8B and unload
    print("=== Exp 35: Encoding 20 unseen OOD prompts with Qwen3-VL-8B ===")
    with torch.no_grad():
        clip = comfy.sd.load_clip(
            ckpt_paths=[str(models_root / "text_encoders/ig4/qwen3vl_8b_bf16.safetensors")],
            clip_type=comfy.sd.CLIPType.IDEOGRAM4,
        )
        conds = {pk: clip.encode_from_tokens_scheduled(clip.tokenize(pt)) for pk, pt in UNSEEN_PROMPTS}
        neg_cond = clip.encode_from_tokens_scheduled(clip.tokenize(""))
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # 2. Load Ideogram 4.6 BF16 + Flux2 VAE
    print("=== Loading Ideogram 4.6 BF16 + Flux2 VAE ===")
    base_mp = comfy.sd.load_diffusion_model(str(models_root / "diffusion_models/ig4/ideogram_4.6_bf16.safetensors"))
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(models_root / "vae/flux2-vae.safetensors")))
    sampler = comfy.samplers.sampler_object("euler")

    full_rel = "ig4/ideogram_4_turbotime_v1.safetensors"
    r1_rel = "ig4/minimal_r1/ideogram_4_turbotime_r1_all_bf16.safetensors"
    r4_rel = "ig4/minimal_r1/ideogram_4_turbotime_r4_all_bf16.safetensors"
    early_b = "dials/basins/ig46_early_spatial_counterfactual.basin.safetensors"
    late_b = "dials/basins/ig46_late_style_counterfactual.basin.safetensors"

    sd_full = comfy.utils.load_torch_file(str(models_root / "loras" / full_rel), safe_load=True)
    mp_full4, _ = comfy.sd.load_lora_for_models(base_mp, None, sd_full, 1.0, 0.0)
    del sd_full

    mp_r1_4 = nodes.TurboUnclamp.execute(
        model=base_mp, lora_name=r1_rel, strength=1.0, mean_clamp=1.0, max_rank=1, min_block=0,
    ).result[0]
    mp_graft5 = nodes.TurboUnclamp.execute(
        model=base_mp, lora_name=r4_rel, strength=1.0, mean_clamp=1.0, max_rank=4, min_block=0,
        graft_lora_name="(native_base)", graft_strength=1.0, graft_start_step=2, graft_max_rank=4, graft_min_block=0,
    ).result[0]

    # Pre-build 4 sign-corner models for 397 KB zero-hook DeTangle LoRAs (1 per seed!)
    det_dir = models_root / "loras/ig4/basin_loras"
    det_sds = [comfy.utils.load_torch_file(str(det_dir / f"ig46_detangle_basin_{k}_r2_fp32.safetensors"), safe_load=True) for k in (1, 2, 3)]
    det_seed_models = {}
    for si, sd_val in enumerate(SEEDS_FAST):
        signs = CORNERS_8[(si * 2) % 8]  # 4 orthogonal opposite corners across 4 seeds
        m = base_mp
        for dsd, sg in zip(det_sds, signs):
            m, _ = comfy.sd.load_lora_for_models(m, None, dsd, sg * 1.2, 0.0)
        det_seed_models[sd_val] = nodes.TurboUnclamp.execute(
            model=m, lora_name=r4_rel, strength=1.0, mean_clamp=1.0, max_rank=4, min_block=0,
            graft_lora_name="(native_base)", graft_strength=1.0, graft_start_step=2, graft_max_rank=4, graft_min_block=0,
        ).result[0]
    del det_sds

    sig_4 = n_ig4.Ideogram4Scheduler.execute(steps=4, width=1024, height=1024, mu=1.25, std=2.25, alpha=0.25).result[0]
    sig_5 = n_ig4.Ideogram4Scheduler.execute(steps=5, width=1024, height=1024, mu=1.25, std=2.25, alpha=0.25).result[0]
    sig_12 = n_ig4.Ideogram4Scheduler.execute(steps=12, width=1024, height=1024, mu=1.25, std=2.25, alpha=0.25).result[0]

    @torch.no_grad()
    def sample_ig(mp, cond, seed: int, sigs: torch.Tensor):
        lat = torch.zeros((1, 128, 64, 64), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, seed, None)
        torch.cuda.synchronize()
        t0 = time.time()
        out_lat = comfy.sample.sample_custom(mp, noise, 1.0, sampler, sigs, cond, neg_cond, lat, disable_pbar=True, seed=seed)
        torch.cuda.synchronize()
        dt = time.time() - t0
        dec = vae.decode(out_lat)[0].detach().float().cpu().numpy()
        return Image.fromarray((dec * 255.0).round().clip(0, 255).astype(np.uint8)), dt

    def make_2d_spatial(seed: int):
        m1 = nodes.BasinDialRack.execute(
            model=mp_graft5, basin_file=early_b, strength=0.9, space="spatial",
            auto_spread_radius=1.0, auto_spread_seed=seed, gate_steps=1,
        ).result[0]
        return nodes.BasinDialRack.execute(
            model=m1, basin_file=late_b, strength=1.0, space="spatial",
            auto_spread_radius=1.0, auto_spread_seed=seed + 1000, gate_steps=1,
        ).result[0]

    # Warmup
    _ = sample_ig(mp_graft5, conds[UNSEEN_PROMPTS[0][0]], 9999, sig_5)

    arm_specs = [
        ("full_847MB_4s", "847 MB Full 4s", sig_4, SEEDS_FAST, lambda s: mp_full4),
        ("r1_6.6MB_4s", "6.62 MB R1 4s (128x)", sig_4, SEEDS_FAST, lambda s: mp_r1_4),
        ("graft_5s_native", "5s Native Graft", sig_5, SEEDS_FAST, lambda s: mp_graft5),
        ("graft_5s_2d_spatial", "5s Graft + 2D Spatial", sig_5, SEEDS_FAST, make_2d_spatial),
        ("graft_5s_detangle397", "5s Graft + 397KB 0-Hook", sig_5, SEEDS_FAST, lambda s: det_seed_models[s]),
        ("teacher_12s_native", "12s Native Teacher", sig_12, SEEDS_TEACHER, lambda s: base_mp),
    ]

    t_gen0 = time.time()
    times = {k: [] for k, *_ in arm_specs}
    saved: dict[str, dict[str, list[Path]]] = {k: {} for k, *_ in arm_specs}

    for akey, albl, sigs, seeds, mk in arm_specs:
        print(f"\n--- Generating Arm: {akey} ({len(UNSEEN_PROMPTS)} prompts x {len(seeds)} seeds) ---")
        for pi, (pk, _) in enumerate(UNSEEN_PROMPTS):
            plist = []
            for sd in seeds:
                fp = img_dir / f"{akey}__{pk}__s{sd}.jpg"
                if not fp.is_file():
                    im, dt = sample_ig(mk(sd), conds[pk], sd, sigs)
                    im.save(fp, quality=92)
                    times[akey].append(dt)
                plist.append(fp)
            saved[akey][pk] = plist
            if (pi + 1) % 5 == 0:
                avg_t = float(np.mean(times[akey])) if times[akey] else 0.0
                print(f"  [{akey}] {pi+1:2d}/20 prompts | avg {avg_t:.2f} s/img")

    # Unload diffusion model before DINOv2 + CLIP-L/14 scoring
    del base_mp, mp_full4, mp_r1_4, mp_graft5, det_seed_models, vae
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    print(f"\nAll 440 IG 4.6 OOD renders done in {time.time()-t_gen0:.1f}s. Scoring with DINOv2 + CLIP-ViT-L/14...")
    dino = DinoScorer(device=str(dev))
    clip_dir = str(models_root / "text_encoders" / "clip-vit-large-patch14")
    clip_m = CLIPModel.from_pretrained(clip_dir, local_files_only=True).to(dev).eval()
    clip_proc = CLIPProcessor.from_pretrained(clip_dir, local_files_only=True)

    @torch.no_grad()
    def clip_scores_for(ims: list[Image.Image], prompt_text: str) -> float:
        inp = clip_proc(text=[prompt_text], images=ims, return_tensors="pt", padding=True, truncation=True).to(dev)
        out = clip_m(**inp)
        ie = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
        te = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
        return float((ie @ te.T).mean().item() * 100.0)

    # Teacher DINO embeddings per prompt
    tea_embs = {}
    for pk, _ in UNSEEN_PROMPTS:
        ims = [Image.open(p).convert("RGB") for p in saved["teacher_12s_native"][pk]]
        tea_embs[pk] = dino.embed(ims).detach().float().cpu()

    summary = {}
    for akey, albl, _, _, _ in arm_specs:
        dinos, pats, lums, laps, clips, vsteas = [], [], [], [], [], []
        for pk, pt in UNSEEN_PROMPTS:
            ims = [Image.open(p).convert("RGB") for p in saved[akey][pk]]
            emb, pat = dino.embed_cls_and_patches(ims)
            dinos.append(pairwise_dino_diversity(emb)[0])
            pats.append(pairwise_patch_layout_div(pat))
            lum, _ = structural_and_color_div(ims)
            lums.append(lum)
            laps.append(float(np.mean([sharpness_metrics(im)["laplacian_rms"] for im in ims])))
            clips.append(clip_scores_for(ims, pt))
            emb_c = emb.detach().float().cpu()
            vsteas.append(float((1.0 - (emb_c @ tea_embs[pk].T).clamp(-1, 1)).mean().item() * 100.0))

        dd, dd_ci = bootstrap_ci95(dinos)
        pd, pd_ci = bootstrap_ci95(pats)
        ld, ld_ci = bootstrap_ci95(lums)
        lp, lp_ci = bootstrap_ci95(laps)
        cs, cs_ci = bootstrap_ci95(clips)
        vt, _ = bootstrap_ci95(vsteas)
        summary[akey] = {
            "label": albl,
            "sec_per_img": round(float(np.mean(times[akey])), 2) if times[akey] else 0.0,
            "clip_score": cs, "clip_score_ci95": cs_ci,
            "dino_div": dd, "dino_div_ci95": dd_ci,
            "patch_div": pd, "patch_div_ci95": pd_ci,
            "lum_div": ld, "lum_div_ci95": ld_ci,
            "lap_rms": lp, "lap_rms_ci95": lp_ci,
            "vs_teacher": vt,
        }

    (out_root / "exp35_summary.json").write_text(json.dumps(summary, indent=2))
    plot_pareto_ig46(summary, out_root / "exp35_ig46_ood20_pareto.png")

    # 6-Prompt Visual Showcase Sheet (seed 9101)
    show_pks = [UNSEEN_PROMPTS[i][0] for i in SHOWCASE_IDXS]
    rows_ims = [[Image.open(saved[ak][pk][0]).convert("RGB") for pk in show_pks] for ak, *_ in arm_specs]
    row_lbls = [f"{summary[ak]['label']} ({summary[ak]['sec_per_img']:.2f}s | CLIP {summary[ak]['clip_score']:.2f} | DINO {summary[ak]['dino_div']:.1f})" for ak, *_ in arm_specs]
    make_contact_sheet(
        rows_ims, row_lbls, show_pks, out_root / "exp35_ig46_unseen6_showcase_s9101.jpg",
        title="Exp 35: Ideogram 4.6 — 6 Completely Unseen OOD Prompts (Seed s9101)",
    )

    print("\n================ EXP 35: IDEOGRAM 4.6 20-PROMPT UNSEEN OOD PARETO ================")
    for ak, *_ in arm_specs:
        r = summary[ak]
        print(
            f"{ak:22s} | {r['sec_per_img']:5.2f}s | CLIP {r['clip_score']:5.2f}±{r['clip_score_ci95']:4.2f} | "
            f"DINO {r['dino_div']:5.2f}±{r['dino_div_ci95']:4.2f} | PatD {r['patch_div']:5.2f} | "
            f"LumD {r['lum_div']:5.2f} | lap {r['lap_rms']:5.2f} | vsTea {r['vs_teacher']:5.2f}"
        )


if __name__ == "__main__":
    main()
