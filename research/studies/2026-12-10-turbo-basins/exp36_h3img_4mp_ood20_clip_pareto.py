#!/usr/bin/env python3
"""Q35 / Exp 36: MiniMax-H3-Image Native 4 MP (2048x2048) — 20-Prompt Completely Unseen OOD Pareto (320 True 4MP Renders).

Uses the EXACT same 20 completely unseen OOD prompts as Exp 17 (MOSS) & Exp 35 (IG 4.6) at TRUE NATIVE 4 MP
(2048x2048, 6-step PDD) across 4 arms (4 seeds/prompt = 320 true 4MP renders!):
  1. `h3img_4mp_base`          : Native 6s PDD Base (0 steering)
  2. `h3img_4mp_spatial_s16`   : ★ Native-4MP Basin Auto-Spread (`space='spatial'`, s=1.6, g=2 — Exp 28D spotless winner!)
  3. `h3img_4mp_both_s16`      : Native-4MP Basin Auto-Spread (`space='both'`, s=1.6, g=2 — testing basis_ch stipple OOD!)
  4. `h3img_4mp_detangle463kb` : ★ 463.2 KB Zero-Hook DeTangle LoRAs (seed-keyed corners @ +-2.5, 0 hooks, exact Base speed!)

Computes CLIP-ViT-L/14, DINOv2 CLS/Patch diversity, LumStruct diversity, full-frame lapRMS, AND true 1:1 512px
center-crop lapRMS (directly auditing high-res stipple cleanliness across all 20 unseen OOD prompts!).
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


def center_crop_512(im: Image.Image) -> Image.Image:
    w, h = im.size
    cx, cy = w // 2, h // 2
    return im.crop((cx - 256, cy - 256, cx + 256, cy + 256))


def plot_pareto_h3img(summary: dict, out_path: Path):
    arms = [
        ("h3img_4mp_base", "Native 4MP Base (6s PDD)", "#94a3b8", "o", 120),
        ("h3img_4mp_spatial_s16", "4MP Basin SPATIAL-ONLY (s=1.6)", "#34d399", "*", 260),
        ("h3img_4mp_both_s16", "4MP Basin BOTH ch+sp (s=1.6)", "#fb7185", "D", 120),
        ("h3img_4mp_detangle463kb", "463KB 0-Hook LoRAs (±2.5)", "#38bdf8", "^", 160),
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
            r["patch_div"], r["crop_lap_rms"], xerr=r["patch_div_ci95"], yerr=r["crop_lap_rms_ci95"],
            fmt="none", ecolor=col, elinewidth=1.3, capsize=3, alpha=0.7,
        )
        axes[1].scatter([r["patch_div"]], [r["crop_lap_rms"]], c=col, marker=mk, s=sz, edgecolors="#111318", linewidths=0.8, label=lbl, zorder=5)

    axes[0].set_title("Native 4MP H3-Image · CLIP-L/14 Alignment vs Diversity (20 Unseen OOD)")
    axes[0].set_xlabel("DINOv2 CLS Pairwise Diversity (higher = more diverse)")
    axes[0].set_ylabel("CLIP-ViT-L/14 Score (higher = better)")
    axes[0].legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=8, loc="lower right")

    axes[1].set_title("Native 4MP H3-Image · True 1:1 512px Crop Lap vs Patch Layout Div")
    axes[1].set_xlabel("DINOv2 Patch Layout Diversity (higher = more variety)")
    axes[1].set_ylabel("1:1 512px Crop lapRMS (lower spike = zero stipple)")
    axes[1].legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=8, loc="upper left")

    fig.suptitle("Exp 36: MiniMax-H3-Image Native 4 MP (2048x2048) — 20 Unseen OOD Prompts (320 Renders, 95% CI)", color="#f8fafc", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp36_h3img_4mp_ood20_pareto"
    img_dir = out_root / "images_1024"
    crop_dir = out_root / "crops_1to1_512"
    img_dir.mkdir(parents=True, exist_ok=True)
    crop_dir.mkdir(parents=True, exist_ok=True)
    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True

    import comfy.model_management as mm
    import comfy.sample
    import comfy.sd
    import comfy.utils
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageConditioning
    import folder_paths

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    nodes = load_mainodes_dials(comfy_root)
    dev = torch.device("cuda:0")

    # 1. Encode all 20 unseen prompts with Qwen3-VL-32B and unload completely
    te_path = str(models_root / "text_encoders/minimax_h3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
    print("=== Exp 36: Encoding 20 unseen OOD prompts with Qwen3-VL-32B (Native 2048x2048) ===")
    with torch.no_grad():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.MINIMAX)
        conds = {}
        init_lat_template = None
        for pk, pt in UNSEEN_PROMPTS:
            c, lat_d = MiniMaxH3ImageConditioning.execute(clip=clip, prompt=pt, width=2048, height=2048).result
            conds[pk] = c
            if init_lat_template is None:
                init_lat_template = lat_d["samples"].clone().cpu()
        neg_cond, _ = MiniMaxH3ImageConditioning.execute(clip=clip, prompt="", width=2048, height=2048).result
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # 2. Load H3-Image UNet + FP16 Image VAE
    print("=== Loading MiniMax-H3-Image (Native 4MP PDD) + Image VAE ===")
    base_img = comfy.sd.load_diffusion_model(str(models_root / "diffusion_models/minimax_h3/minimax_h3_image_pruned_int8_convrot.safetensors"))
    ivae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(models_root / "vae/minimax_h3/minimax_h3_image_vae_fp16.safetensors")))

    basin_rel = "dials/basins/h3img_4mp_native_b36_40_44.basin.safetensors"
    det_dir = models_root / "loras/minimax_h3/basin_loras"
    det_sds = [
        comfy.utils.load_torch_file(str(det_dir / f"h3img_4mp_detangle_basin_{k}_r2_fp32.safetensors"), safe_load=True)
        for k in (1, 2, 3)
    ]

    @torch.no_grad()
    def sample_4mp(mp, cond, seed: int):
        lat = init_lat_template.clone()
        noise = comfy.sample.prepare_noise(lat, seed, None)
        torch.cuda.synchronize()
        t0 = time.time()
        out_lat = comfy.sample.sample(
            mp, noise, 6, 1.0, "euler", "simple", cond, neg_cond, lat,
            denoise=1.0, force_full_denoise=True, disable_pbar=True, seed=seed,
        )
        torch.cuda.synchronize()
        dt = time.time() - t0
        dec = ivae.decode(out_lat)
        arr = dec.reshape(-1, *dec.shape[-3:])[0].detach().float().cpu().numpy()
        im4k = Image.fromarray((arr * 255.0).round().clip(0, 255).astype(np.uint8))
        return im4k, dt

    # Warmup
    _ = sample_4mp(base_img, conds[UNSEEN_PROMPTS[0][0]], 9999)

    arm_keys = [
        ("h3img_4mp_base", "Native 4MP Base (6s PDD)"),
        ("h3img_4mp_spatial_s16", "4MP Basin SPATIAL-ONLY (s=1.6)"),
        ("h3img_4mp_both_s16", "4MP Basin BOTH (s=1.6)"),
        ("h3img_4mp_detangle463kb", "463KB 0-Hook LoRAs (±2.5)"),
    ]
    times = {k: [] for k, _ in arm_keys}
    saved_1k: dict[str, dict[str, list[Path]]] = {k: {} for k, _ in arm_keys}
    saved_crop: dict[str, dict[str, list[Path]]] = {k: {} for k, _ in arm_keys}
    t_gen0 = time.time()

    # Run arms 1-3 cleanly (seed-inner loop)
    for akey, albl in arm_keys[:3]:
        print(f"\n--- Generating Arm: {akey} (20 prompts x 4 seeds @ 2048x2048) ---")
        for pi, (pk, _) in enumerate(UNSEEN_PROMPTS):
            p1k, pcr = [], []
            for sd in SEEDS_FAST:
                f1k = img_dir / f"{akey}__{pk}__s{sd}.jpg"
                fcr = crop_dir / f"{akey}__{pk}__s{sd}.jpg"
                if not (f1k.is_file() and fcr.is_file()):
                    if akey == "h3img_4mp_base":
                        mp = base_img
                    elif akey == "h3img_4mp_spatial_s16":
                        mp = nodes.BasinDialRack.execute(
                            model=base_img, basin_file=basin_rel, strength=1.6, space="spatial",
                            auto_spread_radius=1.0, auto_spread_seed=sd, gate_steps=2,
                        ).result[0]
                    else:
                        mp = nodes.BasinDialRack.execute(
                            model=base_img, basin_file=basin_rel, strength=1.6, space="both",
                            auto_spread_radius=1.0, auto_spread_seed=sd, gate_steps=2,
                        ).result[0]
                    im4k, dt = sample_4mp(mp, conds[pk], sd)
                    center_crop_512(im4k).save(fcr, quality=92)
                    im4k.resize((1024, 1024), Image.Resampling.LANCZOS).save(f1k, quality=92)
                    times[akey].append(dt)
                p1k.append(f1k)
                pcr.append(fcr)
            saved_1k[akey][pk] = p1k
            saved_crop[akey][pk] = pcr
            if (pi + 1) % 5 == 0:
                avg_t = float(np.mean(times[akey])) if times[akey] else 0.0
                print(f"  [{akey}] {pi+1:2d}/20 prompts | avg {avg_t:.2f} s/img")

    # Arm 4 (463.2 KB Zero-Hook DeTangle LoRAs): Group by SEED OUTER LOOP so int8_convrot repatches only 4 times total!
    akey = "h3img_4mp_detangle463kb"
    print(f"\n--- Generating Arm: {akey} (4 seed-corner batches x 20 prompts @ 2048x2048, 0 hooks!) ---")
    for pk, _ in UNSEEN_PROMPTS:
        saved_1k[akey][pk] = []
        saved_crop[akey][pk] = []
    for si, sd in enumerate(SEEDS_FAST):
        signs = CORNERS_8[(si * 2) % 8]
        m_det = base_img
        for dsd, sg in zip(det_sds, signs):
            m_det, _ = comfy.sd.load_lora_for_models(m_det, None, dsd, sg * 2.5, 0.0)
        for pi, (pk, _) in enumerate(UNSEEN_PROMPTS):
            f1k = img_dir / f"{akey}__{pk}__s{sd}.jpg"
            fcr = crop_dir / f"{akey}__{pk}__s{sd}.jpg"
            if not (f1k.is_file() and fcr.is_file()):
                im4k, dt = sample_4mp(m_det, conds[pk], sd)
                center_crop_512(im4k).save(fcr, quality=92)
                im4k.resize((1024, 1024), Image.Resampling.LANCZOS).save(f1k, quality=92)
                if pi > 0:  # exclude 1-time convrot repatch on pi==0 from steady-state timing
                    times[akey].append(dt)
            saved_1k[akey][pk].append(f1k)
            saved_crop[akey][pk].append(fcr)
        print(f"  [{akey}] seed batch {si+1}/4 (signs={signs}) complete | steady avg {float(np.mean(times[akey])) if times[akey] else 0:.2f} s/img")
        del m_det

    del base_img, ivae, det_sds
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    print(f"\nAll 320 true 4MP renders done in {time.time()-t_gen0:.1f}s. Scoring with DINOv2 + CLIP-ViT-L/14...")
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

    summary = {}
    for akey, albl in arm_keys:
        dinos, pats, lums, laps, claps, clips = [], [], [], [], [], []
        for pk, pt in UNSEEN_PROMPTS:
            ims = [Image.open(p).convert("RGB") for p in saved_1k[akey][pk]]
            crops = [Image.open(p).convert("RGB") for p in saved_crop[akey][pk]]
            emb, pat = dino.embed_cls_and_patches(ims)
            dinos.append(pairwise_dino_diversity(emb)[0])
            pats.append(pairwise_patch_layout_div(pat))
            lum, _ = structural_and_color_div(ims)
            lums.append(lum)
            laps.append(float(np.mean([sharpness_metrics(im)["laplacian_rms"] for im in ims])))
            claps.append(float(np.mean([sharpness_metrics(c)["laplacian_rms"] for c in crops])))
            clips.append(clip_scores_for(ims, pt))

        dd, dd_ci = bootstrap_ci95(dinos)
        pd, pd_ci = bootstrap_ci95(pats)
        ld, ld_ci = bootstrap_ci95(lums)
        lp, lp_ci = bootstrap_ci95(laps)
        clp, clp_ci = bootstrap_ci95(claps)
        cs, cs_ci = bootstrap_ci95(clips)
        summary[akey] = {
            "label": albl,
            "sec_per_img": round(float(np.mean(times[akey])), 2) if times[akey] else 0.0,
            "clip_score": cs, "clip_score_ci95": cs_ci,
            "dino_div": dd, "dino_div_ci95": dd_ci,
            "patch_div": pd, "patch_div_ci95": pd_ci,
            "lum_div": ld, "lum_div_ci95": ld_ci,
            "lap_rms": lp, "lap_rms_ci95": lp_ci,
            "crop_lap_rms": clp, "crop_lap_rms_ci95": clp_ci,
        }

    (out_root / "exp36_summary.json").write_text(json.dumps(summary, indent=2))
    plot_pareto_h3img(summary, out_root / "exp36_h3img_4mp_ood20_pareto.png")

    show_pks = [UNSEEN_PROMPTS[i][0] for i in SHOWCASE_IDXS]
    rows_ims = [[Image.open(saved_1k[ak][pk][0]).convert("RGB") for pk in show_pks] for ak, _ in arm_keys]
    rows_crp = [[Image.open(saved_crop[ak][pk][0]).convert("RGB") for pk in show_pks] for ak, _ in arm_keys]
    row_lbls = [f"{summary[ak]['label']} ({summary[ak]['sec_per_img']:.2f}s | CLIP {summary[ak]['clip_score']:.2f} | DINO {summary[ak]['dino_div']:.1f})" for ak, _ in arm_keys]
    make_contact_sheet(
        rows_ims, row_lbls, show_pks, out_root / "exp36_h3img_4mp_unseen6_showcase_s9101.jpg",
        title="Exp 36: MiniMax-H3-Image Native 4 MP — 6 Completely Unseen OOD Prompts (Seed s9101)",
    )
    make_contact_sheet(
        rows_crp, row_lbls, show_pks, out_root / "exp36_h3img_4mp_unseen6_1to1_crops_s9101.jpg",
        title="Exp 36: MiniMax-H3-Image Native 4 MP — True 1:1 512px Center Crops (Stipple Audit, s9101)",
    )

    print("\n================ EXP 36: MINIMAX-H3-IMAGE 4MP 20-PROMPT UNSEEN OOD PARETO ================")
    for ak, _ in arm_keys:
        r = summary[ak]
        print(
            f"{ak:24s} | {r['sec_per_img']:5.2f}s | CLIP {r['clip_score']:5.2f}±{r['clip_score_ci95']:4.2f} | "
            f"DINO {r['dino_div']:5.2f}±{r['dino_div_ci95']:4.2f} | PatD {r['patch_div']:5.2f} | "
            f"LumD {r['lum_div']:5.2f} | 1:1_lap {r['crop_lap_rms']:5.2f}±{r['crop_lap_rms_ci95']:4.2f}"
        )


if __name__ == "__main__":
    main()
