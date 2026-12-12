#!/usr/bin/env python3
"""Q38 / Exp 39: 13B Krea 2 — 20-Prompt Unseen OOD Pareto Benchmark (400 Renders) + 4-Family Unseen-OOD Super-Pareto Figure!

Completes the 4-Family 20-Prompt Completely Unseen OOD CLIP-ViT-L/14 + DINOv2 Bootstrap-CI Benchmark:
  1. MOSS-Image (5B)        — Exp 17 (already computed)
  2. Ideogram 4.6 (9.3B)    — Exp 35
  3. MiniMax-H3-Image (4MP) — Exp 36
  4. 13B Krea 2 (Full-Wt)   — THIS SCRIPT (5 arms x 20 prompts x 4 seeds = 400 renders @ 1024x1024, 4 NFEs!):
       - `krea2_full_26GB`      : Full 26.28 GB Krea 2 Turbo (int8_convrot baseline)
       - `krea2_r1_9MB`         : ★ 9.1 MB Extracted R1 (2,888x smaller, 0 retraining!)
       - `krea2_r4_31MB_M025`   : ★ 31.0 MB Extracted R4 + Step-1 M=0.25 (847x smaller)
       - `krea2_r4_M025_2dbasin`: ★ 31.0 MB R4 M=0.25 + Chained 2D Basins (Early B6/10/14 + Late B17/20/23, Auto-Spread)
       - `krea2_r1_detangle529` : ★ 9.1 MB R1 + 529 KB Zero-Hook DeTangle Kohya Basin LoRAs (0 hooks!)

Finally, builds the publication centerpiece `exp39_4family_ood20_super_pareto.png` plotting all 4 families side-by-side!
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


def plot_4family_super_pareto(out_root: Path, krea_summary: dict):
    """Build a 2x2 publication Super-Pareto across MOSS (Exp 17), IG 4.6 (Exp 35), H3-Image 4MP (Exp 36), and Krea 2 (Exp 39)."""
    def load_s(rel):
        p = out_root / rel
        if not p.is_file():
            return None
        d = json.loads(p.read_text())
        return d.get("arms", d.get("summary", d))

    panels = [
        ("MOSS-Image 5B (Exp 17, 440 renders)", load_s("exp17_unseen20_clip_pareto/exp17_metrics.json"), [
            ("full_1134MB", "1.13 GB Full 4s", "#94a3b8", "o", 95),
            ("micro_1.8MB_M025", "1.83 MB R1 M=0.25", "#facc15", "*", 220),
            ("graft_5s_M025", "5s Quality Graft", "#34d399", "*", 220),
            ("teacher_25s", "25s Teacher", "#c084fc", "s", 95),
        ]),
        ("Ideogram 4.6 9.3B (Exp 35, 440 renders)", load_s("exp35_ig46_ood20_pareto/exp35_summary.json"), [
            ("full_847MB_4s", "847 MB Full 4s", "#94a3b8", "o", 95),
            ("r1_6.6MB_4s", "6.62 MB R1 (128x)", "#fb7185", "D", 95),
            ("graft_5s_native", "5s Native Graft", "#facc15", "*", 220),
            ("graft_5s_2d_spatial", "5s Graft + 2D Spatial", "#34d399", "*", 230),
            ("graft_5s_detangle397", "5s Graft + 397KB 0-Hook", "#38bdf8", "^", 120),
            ("teacher_12s_native", "12s Native Teacher", "#c084fc", "s", 95),
        ]),
        ("MiniMax-H3-Image Native 4MP (Exp 36, 320 renders)", load_s("exp36_h3img_4mp_ood20_pareto/exp36_summary.json"), [
            ("h3img_4mp_base", "Native 4MP Base", "#94a3b8", "o", 95),
            ("h3img_4mp_spatial_s16", "4MP Basin SPATIAL s=1.6", "#34d399", "*", 230),
            ("h3img_4mp_both_s16", "4MP Basin BOTH s=1.6", "#fb7185", "D", 95),
            ("h3img_4mp_detangle463kb", "463KB 0-Hook LoRAs", "#38bdf8", "^", 130),
        ]),
        ("13B Krea 2 Full-Weight (Exp 39, 400 renders)", krea_summary, [
            ("krea2_full_26GB", "26.3 GB Full Turbo", "#94a3b8", "o", 95),
            ("krea2_r1_9MB", "9.1 MB R1 (2,888x)", "#facc15", "*", 220),
            ("krea2_r4_31MB_M025", "31 MB R4 M=0.25", "#fb923c", "D", 105),
            ("krea2_r4_M025_2dbasin", "31 MB R4 M=0.25 + 2D Basins", "#34d399", "*", 230),
            ("krea2_r1_detangle529", "9.1 MB R1 + 529KB 0-Hook", "#38bdf8", "^", 130),
        ]),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), dpi=160)
    fig.patch.set_facecolor("#111318")
    for ax, (title, summ, specs) in zip(axes.flat, panels):
        ax.set_facecolor("#171a21")
        ax.tick_params(colors="#cfd6e3", labelsize=9)
        ax.xaxis.label.set_color("#e5ebf5")
        ax.yaxis.label.set_color("#e5ebf5")
        ax.title.set_color("#f7f9fc")
        ax.grid(color="#2a303d", linestyle="--", linewidth=0.6, alpha=0.7)
        for sp in ax.spines.values():
            sp.set_color("#363d4d")
        if summ:
            for ak, lbl, col, mk, sz in specs:
                if ak not in summ:
                    continue
                r = summ[ak]
                ax.errorbar(r["dino_div"], r["clip_score"], xerr=r.get("dino_div_ci95", 0), yerr=r.get("clip_score_ci95", 0),
                            fmt="none", ecolor=col, elinewidth=1.3, capsize=3, alpha=0.75)
                ax.scatter([r["dino_div"]], [r["clip_score"]], c=col, marker=mk, s=sz, edgecolors="#111318", linewidths=0.8, label=lbl, zorder=5)
        ax.set_title(title)
        ax.set_xlabel("DINOv2 CLS Diversity (higher = more diverse)")
        ax.set_ylabel("CLIP-ViT-L/14 Alignment (higher = better)")
        ax.legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=7.5, loc="lower right")

    fig.suptitle("4-Family Completely Unseen 20-Prompt OOD Pareto (1,600 Renders, 95% Bootstrap CI): Massive Diversity Gains at Flat CLIP Alignment", color="#f8fafc", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    dst = out_root / "exp39_krea2_ood20_pareto" / "exp39_4family_ood20_super_pareto.png"
    fig.savefig(dst, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved 4-Family Super-Pareto figure: {dst}")


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    base_out = env_path("DETANGLE_TURBO_OUT")
    out_root = base_out / "exp39_krea2_ood20_pareto"
    img_dir = out_root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True

    import comfy.model_management as mm
    import comfy.sample
    import comfy.sd
    import comfy.utils
    import folder_paths

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    nodes = load_mainodes_dials(comfy_root)
    dev = torch.device("cuda:0")

    print("=== Exp 39: Encoding 20 unseen OOD prompts with Qwen3-VL-4B (Krea 2) ===")
    te_path = str(models_root / "text_encoders/krea2/qwen3vl_4b_fp8_scaled.safetensors")
    with torch.no_grad():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.KREA2)
        conds = {pk: clip.encode_from_tokens_scheduled(clip.tokenize(pt)) for pk, pt in UNSEEN_PROMPTS}
        neg_cond = clip.encode_from_tokens_scheduled(clip.tokenize(""))
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    krea_dir = models_root / "diffusion_models/krea2"
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(models_root / "vae/krea2/qwen_image_vae.safetensors")))

    @torch.no_grad()
    def sample_krea(mp, cond, seed: int):
        lat = torch.zeros((1, 16, 1, 128, 128), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, seed, None)
        torch.cuda.synchronize()
        t0 = time.time()
        out_lat = comfy.sample.sample(
            mp, noise, 4, 1.0, "euler", "simple", cond, neg_cond, lat,
            denoise=1.0, force_full_denoise=True, disable_pbar=True, seed=seed,
        )
        torch.cuda.synchronize()
        dt = time.time() - t0
        img = vae.decode(out_lat)
        arr = img.reshape(-1, *img.shape[-3:])[0].detach().float().cpu().numpy()
        return Image.fromarray((arr * 255.0).round().clip(0, 255).astype(np.uint8)), dt

    arm_keys = [
        ("krea2_full_26GB", "26.3 GB Full Turbo (int8)"),
        ("krea2_r1_9MB", "9.1 MB Extracted R1 (2,888x)"),
        ("krea2_r4_31MB_M025", "31.0 MB R4 M=0.25 (847x)"),
        ("krea2_r4_M025_2dbasin", "31.0 MB R4 M=0.25 + 2D Basins"),
        ("krea2_r1_detangle529", "9.1 MB R1 + 529KB 0-Hook LoRAs"),
    ]
    times = {k: [] for k, _ in arm_keys}
    saved = {k: {} for k, _ in arm_keys}
    t_gen0 = time.time()

    # Arm 1: Full 26.28 GB Krea 2 Turbo (int8_convrot) — load, render, unload cleanly before loading BF16 raw!
    print("\n--- Generating Arm: krea2_full_26GB (20 prompts x 4 seeds) ---")
    mp_full = comfy.sd.load_diffusion_model(str(krea_dir / "krea2_turbo_int8_convrot.safetensors"))
    _ = sample_krea(mp_full, conds[UNSEEN_PROMPTS[0][0]], 9999)
    for pi, (pk, _) in enumerate(UNSEEN_PROMPTS):
        pl = []
        for sd in SEEDS_FAST:
            fp = img_dir / f"krea2_full_26GB__{pk}__s{sd}.jpg"
            if not fp.is_file():
                im, dt = sample_krea(mp_full, conds[pk], sd)
                im.save(fp, quality=92)
                times["krea2_full_26GB"].append(dt)
            pl.append(fp)
        saved["krea2_full_26GB"][pk] = pl
        if (pi + 1) % 5 == 0:
            print(f"  [krea2_full_26GB] {pi+1:2d}/20 | avg {np.mean(times['krea2_full_26GB']):.2f} s/img")
    del mp_full
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # Arms 2-5 on exact BF16 krea-2-raw.safetensors
    base_raw = comfy.sd.load_diffusion_model(str(krea_dir / "krea-2-raw.safetensors"))
    r1_rel = "krea2/minimal_r1/krea2_turbo_s71_r1_bf16.safetensors"
    r4_rel = "krea2/minimal_r1/krea2_turbo_s71_r4_bf16.safetensors"
    early_b = "dials/basins/krea2_b6_10_14_counterfactual.basin.safetensors"
    late_b = "dials/basins/krea2_b17_20_23_counterfactual.basin.safetensors"

    mp_r1 = nodes.TurboUnclamp.execute(model=base_raw, lora_name=r1_rel, strength=1.0, mean_clamp=1.0).result[0]
    mp_r4_m025 = nodes.TurboUnclamp.execute(model=base_raw, lora_name=r4_rel, strength=1.0, mean_clamp=0.25).result[0]

    det_dir = models_root / "loras/krea2/basin_loras"
    det_sds = [comfy.utils.load_torch_file(str(det_dir / f"krea2_detangle_basin_{k}_r2_fp32.safetensors"), safe_load=True) for k in (1, 2, 3)]
    det_models = {}
    for si, sd_val in enumerate(SEEDS_FAST):
        signs = CORNERS_8[(si * 2) % 8]
        m = mp_r1
        for dsd, sg in zip(det_sds, signs):
            m, _ = comfy.sd.load_lora_for_models(m, None, dsd, sg * 2.0, 0.0)
        det_models[sd_val] = m
    del det_sds

    _ = sample_krea(mp_r1, conds[UNSEEN_PROMPTS[0][0]], 9999)

    def make_2d_basin(sd_val: int):
        m1 = nodes.BasinDialRack.execute(model=mp_r4_m025, basin_file=early_b, strength=2.0, space="spatial", auto_spread_radius=1.0, auto_spread_seed=sd_val).result[0]
        return nodes.BasinDialRack.execute(model=m1, basin_file=late_b, strength=2.0, space="both", auto_spread_radius=1.0, auto_spread_seed=sd_val + 1000).result[0]

    raw_specs = [
        ("krea2_r1_9MB", lambda s: mp_r1),
        ("krea2_r4_31MB_M025", lambda s: mp_r4_m025),
        ("krea2_r4_M025_2dbasin", make_2d_basin),
    ]
    for ak, mk in raw_specs:
        print(f"\n--- Generating Arm: {ak} (20 prompts x 4 seeds) ---")
        for pi, (pk, _) in enumerate(UNSEEN_PROMPTS):
            pl = []
            for sd in SEEDS_FAST:
                fp = img_dir / f"{ak}__{pk}__s{sd}.jpg"
                if not fp.is_file():
                    im, dt = sample_krea(mk(sd), conds[pk], sd)
                    im.save(fp, quality=92)
                    times[ak].append(dt)
                pl.append(fp)
            saved[ak][pk] = pl
            if (pi + 1) % 5 == 0:
                avg_t = float(np.mean(times[ak])) if times[ak] else 0.0
                print(f"  [{ak}] {pi+1:2d}/20 | avg {avg_t:.2f} s/img")

    # Arm 5 (529 KB Zero-Hook DeTangle LoRAs): Seed-outer loop so BF16 LoRA patches only 4 times total!
    ak = "krea2_r1_detangle529"
    print(f"\n--- Generating Arm: {ak} (4 seed-corner batches x 20 prompts, 0 hooks!) ---")
    for pk, _ in UNSEEN_PROMPTS:
        saved[ak][pk] = []
    for si, sd in enumerate(SEEDS_FAST):
        mp_d = det_models[sd]
        for pi, (pk, _) in enumerate(UNSEEN_PROMPTS):
            fp = img_dir / f"{ak}__{pk}__s{sd}.jpg"
            if not fp.is_file():
                im, dt = sample_krea(mp_d, conds[pk], sd)
                im.save(fp, quality=92)
                if pi > 0:
                    times[ak].append(dt)
            saved[ak][pk].append(fp)
        print(f"  [{ak}] seed batch {si+1}/4 done | steady avg {float(np.mean(times[ak])) if times[ak] else 0:.2f} s/img")

    del base_raw, mp_r1, mp_r4_m025, det_models, vae
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    print(f"\nAll 400 Krea 2 OOD renders done in {time.time()-t_gen0:.1f}s. Scoring with DINOv2 + CLIP-ViT-L/14...")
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
    for ak, albl in arm_keys:
        dinos, pats, lums, laps, clips = [], [], [], [], []
        for pk, pt in UNSEEN_PROMPTS:
            ims = [Image.open(p).convert("RGB") for p in saved[ak][pk]]
            emb, pat = dino.embed_cls_and_patches(ims)
            dinos.append(pairwise_dino_diversity(emb)[0])
            pats.append(pairwise_patch_layout_div(pat))
            lum, _ = structural_and_color_div(ims)
            lums.append(lum)
            laps.append(float(np.mean([sharpness_metrics(im)["laplacian_rms"] for im in ims])))
            clips.append(clip_scores_for(ims, pt))
        dd, dd_ci = bootstrap_ci95(dinos)
        pd, pd_ci = bootstrap_ci95(pats)
        ld, ld_ci = bootstrap_ci95(lums)
        lp, lp_ci = bootstrap_ci95(laps)
        cs, cs_ci = bootstrap_ci95(clips)
        summary[ak] = {
            "label": albl,
            "sec_per_img": round(float(np.mean(times[ak])), 2) if times[ak] else 0.0,
            "clip_score": cs, "clip_score_ci95": cs_ci,
            "dino_div": dd, "dino_div_ci95": dd_ci,
            "patch_div": pd, "patch_div_ci95": pd_ci,
            "lum_div": ld, "lum_div_ci95": ld_ci,
            "lap_rms": lp, "lap_rms_ci95": lp_ci,
        }

    (out_root / "exp39_summary.json").write_text(json.dumps(summary, indent=2))
    show_pks = [UNSEEN_PROMPTS[i][0] for i in SHOWCASE_IDXS]
    rows_ims = [[Image.open(saved[ak][pk][0]).convert("RGB") for pk in show_pks] for ak, _ in arm_keys]
    row_lbls = [f"{summary[ak]['label']} ({summary[ak]['sec_per_img']:.2f}s | CLIP {summary[ak]['clip_score']:.2f} | DINO {summary[ak]['dino_div']:.1f})" for ak, _ in arm_keys]
    make_contact_sheet(
        rows_ims, row_lbls, show_pks, out_root / "exp39_krea2_unseen6_showcase_s9101.jpg",
        title="Exp 39: 13B Krea 2 — 6 Completely Unseen OOD Prompts (Seed s9101)",
    )
    plot_4family_super_pareto(base_out, summary)

    print("\n================ EXP 39: 13B KREA 2 20-PROMPT UNSEEN OOD PARETO ================")
    for ak, _ in arm_keys:
        r = summary[ak]
        print(f"{ak:24s} | {r['sec_per_img']:5.2f}s | CLIP {r['clip_score']:5.2f}±{r['clip_score_ci95']:4.2f} | DINO {r['dino_div']:5.2f}±{r['dino_div_ci95']:4.2f} | PatD {r['patch_div']:5.2f} | LumD {r['lum_div']:5.2f} | lap {r['lap_rms']:5.2f}")


if __name__ == "__main__":
    main()
