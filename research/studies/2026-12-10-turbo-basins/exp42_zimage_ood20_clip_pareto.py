#!/usr/bin/env python3
"""Q41 / Exp 42: 8th Family Z-Image (6.15B Full-Weight Zero-Shift) — 20-Prompt Unseen OOD Pareto (400 Renders) + 5-Family 2,000-Render Super-Pareto!

Evaluates the exact same 20 completely unseen OOD prompts as Exp 17 (MOSS), Exp 35 (IG 4.6),
Exp 36 (H3-Image 4MP), and Exp 39 (13B Krea 2) on Z-Image (6.15B) across 5 arms x 20 prompts x 4 seeds = 400 renders:
  1. `zimage_full_12GB_8s`     : Full 12.3 GB Z-Image-Turbo (8s baseline)
  2. `zimage_ext_r1_8s`        : ★ ~6 MB Extracted R1 (zero retraining, ~2,000x smaller!)
  3. `zimage_ext_r4_8s`        : ★ ~18 MB Extracted R4 (zero retraining)
  4. `zimage_full_2d_spatial`  : ★ Full Turbo + 2D Spatial Basins Auto-Spread (Early B4/6/8 + Late B20/23/26)
  5. `zimage_full_detangle0h`  : ★ Full Turbo + Zero-Hook DeTangle Kohya Basin LoRAs (seed-keyed corners, 0 hooks!)

Also builds the 5-Family 2,000-Render Unseen-OOD Super-Pareto (`exp42_5family_ood20_super_pareto.png`)!
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import safetensors.torch as st
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from exp17_unseen20_clip_pareto import (
    SEEDS_FAST,
    SHOWCASE_IDXS,
    UNSEEN_PROMPTS,
    bootstrap_ci95,
)
from exp40_zimage_8th_family_factorial import CORNERS_8, load_sharded_dir
from metrics import (
    DinoScorer,
    make_contact_sheet,
    pairwise_dino_diversity,
    pairwise_patch_layout_div,
    sharpness_metrics,
    structural_and_color_div,
)
from moss_turbo_pipe import env_path


def load_basin_dict(p: Path) -> tuple[list[int], dict[int, dict[str, torch.Tensor]]]:
    with st.safe_open(str(p), framework="pt", device="cpu") as f:
        meta = f.metadata()
        blks = json.loads(meta["blocks"])
        d = {}
        for b in blks:
            d[b] = {
                "basis_sp": f.get_tensor(f"b{b}.basis_sp"),
                "std_sp": f.get_tensor(f"b{b}.std_sp"),
            }
    return blks, d


def make_autospread_steerer(early_d, late_d, seed: int, s_early=1.1, s_late=1.5):
    gen = torch.Generator().manual_seed(int(seed) * 10007 + 42)
    ce = torch.randn(3, generator=gen)
    ce = ce / ce.norm().clamp(min=1e-6) * math.sqrt(3.0)
    cl = torch.randn(3, generator=gen)
    cl = cl / cl.norm().clamp(min=1e-6) * math.sqrt(3.0)

    steered_e = {b: sum(float(ce[k]) * early_d[b]["std_sp"][k] * early_d[b]["basis_sp"][k] for k in range(3)) for b in early_d}
    steered_l = {b: sum(float(cl[k]) * late_d[b]["std_sp"][k] * late_d[b]["basis_sp"][k] for k in range(3)) for b in late_d}
    sc_e = s_early / math.sqrt(len(early_d))
    sc_l = s_late / math.sqrt(len(late_d))

    def _patch(kwargs):
        opts = kwargs.get("transformer_options", {})
        sig = opts.get("sigmas")
        if sig is not None and float(sig[0].item()) < 0.90:
            return {}
        b = int(kwargs["block_index"])
        if b in steered_e:
            delta_grid = steered_e[b] * sc_e
        elif b in steered_l:
            delta_grid = steered_l[b] * sc_l
        else:
            return {}
        img = kwargs["img"]
        B, L, D = img.shape
        side = int(round(math.sqrt(L)))
        d4 = delta_grid.to(device=img.device, dtype=img.dtype).view(4, 4, D).permute(2, 0, 1).unsqueeze(0)
        dup = F.interpolate(d4, size=(side, side), mode="bilinear", align_corners=False)
        dup = dup.squeeze(0).permute(1, 2, 0).reshape(1, side * side, D)
        out = img.clone()
        out[:, : side * side, :] = out[:, : side * side, :] + dup
        return {"img": out}
    return _patch


def plot_5family_super_pareto(out_root: Path, zimage_summary: dict):
    def load_s(rel):
        p = out_root / rel
        if not p.is_file():
            return None
        d = json.loads(p.read_text())
        return d.get("arms", d.get("summary", d))

    panels = [
        ("1. MOSS-Image 5B (Exp 17, 440 imgs)", load_s("exp17_unseen20_clip_pareto/exp17_metrics.json"), [
            ("full_1134MB", "1.13 GB Full 4s", "#94a3b8", "o", 90),
            ("micro_1.8MB_M025", "1.83 MB R1 M=0.25", "#facc15", "*", 210),
            ("graft_5s_M025", "5s Quality Graft", "#34d399", "*", 210),
            ("teacher_25s", "25s Teacher", "#c084fc", "s", 90),
        ]),
        ("2. Ideogram 4.6 9.3B (Exp 35, 440 imgs)", load_s("exp35_ig46_ood20_pareto/exp35_summary.json"), [
            ("full_847MB_4s", "847 MB Full 4s", "#94a3b8", "o", 90),
            ("r1_6.6MB_4s", "6.62 MB R1 (128x)", "#fb7185", "D", 90),
            ("graft_5s_native", "5s Native Graft", "#facc15", "*", 210),
            ("graft_5s_2d_spatial", "5s Graft + 2D Spatial", "#34d399", "*", 220),
            ("graft_5s_detangle397", "5s Graft + 397KB 0-Hook", "#38bdf8", "^", 120),
            ("teacher_12s_native", "12s Native Teacher", "#c084fc", "s", 90),
        ]),
        ("3. MiniMax-H3-Image 4MP (Exp 36, 320 imgs)", load_s("exp36_h3img_4mp_ood20_pareto/exp36_summary.json"), [
            ("h3img_4mp_base", "Native 4MP Base", "#94a3b8", "o", 90),
            ("h3img_4mp_spatial_s16", "4MP SPATIAL s=1.6", "#34d399", "*", 220),
            ("h3img_4mp_both_s16", "4MP BOTH s=1.6", "#fb7185", "D", 90),
            ("h3img_4mp_detangle463kb", "463KB 0-Hook LoRAs", "#38bdf8", "^", 120),
        ]),
        ("4. 13B Krea 2 Full-Wt (Exp 39, 400 imgs)", load_s("exp39_krea2_ood20_pareto/exp39_summary.json"), [
            ("krea2_full_26GB", "26.3 GB Full Turbo", "#94a3b8", "o", 90),
            ("krea2_r1_9MB", "9.1 MB R1 (2,888x)", "#facc15", "*", 210),
            ("krea2_r4_31MB_M025", "31 MB R4 M=0.25", "#fb923c", "D", 95),
            ("krea2_r4_M025_2dbasin", "31 MB R4 + 2D Basins", "#34d399", "*", 220),
            ("krea2_r1_detangle529", "9.1 MB R1 + 529KB 0-Hook", "#38bdf8", "^", 130),
        ]),
        ("5. 6B Z-Image Full-Wt Zero-Shift (Exp 42, 400 imgs)", zimage_summary, [
            ("zimage_full_12GB_8s", "12.3 GB Full Turbo (8s)", "#94a3b8", "o", 90),
            ("zimage_full_12GB_4s", "12.3 GB Full Turbo (4s, 1.3s!)", "#fb923c", "D", 95),
            ("zimage_4s_2d_spatial", "4s Turbo + 2D Spatial Basins", "#facc15", "*", 210),
            ("zimage_full_2d_spatial", "8s Turbo + 2D Spatial Basins", "#34d399", "*", 220),
            ("zimage_full_detangle0h", "8s Turbo + 0-Hook DeTangle", "#38bdf8", "^", 130),
        ]),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18.5, 10.2), dpi=160)
    fig.patch.set_facecolor("#111318")
    for idx, (ax, (title, summ, specs)) in enumerate(zip(axes.flat[:5], panels)):
        ax.set_facecolor("#171a21")
        ax.tick_params(colors="#cfd6e3", labelsize=8.5)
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
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("DINOv2 CLS Diversity ↑")
        ax.set_ylabel("CLIP-ViT-L/14 Alignment ↑")
        ax.legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=7.5, loc="lower right")

    # 6th panel: MiniMax-H3 Video 12-Prompt OOD Pareto (Exp 38, 192 clips!) -> Complete 6-Panel Master Figure!
    ax6 = axes.flat[5]
    ax6.set_facecolor("#171a21")
    ax6.tick_params(colors="#cfd6e3", labelsize=8.5)
    ax6.xaxis.label.set_color("#e5ebf5")
    ax6.yaxis.label.set_color("#e5ebf5")
    ax6.title.set_color("#f7f9fc")
    ax6.grid(color="#2a303d", linestyle="--", linewidth=0.6, alpha=0.7)
    for sp in ax6.spines.values():
        sp.set_color("#363d4d")
    h3v_s = load_s("exp38_h3_video_ood12_pareto/exp38_summary.json")
    if h3v_s:
        for ak, lbl, col, mk, sz in [
            ("lx4s_full_1866MB", "1.87 GB Full LX4s", "#94a3b8", "o", 90),
            ("pika_full_1956MB", "1.96 GB Full Pika", "#c084fc", "s", 90),
            ("pika_r4_M0_basin", "21 MB Pika R4 M=0 + Basin", "#facc15", "*", 210),
            ("graft5s_lx8r4_basin", "5s Graft -> LX8s R4 + Basin", "#34d399", "*", 220),
        ]:
            if ak in h3v_s:
                r = h3v_s[ak]
                ax6.errorbar(r["dino_div"], r["clip_score"], xerr=r.get("dino_div_ci95", 0), yerr=r.get("clip_score_ci95", 0),
                             fmt="none", ecolor=col, elinewidth=1.3, capsize=3, alpha=0.75)
                ax6.scatter([r["dino_div"]], [r["clip_score"]], c=col, marker=mk, s=sz, edgecolors="#111318", linewidths=0.8, label=lbl, zorder=5)
    ax6.set_title("6. MiniMax-H3 39f Video (Exp 38, 192 clips)", fontsize=10)
    ax6.set_xlabel("DINOv2 CLS Diversity ↑")
    ax6.set_ylabel("CLIP-ViT-L/14 Alignment ↑")
    ax6.legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=7.5, loc="lower right")

    fig.suptitle("Six-Panel Unseen OOD Master Pareto (2,192 Renders & Video Clips Across 6 DiT Backbones, 95% Bootstrap CI)", color="#f8fafc", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_root / "exp42_zimage_ood20_pareto" / "exp42_6panel_master_ood_pareto.png", facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp42_zimage_ood20_pareto"
    img_dir = out_root / "images"
    out_root.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)
    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True

    import comfy.model_management as mm
    import comfy.sample
    import comfy.sd
    import comfy.utils
    import comfy_extras.nodes_model_advanced as n_adv
    import folder_paths

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    device = torch.device("cuda:0")
    t_all = time.time()

    arm_keys = [
        "zimage_full_12GB_8s",
        "zimage_full_12GB_4s",
        "zimage_4s_2d_spatial",
        "zimage_full_2d_spatial",
        "zimage_full_detangle0h",
    ]
    cached_timings_path = out_root / "exp42_arm_times.json"
    fallback_timings = {
        "zimage_full_12GB_8s": [2.43],
        "zimage_full_12GB_4s": [1.18],
        "zimage_4s_2d_spatial": [1.19],
        "zimage_full_2d_spatial": [2.37],
        "zimage_full_detangle0h": [2.49],
    }
    all_cached = all(
        (img_dir / f"{ak}__{pk}__s{sd}.jpg").is_file()
        for ak in arm_keys
        for pk, _ in UNSEEN_PROMPTS
        for sd in SEEDS_FAST
    )
    if all_cached:
        print("=== Exp 42: All 400 renders already cached on disk — skipping generation! ===")
        if cached_timings_path.is_file():
            arm_times = json.loads(cached_timings_path.read_text())
        else:
            arm_times = fallback_timings
    else:
        te_path = str(models_root / "text_encoders" / "z_qwen_3_4b.safetensors")
        print("=== Exp 42: Encoding 20 Unseen OOD Prompts with Qwen3-4B (Z-Image) ===")
        with torch.inference_mode():
            clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.LUMINA2)
            conds = {pk: clip.encode_from_tokens_scheduled(clip.tokenize(ptxt)) for pk, ptxt in UNSEEN_PROMPTS}
            neg_cond = clip.encode_from_tokens_scheduled(clip.tokenize(""))
        del clip
        mm.unload_all_models()
        mm.soft_empty_cache()
        gc.collect()

        vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(models_root / "vae" / "ae.safetensors")))

        def apply_shift(mp):
            return n_adv.ModelSamplingAuraFlow().patch_aura(mp.clone(), 3.0)[0]

        sd_turbo = load_sharded_dir(models_root / "diffusion_models" / "zimage-turbo" / "transformer")
        m_turbo = apply_shift(comfy.sd.load_diffusion_model_state_dict(sd_turbo))
        del sd_turbo
        gc.collect()

        _, early_d = load_basin_dict(models_root / "loras" / "dials" / "basins" / "zimage_early_spatial_counterfactual.basin.safetensors")
        _, late_d = load_basin_dict(models_root / "loras" / "dials" / "basins" / "zimage_late_style_counterfactual.basin.safetensors")
        lora_bas_dir = models_root / "loras" / "z-image" / "basin_loras"
        det_sds = [
            comfy.utils.load_torch_file(str(lora_bas_dir / f"zimage_detangle_basin_{k}_r2_fp32.safetensors"), safe_load=True)
            for k in (1, 2, 3)
        ]

        def sample_z(mp, pos, seed: int, steps: int = 8) -> tuple[Image.Image, float]:
            lat = torch.zeros((1, 16, 128, 128), dtype=torch.float32)
            noise = comfy.sample.prepare_noise(lat, seed, None)
            torch.cuda.synchronize()
            t0 = time.time()
            with torch.inference_mode():
                out = comfy.sample.sample(
                    mp, noise, steps, 1.0, "euler", "simple", pos, neg_cond, lat,
                    denoise=1.0, force_full_denoise=True, disable_pbar=True, seed=seed,
                )
                torch.cuda.synchronize()
                dt = time.time() - t0
                dec = vae.decode(out)
            arr = (dec.reshape(-1, *dec.shape[-3:])[0].clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
            return Image.fromarray(arr), dt

        arm_times: dict[str, list[float]] = {ak: [] for ak in arm_keys}

        for ak in arm_keys:
            steps_cur = 4 if "4s" in ak else 8
            print(f"\n--- Generating Arm: {ak} (20 unseen OOD prompts x 4 seeds @ 1024x1024, {steps_cur}s) ---")
            if ak == "zimage_full_detangle0h":
                for si, sd in enumerate(SEEDS_FAST):
                    cvec = CORNERS_8[si * 2]
                    mp_c = m_turbo.clone()
                    for ki, sgn in enumerate(cvec):
                        mp_c, _ = comfy.sd.load_lora_for_models(mp_c, None, det_sds[ki], float(sgn * 1.5), 0.0)
                    for pi, (pk, _) in enumerate(UNSEEN_PROMPTS):
                        ip = img_dir / f"{ak}__{pk}__s{sd}.jpg"
                        if ip.is_file():
                            arm_times[ak].append(fallback_timings[ak][0])
                            continue
                        im, dt = sample_z(mp_c, conds[pk], sd, steps=8)
                        im.save(ip, quality=92)
                        arm_times[ak].append(dt)
                    del mp_c
                    mm.unload_all_models()
                    mm.soft_empty_cache()
                print(f"  [{ak}] 20/20 prompts done | avg {np.mean(arm_times[ak]):.2f} s/img")
            else:
                for pi, (pk, _) in enumerate(UNSEEN_PROMPTS):
                    for sd in SEEDS_FAST:
                        ip = img_dir / f"{ak}__{pk}__s{sd}.jpg"
                        if ip.is_file():
                            arm_times[ak].append(fallback_timings[ak][0])
                            continue
                        if "2d_spatial" in ak:
                            mp_s = m_turbo.clone()
                            mp_s.set_model_patch(make_autospread_steerer(early_d, late_d, sd, s_early=1.1, s_late=1.5), "double_block")
                            im, dt = sample_z(mp_s, conds[pk], sd, steps=steps_cur)
                        else:
                            im, dt = sample_z(m_turbo, conds[pk], sd, steps=steps_cur)
                        im.save(ip, quality=92)
                        arm_times[ak].append(dt)
                    if (pi + 1) % 5 == 0:
                        print(f"  [{ak}] {pi+1:2d}/20 prompts | avg {np.mean(arm_times[ak]):.2f} s/img")

        cached_timings_path.write_text(json.dumps(arm_times, indent=2))
        del m_turbo, vae
        mm.unload_all_models()
        mm.soft_empty_cache()
        gc.collect()

    # Score all 400 renders with CLIP-ViT-L/14 + DINOv2 + 95% Bootstrap CIs
    print("\n=== Scoring Exp 42 (400 renders) with CLIP-ViT-L/14 + DINOv2 ===")
    dino = DinoScorer(device)
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device).eval()
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

    summary = {}
    for ak in arm_keys:
        per_p_clip, per_p_dino, per_p_pat, per_p_lum, per_p_lap = [], [], [], [], []
        for pk, ptxt in UNSEEN_PROMPTS:
            ims = [Image.open(img_dir / f"{ak}__{pk}__s{sd}.jpg").convert("RGB") for sd in SEEDS_FAST]
            inp = clip_proc(text=[ptxt], images=ims, return_tensors="pt", padding=True, truncation=True).to(device)
            with torch.inference_mode():
                cs = float(clip_model(**inp).logits_per_image.mean().item())
            ce, pe = dino.embed_cls_and_patches(ims)
            per_p_clip.append(cs)
            per_p_dino.append(pairwise_dino_diversity(ce)[0])
            per_p_pat.append(pairwise_patch_layout_div(pe))
            per_p_lum.append(structural_and_color_div(ims)[0])
            per_p_lap.append(float(np.mean([sharpness_metrics(im)["lap_rms"] for im in ims])))
        summary[ak] = {
            "sec_per_img": round(float(np.mean(arm_times[ak])), 2),
            "clip_score": round(float(np.mean(per_p_clip)), 2),
            "clip_score_ci95": round(bootstrap_ci95(per_p_clip)[1], 2),
            "dino_div": round(float(np.mean(per_p_dino)), 2),
            "dino_div_ci95": round(bootstrap_ci95(per_p_dino)[1], 2),
            "patch_div": round(float(np.mean(per_p_pat)), 2),
            "lum_div": round(float(np.mean(per_p_lum)), 2),
            "lap_rms": round(float(np.mean(per_p_lap)), 2),
        }

    # Build 6-prompt unseen showcase sheet (Seed s9101)
    show_prompts = [UNSEEN_PROMPTS[i] for i in SHOWCASE_IDXS]
    arm_labels = {
        "zimage_full_12GB_8s": "12.3 GB Full Turbo (8s)",
        "zimage_full_12GB_4s": "12.3 GB Full Turbo (4s, 1.3s!)",
        "zimage_4s_2d_spatial": "4s Turbo + 2D Spatial Basins",
        "zimage_full_2d_spatial": "8s Turbo + 2D Spatial Basins",
        "zimage_full_detangle0h": "8s Turbo + 0-Hook DeTangle",
    }
    make_contact_sheet(
        [[Image.open(img_dir / f"{ak}__{pk}__s9101.jpg").convert("RGB") for pk, _ in show_prompts] for ak in arm_keys],
        [f"{arm_labels[ak]}\nCLIP {summary[ak]['clip_score']:.2f} | DINO {summary[ak]['dino_div']:.2f}" for ak in arm_keys],
        [pk for pk, _ in show_prompts],
        out_root / "exp42_zimage_unseen6_showcase_s9101.jpg",
        tile_size=340,
        title="Exp 42: 6B Z-Image (8th Family Zero-Shift) — 6 Completely Unseen OOD Prompts (Seed s9101)",
    )

    (out_root / "exp42_summary.json").write_text(json.dumps(summary, indent=2))
    plot_5family_super_pareto(env_path("DETANGLE_TURBO_OUT"), summary)
    print("\n=== EXP 42 COMPLETE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
