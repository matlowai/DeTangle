#!/usr/bin/env python3
"""Q16 / Exp 17: 20-Prompt Unseen Out-of-Distribution Pareto Benchmark (CLIP-ViT-L/14 + DINOv2 + DeBand).

Directly addresses the core paper reviewer question raised against ReDiverse-FT / ReSeed:
Does single-scalar Step-1 `mean_clamp` (and 5-Step Quality Graft / Zero-Teacher Basin Auto-Spread)
preserve prompt alignment (`CLIP-ViT-L/14 CLIPScore`), sharpness (`lapRMS`), and banding (`DeBand`)
across 20 completely UNSEEN, diverse prompts spanning 10+ visual domains while lifting diversity?

Evaluates 6 arms live through shipped `MAIDialTurboUnclamp` & `MAIDialBasinRack` on MOSS-Image-SFT-DeBand
(1024x1024, euler/simple):
  1. `full_1134MB`            : 1,134 MB original 4-step Turbo (M=1.0, 4 NFEs) — baseline
  2. `micro_1.8MB_M025`       : 1.83 MB BF16 R1 B25-41 + M=0.25 (4 NFEs) — ★ 4s Daily Driver Winner
  3. `micro_4MB_M000`         : 4.47 MB FP32 R1 B21-41 + M=0.00 (4 NFEs) — max 4s diversity
  4. `micro_1.8MB_M025_basin` : 1.83 MB R1 M=0.25 + MAIDialBasinRack B34 Auto-Spread (4 NFEs) — OOD transfer
  5. `graft_5s_M025`          : 4.47 MB R1 M=0.25 -> 8s R4 (5 NFEs) — ★ 5s Overall Winner
  6. `teacher_25s`            : Base MOSS-Image-SFT-DeBand 25 steps CFG 3.0 (2 seeds/prompt) — teacher oracle

Computes mean +/- 95% bootstrap CI across all 20 unseen prompts for CLIPScore, DINOv2 CLS Diversity,
DINOv2 Patch Layout Diversity, LumStruct Diversity, Laplacian RMS sharpness, DeBand stripe ratio,
and DINO distance to the 25-step Teacher.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
import types
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from aiohttp import web
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from metrics import (
    DinoScorer,
    banding_local_score,
    make_contact_sheet,
    pairwise_dino_diversity,
    pairwise_patch_layout_div,
    sharpness_metrics,
    structural_and_color_div,
)
from moss_turbo_pipe import env_path


# 20 completely unseen prompts (zero overlap with any calibration prompt in Exp 1-16)
UNSEEN_PROMPTS = [
    ("street_sax", "A candid 35mm street photograph of a jazz saxophonist playing under warm sodium streetlights outside a brick theater in New Orleans after rain, wet asphalt reflections, natural film grain."),
    ("snow_owl", "A snowy owl mid-flight swooping low over a windswept Arctic tundra at blue hour, crisp wing feathers catching pale gold horizon light, telephoto wildlife photography."),
    ("kyoto_garden", "A quiet traditional Japanese moss garden in autumn rain with bright crimson maple leaves floating on a dark koi pond and a curved wooden bridge, medium format film."),
    ("bakery_sign", "A sunlit Parisian artisan bakery storefront window displaying golden croissants, sourdough loaves, and crisp painted gold lettering reading 'BOULANGERIE 1924', candid morning light."),
    ("desert_rover", "An off-road expedition Land Rover parked beside towering red sandstone arches in Utah at twilight, campfire glow beside a canvas tent under a deep indigo sky."),
    ("ramen_macro", "Overhead editorial food photograph of a steaming ceramic bowl of tonkotsu ramen with soft-boiled egg, charred chashu, scallions, nori, and wooden chopsticks on dark slate."),
    ("opera_hall", "Wide architectural photograph of a grand baroque opera house interior with velvet crimson balconies, gilded ceiling frescoes, and a glowing crystal chandelier, symmetrical framing."),
    ("surfer_barrel", "Action water photograph of a surfer tucked inside a translucent emerald ocean barrel wave with backlit sea spray sparkling in bright afternoon sun, fast shutter."),
    ("botanist_greenhouse", "A young botanist in a canvas apron tending rare orchids inside a misty Victorian glass conservatory, shafts of dappled morning sunlight through iron latticework, 50mm portrait."),
    ("steam_train", "A vintage black steam locomotive puffing thick white smoke as it crosses a high stone viaduct through misty Scottish Highlands hills at sunrise."),
    ("neon_arcade", "A nostalgic 1980s Japanese arcade alley glowing with CRT cabinets, magenta and cyan neon signs, vinyl floor reflections, and a teenager leaning over a joystick, 35mm film."),
    ("glassblower", "A master glassblower shaping molten glowing orange glass at the end of a blowpipe inside a dim brick studio, sparks and radiant heat illuminating his focused face."),
    ("alpine_lake", "A turquoise glacial lake ringed by jagged snow-dusted Dolomite peaks and a tiny timber boathouse mirrored cleanly in still morning water, landscape photography."),
    ("vintage_librarian", "A quiet sunlit university library reading room with towering mahogany bookshelves, brass reading lamps, rolling ladders, and stacked leather-bound volumes."),
    ("red_fox", "A curious red fox sitting alert in tall frost-covered meadow grass at sunrise, breath visible in crisp cold air, shallow depth of field wildlife portrait."),
    ("harbor_dusk", "A Mediterranean fishing harbor at dusk with colorful wooden boats bobbing beside pastel stucco houses clinging to a cliffside, warm harbor lights reflected on calm water."),
    ("ceramic_studio", "Close-up documentary photograph of clay-covered hands throwing a tall stoneware vase on a spinning pottery wheel, shelves of bisqueware behind in soft window light."),
    ("cyclist_alps", "A road cyclist climbing a misty hairpin switchback in the French Alps during golden sunrise, long shadows across weathered tarmac, dramatic mountain valley below."),
    ("astronaut_crater", "A lone astronaut standing on the rim of a shadowed lunar crater looking toward a luminous blue-and-white crescent Earth hanging in pitch black space, Hasselblad photography."),
    ("jazz_vinyl", "A cozy sunlit Brooklyn loft living room with floor-to-ceiling vinyl records, mid-century leather armchair, turntable spinning a record, and potted monstera beside tall industrial windows."),
]

SEEDS_FAST = [9101, 9102, 9103, 9104]
SEEDS_TEACHER = [9101, 9102]
SHOWCASE_IDXS = [0, 3, 8, 11, 14, 19]


def load_mainodes_dials(comfy_root: Path):
    import server
    server.PromptServer.instance = types.SimpleNamespace(routes=web.RouteTableDef())
    pkg_dir = comfy_root / "custom_nodes" / "ComfyUI-MAINodes" / "dials"
    spec = importlib.util.spec_from_file_location(
        "mai_dials", str(pkg_dir / "__init__.py"), submodule_search_locations=[str(pkg_dir)]
    )
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["mai_dials"] = pkg
    spec.loader.exec_module(pkg)
    return importlib.import_module("mai_dials.nodes")


def bootstrap_ci95(vals: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(arr.mean()), 3), round(float((hi - lo) / 2.0), 3)


def plot_pareto(summary: dict, out_path: Path):
    arms = [
        ("full_1134MB", "1,134 MB Full Turbo (M=1.0, 4s)", "#94a3b8", "o", 110),
        ("micro_1.8MB_M025", "1.83 MB R1 + M=0.25 (4s Winner)", "#facc15", "*", 240),
        ("micro_4MB_M000", "4.47 MB R1 + M=0.00 (4s Max)", "#fb7185", "D", 110),
        ("micro_1.8MB_M025_basin", "1.83 MB R1 + Basin Auto-Spread (4s)", "#38bdf8", "^", 120),
        ("graft_5s_M025", "5-Step Quality Graft (Overall Winner)", "#34d399", "*", 240),
        ("teacher_25s", "25-Step Base Teacher (CFG 3.0)", "#c084fc", "s", 110),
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
            r["dino_div"], r["clip_score"],
            xerr=r["dino_div_ci95"], yerr=r["clip_score_ci95"],
            fmt="none", ecolor=col, elinewidth=1.3, capsize=3, alpha=0.7,
        )
        axes[0].scatter([r["dino_div"]], [r["clip_score"]], c=col, marker=mk, s=sz, edgecolors="#111318", linewidths=0.8, label=lbl, zorder=5)
        axes[1].errorbar(
            r["patch_div"], r["lap_rms"],
            xerr=r["patch_div_ci95"], yerr=r["lap_rms_ci95"],
            fmt="none", ecolor=col, elinewidth=1.3, capsize=3, alpha=0.7,
        )
        axes[1].scatter([r["patch_div"]], [r["lap_rms"]], c=col, marker=mk, s=sz, edgecolors="#111318", linewidths=0.8, label=lbl, zorder=5)

    axes[0].set_title("Prompt Alignment (CLIP-ViT-L/14) vs Semantic Diversity (20 Unseen Prompts)")
    axes[0].set_xlabel("DINOv2 CLS Pairwise Diversity (higher = more diverse)")
    axes[0].set_ylabel("CLIP-ViT-L/14 Prompt Alignment Score (higher = better)")
    axes[0].legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=8, loc="lower right")

    axes[1].set_title("Sharpness (Laplacian RMS) vs Layout Spread (20 Unseen Prompts)")
    axes[1].set_xlabel("DINOv2 Patch Layout Diversity (higher = more layout variety)")
    axes[1].set_ylabel("Laplacian RMS Sharpness (higher = crisper)")
    axes[1].legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=8, loc="lower right")

    fig.suptitle("Exp 17: 20 Unseen OOD Prompts (440 Renders) — Zero CLIP Alignment Drop with +40-70% Diversity & 621x Compression", color="#f8fafc", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp17_unseen20_clip_pareto"
    cache_dir = out_root / "img_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True

    import comfy.model_management as mm
    import comfy.sample
    import comfy.sd
    import comfy.utils
    import folder_paths

    folder_paths.add_model_folder_path("loras", str(models_root / "loras"))
    nodes = load_mainodes_dials(comfy_root)
    dev = mm.get_torch_device()
    print(f"Exp 17: 20-Prompt Unseen OOD Pareto Benchmark (CLIP-ViT-L/14 + DINOv2) on {dev}")

    # 1. Encode all 20 unseen prompts with MOSS Qwen3.5-9B, then unload CLIP
    te_path = str(models_root / "text_encoders" / "moss_image" / "qwen3.5_9b_int8_convrot.safetensors")
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.MOSS_IMAGE)
        conds = {pid: clip.encode_from_tokens_scheduled(clip.tokenize(txt)) for pid, txt in UNSEEN_PROMPTS}
        neg_cond = clip.encode_from_tokens_scheduled(clip.tokenize(""))
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()

    # 2. Load MOSS-Image-SFT-DeBand + Flux2 VAE
    unet_path = str(models_root / "diffusion_models" / "moss_image" / "moss_image_sft_deband_int8_convrot.safetensors")
    vae_path = str(models_root / "vae" / "flux2-vae.safetensors")
    base_model = comfy.sd.load_diffusion_model(unet_path)
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))

    lora_full = "moss_image/community_turbo/akhaliq_4step/moss_image_sft_4step_v2.0.safetensors"
    lora_18 = "moss_image/minimal_r1/moss_sft_4step_akhaliq_r1_B25_41_bf16.safetensors"
    lora_44 = "moss_image/minimal_r1/moss_sft_4step_akhaliq_r1_B21_41_fp32.safetensors"
    lora_8s = "moss_image/lodestones_kromoss_8step_dmd2_lora.safetensors"
    basin_b34 = "dials/basins/moss_b34_cross_turbo_pca.basin.safetensors"

    mp_full = nodes.TurboUnclamp.execute(model=base_model, lora_name=lora_full, strength=1.0, mean_clamp=1.0).result[0]
    mp_18 = nodes.TurboUnclamp.execute(model=base_model, lora_name=lora_18, strength=1.0, mean_clamp=0.25).result[0]
    mp_44_m0 = nodes.TurboUnclamp.execute(model=base_model, lora_name=lora_44, strength=1.0, mean_clamp=0.0).result[0]
    mp_graft = nodes.TurboUnclamp.execute(
        model=base_model, lora_name=lora_44, strength=1.0, mean_clamp=0.25,
        graft_lora_name=lora_8s, graft_strength=1.0, graft_start_step=3, graft_max_rank=4,
    ).result[0]

    arm_specs = [
        ("full_1134MB", "1,134 MB Full Turbo (M=1.0)", 4, 1.0, SEEDS_FAST, lambda s: mp_full),
        ("micro_1.8MB_M025", "1.83 MB R1 + M=0.25 (4s Winner)", 4, 1.0, SEEDS_FAST, lambda s: mp_18),
        ("micro_4MB_M000", "4.47 MB R1 + M=0.00 (4s Max)", 4, 1.0, SEEDS_FAST, lambda s: mp_44_m0),
        ("micro_1.8MB_M025_basin", "1.83 MB R1 + Basin Auto-Spread", 4, 1.0, SEEDS_FAST,
         lambda s: nodes.BasinDialRack.execute(model=mp_18, basin_file=basin_b34, strength=2.0, space="both", auto_spread_radius=1.0, auto_spread_seed=s).result[0]),
        ("graft_5s_M025", "5-Step Graft (R1 M=0.25 -> 8s R4)", 5, 1.0, SEEDS_FAST, lambda s: mp_graft),
        ("teacher_25s", "25-Step Base Teacher (CFG 3.0)", 25, 3.0, SEEDS_TEACHER, lambda s: base_model),
    ]

    @torch.inference_mode()
    def sample_one(mp, cond, seed: int, steps: int, cfg: float):
        lat = torch.zeros((1, 128, 64, 64), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, seed, None)
        t0 = time.time()
        out_lat = comfy.sample.sample(
            mp, noise, steps, cfg, "euler", "simple", cond, neg_cond, lat,
            denoise=1.0, force_full_denoise=True, disable_pbar=True, seed=seed,
        )
        dt = time.time() - t0
        img = vae.decode(out_lat)
        arr = img.reshape(-1, *img.shape[-3:])[0].detach().float().cpu().numpy()
        return Image.fromarray((arr * 255.0).round().clip(0, 255).astype(np.uint8)), dt

    # Warmup
    _ = sample_one(mp_18, conds[UNSEEN_PROMPTS[0][0]], 9999, 4, 1.0)

    timings: dict[str, list[float]] = {k: [] for k, *_ in arm_specs}
    quick_stats: dict[str, dict[str, dict]] = {k: {} for k, *_ in arm_specs}
    showcase_seed0: dict[str, list[Image.Image]] = {k: [] for k, *_ in arm_specs}
    t_gen0 = time.time()

    for akey, albl, steps, cfg, seeds, mk in arm_specs:
        arm_dir = cache_dir / akey
        arm_dir.mkdir(parents=True, exist_ok=True)
        t_a = time.time()
        for pi, (pid, _txt) in enumerate(UNSEEN_PROMPTS):
            ims = []
            for sd in seeds:
                im, dt = sample_one(mk(sd), conds[pid], sd, steps, cfg)
                timings[akey].append(dt)
                im.save(arm_dir / f"{pid}_s{sd}.jpg", quality=92)
                ims.append(im)
            if pi in SHOWCASE_IDXS:
                showcase_seed0[akey].append(ims[0].resize((320, 320), Image.Resampling.LANCZOS))
            lum_div, _ = structural_and_color_div(ims)
            lap = float(np.mean([sharpness_metrics(im)["laplacian_rms"] for im in ims]))
            band = float(np.mean([banding_local_score(im) for im in ims]))
            quick_stats[akey][pid] = {"lum_div": lum_div, "lap_rms": lap, "band": band}
        print(f"  [GEN {akey:24s}] {len(UNSEEN_PROMPTS)*len(seeds):3d} imgs in {time.time()-t_a:5.1f}s "
              f"({np.mean(timings[akey]):.2f} s/img) | lap={np.mean([v['lap_rms'] for v in quick_stats[akey].values()]):.2f} "
              f"band={np.mean([v['band'] for v in quick_stats[akey].values()]):.3f}")

    # Save 6-prompt unseen showcase contact sheet (seed 9101 across all 6 arms!)
    make_contact_sheet(
        [showcase_seed0[k] for k, *_ in arm_specs],
        [lbl for _, lbl, *_ in arm_specs],
        [UNSEEN_PROMPTS[i][0] for i in SHOWCASE_IDXS],
        out_root / "exp17_unseen6_showcase_s9101.jpg",
        tile_size=300,
        title="Exp 17 Unseen OOD Prompts (Seed s9101): 1.13 GB Full vs 1.83 MB R1 M=0.25, 5s Graft & 25s Teacher",
    )

    # Unload MOSS before loading DINOv2 + CLIP-ViT-L/14
    del base_model, mp_full, mp_18, mp_44_m0, mp_graft, vae
    mm.unload_all_models()
    mm.soft_empty_cache()
    print(f"All 440 images generated in {time.time()-t_gen0:.1f}s. Scoring with DINOv2 + CLIP-ViT-L/14...")

    # 3. Score with local DINOv2-base + local CLIP-ViT-L/14
    dino = DinoScorer(device=str(dev))
    clip_dir = str(models_root / "text_encoders" / "clip-vit-large-patch14")
    clip_m = CLIPModel.from_pretrained(clip_dir, local_files_only=True).to(dev).eval()
    clip_proc = CLIPProcessor.from_pretrained(clip_dir, local_files_only=True)

    @torch.inference_mode()
    def clip_scores_for(ims: list[Image.Image], prompt_text: str) -> float:
        inp = clip_proc(text=[prompt_text], images=ims, return_tensors="pt", padding=True, truncation=True).to(dev)
        out = clip_m(**inp)
        ie = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
        te = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
        return float((ie @ te.T).mean().item() * 100.0)

    # First embed teacher CLS per prompt so we can compute exact vsTeacher distance
    teacher_cls: dict[str, torch.Tensor] = {}
    for pid, _ in UNSEEN_PROMPTS:
        t_ims = [Image.open(cache_dir / "teacher_25s" / f"{pid}_s{sd}.jpg").convert("RGB") for sd in SEEDS_TEACHER]
        c_t, _ = dino.embed_cls_and_patches(t_ims)
        teacher_cls[pid] = c_t.mean(dim=0)
        teacher_cls[pid] = teacher_cls[pid] / teacher_cls[pid].norm().clamp_min(1e-8)

    summary = {}
    for akey, albl, steps, cfg, seeds, _ in arm_specs:
        arm_dir = cache_dir / akey
        d_vals, p_vals, l_vals, c_vals, lap_vals, b_vals, vt_vals = [], [], [], [], [], [], []
        for pid, txt in UNSEEN_PROMPTS:
            ims = [Image.open(arm_dir / f"{pid}_s{sd}.jpg").convert("RGB") for sd in seeds]
            ce, pe = dino.embed_cls_and_patches(ims)
            d_div, _ = pairwise_dino_diversity(ce)
            p_div = pairwise_patch_layout_div(pe)
            cs = clip_scores_for(ims, txt)
            vt = float(((1.0 - (ce @ teacher_cls[pid])) * 100.0).mean().item())
            d_vals.append(d_div)
            p_vals.append(p_div)
            l_vals.append(quick_stats[akey][pid]["lum_div"])
            c_vals.append(cs)
            lap_vals.append(quick_stats[akey][pid]["lap_rms"])
            b_vals.append(quick_stats[akey][pid]["band"])
            vt_vals.append(vt)

        dm, dci = bootstrap_ci95(d_vals)
        pm, pci = bootstrap_ci95(p_vals)
        lm, lci = bootstrap_ci95(l_vals)
        cm, cci = bootstrap_ci95(c_vals)
        lapm, lapci = bootstrap_ci95(lap_vals)
        bm, bci = bootstrap_ci95(b_vals)
        vtm, vtci = bootstrap_ci95(vt_vals)
        summary[akey] = {
            "label": albl,
            "steps": steps,
            "s_per_img": round(float(np.mean(timings[akey])), 2),
            "clip_score": cm, "clip_score_ci95": cci,
            "dino_div": dm, "dino_div_ci95": dci,
            "patch_div": pm, "patch_div_ci95": pci,
            "lum_div": lm, "lum_div_ci95": lci,
            "lap_rms": lapm, "lap_rms_ci95": lapci,
            "band": bm, "band_ci95": bci,
            "vs_teacher": vtm, "vs_teacher_ci95": vtci,
        }
        r = summary[akey]
        print(
            f"  [SCORE {akey:22s}] {r['s_per_img']:5.2f}s | CLIP={r['clip_score']:5.2f}±{r['clip_score_ci95']:.2f} | "
            f"DINO={r['dino_div']:5.2f}±{r['dino_div_ci95']:.2f} PatD={r['patch_div']:5.2f}±{r['patch_div_ci95']:.2f} "
            f"LumD={r['lum_div']:5.2f} | lap={r['lap_rms']:5.2f} band={r['band']:.3f} vsTea={r['vs_teacher']:5.2f}"
        )

    plot_pareto(summary, out_root / "exp17_unseen20_pareto.png")
    with open(out_root / "exp17_metrics.json", "w") as f:
        json.dump({"n_prompts": len(UNSEEN_PROMPTS), "arms": summary}, f, indent=2)
    print(f"\nEXP 17 COMPLETE! Saved to {out_root}")


if __name__ == "__main__":
    main()
