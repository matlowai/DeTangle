#!/usr/bin/env python3
"""Q37 / Exp 38: MiniMax-H3 Video — 12-Prompt Unseen OOD Pareto Benchmark (192 39-Frame Clips, CLIP + DINOv2 + Motion + tCos).

Tests 4 key MiniMax-H3 video recipes across 12 completely unseen dynamic video prompts x 4 seeds (192 clips @ 832x480 x 39f):
  1. `lx4s_full_1866MB`       : 1,866 MB Full LightX2V 4s (baseline)
  2. `pika_full_1956MB`       : 1,956 MB Full Pika H3 Flex 6s (flagship baseline)
  3. `pika_r4_M0_basin`       : ★ 21.4 MB Pika R4 M=0 (91x smaller) + Spatial Basin Auto-Spread (6s)
  4. `graft5s_lx8r4_basin`    : ★ 5s Quality Graft (3.91 MB R1 M=0 -> 21 MB LX8s R4) + Spatial Basin Auto-Spread (5s)

Computes 95% bootstrap CIs across all 12 unseen video prompts for CLIP-ViT-L/14, DINOv2 CLS Diversity,
PatchLayout Diversity, LumStruct Diversity, Laplacian RMS sharpness, motion_L1, and temporal coherence tCos!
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

import exp33_h3_temporal_derope as e33
from exp17_unseen20_clip_pareto import bootstrap_ci95, load_mainodes_dials
from metrics import (
    DinoScorer,
    pairwise_dino_diversity,
    pairwise_patch_layout_div,
    sharpness_metrics,
    structural_and_color_div,
)
from moss_turbo_pipe import env_path


UNSEEN_VID_PROMPTS = [
    ("prague_violinist", "A street violinist playing intensely on wet cobblestones in Prague at twilight as light rain falls under glowing streetlamps, warm amber reflections, handheld 35mm documentary shot."),
    ("forge_blacksmith", "A muscular blacksmith hammering a glowing white-hot iron bar on an anvil inside a smoky workshop, bright orange sparks bursting outward in slow motion, cinematic 35mm."),
    ("bangkok_wok", "A street food chef tossing fiery noodles in a seasoned carbon steel wok over roaring blue flames at a bustling Bangkok night market, steam and embers rising sharply."),
    ("surfer_wave", "A surfer carving fast along the face of a glowing translucent emerald ocean wave at sunrise, sparkling water spray fanning behind the board, telephoto action camera."),
    ("snowy_owl_flight", "A snowy owl banking sharply low over a windswept snow-covered Arctic tundra at blue hour, powerful wingbeats kicking up powdery snow crystals, 35mm wildlife cinema."),
    ("steam_viaduct", "A vintage black steam locomotive thundering across a towering stone viaduct in the misty Scottish Highlands, billowing white steam trailing back into golden dawn hills."),
    ("kyoto_rain_koi", "Gentle autumn rain rippling across a dark Kyoto temple koi pond covered with drifting crimson maple leaves beside a curved wooden bridge, serene medium-format cinema."),
    ("desert_rally", "An off-road rally car drifting hard around a red sandstone canyon bend in Utah at golden hour, towering rooster tail of orange dust backlit by low sun."),
    ("glassblower_spin", "A master glassblower rotating a molten orange glass vessel on a blowpipe inside a dim brick workshop, radiant orange glow reflecting off his face and goggles."),
    ("ballet_pirouette", "A classical ballerina executing a fast spinning pirouette across a sunlit wooden rehearsal studio floor as tulle skirt pleats flare sharply and dust motes swirl."),
    ("alpine_cyclist", "A road cyclist sprinting out of the saddle up a misty alpine hairpin switchback at sunrise, crisp breath in cold mountain air, tracking camera from alongside."),
    ("harbor_seagulls", "Wooden Mediterranean fishing boats gently rocking beside pastel harbor walls at dusk while white seagulls swoop low over shimmering warm reflections on calm water."),
]
SEEDS = [9601, 9602, 9603, 9604]
SHOW_IDXS = [0, 1, 3, 5, 7, 9]


def plot_vid_pareto(summary: dict, out_path: Path):
    arms = [
        ("lx4s_full_1866MB", "1,866 MB Full LX4s (4s)", "#94a3b8", "o", 120),
        ("pika_full_1956MB", "1,956 MB Full Pika Flex (6s)", "#c084fc", "s", 120),
        ("pika_r4_M0_basin", "21.4 MB Pika R4 M=0 + Spatial Basin (6s)", "#38bdf8", "*", 250),
        ("graft5s_lx8r4_basin", "5s Graft -> 21MB LX8s R4 + Spatial Basin (5s)", "#34d399", "*", 260),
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

    for ak, lbl, col, mk, sz in arms:
        r = summary[ak]
        axes[0].errorbar(r["dino_div"], r["clip_score"], xerr=r["dino_div_ci95"], yerr=r["clip_score_ci95"], fmt="none", ecolor=col, elinewidth=1.3, capsize=3, alpha=0.75)
        axes[0].scatter([r["dino_div"]], [r["clip_score"]], c=col, marker=mk, s=sz, edgecolors="#111318", linewidths=0.8, label=lbl, zorder=5)
        axes[1].errorbar(r["motion_L1"], r["tCos"], xerr=r["motion_L1_ci95"], yerr=r["tCos_ci95"], fmt="none", ecolor=col, elinewidth=1.3, capsize=3, alpha=0.75)
        axes[1].scatter([r["motion_L1"]], [r["tCos"]], c=col, marker=mk, s=sz, edgecolors="#111318", linewidths=0.8, label=lbl, zorder=5)

    axes[0].set_title("H3 Video (12 Unseen OOD Prompts) · CLIP-L/14 vs DINOv2 Diversity")
    axes[0].set_xlabel("DINOv2 Pairwise Diversity (higher = more diverse)")
    axes[0].set_ylabel("CLIP-ViT-L/14 Alignment Score")
    axes[0].legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=8, loc="lower right")

    axes[1].set_title("H3 Video · Temporal Coherence (tCos) vs Motion Energy")
    axes[1].set_xlabel("Mean Frame-to-Frame Motion L1 (higher = richer dynamics)")
    axes[1].set_ylabel("Temporal Coherence tCos (higher = smoother)")
    axes[1].legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=8, loc="lower left")

    fig.suptitle("Exp 38: MiniMax-H3 39-Frame Video — 12 Completely Unseen OOD Prompts (192 Clips, 95% Bootstrap CI)", color="#f8fafc", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp38_h3_video_ood12_pareto"
    mid_dir = out_root / "midframes"
    mid_dir.mkdir(parents=True, exist_ok=True)
    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True

    import comfy.model_management as mm
    import comfy.sample
    import comfy.sd
    import comfy.utils
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo, MiniMaxH3SigmaShift, _empty_av_latent
    import folder_paths

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    nodes = load_mainodes_dials(comfy_root)
    dev = torch.device("cuda:0")

    print("=== Exp 38: Encoding 12 unseen video prompts with Qwen3-VL-32B ===")
    te_path = str(models_root / "text_encoders/minimax_h3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
    with torch.no_grad():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.MINIMAX)
        conds = {}
        for pk, pt in UNSEEN_VID_PROMPTS:
            c, _ = MiniMaxH3ImageToVideo.execute(clip=clip, vae=None, prompt=pt, width=832, height=480, length=39).result
            conds[pk] = c
        neg_c, _ = MiniMaxH3ImageToVideo.execute(clip=clip, vae=None, prompt="", width=832, height=480, length=39).result
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    base_raw = comfy.sd.load_diffusion_model(str(models_root / "diffusion_models/minimax_h3/minimax_h3_fl2va_pruned_int8_convrot.safetensors"))
    base_s = MiniMaxH3SigmaShift.execute(model=base_raw, shift_video=12.0, shift_audio=3.0).result[0]
    vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(models_root / "vae/minimax_h3/minimax_h3_video_vae_fp16.safetensors")))

    lora_lx4s = "minimax_h3-lightx2v/minimax_h3_fl2v_lightx2v_turbo_4step_v0.1_comfy.safetensors"
    lora_lx8s = "minimax_h3-lightx2v/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
    lora_pika = "pika_h3_flex_fl2va_v1_bf16.safetensors"
    lora_pika_r4 = "minimax_h3-lightx2v/minimal_r1/pika_h3_flex_fl2va_r4_B20_49_bf16.safetensors"
    basin_rel = "dials/basins/h3_b36_40_44_cross_turbo_pca.basin.safetensors"

    sd_lx4 = comfy.utils.load_torch_file(str(models_root / "loras" / lora_lx4s), safe_load=True)
    m_lx4_full, _ = comfy.sd.load_lora_for_models(base_s, None, sd_lx4, 1.0, 0.0)
    del sd_lx4

    sd_pk = comfy.utils.load_torch_file(str(models_root / "loras" / lora_pika), safe_load=True)
    m_pika_full, _ = comfy.sd.load_lora_for_models(base_s, None, sd_pk, 1.0, 0.0)
    del sd_pk

    m_pika_r4_m0 = nodes.TurboUnclamp.execute(
        model=base_s, lora_name=lora_pika_r4, strength=1.0, mean_clamp=0.0, gate_steps=2, max_rank=4, min_block=20,
    ).result[0]
    m_graft5s = nodes.TurboUnclamp.execute(
        model=base_s, lora_name=lora_lx4s, strength=1.0, mean_clamp=0.0, gate_steps=2, max_rank=1, min_block=28,
        graft_lora_name=lora_lx8s, graft_strength=1.0, graft_start_step=3, graft_max_rank=4, graft_min_block=20,
    ).result[0]

    @torch.no_grad()
    def sample_vid(mp, cond, seed: int, steps: int):
        lat_d, _ = _empty_av_latent(832, 480, 39)
        lat = lat_d["samples"]
        noise = comfy.sample.prepare_noise(lat, seed, None)
        torch.cuda.synchronize()
        t0 = time.time()
        out_lat = comfy.sample.sample(
            mp, noise, steps, 1.0, "euler", "simple", cond, neg_c, lat,
            denoise=1.0, force_full_denoise=True, disable_pbar=True, seed=seed,
        )
        torch.cuda.synchronize()
        dt = time.time() - t0
        vid_lat = out_lat.unbind()[0] if hasattr(out_lat, "unbind") else (out_lat[0] if isinstance(out_lat, (list, tuple)) else out_lat)
        dec = vvae.decode(vid_lat)
        frames = (dec.reshape(-1, *dec.shape[-3:]).detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        diffs = [float(np.abs(frames[i + 1].astype(np.float32) - frames[i].astype(np.float32)).mean()) for i in range(len(frames) - 1)]
        return frames, float(np.mean(diffs)), dt

    _ = sample_vid(m_graft5s, conds[UNSEEN_VID_PROMPTS[0][0]], 9999, 5)

    arm_specs = [
        ("lx4s_full_1866MB", "1,866 MB Full LX4s (4s)", 4, lambda s: m_lx4_full),
        ("pika_full_1956MB", "1,956 MB Full Pika Flex (6s)", 6, lambda s: m_pika_full),
        ("pika_r4_M0_basin", "21.4 MB Pika R4 M=0 + Spatial Basin (6s)", 6,
         lambda s: nodes.BasinDialRack.execute(model=m_pika_r4_m0, basin_file=basin_rel, strength=2.5, space="spatial", auto_spread_radius=1.0, auto_spread_seed=s, gate_steps=2).result[0]),
        ("graft5s_lx8r4_basin", "5s Graft -> 21MB LX8s R4 + Spatial Basin (5s)", 5,
         lambda s: nodes.BasinDialRack.execute(model=m_graft5s, basin_file=basin_rel, strength=2.5, space="spatial", auto_spread_radius=1.0, auto_spread_seed=s, gate_steps=2).result[0]),
    ]

    times = {k: [] for k, *_ in arm_specs}
    mots_p = {k: {pk: [] for pk, _ in UNSEEN_VID_PROMPTS} for k, *_ in arm_specs}
    saved_mids = {k: {pk: [] for pk, _ in UNSEEN_VID_PROMPTS} for k, *_ in arm_specs}
    saved_seqs = {k: {pk: [] for pk, _ in UNSEEN_VID_PROMPTS} for k, *_ in arm_specs}
    t_gen0 = time.time()

    for ak, albl, stp, mk in arm_specs:
        print(f"\n--- Generating H3 OOD Arm: {ak} (12 prompts x 4 seeds = 48 clips) ---")
        for pi, (pk, _) in enumerate(UNSEEN_VID_PROMPTS):
            for sd in SEEDS:
                frames, mot, dt = sample_vid(mk(sd), conds[pk], sd, stp)
                mots_p[ak][pk].append(mot)
                times[ak].append(dt)
                mid_p = mid_dir / f"{ak}__{pk}__s{sd}_mid.jpg"
                Image.fromarray(frames[19]).save(mid_p, quality=92)
                saved_mids[ak][pk].append(mid_p)
                saved_seqs[ak][pk].append([Image.fromarray(frames[i]) for i in (0, 12, 24, 38)])
            if (pi + 1) % 4 == 0:
                print(f"  [{ak}] {pi+1:2d}/12 prompts | avg {np.mean(times[ak]):.2f} s/clip | mot {np.mean(mots_p[ak][pk]):.2f}")

    del base_raw, base_s, m_lx4_full, m_pika_full, m_pika_r4_m0, m_graft5s, vvae
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    print(f"\nAll 192 H3 OOD video clips generated in {time.time()-t_gen0:.1f}s. Scoring with DINOv2 + CLIP-ViT-L/14...")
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
    for ak, albl, *_ in arm_specs:
        dinos, pats, lums, laps, clips, mots, tcs = [], [], [], [], [], [], []
        for pk, pt in UNSEEN_VID_PROMPTS:
            ims = [Image.open(p).convert("RGB") for p in saved_mids[ak][pk]]
            emb, pat = dino.embed_cls_and_patches(ims)
            dinos.append(pairwise_dino_diversity(emb)[0])
            pats.append(pairwise_patch_layout_div(pat))
            lum, _ = structural_and_color_div(ims)
            lums.append(lum)
            laps.append(float(np.mean([sharpness_metrics(im)["laplacian_rms"] for im in ims])))
            clips.append(clip_scores_for(ims, pt))
            mots.append(float(np.mean(mots_p[ak][pk])))
            p_tcs = []
            for seq4 in saved_seqs[ak][pk]:
                es = dino.embed(seq4).detach().float().cpu()
                p_tcs.append(float(np.mean([float((es[i] * es[i + 1]).sum().item()) for i in range(3)])))
            tcs.append(float(np.mean(p_tcs)))

        dd, dd_ci = bootstrap_ci95(dinos)
        pd, pd_ci = bootstrap_ci95(pats)
        ld, ld_ci = bootstrap_ci95(lums)
        lp, lp_ci = bootstrap_ci95(laps)
        cs, cs_ci = bootstrap_ci95(clips)
        mt, mt_ci = bootstrap_ci95(mots)
        tc, tc_ci = bootstrap_ci95(tcs)
        summary[ak] = {
            "label": albl,
            "sec_per_clip": round(float(np.mean(times[ak])), 2),
            "clip_score": cs, "clip_score_ci95": cs_ci,
            "dino_div": dd, "dino_div_ci95": dd_ci,
            "patch_div": pd, "patch_div_ci95": pd_ci,
            "lum_div": ld, "lum_div_ci95": ld_ci,
            "lap_rms": lp, "lap_rms_ci95": lp_ci,
            "motion_L1": mt, "motion_L1_ci95": mt_ci,
            "tCos": tc, "tCos_ci95": tc_ci,
        }

    (out_root / "exp38_summary.json").write_text(json.dumps(summary, indent=2))
    plot_vid_pareto(summary, out_root / "exp38_h3_video_ood12_pareto.png")

    show_pks = [UNSEEN_VID_PROMPTS[i][0] for i in SHOW_IDXS]
    rows_ims = [[Image.open(saved_mids[ak][pk][0]).convert("RGB") for pk in show_pks] for ak, *_ in arm_specs]
    row_lbls = [f"{summary[ak]['label']}\n({summary[ak]['sec_per_clip']:.1f}s | CLIP {summary[ak]['clip_score']:.2f} | DINO {summary[ak]['dino_div']:.1f} | tCos {summary[ak]['tCos']:.3f})" for ak, *_ in arm_specs]
    e33.save_burst_sheet(
        list(zip(row_lbls, rows_ims)), show_pks,
        out_root / "exp38_h3_video_ood6_showcase_s9601.jpg",
        "Exp 38: MiniMax-H3 39f Video — 6 Completely Unseen OOD Prompts (Seed s9601)",
    )

    print("\n================ EXP 38: H3 VIDEO 12-PROMPT UNSEEN OOD PARETO ================")
    for ak, *_ in arm_specs:
        r = summary[ak]
        print(f"{ak:20s} | {r['sec_per_clip']:5.2f}s | CLIP {r['clip_score']:5.2f}±{r['clip_score_ci95']:4.2f} | DINO {r['dino_div']:5.2f}±{r['dino_div_ci95']:4.2f} | PatD {r['patch_div']:5.2f} | lap {r['lap_rms']:5.2f} | mot {r['motion_L1']:5.2f} | tCos {r['tCos']:.3f}")


if __name__ == "__main__":
    main()
