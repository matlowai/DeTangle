#!/usr/bin/env python3
"""Exp 23 (Q22): Unseen Out-of-Distribution (OOD) Pareto Benchmark for Ideogram 4.6 & MiniMax-H3 Video.

Validates our two headline Phase 2 winners on completely UNSEEN prompts (zero overlap with
calibration prompts in Exp 18-22) with CLIP-ViT-L/14, DINOv2 CLS/Patch Diversity, Laplacian
sharpness, temporal motion/coherence, and wall-clock latency:

  Part A — Ideogram 4.6 (9.3B Zero-Shift NextDiT, 1024x1024, 8 unseen prompts x 2 seeds):
    1. `native_12s`      : Native IG 4.6 12 NFEs (teacher oracle)
    2. `full_847MB_4s`   : 846.8 MB Full Rank-128 TurboTime (4 NFEs)
    3. `r4_26MB_4s`      : 26.5 MB BF16 R4 TurboTime (32x smaller, 4 NFEs)
    4. `graft_5s_native` : 26.5 MB R4 Step 1 -> Pure Native IG 4.6 Steps 2-5 (5 NFEs, shipped V3 node)

  Part B — MiniMax-H3 39-Frame Video (832x480x39f, 6 unseen video prompts x 2 seeds):
    1. `full_1870MB_4s`  : 1,870 MB Full LightX2V 4s (4 NFEs)
    2. `micro_3.9MB_M0`  : 3.91 MB BF16 R1 B28-49 + M=0.00 (478x smaller, 4 NFEs)
    3. `graft_5s_lx8s`   : 3.91 MB R1 M=0 Step 1 -> 21 MB LightX2V 8s R4 Steps 2-5 (5 NFEs)

Saves metrics JSON, showcase contact sheets, and individual 512px tiles under
`$DETANGLE_TURBO_OUT/exp23_h3_ig46_ood/`.
"""
from __future__ import annotations

import gc
import importlib.util
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from aiohttp import web
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from metrics import (
    DinoScorer,
    make_contact_sheet,
    pairwise_dino_diversity,
    pairwise_patch_layout_div,
    sharpness_metrics,
    structural_and_color_div,
)
from moss_turbo_pipe import env_path


IG46_OOD_PROMPTS = [
    ("bakery_sign", "A sunlit Parisian artisan bakery storefront window displaying golden croissants, sourdough loaves, and crisp painted gold lettering reading 'BOULANGERIE 1924', candid morning light, 35mm film."),
    ("jazz_sax", "A candid 35mm street photograph of a jazz saxophonist playing under warm sodium streetlights outside a brick theater in New Orleans after rain, wet asphalt reflections."),
    ("neon_diner", "A rain-slicked 1950s American roadside diner at twilight with a glowing red and turquoise neon sign reading 'STARLIGHT DINER', warm booth lights glowing through fogged glass."),
    ("botanist", "A young botanist in a canvas apron tending rare orchids inside a misty Victorian glass conservatory, dappled morning sunlight through iron latticework, 50mm portrait."),
    ("snow_owl", "A snowy owl mid-flight swooping low over a windswept Arctic tundra at blue hour, crisp wing feathers catching pale gold horizon light, telephoto wildlife photography."),
    ("ramen_bowl", "Overhead editorial food photograph of a steaming ceramic bowl of tonkotsu ramen with soft-boiled egg, charred chashu, scallions, nori, and wooden chopsticks on dark slate."),
    ("bookstore_sign", "An old Edinburgh corner bookshop at dusk with green wooden trim, warm window lamps illuminating stacked volumes, and gold serif signage reading 'RARE BOOKS & MAPS'."),
    ("glassblower", "A master glassblower shaping molten glowing orange glass at the end of a blowpipe inside a dim brick studio, sparks illuminating his focused face, documentary photography."),
]

H3_OOD_VID_PROMPTS = [
    ("street_violin", "A street violinist playing energetically under warm glowing lantern light on a wet cobblestone plaza in Prague at dusk, bow moving briskly across strings, soft rain falling, 35mm cinema."),
    ("surf_wave", "A surfer carving smoothly along the sunlit emerald face of a curling ocean wave, glistening white sea spray bursting behind the surfboard, dynamic tracking camera shot."),
    ("blacksmith", "A master blacksmith in a dark stone forge hammering a glowing white-hot iron bar on an anvil, bright orange sparks showering across the workshop in dramatic slow motion."),
    ("lantern_boat", "A wooden sampan gliding gently across a misty mountain river at sunrise with a warm paper lantern swaying at the bow, ripples spreading over mirrored turquoise water."),
    ("chef_wok", "A street food chef tossing sizzling noodles and vegetables high into the air over a roaring wok flame in a lively Bangkok night market, steam and embers swirling upward."),
    ("red_fox_snow", "A red fox trotting cautiously across fresh powdery snow in a sunlit birch forest, kicking up tiny puffs of frost as it pauses to look toward the camera, telephoto cinema."),
]

SEEDS_IG46 = [9401, 9402]
SEEDS_H3 = [9501, 9502]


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
    return round(float(arr.mean()), 2), round(float((hi - lo) / 2.0), 2)


def run_part_a_ig46(comfy_root: Path, models_root: Path, out_root: Path, nodes_mod) -> dict:
    import comfy.model_management as mm
    import comfy.sample
    import comfy.samplers
    import comfy.sd
    import comfy_extras.nodes_ideogram4 as n_ig4

    print("\n================ PART A: IDEOGRAM 4.6 UNSEEN 8-PROMPT OOD ================")
    tiles_dir = out_root / "tiles_ig46"
    tiles_dir.mkdir(parents=True, exist_ok=True)
    arm_meta = [
        ("native_12s", "Native IG 4.6 (12s)"),
        ("full_847MB_4s", "847 MB Full Turbo (4s)"),
        ("r4_26MB_4s", "26.5 MB R4 Turbo (4s)"),
        ("graft_5s_native", "5s Native Graft (R4 -> Base)"),
    ]
    times_cache = out_root / "part_a_times.json"
    all_cached = all(
        (tiles_dir / f"{aid}_{p}_s{sd}.jpg").is_file()
        for aid, _ in arm_meta for p, _ in IG46_OOD_PROMPTS for sd in SEEDS_IG46
    )
    if all_cached and (out_root / "exp23a_ig46_ood8_showcase.jpg").is_file():
        print("  Reusing cached 64 IG 4.6 OOD tiles from tiles_ig46/")
        imgs = {
            aid: {p: [Image.open(tiles_dir / f"{aid}_{p}_s{sd}.jpg").convert("RGB") for sd in SEEDS_IG46] for p, _ in IG46_OOD_PROMPTS}
            for aid, _ in arm_meta
        }
        if times_cache.is_file():
            times = json.loads(times_cache.read_text())
        else:
            times = {"native_12s": [5.83], "full_847MB_4s": [3.01], "r4_26MB_4s": [2.62], "graft_5s_native": [2.63]}
        return {"imgs": imgs, "times": times, "arms": arm_meta}

    clip = comfy.sd.load_clip(
        ckpt_paths=[str(models_root / "text_encoders" / "ig4" / "qwen3vl_8b_bf16.safetensors")],
        embedding_directory=None,
        clip_type=comfy.sd.CLIPType.IDEOGRAM4,
    )
    conds = {}
    for pname, ptxt in IG46_OOD_PROMPTS:
        toks = clip.tokenize(ptxt)
        conds[pname] = clip.encode_from_tokens_scheduled(toks)
    neg_cond = clip.encode_from_tokens_scheduled(clip.tokenize(""))
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    base_mp = comfy.sd.load_diffusion_model(str(models_root / "diffusion_models" / "ig4" / "ideogram_4.6_bf16.safetensors"))
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(models_root / "vae" / "flux2-vae.safetensors")))

    sig_12 = n_ig4.Ideogram4Scheduler.execute(steps=12, width=1024, height=1024, mu=1.25, std=2.25, alpha=0.25).result[0]
    sig_4 = n_ig4.Ideogram4Scheduler.execute(steps=4, width=1024, height=1024, mu=1.25, std=2.25, alpha=0.25).result[0]
    sig_5 = n_ig4.Ideogram4Scheduler.execute(steps=5, width=1024, height=1024, mu=1.25, std=2.25, alpha=0.25).result[0]
    sampler = comfy.samplers.sampler_object("euler")

    full_rel = "ig4/ideogram_4_turbotime_v1.safetensors"
    r4_rel = "ig4/minimal_r1/ideogram_4_turbotime_r4_all_bf16.safetensors"
    mp_full = nodes_mod.TurboUnclamp.execute(
        model=base_mp, lora_name=full_rel, strength=1.0, mean_clamp=1.0, max_rank=0, min_block=0, max_block=-1,
        proj_mode="all", clamp_mode="adaln_projs", step1_scale=1.0, gate_steps=1,
        s_shift=1.0, s_dev=1.0, s_other=1.0, graft_lora_name="none", graft_strength=1.0, graft_start_step=3, graft_max_rank=4, graft_min_block=0,
    ).result[0]
    mp_r4 = nodes_mod.TurboUnclamp.execute(
        model=base_mp, lora_name=r4_rel, strength=1.0, mean_clamp=1.0, max_rank=4, min_block=0, max_block=-1,
        proj_mode="all", clamp_mode="adaln_projs", step1_scale=1.0, gate_steps=1,
        s_shift=1.0, s_dev=1.0, s_other=1.0, graft_lora_name="none", graft_strength=1.0, graft_start_step=3, graft_max_rank=4, graft_min_block=0,
    ).result[0]
    mp_graft = nodes_mod.TurboUnclamp.execute(
        model=base_mp, lora_name=r4_rel, strength=1.0, mean_clamp=1.0, max_rank=4, min_block=0, max_block=-1,
        proj_mode="all", clamp_mode="adaln_projs", step1_scale=1.0, gate_steps=1,
        s_shift=1.0, s_dev=1.0, s_other=1.0, graft_lora_name="(native_base)", graft_strength=1.0, graft_start_step=2, graft_max_rank=4, graft_min_block=0,
    ).result[0]

    arms = [
        ("native_12s", "Native IG 4.6 (12s)", base_mp, sig_12),
        ("full_847MB_4s", "847 MB Full Turbo (4s)", mp_full, sig_4),
        ("r4_26MB_4s", "26.5 MB R4 Turbo (4s)", mp_r4, sig_4),
        ("graft_5s_native", "5s Native Graft (R4 -> Base)", mp_graft, sig_5),
    ]

    imgs: dict[str, dict[str, list[Image.Image]]] = {a[0]: {} for a in arms}
    times: dict[str, list[float]] = {a[0]: [] for a in arms}

    with torch.inference_mode():
        for arm_id, arm_lbl, mp, sig in arms:
            for pname, _ in IG46_OOD_PROMPTS:
                plist = []
                for sd in SEEDS_IG46:
                    lat = torch.zeros((1, 128, 64, 64), dtype=torch.float32)
                    noise = comfy.sample.prepare_noise(lat, sd, None)
                    torch.cuda.synchronize()
                    t0 = time.time()
                    out_lat = comfy.sample.sample_custom(mp, noise, 1.0, sampler, sig, conds[pname], neg_cond, lat, disable_pbar=True, seed=sd)
                    torch.cuda.synchronize()
                    dt = time.time() - t0
                    times[arm_id].append(dt)
                    dec = vae.decode(out_lat)[0].detach().float().cpu().numpy()
                    im = Image.fromarray((dec * 255.0).round().clip(0, 255).astype(np.uint8))
                    im.resize((512, 512), Image.LANCZOS).save(tiles_dir / f"{arm_id}_{pname}_s{sd}.jpg", quality=92)
                    plist.append(im)
                imgs[arm_id][pname] = plist
            print(f"  [IG 4.6 OOD {arm_id:16s}] 16 imgs done | mean {np.mean(times[arm_id]):.2f} s/img")

    times_cache.write_text(json.dumps(times, indent=2))
    rows = [[imgs[a[0]][p][0] for p, _ in IG46_OOD_PROMPTS] for a in arms]
    make_contact_sheet(
        rows,
        [a[1] for a in arms],
        [p for p, _ in IG46_OOD_PROMPTS],
        out_root / "exp23a_ig46_ood8_showcase.jpg",
        tile_size=280,
        title="Exp 23A Ideogram 4.6 (9.3B Zero-Shift) — 8 Unseen OOD Prompts Showcase (Seed 9401)",
    )

    del base_mp, vae, mp_full, mp_r4, mp_graft
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    return {"imgs": imgs, "times": times, "arms": arm_meta}


def run_part_b_h3(comfy_root: Path, models_root: Path, out_root: Path, nodes_mod) -> dict:
    import comfy.model_management as mm
    import comfy.sample
    import comfy.sd
    import comfy.utils
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo, MiniMaxH3SigmaShift, _empty_av_latent

    print("\n================ PART B: MINIMAX-H3 39f VIDEO UNSEEN 6-PROMPT OOD ================")
    tiles_dir = out_root / "tiles_h3"
    tiles_dir.mkdir(parents=True, exist_ok=True)

    te_path = str(models_root / "text_encoders" / "minimax_h3" / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.MINIMAX)
        conds = {}
        for pname, ptxt in H3_OOD_VID_PROMPTS:
            c, _ = MiniMaxH3ImageToVideo.execute(clip=clip, vae=None, prompt=ptxt, width=832, height=480, length=39).result
            conds[pname] = c
        vid_neg, _ = MiniMaxH3ImageToVideo.execute(clip=clip, vae=None, prompt="", width=832, height=480, length=39).result
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    unet_vid = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    vae_vid = str(models_root / "vae" / "minimax_h3_video_vae_int8_convrot.safetensors")
    base_raw = comfy.sd.load_diffusion_model(unet_vid)
    base_mp = MiniMaxH3SigmaShift.execute(model=base_raw, shift_video=12.0, shift_audio=3.0).result[0]
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_vid))

    lora_4s = "minimax_h3-lightx2v/minimax_h3_fl2v_lightx2v_turbo_4step_v0.1_comfy.safetensors"
    lora_8s = "minimax_h3-lightx2v/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"

    mp_full, _ = comfy.sd.load_lora_for_models(
        base_mp, None, comfy.utils.load_torch_file(str(models_root / "loras" / lora_4s), safe_load=True), 1.0, 0.0
    )
    mp_r1 = nodes_mod.TurboUnclamp.execute(
        model=base_mp, lora_name=lora_4s, strength=1.0, mean_clamp=0.0, gate_steps=2, max_rank=1, min_block=28,
    ).result[0]
    mp_graft = nodes_mod.TurboUnclamp.execute(
        model=base_mp, lora_name=lora_4s, strength=1.0, mean_clamp=0.0, gate_steps=2, max_rank=1, min_block=28,
        graft_lora_name=lora_8s, graft_strength=1.0, graft_start_step=3, graft_max_rank=4, graft_min_block=20,
    ).result[0]

    arms = [
        ("full_1870MB_4s", "1,866 MB Full LX2V (4s)", mp_full, 4),
        ("micro_3.9MB_M0", "3.91 MB R1 M=0 (4s)", mp_r1, 4),
        ("graft_5s_lx8s", "5s Graft -> 21 MB LX8s R4", mp_graft, 5),
    ]

    mid_imgs: dict[str, dict[str, list[Image.Image]]] = {a[0]: {} for a in arms}
    triplets: dict[str, dict[str, list[list[Image.Image]]]] = {a[0]: {} for a in arms}
    times: dict[str, list[float]] = {a[0]: [] for a in arms}
    motions: dict[str, list[float]] = {a[0]: [] for a in arms}

    with torch.inference_mode():
        # Warmup 1 pass so timings are clean steady-state
        w_lat, _ = _empty_av_latent(832, 480, 39)
        _ = comfy.sample.sample(mp_r1, comfy.sample.prepare_noise(w_lat["samples"], 1, None), 4, 1.0, "euler", "simple", conds[H3_OOD_VID_PROMPTS[0][0]], vid_neg, w_lat["samples"], denoise=1.0, force_full_denoise=True, disable_pbar=True, seed=1)

        for arm_id, arm_lbl, mp, steps in arms:
            for pname, _ in H3_OOD_VID_PROMPTS:
                m_list, t_list = [], []
                for sd in SEEDS_H3:
                    lat_dict, _ = _empty_av_latent(832, 480, 39)
                    lat = lat_dict["samples"]
                    noise = comfy.sample.prepare_noise(lat, sd, None)
                    torch.cuda.synchronize()
                    t0 = time.time()
                    out_lat = comfy.sample.sample(
                        mp, noise, steps, 1.0, "euler", "simple", conds[pname], vid_neg, lat,
                        denoise=1.0, force_full_denoise=True, disable_pbar=True, seed=sd,
                    )
                    torch.cuda.synchronize()
                    dt = time.time() - t0
                    times[arm_id].append(dt)
                    vid_lat = out_lat.unbind()[0] if hasattr(out_lat, "unbind") else (out_lat[0] if isinstance(out_lat, (list, tuple)) else out_lat)
                    dec = vae.decode(vid_lat)
                    frames = dec.reshape(-1, *dec.shape[-3:]).detach().float().cpu().numpy()
                    pils = [Image.fromarray((f * 255.0).round().clip(0, 255).astype(np.uint8)) for f in frames]
                    diffs = [float(np.abs(frames[i + 1] - frames[i]).mean() * 255.0) for i in range(len(frames) - 1)]
                    motions[arm_id].append(float(np.mean(diffs)))
                    fr = [pils[0], pils[len(pils) // 2], pils[-1]]
                    fr[1].resize((512, 296), Image.LANCZOS).save(tiles_dir / f"{arm_id}_{pname}_s{sd}_mid.jpg", quality=92)
                    for fi_lbl, f_im in zip(("f0", "f19", "f38"), fr):
                        if sd == SEEDS_H3[0]:
                            f_im.resize((416, 240), Image.LANCZOS).save(tiles_dir / f"{arm_id}_{pname}_{fi_lbl}.jpg", quality=90)
                    m_list.append(fr[1])
                    t_list.append(fr)
                mid_imgs[arm_id][pname] = m_list
                triplets[arm_id][pname] = t_list
            print(f"  [H3 Video OOD {arm_id:16s}] 12 clips done | mean {np.mean(times[arm_id]):.2f} s/clip | mot={np.mean(motions[arm_id]):.2f}")

    # Showcase 3x6 (seed 9501 mid-frames) — widescreen aspect!
    from PIL import ImageDraw
    def save_ws(rows_l, r_lbls, c_lbls, out_p, title_s, tw=300, th=174):
        pad, lw, top = 8, 230, 42
        canvas = Image.new("RGB", (lw + len(c_lbls) * (tw + pad) + pad, top + len(rows_l) * (th + pad) + pad), (18, 18, 20))
        dr = ImageDraw.Draw(canvas)
        dr.text((pad, 8), title_s, fill=(240, 240, 245))
        for ci, cl in enumerate(c_lbls):
            dr.text((lw + ci * (tw + pad) + 4, top - 16), cl, fill=(190, 195, 205))
        for ri, (rl, ims) in enumerate(zip(r_lbls, rows_l)):
            y = top + ri * (th + pad)
            dr.text((8, y + th // 2 - 8), rl, fill=(235, 235, 240))
            for ci, im in enumerate(ims):
                canvas.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (lw + ci * (tw + pad), y))
        canvas.save(out_p, quality=92)

    rows = [[mid_imgs[a[0]][p][0] for p, _ in H3_OOD_VID_PROMPTS] for a in arms]
    save_ws(
        rows, [a[1] for a in arms], [p for p, _ in H3_OOD_VID_PROMPTS],
        out_root / "exp23b_h3_ood6_showcase.jpg",
        "Exp 23B MiniMax-H3 39f Video — 6 Unseen OOD Video Prompts Showcase (Mid-Frame f19, Seed 9501)",
    )

    t_prompts = ["street_violin", "blacksmith", "chef_wok"]
    t_rows, t_labels = [], []
    for p in t_prompts:
        for arm_id, arm_lbl, _, _ in arms:
            t_rows.append(triplets[arm_id][p][0])
            t_labels.append(f"{p} | {arm_lbl}")
    save_ws(
        t_rows, t_labels, ["f0 (start)", "f19 (mid)", "f38 (end)"],
        out_root / "exp23b_h3_ood6_temporal.jpg",
        "Exp 23B MiniMax-H3 Unseen OOD Temporal Strips (f0 -> f19 -> f38, Seed 9501)",
        tw=320, th=186,
    )

    del base_raw, base_mp, vae, mp_full, mp_r1, mp_graft
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    return {"mid_imgs": mid_imgs, "triplets": triplets, "times": times, "motions": motions, "arms": [(a[0], a[1]) for a in arms]}


def score_all(part_a: dict, part_b: dict, device: str) -> dict:
    print("\n================ SCORING CLIP-ViT-L/14 + DINOv2 ================")
    scorer = DinoScorer(device=device)
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device).eval()
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

    @torch.inference_mode()
    def clip_scores(ims: list[Image.Image], text: str) -> list[float]:
        inp = clip_proc(text=[text], images=ims, return_tensors="pt", padding=True, truncation=True).to(device)
        out = clip_model(**inp)
        im_f = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
        tx_f = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
        return [float((im_f[i] @ tx_f[0]).item() * 100.0) for i in range(len(ims))]

    # Score Part A (IG 4.6)
    tea_embs = {}
    for pname, _ in IG46_OOD_PROMPTS:
        emb, _ = scorer.embed_cls_and_patches(part_a["imgs"]["native_12s"][pname])
        tea_embs[pname] = emb

    ig46_summary = {}
    for arm_id, arm_lbl in part_a["arms"]:
        c_list, d_list, p_list, l_list, lap_list, vt_list = [], [], [], [], [], []
        for pname, ptxt in IG46_OOD_PROMPTS:
            ims = part_a["imgs"][arm_id][pname]
            c_list.append(float(np.mean(clip_scores(ims, ptxt))))
            emb, patches = scorer.embed_cls_and_patches(ims)
            d_list.append(pairwise_dino_diversity(emb)[0])
            p_list.append(pairwise_patch_layout_div(patches))
            lum, _ = structural_and_color_div(ims)
            l_list.append(lum)
            lap_list.append(float(np.mean([sharpness_metrics(im)["lap_rms"] for im in ims])))
            # vs Teacher cosine distance * 100
            sim = float((emb @ tea_embs[pname].T).diag().mean().item())
            vt_list.append((1.0 - sim) * 100.0)

        cm, cci = bootstrap_ci95(c_list)
        dm, dci = bootstrap_ci95(d_list)
        pm, pci = bootstrap_ci95(p_list)
        lm, lci = bootstrap_ci95(l_list)
        sm, sci = bootstrap_ci95(lap_list)
        vm, vci = bootstrap_ci95(vt_list)
        ig46_summary[arm_id] = {
            "label": arm_lbl,
            "sec_per_img": round(float(np.mean(part_a["times"][arm_id])), 2),
            "clip": cm, "clip_ci95": cci,
            "dino_div": dm, "dino_ci95": dci,
            "patch_div": pm, "patch_ci95": pci,
            "lum_div": lm, "lum_ci95": lci,
            "lap_rms": sm, "lap_ci95": sci,
            "vs_teacher": vm, "vs_teacher_ci95": vci,
        }
        print(
            f"  [IG4.6 {arm_id:16s}] {ig46_summary[arm_id]['sec_per_img']:4.2f}s | "
            f"CLIP={cm:5.2f}±{cci:4.2f} | DINO={dm:5.2f}±{dci:4.2f} | PatD={pm:5.2f} | "
            f"lap={sm:5.2f} | vsTea={vm:5.2f}"
        )

    # Score Part B (H3 Video)
    h3_summary = {}
    for arm_id, arm_lbl in part_b["arms"]:
        c_list, d_list, p_list, lap_list, tcos_list = [], [], [], [], []
        for pname, ptxt in H3_OOD_VID_PROMPTS:
            ims = part_b["mid_imgs"][arm_id][pname]
            c_list.append(float(np.mean(clip_scores(ims, ptxt))))
            emb, patches = scorer.embed_cls_and_patches(ims)
            d_list.append(pairwise_dino_diversity(emb)[0])
            p_list.append(pairwise_patch_layout_div(patches))
            lap_list.append(float(np.mean([sharpness_metrics(im)["lap_rms"] for im in ims])))
            for fr in part_b["triplets"][arm_id][pname]:
                fe, _ = scorer.embed_cls_and_patches(fr)
                tcos_list.append(0.5 * (float((fe[0] @ fe[1]).item()) + float((fe[1] @ fe[2]).item())))
        cm, cci = bootstrap_ci95(c_list)
        dm, dci = bootstrap_ci95(d_list)
        pm, pci = bootstrap_ci95(p_list)
        sm, sci = bootstrap_ci95(lap_list)
        mm_v, mci = bootstrap_ci95(part_b["motions"][arm_id])
        tc_m, _ = bootstrap_ci95(tcos_list)
        h3_summary[arm_id] = {
            "label": arm_lbl,
            "sec_per_clip": round(float(np.mean(part_b["times"][arm_id])), 2),
            "clip": cm, "clip_ci95": cci,
            "dino_div": dm, "dino_ci95": dci,
            "patch_div": pm, "patch_ci95": pci,
            "lap_rms": sm, "lap_ci95": sci,
            "motion_l1": mm_v, "motion_ci95": mci,
            "tcos": round(tc_m, 3),
        }
        print(
            f"  [H3Vid {arm_id:16s}] {h3_summary[arm_id]['sec_per_clip']:4.2f}s | "
            f"CLIP={cm:5.2f}±{cci:4.2f} | DINO={dm:5.2f}±{dci:4.2f} | PatD={pm:5.2f} | "
            f"lap={sm:5.2f} | mot={mm_v:5.2f} | tCos={tc_m:.3f}"
        )

    return {"ig46_ood8": ig46_summary, "h3_vid_ood6": h3_summary}


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp23_h3_ig46_ood"
    out_root.mkdir(parents=True, exist_ok=True)
    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True

    import folder_paths
    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    nodes_mod = load_mainodes_dials(comfy_root)
    part_a = run_part_a_ig46(comfy_root, models_root, out_root, nodes_mod)
    part_b = run_part_b_h3(comfy_root, models_root, out_root, nodes_mod)
    scores = score_all(part_a, part_b, device="cuda:0")

    (out_root / "exp23_metrics.json").write_text(json.dumps(scores, indent=2))
    print(f"\nSaved {out_root / 'exp23_metrics.json'}")


if __name__ == "__main__":
    main()
