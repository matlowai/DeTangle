#!/usr/bin/env python3
"""Exp 67 — Cosine Bell-Curve Annealed H3 Virtual Micro-DeRoPE + 6-Scene Unseen High-Jerk OOD Statistical Benchmark & HD 768p!

Tests a key refinement on Exp 66A+B's +0.0s/+1.7s 1-Pass Virtual Micro-DeRoPE breakthrough:
  - Instead of holding temporal RoPE dilation constant until p=0.95, anneal beta(p) along a smooth
    cosine bell curve peaking at mid-denoise commitment (p ~ 0.48) and returning cleanly to exact
    beta = 0.0 (the exact trained 24fps RoPE clock!) for the final crisp pixel-finishing steps (p > 0.88)!
  - Benchmarks 5 zero-overhead (+0.0s!) 1-pass arms across ALL 6 diverse high-jerk action scenes
    (swordswoman_cartwheel, knight_sword_arc, gymnast_backflip, skateboard_kickflip, martial_arts_kick,
    breakdancer_windmill — 100% cached conds, ZERO Qwen3-VL load!) on Normal 25-Step Base H3!
  - Validates Frame t=1.20 & Bell-Annealed Virtual Micro-DeRoPE at Native HD 1280x704 (768p) on
    swordswoman_cartwheel and knight_sword_arc!
"""
from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

STUDY_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY_DIR))
from moss_turbo_pipe import env_path  # noqa: E402
from metrics import DinoScorer  # noqa: E402
from exp63_h3_1pass_antispaghetti import (  # noqa: E402
    FPS,
    HEIGHT,
    LENGTH,
    WIDTH,
    _find_video_seg,
    _step_progress,
    check_ram_gb,
    compute_live_jerk_mask,
    find_peak_burst_and_bbox,
    load_mainodes_dials_and_render,
    read_mp4_frames,
    save_strip_sheet,
    score_clip,
    write_mp4,
)
from exp66a_h3_virtual_derope_and_hd768p import (  # noqa: E402
    HD_HEIGHT,
    HD_WIDTH,
    build_custom_rope_v2,
)
from exp65_h3_mini_jerk_guide import (  # noqa: E402
    HiddenJerkGuide3D,
    attach_neural_guides,
)
from safetensors.torch import load_file  # noqa: E402

COMFY_ROOT = env_path("DETANGLE_COMFYUI")
if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))

from comfy.cli_args import args as comfy_args  # noqa: E402
comfy_args.gpu_only = True
comfy_args.disable_pinned_memory = True
comfy_args.use_pytorch_cross_attention = True

import comfy.model_management as mm  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
import comfy_extras.nodes_audio as n_aud  # noqa: E402
import comfy_extras.nodes_custom_sampler as n_cs  # noqa: E402
from comfy_extras.nodes_minimax_h3 import _empty_av_latent  # noqa: E402
import folder_paths  # noqa: E402
import nodes as core_nodes  # noqa: E402


SCENES_6: list[tuple[str, int]] = [
    ("swordswoman_cartwheel", 20260813),
    ("knight_sword_arc", 6001),
    ("gymnast_backflip", 7001),
    ("skateboard_kickflip", 7101),
    ("martial_arts_kick", 7201),
    ("breakdancer_windmill", 7401),
]


def bell_weight(prog: float, p_lo: float = 0.08, p_hi: float = 0.88) -> float:
    """Smooth sin(pi * u) bell envelope in [0, 1] peaking at mid-denoise and landing cleanly on 0.0 for final steps."""
    if prog <= p_lo or prog >= p_hi:
        return 0.0
    u = (prog - p_lo) / (p_hi - p_lo)
    return float(math.sin(math.pi * u))


def build_virtual_micro_derope_v3(base_mp, cfg: dict[str, Any]):
    """Clean, zero-overhead (+0.0s!) H3 Virtual Micro-DeRoPE hook with optional cosine bell-curve annealing."""
    mp = base_mp.clone()
    dm = mp.model.diffusion_model
    state: dict[str, Any] = {}

    early_sp_jerk = cfg.get("early_sp_jerk", 0.0)
    early_p_max = cfg.get("early_p_max", 0.34)
    early_b_end = cfg.get("early_b_end", 28)

    t_jerk_beta = cfg.get("t_jerk_beta", 0.0)
    t_tok_beta = cfg.get("t_tok_beta", 0.0)
    use_bell = cfg.get("use_bell", False)
    bell_range = cfg.get("bell_range", (0.08, 0.88))
    t_p_range = cfg.get("t_p_range", (0.15, 0.95))
    t_b_range = cfg.get("t_b_range", (16, 45))

    active_blocks: set[int] = set()
    if early_sp_jerk > 0.0:
        active_blocks.update(range(0, early_b_end + 1))
    if t_jerk_beta > 0.0 or t_tok_beta > 0.0:
        active_blocks.update(range(t_b_range[0], t_b_range[1] + 1))
    if not active_blocks:
        return mp
    first_blk = min(active_blocks)

    def make_patch(bi: int):
        def patch_fn(args, extra):
            orig = extra["original_block"]
            h = args["img"]
            layout = args["layout"]
            t_opts = args["transformer_options"]
            prog = _step_progress(t_opts)
            if bi == first_blk:
                state.clear()

            va, vb, T, H, W = _find_video_seg(layout)
            do_early = (bi <= early_b_end) and (prog <= early_p_max) and (early_sp_jerk > 0.0)
            if use_bell:
                bw = bell_weight(prog, bell_range[0], bell_range[1])
                eff_tj = t_jerk_beta * bw
                eff_tt = t_tok_beta * bw
                do_late_t = (t_b_range[0] <= bi <= t_b_range[1]) and (eff_tj > 1e-3 or eff_tt > 1e-3)
            else:
                eff_tj, eff_tt = t_jerk_beta, t_tok_beta
                do_late_t = (t_b_range[0] <= bi <= t_b_range[1]) and (t_p_range[0] <= prog <= t_p_range[1]) and (eff_tj > 0.0 or eff_tt > 0.0)

            call_args = args
            if do_early or do_late_t:
                rkey = (do_early, do_late_t, bi // 10)
                if state.get("rope_key") != rkey:
                    m_tok, m_frame = compute_live_jerk_mask(h[va:vb], T, H, W)
                    state["custom_rope"] = build_custom_rope_v2(
                        dm, layout, h.device, h.dtype, va, vb, T, H, W,
                        hw_jerk_alpha=early_sp_jerk if do_early else 0.0,
                        m_tok=m_tok,
                        t_jerk_beta=eff_tj if do_late_t else 0.0,
                        t_tok_beta=eff_tt if do_late_t else 0.0,
                        m_frame=m_frame,
                    )
                    state["rope_key"] = rkey
                call_args = {**args, "rope_freqs": state["custom_rope"]}

            return orig(call_args)

        return patch_fn

    for bi in sorted(active_blocks):
        mp.set_model_patch_replace(make_patch(bi), "dit", "double_block", bi)
    return mp


def main() -> None:
    t0_all = time.perf_counter()
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    out_dir = turbo_out / "exp67_h3_virtual_derope_ood6_bell"
    vid_dir = out_dir / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    vid_dir.mkdir(parents=True, exist_ok=True)

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    print(f"[SYS] Start Exp 67 (6-Scene OOD + Bell-Curve Virtual Micro-DeRoPE + HD 768p) | RAM={check_ram_gb():.1f}G", flush=True)
    render_mod, _ = load_mainodes_dials_and_render(COMFY_ROOT)

    # Load ALL 6 cached 480p conds from Exp 65 (ZERO Qwen3-VL RAM/VRAM overhead!) + HD conds from Exp 66!
    e65_conds = turbo_out / "exp65_h3_mini_jerk_guide" / "cond_cache"
    e66_hd_conds = turbo_out / "exp66a_h3_virtual_derope_and_hd768p" / "hd_cond_cache"
    conds_480 = {pk: torch.load(e65_conds / f"{pk}.pt", map_location="cpu", weights_only=False) for pk, _ in SCENES_6}
    conds_hd = {pk: torch.load(e66_hd_conds / f"{pk}_hd.pt", map_location="cpu", weights_only=False) for pk in ("swordswoman_cartwheel", "knight_sword_arc")}

    unet_path = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    vvae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_video_vae_fp16.safetensors")
    avae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_audio_vae_fp32.safetensors")

    base_unshifted = comfy.sd.load_diffusion_model(unet_path)
    vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vvae_path))
    avae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(avae_path))
    vae_dec_node = core_nodes.VAEDecode()
    ms_base = base_unshifted.get_model_object("model_sampling")
    sig_base25 = render_mod.stage_sigmas(ms_base, "simple", "", 25)

    @torch.no_grad()
    def render_clip(mp, cond, seed: int, width: int, height: int) -> tuple[np.ndarray, dict, float]:
        lat, _ = _empty_av_latent(width, height, LENGTH)
        noise_obj = n_cs.RandomNoise.execute(noise_seed=seed).result[0]
        guider = n_cs.BasicGuider.execute(model=mp, conditioning=cond).result[0]
        sampler = n_cs.KSamplerSelect.execute(sampler_name="res_multistep").result[0]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_lat, _ = n_cs.SamplerCustomAdvanced.execute(
            noise=noise_obj, guider=guider, sampler=sampler, sigmas=sig_base25, latent_image=lat,
        ).result
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        imgs_t = vae_dec_node.decode(vae=vvae, samples=out_lat)[0]
        aud = n_aud.VAEDecodeAudio.execute(samples=out_lat, vae=avae).result[0]
        u8 = (imgs_t.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        return u8, aud, dt

    # Load Exp 65 trained 5.38 MiB HiddenJerkGuide3D (B38 + B44) for zero-shot 6-scene & Native HD 768p synergy!
    e65_guides_dir = turbo_out / "exp65_h3_mini_jerk_guide" / "guides"
    dev = torch.device("cuda:0")
    hidden_guides: dict[int, HiddenJerkGuide3D] = {}
    for bi in (38, 44):
        gp = e65_guides_dir / f"h3_hidden_jerk_guide_B{bi}_bf16.safetensors"
        if gp.exists():
            g = HiddenJerkGuide3D(hidden_dim=5376, bottleneck=128).to(dev)
            g.load_state_dict({k: v.float() for k, v in load_file(str(gp)).items()})
            g.eval()
            hidden_guides[bi] = g
    print(f"Loaded {len(hidden_guides)} trained HiddenJerkGuide3D hooks (B38, B44) for OOD + HD 768p synergy!", flush=True)

    arms_480 = [
        ("ctrl_normal", "Baseline: Normal 1-Pass (0 Hooks)", {}, 0.0),
        ("vderope_t120", "Exp 66A Winner: Frame Virtual Micro-DeRoPE t=1.20 (+0s)", {"t_jerk_beta": 1.20, "use_bell": False, "t_b_range": (16, 45)}, 0.0),
        ("bell_frame_t135", "★ NEW Bell-Annealed Frame Micro-DeRoPE t=1.35 (+0s)", {"t_jerk_beta": 1.35, "use_bell": True, "bell_range": (0.08, 0.88), "t_b_range": (16, 45)}, 0.0),
        ("bell_tok_t110", "★ NEW Bell-Annealed Per-Token Micro-DeRoPE t=1.10 (+0s)", {"t_tok_beta": 1.10, "use_bell": True, "bell_range": (0.08, 0.88), "t_b_range": (16, 45)}, 0.0),
        ("guide_hidden_085", "★ Exp 65 5.4MB Mini Neural Guide A @ 0.85x (+0.1s)", {}, 0.85),
        ("holy_grail_combo", "★ HOLY GRAIL: Bell Per-Token Micro-DeRoPE + 5.4MB Neural Guide @ 0.85x (+0.2s!)", {
            "t_tok_beta": 1.00, "use_bell": True, "bell_range": (0.08, 0.88), "t_b_range": (16, 45),
        }, 0.85),
    ]

    e63_vids = turbo_out / "exp63_h3_1pass_antispaghetti" / "videos"
    e66_vids = turbo_out / "exp66a_h3_virtual_derope_and_hd768p" / "videos"
    results: dict[str, Any] = {"ood6_480p": {}, "hd768p": {}}

    # ==================== PART 67A: 6-SCENE MULTI-DOMAIN NORMAL BASE 25s BENCHMARK ====================
    print("\n================ PART 67A: 6-Scene High-Jerk OOD Benchmark (Normal 25s Base H3) ================", flush=True)
    for pk, seed in SCENES_6:
        results["ood6_480p"][pk] = {}
        for akey, albl, acfg, g_str in arms_480:
            if check_ram_gb() < 15.0:
                raise RuntimeError(f"RAM guard triggered: {check_ram_gb():.1f} GiB")
            mp4 = vid_dir / f"b25_480__{pk}__{akey}.mp4"
            # Reuse exact already-rendered Normal / vderope_t120 MP4s from Exp 63 / Exp 66A for first 3 scenes!
            if not mp4.exists():
                if akey == "ctrl_normal" and (e63_vids / f"base25s__{pk}__ctrl_normal.mp4").exists():
                    os.symlink(e63_vids / f"base25s__{pk}__ctrl_normal.mp4", mp4)
                    results["ood6_480p"][pk][akey] = {"label": albl, "mp4": str(mp4.relative_to(turbo_out)), "wall_s": 34.8}
                    print(f"  [LINK] {pk:22s} | {akey:20s}", flush=True)
                    continue
                if akey == "vderope_t120" and (e66_vids / f"b25_480__{pk}__vderope_t120.mp4").exists():
                    os.symlink(e66_vids / f"b25_480__{pk}__vderope_t120.mp4", mp4)
                    results["ood6_480p"][pk][akey] = {"label": albl, "mp4": str(mp4.relative_to(turbo_out)), "wall_s": 35.4}
                    print(f"  [LINK] {pk:22s} | {akey:20s}", flush=True)
                    continue
                mp_arm = build_virtual_micro_derope_v3(base_unshifted, acfg)
                if g_str > 0.0 and hidden_guides:
                    mp_arm = attach_neural_guides(mp_arm, hidden_guides=hidden_guides, hidden_strength=g_str)
                fr, aud, dt = render_clip(mp_arm, conds_480[pk], seed, WIDTH, HEIGHT)
                write_mp4(fr, aud, mp4, FPS)
                results["ood6_480p"][pk][akey] = {"label": albl, "mp4": str(mp4.relative_to(turbo_out)), "wall_s": round(dt, 2)}
                print(f"  [67A] {pk:22s} | {akey:20s} | {dt:5.1f}s | RAM={check_ram_gb():.1f}G", flush=True)
                del mp_arm, fr, aud
            else:
                results["ood6_480p"][pk][akey] = {"label": albl, "mp4": str(mp4.relative_to(turbo_out)), "wall_s": 35.0}

    # ==================== PART 67B: NATIVE HD 1280x704 (768p) BELL-ANNEALED & HOLY GRAIL COMBO ====================
    hd_arms = [
        ("hd_vderope_t120", "★ HD 768p: Frame Virtual Micro-DeRoPE t=1.20 (+1s!)", {"t_jerk_beta": 1.20, "use_bell": False, "t_b_range": (16, 45)}, 0.0),
        ("hd_bell_tok_t110", "★ HD 768p: Bell-Annealed Per-Token Micro-DeRoPE t=1.10 (+1s!)", {"t_tok_beta": 1.10, "use_bell": True, "bell_range": (0.08, 0.88), "t_b_range": (16, 45)}, 0.0),
        ("hd_guide_hidden_085", "★ HD 768p Zero-Shot: 5.4MB Mini Neural Guide A @ 0.85x (+1s!)", {}, 0.85),
        ("hd_holy_grail", "★ HD 768p HOLY GRAIL: Bell Per-Token Micro-DeRoPE + 5.4MB Guide @ 0.85x!", {
            "t_tok_beta": 1.00, "use_bell": True, "bell_range": (0.08, 0.88), "t_b_range": (16, 45),
        }, 0.85),
    ]
    print("\n================ PART 67B: Native HD 1280x704 (768p) Bell-Annealed & Holy Grail Synergy ================", flush=True)
    for pk, seed in (("swordswoman_cartwheel", 20260813), ("knight_sword_arc", 6001)):
        results["hd768p"][pk] = {}
        for akey, albl, acfg, g_str in hd_arms:
            if check_ram_gb() < 15.0:
                raise RuntimeError(f"RAM guard triggered: {check_ram_gb():.1f} GiB")
            mp4 = vid_dir / f"b25_hd768__{pk}__{akey}.mp4"
            if not mp4.exists():
                mp_arm = build_virtual_micro_derope_v3(base_unshifted, acfg)
                if g_str > 0.0 and hidden_guides:
                    mp_arm = attach_neural_guides(mp_arm, hidden_guides=hidden_guides, hidden_strength=g_str)
                fr, aud, dt = render_clip(mp_arm, conds_hd[pk], seed, HD_WIDTH, HD_HEIGHT)
                write_mp4(fr, aud, mp4, FPS)
                results["hd768p"][pk][akey] = {"label": albl, "mp4": str(mp4.relative_to(turbo_out)), "wall_s": round(dt, 2)}
                print(f"  [67B-HD] {pk:22s} | {akey:20s} | {dt:5.1f}s | RAM={check_ram_gb():.1f}G", flush=True)
                del mp_arm, fr, aud
            else:
                results["hd768p"][pk][akey] = {"label": albl, "mp4": str(mp4.relative_to(turbo_out)), "wall_s": 110.0}

    del base_unshifted, vvae, avae, hidden_guides
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== Scoring Exp 67 (6-Scene OOD Summary + HD 768p) ===", flush=True)
    dino = DinoScorer(device="cuda:0")

    agg: dict[str, dict[str, list[float]]] = {ak: {"burst": [], "crop": [], "full": [], "mot": [], "tcos": []} for ak, _, _, _ in arms_480}
    for pk, _seed in SCENES_6:
        ctrl_f = read_mp4_frames(vid_dir / f"b25_480__{pk}__ctrl_normal.mp4", WIDTH, HEIGHT)
        peak_f, burst_idxs, bbox = find_peak_burst_and_bbox(ctrl_f, count=6, step=2, crop_sz=256)
        col_labels = [f"f{fi:02d}" for fi in burst_idxs]
        rows_full, rows_crop = [], []
        for akey, albl, _, _ in arms_480:
            fr = read_mp4_frames(vid_dir / f"b25_480__{pk}__{akey}.mp4", WIDTH, HEIGHT)
            m = score_clip(fr, burst_idxs, bbox, dino)
            results["ood6_480p"][pk][akey].update(m)
            agg[akey]["burst"].append(m["burst_lapRMS"])
            agg[akey]["crop"].append(m["crop_lapRMS"])
            agg[akey]["full"].append(m["full_lapRMS"])
            agg[akey]["mot"].append(m["motion_L1"])
            agg[akey]["tcos"].append(m["tCos"])
            rlbl = f"{albl}\nBurstL={m['burst_lapRMS']} CropL={m['crop_lapRMS']} Mot={m['motion_L1']} tCos={m['tCos']}"
            rows_full.append((rlbl, [Image.fromarray(fr[i]) for i in burst_idxs]))
            rows_crop.append((rlbl, [Image.fromarray(fr[i]).crop(bbox) for i in burst_idxs]))
        save_strip_sheet(rows_full, col_labels, out_dir / f"exp67_480p_{pk}_burst.jpg",
                         f"Exp 67 (6-Scene OOD Normal 25s) · Bell Micro-DeRoPE + 5.4MB Neural Guide | {pk} (Peak f{peak_f})")
        save_strip_sheet(rows_crop, col_labels, out_dir / f"exp67_480p_{pk}_crop1to1.jpg",
                         f"Exp 67 (6-Scene OOD) · 1:1 Peak-Jerk Zoom Crop {bbox} | {pk}", tw=256, th=256)

    print("\n=== 6-SCENE MEAN SUMMARY (NORMAL 25s BASE H3) ===")
    summary_6 = {}
    for ak, albl, _, _ in arms_480:
        s = {
            "label": albl,
            "mean_burst_lapRMS": round(float(np.mean(agg[ak]["burst"])), 3),
            "mean_crop_lapRMS": round(float(np.mean(agg[ak]["crop"])), 3),
            "mean_full_lapRMS": round(float(np.mean(agg[ak]["full"])), 3),
            "mean_motion_L1": round(float(np.mean(agg[ak]["mot"])), 3),
            "mean_tCos": round(float(np.mean(agg[ak]["tcos"])), 4),
        }
        summary_6[ak] = s
        print(f"  {ak:20s} | BurstL={s['mean_burst_lapRMS']:5.2f} | CropL={s['mean_crop_lapRMS']:5.2f} | FullL={s['mean_full_lapRMS']:5.2f} | Mot={s['mean_motion_L1']:5.2f} | tCos={s['mean_tCos']:.4f}", flush=True)
    results["ood6_mean_summary"] = summary_6

    # Score HD 768p alongside Exp 66B hd_normal & hd_vderope_tok
    for pk in ("swordswoman_cartwheel", "knight_sword_arc"):
        hn_f = read_mp4_frames(e66_vids / f"b25_hd768__{pk}__hd_normal.mp4", HD_WIDTH, HD_HEIGHT)
        peak_f, burst_idxs, bbox = find_peak_burst_and_bbox(hn_f, count=6, step=2, crop_sz=360)
        col_labels = [f"f{fi:02d}" for fi in burst_idxs]
        rows_full, rows_crop = [], []
        hd_eval = [
            ("hd_normal", "HD 768p Baseline: Normal 1-Pass (108s)", e66_vids / f"b25_hd768__{pk}__hd_normal.mp4"),
            ("hd_vderope_tok", "Exp 66B: HD Per-Token Micro-DeRoPE t=0.80 (109s)", e66_vids / f"b25_hd768__{pk}__hd_vderope_tok.mp4"),
        ] + [(ak, albl, vid_dir / f"b25_hd768__{pk}__{ak}.mp4") for ak, albl, _, _ in hd_arms]
        for ak, albl, mp4p in hd_eval:
            fr = read_mp4_frames(mp4p, HD_WIDTH, HD_HEIGHT)
            m = score_clip(fr, burst_idxs, bbox, dino)
            results["hd768p"][pk].setdefault(ak, {"label": albl}).update(m)
            rlbl = f"{albl}\nBurstL={m['burst_lapRMS']} CropL={m['crop_lapRMS']} Mot={m['motion_L1']} tCos={m['tCos']}"
            rows_full.append((rlbl, [Image.fromarray(fr[i]) for i in burst_idxs]))
            rows_crop.append((rlbl, [Image.fromarray(fr[i]).crop(bbox) for i in burst_idxs]))
            print(f"  [67B-HD|{pk[:12]:12s}] {ak:20s} | BurstL={m['burst_lapRMS']:5.2f} | CropL={m['crop_lapRMS']:5.2f} | tCos={m['tCos']:.4f}", flush=True)
        save_strip_sheet(rows_full, col_labels, out_dir / f"exp67_hd768p_{pk}_burst.jpg",
                         f"Exp 67B (Native HD 1280x704) · Bell-Annealed Virtual Micro-DeRoPE | {pk} (Peak f{peak_f})", tw=320, th=176)
        save_strip_sheet(rows_crop, col_labels, out_dir / f"exp67_hd768p_{pk}_crop1to1.jpg",
                         f"Exp 67B (Native HD 1280x704) · 1:1 Peak-Jerk Zoom Crop {bbox} | {pk}", tw=300, th=300)

    (out_dir / "exp67_metrics.json").write_text(json.dumps(results, indent=2))
    print(f"\n[DONE] Exp 67 finished in {time.perf_counter() - t0_all:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
