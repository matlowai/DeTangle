#!/usr/bin/env python3
"""Exp 66A+B — MiniMax-H3 Normal 25-Step 1-Pass Virtual Micro-DeRoPE Deep Pareto + Native HD 1280x704 (768p)!

Follow-up to Exp 63's huge discovery: Dual-Phase Jerk 3D-RoPE (+0.7s overhead vs 200.7s 2-Pass DeRoPE = 5.5x faster!)
lifted Normal 25-Step Base H3 knight CropL +17.1% (11.65 -> 13.63), lifted swordswoman CropL to 22.96 (BEATING 200.7s
DeRoPE's 21.96!), straightened curved banana-sword smears into parallel straight beams, and raised tCos to 0.9115!

This experiment pushes that breakthrough further in two clean parts:
  Part 66A (480p Normal 25-Step Base H3, 10 arms x 3 high-jerk clips):
    - Pure 1-Pass Virtual Micro-DeRoPE t-Stretch sweep (beta = 0.45, 0.80, 1.20 — zero early HW softening!)
    - NOVEL Per-Token Spatiotemporal Virtual Micro-DeRoPE (static bg stays on trained 24fps clock while moving limbs dilate!)
    - Tuned Dual-Phase Jerk 3D-RoPE (gentler early HW 0.25 + stronger late T 0.70 / 0.85)
    - FIXED `h_in = h.clone()` Yan et al. (2026) Jerk Block Looping & Zero-Cost Temporal Δh Unsharp (fixes DiTBlock in-place bug!)
    - Grand Fixed Synergy combining Per-Token Virtual Micro-DeRoPE + Early HW 0.25 + Fixed Δh Unsharp + Fixed Loop Guidance
  Part 66B (Native HD 1280x704 768p Normal 25-Step Base H3, 4 arms x 2 scenes):
    - Validates 1-Pass Dual-Phase RoPE, Per-Token Virtual Micro-DeRoPE, and Grand Fixed Synergy at Native HD 768p!
"""
from __future__ import annotations

import gc
import json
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
    PROMPTS,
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
    temporal_blur_video_tokens,
    write_mp4,
)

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
from comfy.ldm.minimax.model import rope_rotation_table  # noqa: E402
import comfy_extras.nodes_audio as n_aud  # noqa: E402
import comfy_extras.nodes_custom_sampler as n_cs  # noqa: E402
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo, _empty_av_latent  # noqa: E402
import folder_paths  # noqa: E402
import nodes as core_nodes  # noqa: E402


HD_WIDTH = 1280
HD_HEIGHT = 704


def build_custom_rope_v2(
    dm,
    layout,
    device: torch.device,
    dtype: torch.dtype,
    va: int,
    vb: int,
    T: int,
    H: int,
    W: int,
    hw_jerk_alpha: float = 0.0,
    m_tok: torch.Tensor | None = None,
    t_jerk_beta: float = 0.0,
    t_tok_beta: float = 0.0,
    m_frame: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build custom 3D-RoPE with optional Early Jerk Spatial Relax + Frame/Per-Token Virtual Micro-DeRoPE."""
    pos = layout.position_ids.to(torch.float32).to(device).clone()
    if hw_jerk_alpha > 0.0 and m_tok is not None:
        scale = (1.0 - hw_jerk_alpha * m_tok.reshape(-1, 1)).clamp(min=0.35, max=1.0)
        pos[va:vb, 1:] *= scale

    if (t_jerk_beta > 0.0 or t_tok_beta > 0.0) and T > 1:
        t_vid = pos[va:vb, 0].view(T, H * W)
        t_orig = t_vid[:, 0]  # [T]
        dt = t_orig[1:] - t_orig[:-1]  # [T-1]
        if t_tok_beta > 0.0 and m_tok is not None and m_frame is not None:
            # Per-token spatiotemporal local dilation: static bg stays on trained clock, fast limbs stretch!
            mt = m_tok.view(T, H * W)  # [T, HW]
            pair_tok = 0.5 * (mt[:-1] + mt[1:])  # [T-1, HW]
            pair_fr = 0.5 * (m_frame[:-1] + m_frame[1:]).unsqueeze(1)  # [T-1, 1]
            dt_grid = dt.unsqueeze(1) * (1.0 + t_tok_beta * (0.35 * pair_fr + 0.65 * pair_tok))
            t_new = torch.empty((T, H * W), device=device, dtype=torch.float32)
            t_new[0] = t_orig[0]
            t_new[1:] = t_orig[0] + torch.cumsum(dt_grid, dim=0)
            pos[va:vb, 0] = t_new.reshape(-1)
        elif t_jerk_beta > 0.0 and m_frame is not None:
            pair_fr = 0.5 * (m_frame[:-1] + m_frame[1:])
            dt_new = dt * (1.0 + t_jerk_beta * pair_fr)
            t_new = torch.empty_like(t_orig)
            t_new[0] = t_orig[0]
            t_new[1:] = t_orig[0] + torch.cumsum(dt_new, dim=0)
            pos[va:vb, 0] = t_new.unsqueeze(1).expand(T, H * W).reshape(-1)

    inv = comfy.model_management.cast_to(dm.rope.inv_freq, device=device)
    per_axis = pos.unsqueeze(-1) * inv.view(1, 1, -1)
    t_f, h_f, w_f = per_axis.unbind(dim=1)
    half = torch.cat((t_f, h_f, w_f), dim=-1)
    angles = torch.cat((half, half), dim=-1)
    return rope_rotation_table(angles, dtype)


def build_hooked_model_v2(base_mp, cfg: dict[str, Any]):
    """Upgraded 1-pass anti-spaghetti hook with FIXED `h_in = h.clone()` (resolving DiTBlock in-place mutation!)."""
    mp = base_mp.clone()
    dm = mp.model.diffusion_model
    state: dict[str, Any] = {}

    early_sp_jerk = cfg.get("early_sp_jerk", 0.0)
    early_p_max = cfg.get("early_p_max", 0.36)
    early_b_end = cfg.get("early_b_end", 29)

    t_jerk_beta = cfg.get("t_jerk_beta", 0.0)
    t_tok_beta = cfg.get("t_tok_beta", 0.0)
    t_p_range = cfg.get("t_p_range", (0.15, 0.95))
    t_b_range = cfg.get("t_b_range", (16, 45))

    loop_range = cfg.get("loop_range", None)
    loop_k = cfg.get("loop_k", 2)
    loop_lam = cfg.get("loop_lam", 1.0)
    loop_guid = cfg.get("loop_guid", 0.0)
    loop_p_range = cfg.get("loop_p_range", (0.20, 0.88))

    unsharp_range = cfg.get("unsharp_range", None)
    unsharp_beta = cfg.get("unsharp_beta", 0.0)
    unsharp_p_range = cfg.get("unsharp_p_range", (0.20, 0.95))

    active_blocks: set[int] = set()
    if early_sp_jerk > 0.0:
        active_blocks.update(range(0, early_b_end + 1))
    if t_jerk_beta > 0.0 or t_tok_beta > 0.0:
        active_blocks.update(range(t_b_range[0], t_b_range[1] + 1))
    if loop_range is not None:
        active_blocks.update(range(loop_range[0], loop_range[1] + 1))
    if unsharp_range is not None and unsharp_beta > 0.0:
        active_blocks.update(range(unsharp_range[0], unsharp_range[1] + 1))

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

            def get_jerk():
                key = bi // 10
                if state.get("jerk_key") != key:
                    m_tok, m_frame = compute_live_jerk_mask(h[va:vb], T, H, W)
                    state["jerk_key"] = key
                    state["m_tok"] = m_tok
                    state["m_frame"] = m_frame
                return state["m_tok"], state["m_frame"]

            do_early = (bi <= early_b_end) and (prog <= early_p_max) and (early_sp_jerk > 0.0)
            do_late_t = (t_jerk_beta > 0.0 or t_tok_beta > 0.0) and (t_b_range[0] <= bi <= t_b_range[1]) and (t_p_range[0] <= prog <= t_p_range[1])

            call_args = args
            if do_early or do_late_t:
                rkey = (do_early, do_late_t, bi // 10)
                if state.get("rope_key") != rkey:
                    m_tok, m_frame = get_jerk()
                    state["custom_rope"] = build_custom_rope_v2(
                        dm, layout, h.device, h.dtype, va, vb, T, H, W,
                        hw_jerk_alpha=early_sp_jerk if do_early else 0.0,
                        m_tok=m_tok,
                        t_jerk_beta=t_jerk_beta if do_late_t else 0.0,
                        t_tok_beta=t_tok_beta if do_late_t else 0.0,
                        m_frame=m_frame,
                    )
                    state["rope_key"] = rkey
                call_args = {**args, "rope_freqs": state["custom_rope"]}

            do_loop = (loop_range is not None) and (loop_range[0] <= bi <= loop_range[1]) and (loop_p_range[0] <= prog <= loop_p_range[1])
            do_unsharp = (unsharp_range is not None) and (unsharp_beta > 0.0) and (unsharp_range[0] <= bi <= unsharp_range[1]) and (unsharp_p_range[0] <= prog <= unsharp_p_range[1])

            # CRITICAL FIX: DiTBlock._mod_gate mutates x IN-PLACE! Clone BEFORE orig() whenever Δh is needed!
            h_in_saved = h.clone() if (do_loop or do_unsharp) else None
            h_out = orig(call_args)["img"]

            if do_loop and h_in_saved is not None:
                m_tok, _ = get_jerk()
                m_flat = m_tok.reshape(-1, 1).to(h_out.dtype)
                # True residual-budget normalized inner loop (Yan et al., Aug 2026)
                h_loop = h_in_saved + (loop_lam / loop_k) * (h_out - h_in_saved)
                for _ in range(1, loop_k):
                    h_prev = h_loop.clone()
                    h_next = orig({**call_args, "img": h_loop})["img"]
                    h_loop = h_prev + (loop_lam / loop_k) * (h_next - h_prev)
                h_new = h_out.clone()
                scale = loop_guid if loop_guid > 0.0 else 1.0
                h_new[va:vb] = h_out[va:vb] + scale * m_flat * (h_loop[va:vb] - h_out[va:vb])
                h_out = h_new

            if do_unsharp and h_in_saved is not None:
                m_tok, _ = get_jerk()
                m_flat = m_tok.reshape(-1, 1).to(h_out.dtype)
                dh_v = h_out[va:vb] - h_in_saved[va:vb]
                dh_blur = temporal_blur_video_tokens(dh_v, T, H, W)
                h_new = h_out.clone()
                h_new[va:vb] = h_out[va:vb] + unsharp_beta * m_flat * (dh_v - dh_blur)
                h_out = h_new

            return {"img": h_out}

        return patch_fn

    for bi in sorted(active_blocks):
        mp.set_model_patch_replace(make_patch(bi), "dit", "double_block", bi)
    return mp


def main() -> None:
    t0_all = time.perf_counter()
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    out_dir = turbo_out / "exp66a_h3_virtual_derope_and_hd768p"
    vid_dir = out_dir / "videos"
    hd_cond_dir = out_dir / "hd_cond_cache"
    for d in (out_dir, vid_dir, hd_cond_dir):
        d.mkdir(parents=True, exist_ok=True)

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    print(f"[SYS] Start Exp 66A+B | MemAvailable = {check_ram_gb():.1f} GiB", flush=True)
    render_mod, _ = load_mainodes_dials_and_render(COMFY_ROOT)

    # 1. Reuse 480p conds from Exp 63 + encode HD 1280x704 conds for swordswoman & knight (unload Qwen before H3!)
    e63_cond_dir = turbo_out / "exp63_h3_1pass_antispaghetti" / "cond_cache"
    conds_480 = {pk: torch.load(e63_cond_dir / f"{pk}.pt", map_location="cpu", weights_only=False) for pk in PROMPTS}

    hd_prompts = ["swordswoman_cartwheel", "knight_sword_arc"]
    missing_hd = [pk for pk in hd_prompts if not (hd_cond_dir / f"{pk}_hd.pt").exists()]
    if missing_hd:
        te_path = str(models_root / "text_encoders" / "minimax_h3" / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
        print(f"=== Encoding {len(missing_hd)} Native HD 1280x704 prompts with Qwen3-VL-32B ===", flush=True)
        with torch.no_grad():
            clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.MINIMAX)
            for pk in missing_hd:
                c, _ = MiniMaxH3ImageToVideo.execute(
                    clip=clip, vae=None, prompt=PROMPTS[pk]["prompt"], width=HD_WIDTH, height=HD_HEIGHT, length=LENGTH
                ).result
                torch.save(c, hd_cond_dir / f"{pk}_hd.pt")
        del clip
        mm.unload_all_models()
        mm.soft_empty_cache()
        gc.collect()
        torch.cuda.empty_cache()
    conds_hd = {pk: torch.load(hd_cond_dir / f"{pk}_hd.pt", map_location="cpu", weights_only=False) for pk in hd_prompts}

    # 2. Load Normal Base MiniMax-H3 FL2VA (int8_convrot) + VAEs on GPU 1
    unet_path = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    vvae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_video_vae_fp16.safetensors")
    avae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_audio_vae_fp32.safetensors")

    base_unshifted = comfy.sd.load_diffusion_model(unet_path)
    vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vvae_path))
    avae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(avae_path))
    vae_dec_node = core_nodes.VAEDecode()

    ms_base = base_unshifted.get_model_object("model_sampling")
    sig_base25 = render_mod.stage_sigmas(ms_base, "simple", "", 25)

    @torch.inference_mode()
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
        frames_u8 = (imgs_t.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        return frames_u8, aud, dt

    arms_66a: list[tuple[str, str, dict[str, Any]]] = [
        ("vderope_t045", "Pure Virtual Micro-DeRoPE t=0.45 (+0s)", {"t_jerk_beta": 0.45, "t_b_range": (16, 45)}),
        ("vderope_t080", "Pure Virtual Micro-DeRoPE t=0.80 (+0s)", {"t_jerk_beta": 0.80, "t_b_range": (16, 45)}),
        ("vderope_t120", "Pure Virtual Micro-DeRoPE t=1.20 (+0s)", {"t_jerk_beta": 1.20, "t_b_range": (16, 45)}),
        ("vderope_tok_t080", "★ Per-Token Spatiotemporal Micro-DeRoPE t=0.80 (+0s)", {"t_tok_beta": 0.80, "t_b_range": (16, 45)}),
        ("vderope_tok_t120", "Per-Token Spatiotemporal Micro-DeRoPE t=1.20 (+0s)", {"t_tok_beta": 1.20, "t_b_range": (16, 45)}),
        ("dual_hw025_t070", "★ Tuned Dual-Phase RoPE (HW 0.25 + T 0.70, +0s)", {
            "early_sp_jerk": 0.25, "early_p_max": 0.36, "early_b_end": 29,
            "t_jerk_beta": 0.70, "t_b_range": (18, 45),
        }),
        ("dual_hw040_t085", "Strong Dual-Phase RoPE (HW 0.40 + T 0.85, +0s)", {
            "early_sp_jerk": 0.40, "early_p_max": 0.36, "early_b_end": 29,
            "t_jerk_beta": 0.85, "t_b_range": (18, 45),
        }),
        ("fixed_loop_k2", "FIXED Yan2026 Jerk Loop Guid g=0.65 (B28-37)", {
            "loop_range": (28, 37), "loop_k": 2, "loop_lam": 1.0, "loop_guid": 0.65,
        }),
        ("fixed_unsharp_dh", "FIXED Zero-Cost Temporal Δh Unsharp b=0.35 (B32-45)", {
            "unsharp_range": (32, 45), "unsharp_beta": 0.35,
        }),
        ("grand_fixed_combo", "★ Grand Fixed Synergy: Tok-MicroDeRoPE + HW0.25 + Δh + Loop", {
            "early_sp_jerk": 0.25, "early_p_max": 0.36, "early_b_end": 27,
            "t_tok_beta": 0.80, "t_b_range": (18, 45),
            "loop_range": (28, 33), "loop_k": 2, "loop_lam": 1.0, "loop_guid": 0.55,
            "unsharp_range": (34, 45), "unsharp_beta": 0.30,
        }),
    ]

    results: dict[str, Any] = {"part66a_base25s_480p": {}, "part66b_base25s_hd768p": {}}

    # ==================== PART 66A: 480p NORMAL 25-STEP BASE H3 ====================
    print("\n================ PART 66A: Normal 25s Base H3 1-Pass Virtual Micro-DeRoPE Pareto ================", flush=True)
    for pk, pinfo in PROMPTS.items():
        results["part66a_base25s_480p"][pk] = {}
        for akey, albl, acfg in arms_66a:
            if check_ram_gb() < 15.0:
                raise RuntimeError(f"RAM guard triggered: {check_ram_gb():.1f} GiB")
            mp4 = vid_dir / f"b25_480__{pk}__{akey}.mp4"
            if mp4.exists():
                results["part66a_base25s_480p"][pk][akey] = {"label": albl, "mp4": str(mp4.relative_to(turbo_out)), "wall_s": 0.0}
                continue
            mp_arm = build_hooked_model_v2(base_unshifted, acfg)
            fr, aud, dt = render_clip(mp_arm, conds_480[pk], pinfo["seed"], WIDTH, HEIGHT)
            write_mp4(fr, aud, mp4, FPS)
            results["part66a_base25s_480p"][pk][akey] = {"label": albl, "mp4": str(mp4.relative_to(turbo_out)), "wall_s": round(dt, 2)}
            print(f"  [66A] {pk:22s} | {akey:20s} | {dt:5.1f}s | RAM={check_ram_gb():.1f}G", flush=True)
            del mp_arm, fr, aud

    # ==================== PART 66B: NATIVE HD 1280x704 (768p) NORMAL 25-STEP BASE H3 ====================
    hd_arms: list[tuple[str, str, dict[str, Any]]] = [
        ("hd_normal", "HD 768p Baseline: Normal 1-Pass (0 Hooks)", {}),
        ("hd_vderope_tok", "★ HD 768p: Per-Token Virtual Micro-DeRoPE t=0.80 (+1s!)", {"t_tok_beta": 0.80, "t_b_range": (16, 45)}),
        ("hd_dual_rope", "★ HD 768p: Tuned Dual-Phase RoPE (HW 0.25 + T 0.70, +1s!)", {
            "early_sp_jerk": 0.25, "early_p_max": 0.36, "early_b_end": 29,
            "t_jerk_beta": 0.70, "t_b_range": (18, 45),
        }),
        ("hd_grand_combo", "★ HD 768p: Grand Fixed Synergy (Tok-DeRoPE + HW + Δh + Loop)", {
            "early_sp_jerk": 0.25, "early_p_max": 0.36, "early_b_end": 27,
            "t_tok_beta": 0.80, "t_b_range": (18, 45),
            "loop_range": (28, 33), "loop_k": 2, "loop_lam": 1.0, "loop_guid": 0.55,
            "unsharp_range": (34, 45), "unsharp_beta": 0.30,
        }),
    ]
    print("\n================ PART 66B: NATIVE HD 1280x704 (768p) Normal 25s Base H3 ================", flush=True)
    for pk in hd_prompts:
        results["part66b_base25s_hd768p"][pk] = {}
        for akey, albl, acfg in hd_arms:
            if check_ram_gb() < 15.0:
                raise RuntimeError(f"RAM guard triggered: {check_ram_gb():.1f} GiB")
            mp4 = vid_dir / f"b25_hd768__{pk}__{akey}.mp4"
            if mp4.exists():
                results["part66b_base25s_hd768p"][pk][akey] = {"label": albl, "mp4": str(mp4.relative_to(turbo_out)), "wall_s": 0.0}
                continue
            mp_arm = build_hooked_model_v2(base_unshifted, acfg)
            fr, aud, dt = render_clip(mp_arm, conds_hd[pk], PROMPTS[pk]["seed"], HD_WIDTH, HD_HEIGHT)
            write_mp4(fr, aud, mp4, FPS)
            results["part66b_base25s_hd768p"][pk][akey] = {"label": albl, "mp4": str(mp4.relative_to(turbo_out)), "wall_s": round(dt, 2)}
            print(f"  [66B-HD] {pk:22s} | {akey:18s} | {dt:5.1f}s | RAM={check_ram_gb():.1f}G", flush=True)
            del mp_arm, fr, aud

    del base_unshifted, vvae, avae
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== Scoring Exp 66A+B & Building Burst + 1:1 Peak-Jerk Zoom Crop Sheets ===", flush=True)
    dino = DinoScorer(device="cuda:0")
    e63_vids = turbo_out / "exp63_h3_1pass_antispaghetti" / "videos"
    e33_vids = turbo_out / "exp33_h3_temporal_derope" / "videos"

    # Score Part 66A (480p) anchored on Exp 63 ctrl_normal
    for pk, pinfo in PROMPTS.items():
        ctrl_f = read_mp4_frames(e63_vids / f"base25s__{pk}__ctrl_normal.mp4", WIDTH, HEIGHT)
        peak_f, burst_idxs, bbox = find_peak_burst_and_bbox(ctrl_f, count=6, step=2, crop_sz=256)
        col_labels = [f"f{fi:02d}" for fi in burst_idxs]
        rows_full, rows_crop = [], []

        if pinfo.get("exp33_ref"):
            ref_mp4 = e33_vids / f"{pk}_base_25s_derope.mp4"
            if ref_mp4.exists():
                rf = read_mp4_frames(ref_mp4, WIDTH, HEIGHT)
                rm = score_clip(rf, burst_idxs, bbox, dino)
                results["part66a_base25s_480p"][pk]["ref_exp33_derope"] = {"label": "Gold Ref: 2-Pass DeRoPE (200.7s)", **rm}
                rlbl = f"★ Gold Ref: 2-Pass DeRoPE (200.7s)\nBurstL={rm['burst_lapRMS']} CropL={rm['crop_lapRMS']} tCos={rm['tCos']}"
                rows_full.append((rlbl, [Image.fromarray(rf[i]) for i in burst_idxs]))
                rows_crop.append((rlbl, [Image.fromarray(rf[i]).crop(bbox) for i in burst_idxs]))

        cm = score_clip(ctrl_f, burst_idxs, bbox, dino)
        results["part66a_base25s_480p"][pk]["ctrl_normal"] = {"label": "Baseline: Normal 1-Pass (34.8s)", **cm}
        clbl = f"Baseline: Normal 1-Pass (34.8s)\nBurstL={cm['burst_lapRMS']} CropL={cm['crop_lapRMS']} Mot={cm['motion_L1']} tCos={cm['tCos']}"
        rows_full.append((clbl, [Image.fromarray(ctrl_f[i]) for i in burst_idxs]))
        rows_crop.append((clbl, [Image.fromarray(ctrl_f[i]).crop(bbox) for i in burst_idxs]))

        for akey, albl, _ in arms_66a:
            fr = read_mp4_frames(vid_dir / f"b25_480__{pk}__{akey}.mp4", WIDTH, HEIGHT)
            m = score_clip(fr, burst_idxs, bbox, dino)
            rec = results["part66a_base25s_480p"][pk][akey]
            rec.update(m)
            ws = rec.get("wall_s", 0.0)
            rlbl = f"{albl} ({ws:.1f}s)\nBurstL={m['burst_lapRMS']} CropL={m['crop_lapRMS']} Mot={m['motion_L1']} tCos={m['tCos']}"
            rows_full.append((rlbl, [Image.fromarray(fr[i]) for i in burst_idxs]))
            rows_crop.append((rlbl, [Image.fromarray(fr[i]).crop(bbox) for i in burst_idxs]))
            print(f"  [66A|{pk[:12]:12s}] {akey:18s} | {ws:5.1f}s | BurstL={m['burst_lapRMS']:5.2f} | CropL={m['crop_lapRMS']:5.2f} | tCos={m['tCos']:.4f}", flush=True)

        save_strip_sheet(rows_full, col_labels, out_dir / f"exp66a_480p_{pk}_burst.jpg",
                         f"Exp 66A (Normal 25s Base H3) · 1-Pass Virtual Micro-DeRoPE Pareto | {pk} (Peak f{peak_f})")
        save_strip_sheet(rows_crop, col_labels, out_dir / f"exp66a_480p_{pk}_crop1to1.jpg",
                         f"Exp 66A (Normal 25s Base H3) · 1:1 Peak-Jerk Crop {bbox} | {pk}", tw=256, th=256)

    # Score Part 66B (Native HD 1280x704!)
    for pk in hd_prompts:
        ctrl_f = read_mp4_frames(vid_dir / f"b25_hd768__{pk}__hd_normal.mp4", HD_WIDTH, HD_HEIGHT)
        peak_f, burst_idxs, bbox = find_peak_burst_and_bbox(ctrl_f, count=6, step=2, crop_sz=360)
        col_labels = [f"f{fi:02d}" for fi in burst_idxs]
        rows_full, rows_crop = [], []
        for akey, albl, _ in hd_arms:
            fr = read_mp4_frames(vid_dir / f"b25_hd768__{pk}__{akey}.mp4", HD_WIDTH, HD_HEIGHT)
            m = score_clip(fr, burst_idxs, bbox, dino)
            rec = results["part66b_base25s_hd768p"][pk][akey]
            rec.update(m)
            ws = rec.get("wall_s", 0.0)
            rlbl = f"{albl} ({ws:.1f}s)\nBurstL={m['burst_lapRMS']} CropL={m['crop_lapRMS']} Mot={m['motion_L1']} tCos={m['tCos']}"
            rows_full.append((rlbl, [Image.fromarray(fr[i]) for i in burst_idxs]))
            rows_crop.append((rlbl, [Image.fromarray(fr[i]).crop(bbox) for i in burst_idxs]))
            print(f"  [66B-HD|{pk[:12]:12s}] {akey:16s} | {ws:5.1f}s | BurstL={m['burst_lapRMS']:5.2f} | CropL={m['crop_lapRMS']:5.2f} | tCos={m['tCos']:.4f}", flush=True)
        save_strip_sheet(rows_full, col_labels, out_dir / f"exp66b_hd768p_{pk}_burst.jpg",
                         f"Exp 66B (Native HD 1280x704 25s Base H3) · 1-Pass Virtual Micro-DeRoPE | {pk} (Peak f{peak_f})", tw=320, th=176)
        save_strip_sheet(rows_crop, col_labels, out_dir / f"exp66b_hd768p_{pk}_crop1to1.jpg",
                         f"Exp 66B (Native HD 1280x704) · 1:1 Peak-Jerk Zoom Crop {bbox} | {pk}", tw=300, th=300)

    (out_dir / "exp66ab_metrics.json").write_text(json.dumps(results, indent=2))
    print(f"\n[DONE] Exp 66A+B finished in {time.perf_counter() - t0_all:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
