#!/usr/bin/env python3
"""Exp 74 — Fast Swordswoman Lab II: 1-Stage TTC Dream Combo, 3-Anchor 2x Wide Zero-Smear Burst,
& Zero-Training Static 8fps/12fps "On-Threes / On-Twos" Anime-Clock 1-Pass Probes!

Zero baseline regens (reuses verified Exp 71 ctrl_normal + cached Dual-Shift Pass-1 = 0.0s wasted!).
Runs in ~6.5-7.5 min total on GPU 1 via `slot_broker.py wrap --ram-gb 14 --gpu 1`.

Arms:
  1. arm1_1stage_reroll_antientropy_causal : 1-Stage TTC Dream Combo (0 MB, NO dilation!):
                                             Pins ONLY crisp 1f singleton anchors (k%5==0) + static BG,
                                             re-rolls hot 4f tokens from sigma=0.96 with GENTLE
                                             Anti-Entropy Self-Guidance (+0.55 anchor, zero ribbon teleport!)
                                             + Causal-Early (B8-24) Anti-InstaFlip!
  2. arm2_surg17f_1f_only_pose_locked      : Stage-2 1x-Only Surgical 17f 4x V2 (f34..f51, inject=0.96):
                                             Same Exp 73 Arm 4 winner (CropL 26.99!) with stronger early
                                             low-pass pose arc (alpha=0.50, pool_k=5, sigma>0.78) to preserve
                                             the inverted cartwheel pose while keeping 100% zero-smear 1x pixels!
  3. arm3_surg34f_3anchor_2x_wide_dyrope   : ★ NOVEL 3-Anchor Wide 35f (f17..f51) @ 2x Uniform H3DyRoPE!
                                             Exact mathematical grid alignment: holds=[2]*34+[5]=73f maps
                                             f17 -> dil f0 (k=0, 1f!), f34 -> dil f34 (k=10, 1f!), and
                                             f51 -> dil f68 (k=20, 1f!) — ALL THREE crisp 1x anchors land
                                             EXACTLY on 1f singleton slots! Zero-smear interior (inject=0.95)
                                             covering the ENTIRE cartwheel in ONE 73f clip (~60s)!
  4. arm4_static_anime_8fps_1pass          : ★ Backlog Probe A (0 MB, +0% tokens!): Static 8fps "On-Threes"
                                             1-Pass Anime Clock (73f = 22 tokens, uniform t_rope *= 0.36 +
                                             Dual-Shift Heun -> extract 1 crisp cel per token -> 3x hold to 24fps!).
  5. arm5_static_anime_12fps_1pass         : ★ Backlog Probe B (0 MB, 1.6x tokens!): Static 12fps "On-Twos"
                                             Sakuga 1-Pass Anime Clock (121f = 36 tokens = 12 unique cels/sec,
                                             uniform t_rope *= 0.58 + Dual-Shift Heun -> 1 cel/token -> 2x hold!).
"""
from __future__ import annotations

import gc
import importlib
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
import torch.nn.functional as F

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

STUDY_DIR = Path(__file__).resolve().parent
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))

from moss_turbo_pipe import env_path  # noqa: E402
from metrics import DinoScorer  # noqa: E402
import exp63_h3_1pass_antispaghetti as e63  # noqa: E402
import exp69_h3_roundtrip_upscale_hybrid as e69  # noqa: E402
import exp71_h3_xray_guided_interventions as e71  # noqa: E402
import exp72_h3_test_time_compute as e72  # noqa: E402
import exp73_h3_swordswoman_ttc_and_1f_anchor_lab as e73  # noqa: E402

COMFY_ROOT = env_path("DETANGLE_COMFYUI")
if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))

import comfy.model_management as mm  # noqa: E402
import comfy.nested_tensor  # noqa: E402
import comfy.samplers  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
from comfy.ldm.minimax.model import rope_rotation_table  # noqa: E402
import comfy_extras.nodes_audio as n_aud  # noqa: E402
import comfy_extras.nodes_custom_sampler as n_cs  # noqa: E402
from comfy_extras.nodes_minimax_h3 import _empty_av_latent  # noqa: E402
import folder_paths  # noqa: E402
import nodes as core_nodes  # noqa: E402


WIDTH = 832
HEIGHT = 480
LENGTH = 73
FPS = 24


def attach_uniform_temporal_rope_scale(base_mp, t_scale: float = 0.58):
    """Zero-weight Static Uniform Temporal RoPE Scaling across all 50 H3 blocks!

    Unlike non-uniform H3TrueClock (which causes off-distribution seam flash at hold transitions),
    a single constant multiplier on video `pos[:, 0]` preserves exact grid uniformity so every
    latent token naturally renders ONE crisp static anime cel at real-time speed!
    """
    mp = base_mp.clone()
    dm = mp.model.diffusion_model
    cache: dict[str, Any] = {}

    for bi in range(len(dm.blocks)):
        def make_patch(b_idx: int):
            def patch_fn(args, extra):
                if b_idx == 0:
                    layout = args["layout"]
                    h = args["img"]
                    va, vb, _T, _H, _W = e63._find_video_seg(layout)
                    key = (va, vb, h.device, h.dtype)
                    if cache.get("key") != key:
                        pos = layout.position_ids.to(torch.float32).to(h.device).clone()
                        pos[va:vb, 0] = pos[va:vb, 0] * float(t_scale)
                        inv = mm.cast_to(dm.rope.inv_freq, device=h.device)
                        per_axis = pos.unsqueeze(-1) * inv.view(1, 1, -1)
                        t_f, h_f, w_f = per_axis.unbind(dim=1)
                        half = torch.cat((t_f, h_f, w_f), dim=-1)
                        cache["rope"] = rope_rotation_table(torch.cat((half, half), dim=-1), h.dtype)
                        cache["key"] = key
                return extra["original_block"]({**args, "rope_freqs": cache["rope"]})
            return patch_fn
        mp.set_model_patch_replace(make_patch(bi), "dit", "double_block", bi)
    return mp


def extract_token_center_cels(u8_clip: np.ndarray, target_len: int = 73) -> np.ndarray:
    """Sample exactly ONE crisp center frame from each (1, 4, 4, 4, 4) H3 VAE token slot,
    then hold each unique anime drawing evenly across `target_len` (on-twos / on-threes)!"""
    n_f = len(u8_clip)
    # Build exact (1, 4, 4, 4, 4) token spans covering [0..n_f-1]
    cels: list[np.ndarray] = []
    idx = 0
    tok_i = 0
    while idx < n_f:
        span = 1 if (tok_i % 5 == 0) else 4
        end = min(n_f, idx + span)
        mid = idx + (end - idx) // 2
        cels.append(u8_clip[mid])
        idx = end
        tok_i += 1
    n_cels = len(cels)
    # Map each output frame j in [0..target_len-1] to cel floor(j * n_cels / target_len) (clean step hold!)
    out = np.stack([cels[min(n_cels - 1, int(j * n_cels // target_len))] for j in range(target_len)], axis=0)
    return out


@torch.no_grad()
def run_1stage_reroll_with_antientropy(
    mp_dual,
    mode_box: dict[str, str],
    cond,
    seed: int,
    cached_p1_samples,
    cached_p1_dt: float,
    reroll_sigma: float = 0.96,
    reroll_steps: int = 18,
    guide_scale: float = 0.55,
) -> tuple[dict, float]:
    """1-Stage TTC Dream Combo:
    Pin ONLY 1f singleton anchors (k%5==0) + static BG (noise_mask=0), throw away 96% of smeared 4f
    interior, and re-solve with GENTLE Anti-Entropy Self-Guidance (v_sharp + w*(v_sharp - v_diffuse))!
    """
    zv, za = cached_p1_samples.unbind()
    mask_v = e72.build_4f_hot_restart_mask(zv.detach().cpu(), min_mask=0.0, max_mask=1.0)
    mask_v = torch.where(mask_v > 0.25, torch.ones_like(mask_v), mask_v)
    for k in range(zv.shape[2]):
        if k % 5 == 0:
            mask_v[:, :, k] = 0.0
    mask_a = torch.zeros((1, 1, za.shape[2], za.shape[3]), dtype=torch.float32)

    u = np.linspace(1.0, 0.0, reroll_steps + 1, dtype=np.float64)
    w_s = 1.0 / (1.0 + np.exp(-8.0 * (u - 0.55)))
    sh = 4.0 + 5.0 * w_s
    sub = reroll_sigma * ((sh * u) / (1.0 + (sh - 1.0) * u))
    sub[0] = reroll_sigma
    sub[-1] = 0.0
    sig_re = torch.tensor(sub, dtype=torch.float32)

    lat_in = {
        "samples": cached_p1_samples,
        "noise_mask": comfy.nested_tensor.NestedTensor((mask_v.to(zv.dtype), mask_a.to(za.dtype))),
    }
    guider = n_cs.BasicGuider.execute(model=mp_dual, conditioning=cond).result[0]
    noise1 = n_cs.RandomNoise.execute(noise_seed=seed + 777).result[0]

    def sample_ae_heun(model_s, x, sigs, extra_args=None, callback=None, disable=None):
        extra_args = {} if extra_args is None else extra_args
        s_in = x.new_ones([x.shape[0]])
        total = len(sigs) - 1
        for i in range(total):
            sig = sigs[i]
            sig_next = sigs[i + 1]
            sval = float(sig.item())
            mode_box["mode"] = "sharp"
            den_s = model_s(x, sig * s_in, **extra_args)
            if 0.22 <= sval <= 0.92 and guide_scale > 0.0:
                mode_box["mode"] = "diffuse"
                den_d = model_s(x, sig * s_in, **extra_args)
                mode_box["mode"] = "sharp"
                u_w = (sval - 0.22) / 0.70
                w = guide_scale * math.sin(math.pi * max(0.0, min(1.0, u_w)))
                diff_t = den_s - den_d
                vn = den_s.float().norm(dim=-1, keepdim=True).clamp(min=1.0)
                dn = diff_t.float().norm(dim=-1, keepdim=True).clamp(min=1e-5)
                sc = (0.30 * vn / dn).clamp(max=1.0).to(den_s.dtype)
                denoised = den_s + w * diff_t * sc
            else:
                denoised = den_s
            if callback is not None:
                callback({"x": x, "i": i, "sigma": sig, "sigma_hat": sig, "denoised": denoised})
            d = (x - denoised) / sig.clamp(min=1e-6)
            x = x + d * (sig_next - sig)
        return x

    samp_ae = comfy.samplers.KSAMPLER(sample_ae_heun)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out_lat, _ = n_cs.SamplerCustomAdvanced.execute(
        noise=noise1, guider=guider, sampler=samp_ae, sigmas=sig_re, latent_image=lat_in,
    ).result
    torch.cuda.synchronize()
    dt = float(cached_p1_dt) + (time.perf_counter() - t0)
    print(f"    [1-Stage Dream Re-Roll+AE] {reroll_steps}st ({dt:.1f}s total incl P1={cached_p1_dt:.1f}s)", flush=True)
    return out_lat, dt


@torch.no_grad()
def run_surgical_34f_3anchor_2x_dyrope(
    mp,
    cond,
    vvae,
    motion_mod,
    u8_p1: np.ndarray,
    seed: int,
    a0: int = 17,
    a_mid: int = 34,
    a1: int = 51,
    inject_sigma: float = 0.95,
    n_steps: int = 18,
    lowpass_hint_alpha: float = 0.38,
) -> tuple[np.ndarray, float]:
    """★ NOVEL 3-Anchor Wide 35-Frame (f17..f51) @ 2x Uniform H3DyRoPE Zero-Smear Refiner!

    Exact H3 grid alignment:
      35 world frames [f17..f51] dilated with holds = [2]*34 + [5] = 73 frames (1 legal clip!):
        - f17 -> dil f0  -> token k=0  (EXACT 1f singleton anchor!)
        - f34 -> dil f34 -> token k=10 (EXACT 1f singleton anchor!)
        - f51 -> dil f68 -> token k=20 (EXACT 1f singleton anchor!)
      Pins ALL THREE crisp 1x anchors (noise_mask=0 on tokens 0, 10, 20, 21), uses piecewise linear
      endpoint blend (ZERO smeared 4f pixels in init!), gentle early low-pass pose arc (alpha=0.38),
      and official H3DyRoPE 2x physical clock -> covers the ENTIRE cartwheel in 1 single 73f clip (~60s)!
    """
    win_u8 = u8_p1[a0 : a1 + 1]  # [35, H, W, 3]
    holds_35 = [2] * 34 + [5]    # sum = 68 + 5 = 73 exact!
    hold_map_json = json.dumps({"holds": holds_35})

    dil_p1_list = []
    for i, rep in enumerate(holds_35):
        for _ in range(rep):
            dil_p1_list.append(win_u8[i])
    dil_p1_u8 = np.stack(dil_p1_list, axis=0)  # [73, H, W, 3]

    # Zero-smear piecewise-linear init strictly between crisp 1f anchors f17 (0), f34 (34), f51 (68..72)!
    f0 = win_u8[0].astype(np.float32)
    fm = win_u8[a_mid - a0].astype(np.float32)
    f2 = win_u8[-1].astype(np.float32)
    dil_init_list = []
    for idx in range(73):
        if idx == 0:
            fr = f0
        elif idx < 34:
            al = float(idx) / 34.0
            fr = (1.0 - al) * f0 + al * fm
        elif idx == 34:
            fr = fm
        elif idx < 68:
            al = float(idx - 34) / 34.0
            fr = (1.0 - al) * fm + al * f2
        else:
            fr = f2
        dil_init_list.append(fr.round().clip(0, 255).astype(np.uint8))
    dil_init_u8 = np.stack(dil_init_list, axis=0)

    vae_enc = core_nodes.VAEEncode()
    vae_dec = core_nodes.VAEDecode()
    n_v2v = motion_mod.H3V2VInit()
    n_dyrope = motion_mod.H3DyRoPE()

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    dil_vlat = vae_enc.encode(vae=vvae, pixels=torch.from_numpy(dil_init_u8.astype(np.float32) / 255.0))[0]
    v2v_lat = n_v2v.build(samples=dil_vlat)[0]
    zv, za = v2v_lat["samples"].unbind()
    mv = torch.ones((1, 1, zv.shape[2], zv.shape[3], zv.shape[4]), dtype=zv.dtype)
    # Pin ALL THREE exact 1f singleton anchors: k=0 (f17), k=10 (f34), k=20..last (f51)!
    mv[:, :, 0] = 0.0
    if zv.shape[2] > 10:
        mv[:, :, 10] = 0.0
    if zv.shape[2] > 20:
        mv[:, :, 20:] = 0.0
    else:
        mv[:, :, -1] = 0.0
    ma = torch.ones((1, 1, za.shape[2], za.shape[3]), dtype=za.dtype)
    v2v_lat["noise_mask"] = comfy.nested_tensor.NestedTensor((mv, ma))

    mp_run = mp
    if lowpass_hint_alpha > 0.0:
        z_p1_dil = vae_enc.encode(vae=vvae, pixels=torch.from_numpy(dil_p1_u8.astype(np.float32) / 255.0))[0]["samples"].detach().cpu()
        hold_per_tok = torch.full((z_p1_dil.shape[2],), 2.0, dtype=torch.float32)
        mp_run = e69.apply_lowfreq_prior_anchor(
            mp_run, z_p1_dil, hold_per_tok, sigma_min=0.80, alpha_base=lowpass_hint_alpha, pool_k=5,
        )
        del z_p1_dil

    base_samp = e72.make_tail_heun_sampler(heun_sigma_thresh=0.72)
    mp_dy, samp_dy, rep_dy = n_dyrope.wrap(
        model=mp_run, sampler=base_samp, hold_map=hold_map_json,
        mode="fade_physical_blocks", block_lo=0, block_hi=49, fade_end=0.55,
    )

    u = np.linspace(1.0, 0.0, n_steps + 1, dtype=np.float64)
    w_s = 1.0 / (1.0 + np.exp(-8.0 * (u - 0.55)))
    sh = 4.5 + 7.5 * w_s
    sub = inject_sigma * ((sh * u) / (1.0 + (sh - 1.0) * u))
    sub[0] = inject_sigma
    sub[-1] = 0.0
    sig_ref = torch.tensor(sub, dtype=torch.float32)

    noise_obj = n_cs.RandomNoise.execute(noise_seed=seed + 919).result[0]
    guider = n_cs.BasicGuider.execute(model=mp_dy, conditioning=cond).result[0]
    out_lat, _ = n_cs.SamplerCustomAdvanced.execute(
        noise=noise_obj, guider=guider, sampler=samp_dy, sigmas=sig_ref, latent_image=v2v_lat,
    ).result
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    rec_dil = vae_dec.decode(vae=vvae, samples=out_lat)[0]
    rec_u8 = (rec_dil.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    # Recover 1st frame of each 2x pair (0, 2, 4, ..., 66, and 68 for f51!)
    rec_35 = np.stack([rec_u8[min(72, 2 * i)] for i in range(35)], axis=0)
    out_u8 = u8_p1.copy()
    out_u8[a0 + 1 : a1] = rec_35[1:34]
    out_u8[a_mid] = u8_p1[a_mid]  # Keep exact crisp middle 1f anchor f34!
    del dil_vlat, v2v_lat, out_lat, rec_dil
    mm.soft_empty_cache()
    print(f"    [3-Anchor 35f @ 2x DyRoPE] f{a0}/f{a_mid}/f{a1} pinned (k=0,10,20!) | +{dt:.1f}s", flush=True)
    return out_u8, dt


def main() -> None:
    t0_all = time.perf_counter()
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    out_dir = turbo_out / "exp74_h3_1stage_dream_and_anime_clock"
    vid_dir = out_dir / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    print(f"[SYS] Start Exp 74 Swordswoman Lab II (1-Stage Dream + 3-Anchor 2x + Static Anime Clock) | Mem={e63.check_ram_gb():.1f}G", flush=True)
    render_mod, _ = e63.load_mainodes_dials_and_render(COMFY_ROOT)
    motion_mod = importlib.import_module("mai_root.motion")

    unet_path = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    vvae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_video_vae_fp16.safetensors")
    avae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_audio_vae_fp32.safetensors")

    base_model = comfy.sd.load_diffusion_model(unet_path)
    vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vvae_path))
    avae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(avae_path))
    vae_dec = core_nodes.VAEDecode()

    sig_dual25 = e71.build_dual_shift_sigmas(25, s_hi=12.0, s_lo=4.5, split_frac=0.40)
    cond_dir = turbo_out / "exp63_h3_1pass_antispaghetti/cond_cache"
    pk = "swordswoman_cartwheel"
    seed = 20260813
    cond = torch.load(cond_dir / f"{pk}.pt", map_location="cpu", weights_only=False)
    dino = DinoScorer(device=torch.device("cuda:0"))
    sampler_heun = e72.make_tail_heun_sampler(heun_sigma_thresh=0.88)

    # 0. ZERO-REGEN BASELINE CACHE!
    e71_ctrl_mp4 = turbo_out / "exp71_h3_xray_guided_interventions/videos/base25s__swordswoman_cartwheel__ctrl_normal.mp4"
    u8_ctrl = e63.read_mp4_frames(e71_ctrl_mp4, WIDTH, HEIGHT)[:LENGTH]
    dt_ctrl = 38.35
    peak_f, burst, bbox = e63.find_peak_burst_and_bbox(u8_ctrl, count=6, step=2, crop_sz=256)

    ds_cache_pt = turbo_out / "_swordswoman_base25s_cache/dual_shift_12_4p5_p1.pt"
    c_ds = torch.load(ds_cache_pt, map_location="cpu", weights_only=False)
    lat_ds_samples = comfy.nested_tensor.NestedTensor((c_ds["samples_v"], c_ds["samples_a"]))
    u8_ds, aud_ds, dt_ds = c_ds["u8"], c_ds["aud"], float(c_ds["dt"])
    print(f"  [CACHE HIT] ctrl_normal (38.35s) + Dual-Shift P1 ({dt_ds:.1f}s) loaded in 0.0s!", flush=True)

    arms_out: dict[str, Any] = {}
    strip_rows: list[tuple[str, list[Image.Image]]] = []
    crop_rows: list[tuple[str, list[Image.Image]]] = []

    ref_mp4 = turbo_out / f"exp33_h3_temporal_derope/videos/{pk}_base_25s_derope.mp4"
    if ref_mp4.exists():
        u8_ref = e63.read_mp4_frames(ref_mp4, WIDTH, HEIGHT)[:LENGTH]
        m_ref = e63.score_clip(u8_ref, burst, bbox, dino)
        m_ref["spin_min_vel_cos"] = e73.compute_spin_chirality_continuity(u8_ref, burst, bbox)
        arms_out["ref_exp33_derope"] = m_ref
        strip_rows.append((f"Gold Ref: 2-Pass DeRoPE (200.7s)\nBurstL {m_ref['burst_lapRMS']:.1f} | CropL {m_ref['crop_lapRMS']:.1f}", [Image.fromarray(u8_ref[i]) for i in burst]))
        crop_rows.append((f"Gold Ref: 2-Pass DeRoPE (200.7s)\nCropL {m_ref['crop_lapRMS']:.1f} | tCos {m_ref['tCos']:.3f}", [Image.fromarray(u8_ref[i]).crop(bbox) for i in burst]))

    m_ctrl = e63.score_clip(u8_ctrl, burst, bbox, dino)
    m_ctrl["spin_min_vel_cos"] = e73.compute_spin_chirality_continuity(u8_ctrl, burst, bbox)
    m_ctrl.update({"label": "Baseline: Normal 1-Pass Base 25s (Cached)", "mp4": "exp71_h3_xray_guided_interventions/videos/base25s__swordswoman_cartwheel__ctrl_normal.mp4", "wall_s": dt_ctrl, "overhead_pct": 0.0, "peak_frame": int(peak_f)})
    arms_out["ctrl_normal"] = m_ctrl
    strip_rows.append((f"Baseline: Normal 1-Pass (cached)\n38.4s (+0%) | BurstL {m_ctrl['burst_lapRMS']:.1f} | CropL {m_ctrl['crop_lapRMS']:.1f}", [Image.fromarray(u8_ctrl[i]) for i in burst]))
    crop_rows.append((f"Baseline: Normal 1-Pass (cached)\n38.4s (+0%) | CropL {m_ctrl['crop_lapRMS']:.1f} | tCos {m_ctrl['tCos']:.3f}", [Image.fromarray(u8_ctrl[i]).crop(bbox) for i in burst]))

    def record(ak: str, lbl: str, u8: np.ndarray, aud, wall_s: float, extra: dict | None = None):
        mp4_p = vid_dir / f"base25s__{pk}__{ak}.mp4"
        e63.write_mp4(u8, aud, mp4_p, fps=FPS)
        m = e63.score_clip(u8, burst, bbox, dino)
        m["spin_min_vel_cos"] = e73.compute_spin_chirality_continuity(u8, burst, bbox)
        pct = 100.0 * (wall_s - dt_ctrl) / max(1e-5, dt_ctrl)
        m.update({
            "label": lbl,
            "mp4": f"exp74_h3_1stage_dream_and_anime_clock/videos/{mp4_p.name}",
            "wall_s": round(wall_s, 2),
            "overhead_pct": round(pct, 1),
            "peak_frame": int(peak_f),
        })
        if extra:
            m.update(extra)
        arms_out[ak] = m
        print(
            f"  [{ak:36s}] {wall_s:5.1f}s ({pct:+5.1f}%) | BurstL={m['burst_lapRMS']:5.2f} CropL={m['crop_lapRMS']:5.2f} "
            f"FullL={m['full_lapRMS']:5.2f} Mot={m['motion_L1']:.2f} tCos={m['tCos']:.4f} SpinCos={m['spin_min_vel_cos']:+.3f}",
            flush=True,
        )
        strip_rows.append((f"{lbl}\n{wall_s:.1f}s ({pct:+.0f}%) | BurstL {m['burst_lapRMS']:.1f} | CropL {m['crop_lapRMS']:.1f}", [Image.fromarray(u8[i]) for i in burst]))
        crop_rows.append((f"{lbl}\n{wall_s:.1f}s ({pct:+.0f}%) | CropL {m['crop_lapRMS']:.1f} | tCos {m['tCos']:.3f}", [Image.fromarray(u8[i]).crop(bbox) for i in burst]))

    @torch.no_grad()
    def sample_clip_len(mp, length_f: int, sigs, samp):
        lat_init, _ = _empty_av_latent(WIDTH, HEIGHT, length_f)
        noise_obj = n_cs.RandomNoise.execute(noise_seed=seed).result[0]
        guider = n_cs.BasicGuider.execute(model=mp, conditioning=cond).result[0]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_lat, _ = n_cs.SamplerCustomAdvanced.execute(
            noise=noise_obj, guider=guider, sampler=samp, sigmas=sigs, latent_image=lat_init,
        ).result
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        imgs = vae_dec.decode(vae=vvae, samples=out_lat)[0]
        u8 = (imgs.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)[:length_f]
        del imgs, out_lat
        mm.soft_empty_cache()
        return u8, dt

    # 1. Arm 1: 1-Stage TTC Dream Combo (1f-Only 0.96 Re-Roll + GENTLE Anti-Entropy Self-Guidance, NO ribbon teleport!)
    mode_box = {"mode": "sharp"}
    mp_gentle_ae = e73._make_moving_attention_patch(
        block_lo=20, block_hi=36, mode="sharp",
        anchor_bias=0.55, text_bias=0.55, neighbor4f_pen=-0.45, hot_temp=0.88, diffuse_temp=1.45,
        p_range=(0.08, 0.92), mode_box=mode_box,
    )(base_model)
    lat1, dt1 = run_1stage_reroll_with_antientropy(
        mp_gentle_ae, mode_box, cond, seed, lat_ds_samples, dt_ds, reroll_sigma=0.96, reroll_steps=18, guide_scale=0.55,
    )
    del mp_gentle_ae
    mm.soft_empty_cache()
    with torch.no_grad():
        imgs1 = vae_dec.decode(vae=vvae, samples=lat1)[0]
    u8_1 = (imgs1.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)[:LENGTH]
    del imgs1, lat1
    mm.soft_empty_cache()
    record("arm1_1stage_reroll_antientropy", "★ 1-Stage Dream (0 MB, NO Dil!): 1f-Only 0.96 Re-Roll + Gentle Anti-Entropy", u8_1, aud_ds, dt1)

    # 2. Arm 2: Stage-2 1x-Only Surg 17f 4x V2 (f34&f51 ONLY, inject=0.96 + Stronger Low-Pass Pose Arc alpha=0.50!)
    u8_2, dt2_ref, _win2 = e73.run_surgical_17f_dyrope_burst(
        base_model, cond, vvae, motion_mod, u8_ds, seed,
        inject_sigma=0.96, n_steps=18, zero_smear_interp=True, lowpass_hint_alpha=0.50,
    )
    record("arm2_surg17f_1f_only_pose_locked", "★ Stage-2 1x-Only V2: Surg 17f 4x DyRoPE (f34&f51, alpha=0.50 Pose Arc!)", u8_2, aud_ds, dt_ds + dt2_ref)

    # 3. Arm 3: ★ NOVEL 3-Anchor Wide 35f (f17/f34/f51 -> EXACT 1f slots k=0,10,20!) @ 2x Uniform H3DyRoPE!
    u8_3, dt3_ref = run_surgical_34f_3anchor_2x_dyrope(
        base_model, cond, vvae, motion_mod, u8_ds, seed,
        a0=17, a_mid=34, a1=51, inject_sigma=0.95, n_steps=18, lowpass_hint_alpha=0.38,
    )
    record("arm3_surg34f_3anchor_2x_wide", "★ NOVEL 3-Anchor Wide 35f (f17/34/51 -> k=0,10,20!) @ 2x DyRoPE Zero-Smear!", u8_3, aud_ds, dt_ds + dt3_ref)

    # 4. Arm 4: ★ Backlog Probe A — Static 8fps "On-Threes" 1-Pass Anime Clock (73f = 22 tokens = +0% tokens, 0 MB!)
    mp_8fps = attach_uniform_temporal_rope_scale(base_model, t_scale=0.36)
    u8_4_raw, dt4 = sample_clip_len(mp_8fps, 73, sig_dual25, sampler_heun)
    u8_4 = extract_token_center_cels(u8_4_raw, target_len=LENGTH)
    del mp_8fps, u8_4_raw
    record("arm4_static_anime_8fps_1pass", "★ Anime Clock Probe A (1-Pass, +0% Tok!): Static 8fps On-Threes (t*0.36)", u8_4, aud_ds, dt4)

    # 5. Arm 5: ★ Backlog Probe B — Static 12fps "On-Twos" Sakuga 1-Pass Anime Clock (121f = 36 tokens, 0 MB!)
    mp_12fps = attach_uniform_temporal_rope_scale(base_model, t_scale=0.58)
    u8_5_raw, dt5 = sample_clip_len(mp_12fps, 121, sig_dual25, sampler_heun)
    u8_5 = extract_token_center_cels(u8_5_raw, target_len=LENGTH)
    del mp_12fps, u8_5_raw
    record("arm5_static_anime_12fps_1pass", "★ Anime Clock Probe B (1-Pass, 36 Tok!): Static 12fps On-Twos (121f, t*0.58)", u8_5, aud_ds, dt5)

    col_lbls = [f"f{f:02d}" for f in burst]
    e63.save_strip_sheet(
        strip_rows, col_lbls, out_dir / f"exp74_{pk}_burst.jpg",
        title=f"Exp 74 ({pk}) · 1-Stage Dream TTC, 3-Anchor 2x Wide Zero-Smear & Static 8fps/12fps Anime Clock!",
        tw=260, th=150,
    )
    e63.save_strip_sheet(
        crop_rows, col_lbls, out_dir / f"exp74_{pk}_crop1to1.jpg",
        title=f"Exp 74 ({pk}) · 1:1 Peak-Jerk 256px Zoom Crop (1-Stage Dream vs 3-Anchor 2x vs 12fps Anime Clock!)",
        tw=256, th=256,
    )

    payload = {
        "exp": "exp74_h3_1stage_dream_and_anime_clock",
        "elapsed_s": round(time.perf_counter() - t0_all, 1),
        "scene": pk,
        "peak_frame": int(peak_f),
        "burst_frames": burst,
        "bbox": list(bbox),
        "arms": arms_out,
    }
    (out_dir / "exp74_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== EXP 74 COMPLETE in {payload['elapsed_s']:.1f}s | MemAvailable = {e63.check_ram_gb():.1f} GiB ===", flush=True)


if __name__ == "__main__":
    main()
