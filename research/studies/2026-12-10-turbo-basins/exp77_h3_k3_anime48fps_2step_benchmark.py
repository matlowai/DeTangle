#!/usr/bin/env python3
"""Exp 77 — Lightweight 2-Step 12fps <-> 48fps Uniform hold=4 Anime Pipeline Grounded in
MATLOWAI/MiniMax-H3-Variable-Clock (K=3 Fine-Band Splice + handoff_sigma=0.65 + Damped RYS alpha=0.20)!

Directly tests Dylan's exact MATLOWAI/MiniMax-H3-Variable-Clock discoveries on our 12fps anime clock:
  - K=3 Fine-Band Splice (`keep_fine_bands=3`): leaves RoPE Bands 0-2 (3.8f, 6.7f, 11.9f) strictly
    on native stock grid, clocks Band 3+ (period >= 21.2f) ONLY -> kills chunk-start white flashes,
    background ghosting, and 8-frame vertical camera buzz!
  - Uniform `hold=4` on 12fps (36 unique drawings x 4 = 145f = 48fps H3 stream): avoids Dead End 8's
    4-frame Causal VAE Nyquist Ripple (hold=2 aliases!) AND cuts attention FLOPs ~3x vs 260f dynamic DeRoPE!
  - Two-Pass Split (`handoff_sigma=0.65`): K=3 clock + Damped RYS (B20-36, alpha=0.20) + optional
    `k3_hisigma_flow_step1000_lateattn_r16` ONLY on Pass 1 (sigma >= 0.80), then pure native stock +
    deterministic `euler` + `DisableNoise` on Pass 2 (sigma <= 0.571) -> zero ghost limbs!
  - Step 1 native 24fps audio stays 100% untouched (zero slow-mo audio distortion!).

Arms (~4.5 min TOTAL on GPU 1 via `slot_broker.py wrap --ram-gb 14 --gpu 1`):
  1. arm1_k3_pika6s_1pass_12fps             : Upgrades Exp 76 21s Pika 12fps (121f) from all-band to K=3 + handoff=0.65 (cures f41 white flash!)
  2. arm2_2step_anime48fps_k3_rys_nolora    : Lightweight 2-Step 145f uniform hold=4 (6s Pika, ~35s total, ZERO clock LoRA, untouched native audio!)
  3. arm3_2step_anime48fps_k3_hisigma_lora  : Same lightweight 2-Step 145f hold=4 + MATLOWAI `k3_hisigma_flow_step1000_lateattn_r16` on Pass 1 ONLY!
  4. arm4_2step_anime48fps_base25s_k3_lora  : Base 25s quality ceiling of 145f uniform hold=4 K=3 + RYS + k3_hisigma_lateattn (~90s = 2.2x faster than DeRoPE!)
"""
from __future__ import annotations

import gc
import importlib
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
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

STUDY_DIR = Path(__file__).resolve().parent
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))

from moss_turbo_pipe import env_path  # noqa: E402
from metrics import DinoScorer  # noqa: E402
import exp63_h3_1pass_antispaghetti as e63  # noqa: E402
import exp71_h3_xray_guided_interventions as e71  # noqa: E402
import exp73_h3_swordswoman_ttc_and_1f_anchor_lab as e73  # noqa: E402
import exp74_h3_1stage_breakthrough_and_anime_clock as e74  # noqa: E402

COMFY_ROOT = env_path("DETANGLE_COMFYUI")
if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))

import comfy.model_management as mm  # noqa: E402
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
PIKA_SIGMAS = "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"


def attach_k3_clock_and_damped_rys(
    base_mp,
    t_scale: float = 0.50,
    keep_fine_bands: int = 3,
    handoff_sigma: float = 0.65,
    rys_lo: int = 20,
    rys_hi: int = 36,
    rys_alpha: float = 0.20,
):
    """Exact MATLOWAI/MiniMax-H3-Variable-Clock K=3 Fine-Band Splice + Damped RYS (Pass 1 ONLY)!

    - Leaves temporal RoPE Bands 0..(keep_fine_bands-1) strictly on the native stock grid
      (Bands 0-2 = 3.8f, 6.7f, 11.9f), and scales Band 3+ (period >= 21.2f) by `t_scale`.
    - Active STRICTLY when `sigma > handoff_sigma` (Pass 1); pure native stock below `handoff_sigma`.
    - Optional zero-training Damped RYS loop: re-runs blocks [rys_lo..rys_hi] ONCE and blends
      `h = h_save + rys_alpha * (h_loop - h_save)` strictly when `sigma > handoff_sigma`!
    """
    mp = base_mp.clone()
    dm = mp.model.diffusion_model
    cache: dict[str, Any] = {}
    rys_state: dict[str, Any] = {}

    for bi in range(len(dm.blocks)):
        def make_patch(b_idx: int):
            def patch_fn(args, extra):
                t_opts = args["transformer_options"]
                sig = t_opts.get("sigmas", None)
                sval = float(sig.flatten()[0].item()) if isinstance(sig, torch.Tensor) and sig.numel() > 0 else 0.0
                if sval <= handoff_sigma:
                    return extra["original_block"](args)

                if b_idx == 0:
                    layout = args["layout"]
                    h = args["img"]
                    va, vb, _T, _H, _W = e63._find_video_seg(layout)
                    key = (va, vb, h.device, h.dtype)
                    if cache.get("key") != key:
                        pos = layout.position_ids.to(torch.float32).to(h.device)
                        inv = mm.cast_to(dm.rope.inv_freq, device=h.device).to(torch.float32)  # [16]
                        per_axis = pos.unsqueeze(-1) * inv.view(1, 1, -1)  # [S, 3, 16]
                        t_f, h_f, w_f = per_axis.unbind(dim=1)
                        # K=3 Fine-Band Splice: Bands 0..2 STOCK, Band 3+ CLOCKED!
                        t_f_k3 = t_f.clone()
                        t_f_k3[va:vb, keep_fine_bands:] = t_f[va:vb, keep_fine_bands:] * float(t_scale)
                        half = torch.cat((t_f_k3, h_f, w_f), dim=-1)
                        cache["rope"] = rope_rotation_table(torch.cat((half, half), dim=-1), h.dtype)
                        cache["key"] = key
                    rys_state.clear()

                call_args = {**args, "rope_freqs": cache["rope"]}
                if rys_alpha > 0.0 and b_idx == rys_lo:
                    rys_state["h_entry"] = call_args["img"]
                    rys_state["args_base"] = call_args

                out = extra["original_block"](call_args)

                if rys_alpha > 0.0 and b_idx == rys_hi and "h_entry" in rys_state:
                    h_save = out["img"]
                    # Run middle slice [rys_lo..rys_hi] one additional pass with the exact K=3 RoPE!
                    h_loop = h_save
                    ab = rys_state["args_base"]
                    for rj in range(rys_lo, rys_hi + 1):
                        h_loop = dm.blocks[rj](
                            h_loop, ab["t_emb"], ab["mod_segments"], cache["rope"],
                            transformer_options=t_opts,
                        )
                    out = {"img": h_save + float(rys_alpha) * (h_loop - h_save)}
                    rys_state.clear()
                return out
            return patch_fn
        mp.set_model_patch_replace(make_patch(bi), "dit", "double_block", bi)
    return mp


def decimate_12fps_hold4_to_158f(u8_73: np.ndarray) -> np.ndarray:
    """Take 73f (24fps, 3.0s) -> 36 unique cels (12fps on twos) -> uniform hold=4 -> pad tail to
    exact legal H3 Video VAE length 158f = 17*9 + 5 (47 latent tokens, ZERO VAE truncation!).
      - Frames 0..143   : 36 uniform hold=4 plateaus (cels 0..35, center frames 4*i + 2)
      - Frames 144..157 : final frame u8_73[72] held 14x to reach exact 17*9 + 5 = 158f!
    """
    cels = [u8_73[min(72, 2 * i)] for i in range(36)]
    frames = []
    for c in cels:
        for _ in range(4):
            frames.append(c)
    while len(frames) < 158:
        frames.append(u8_73[72])
    return np.stack(frames, axis=0)


def recover_158f_hold4_to_73f_ontwos(u8_dec: np.ndarray) -> np.ndarray:
    """Recover 1 crisp center cel from every uniform hold=4 plateau (36 cels = 12fps!),
    then duplicate 2x to 73f (24fps anime on twos, 100% synced to Step-1 native 24fps audio!)."""
    n = len(u8_dec)
    cels = [u8_dec[min(n - 1, 4 * i + 2)] for i in range(36)]  # center of each 4-frame plateau!
    out = []
    for c in cels:
        out.append(c)
        out.append(c)
    out.append(u8_dec[min(n - 1, 145)])  # 72 + 1 = 73f exact!
    return np.stack(out, axis=0)


@torch.no_grad()
def run_twopass_k3_stage2(
    mp_pass1,
    mp_pass2_stock,
    cond,
    vvae,
    motion_mod,
    u8_158_in: np.ndarray,
    seed: int,
    sig_p1: torch.Tensor,
    sig_p2: torch.Tensor,
) -> tuple[np.ndarray, float, float]:
    """Exact MATLOWAI Two-Pass Stage-2 Handoff:
      - Pass 1 (sigma >= 0.80 -> 0.571): mp_pass1 (K=3 + Damped RYS + optional K=3 LoRA) + euler + RandomNoise
      - Pass 2 (sigma <= 0.571 -> 0.0):  mp_pass2_stock (PURE NATIVE STOCK!) + euler + DisableNoise!
    """
    vae_enc = core_nodes.VAEEncode()
    vae_dec = core_nodes.VAEDecode()
    n_v2v = motion_mod.H3V2VInit()
    samp_eu = n_cs.KSamplerSelect.execute(sampler_name="euler").result[0]

    vlat = vae_enc.encode(vae=vvae, pixels=torch.from_numpy(u8_158_in.astype(np.float32) / 255.0))[0]
    v2v_lat = n_v2v.build(samples=vlat)[0]

    # Pass 1: High-sigma K=3 + RYS + optional K=3 LoRA -> stops cleanly at handoff sigma (~0.571)
    g1 = n_cs.BasicGuider.execute(model=mp_pass1, conditioning=cond).result[0]
    n1 = n_cs.RandomNoise.execute(noise_seed=seed).result[0]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    lat_mid, _ = n_cs.SamplerCustomAdvanced.execute(
        noise=n1, guider=g1, sampler=samp_eu, sigmas=sig_p1, latent_image=v2v_lat,
    ).result
    torch.cuda.synchronize()
    dt1 = time.perf_counter() - t0

    # Pass 2: PURE NATIVE STOCK + DisableNoise -> finishes handoff sigma -> 0.0 (zero ghost boots!)
    g2 = n_cs.BasicGuider.execute(model=mp_pass2_stock, conditioning=cond).result[0]
    n2 = n_cs.DisableNoise.execute().result[0]
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    lat_fin, _ = n_cs.SamplerCustomAdvanced.execute(
        noise=n2, guider=g2, sampler=samp_eu, sigmas=sig_p2, latent_image=lat_mid,
    ).result
    torch.cuda.synchronize()
    dt2 = time.perf_counter() - t1

    mm.soft_empty_cache()
    imgs = vae_dec.decode(vae=vvae, samples=lat_fin)[0]
    u8_dec = (imgs.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    print(f"    [Stage2 K=3] encoded {u8_158_in.shape[0]}f -> decoded {u8_dec.shape[0]}f | P1={dt1:.1f}s P2={dt2:.1f}s", flush=True)
    del vlat, v2v_lat, lat_mid, lat_fin, imgs
    mm.soft_empty_cache()
    return recover_158f_hold4_to_73f_ontwos(u8_dec), dt1, dt2


def main() -> None:
    t0_all = time.perf_counter()
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    out_dir = turbo_out / "exp77_h3_k3_anime48fps_2step_benchmark"
    vid_dir = out_dir / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    print(f"[SYS] Start Exp 77 K=3 Lightweight 2-Step 12fps<->48fps Anime Benchmark | Mem={e63.check_ram_gb():.1f}G", flush=True)
    render_mod, _ = e63.load_mainodes_dials_and_render(COMFY_ROOT)
    motion_mod = importlib.import_module("mai_root.motion")

    unet_path = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    vvae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_video_vae_fp16.safetensors")
    avae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_audio_vae_fp32.safetensors")
    pika_r4_path = str(models_root / "loras/minimax_h3-lightx2v/minimal_r1/pika_h3_flex_fl2va_r4_B20_49_bf16.safetensors")
    k3_lora_path = str(turbo_out / "hf_cache/minimax_h3_variable_clock_k3_hisigma_flow_step1000_lateattn_r16.safetensors")

    base_model = comfy.sd.load_diffusion_model(unet_path)
    vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vvae_path))
    avae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(avae_path))
    vae_dec = core_nodes.VAEDecode()

    sd_pika = comfy.utils.load_torch_file(pika_r4_path)
    m_pika_r4, _ = comfy.sd.load_lora_for_models(base_model, None, sd_pika, 1.0, 0.0)
    del sd_pika
    sd_k3 = comfy.utils.load_torch_file(k3_lora_path)
    m_pika_k3, _ = comfy.sd.load_lora_for_models(m_pika_r4, None, sd_k3, 1.0, 0.0)
    m_base_k3, _ = comfy.sd.load_lora_for_models(base_model, None, sd_k3, 1.0, 0.0)
    del sd_k3

    pk = "swordswoman_cartwheel"
    seed = 20260813
    cond = torch.load(turbo_out / f"exp63_h3_1pass_antispaghetti/cond_cache/{pk}.pt", map_location="cpu", weights_only=False)
    ds_c = torch.load(turbo_out / "_swordswoman_base25s_cache/dual_shift_12_4p5_p1.pt", map_location="cpu", weights_only=False)
    u8_ds_base, aud_base, dt_ds_base = ds_c["u8"], ds_c["aud"], float(ds_c["dt"])

    u8_ctrl = e63.read_mp4_frames(turbo_out / "exp71_h3_xray_guided_interventions/videos/base25s__swordswoman_cartwheel__ctrl_normal.mp4", WIDTH, HEIGHT)[:LENGTH]
    peak_f, burst, bbox = e63.find_peak_burst_and_bbox(u8_ctrl, count=6, step=2, crop_sz=256)
    dino = DinoScorer(device=torch.device("cuda:0"))
    samp_eu = n_cs.KSamplerSelect.execute(sampler_name="euler").result[0]
    samp_lcm = n_cs.KSamplerSelect.execute(sampler_name="lcm").result[0]

    # Step 1 fast 6s Pika R4 (11s) -> native 24fps audio + choreography!
    ms_pk = m_pika_r4.get_model_object("model_sampling")
    sig_pika6 = render_mod.stage_sigmas(ms_pk, "manual", PIKA_SIGMAS, 6)
    with torch.no_grad():
        lat_init, _ = _empty_av_latent(WIDTH, HEIGHT, LENGTH)
        g0 = n_cs.BasicGuider.execute(model=m_pika_r4, conditioning=cond).result[0]
        n0 = n_cs.RandomNoise.execute(noise_seed=seed).result[0]
        t0 = time.perf_counter()
        lat_p1, _ = n_cs.SamplerCustomAdvanced.execute(noise=n0, guider=g0, sampler=samp_lcm, sigmas=sig_pika6, latent_image=lat_init).result
        dt_p1_pika = time.perf_counter() - t0
        imgs_p1 = vae_dec.decode(vae=vvae, samples=lat_p1)[0]
        aud_pika = n_aud.VAEDecodeAudio.execute(samples=lat_p1, vae=avae).result[0]
        u8_p1_pika = (imgs_p1.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)[:LENGTH]
        del lat_p1, imgs_p1
        mm.soft_empty_cache()

    u8_158_pika = decimate_12fps_hold4_to_158f(u8_p1_pika)
    u8_158_base = decimate_12fps_hold4_to_158f(u8_ds_base)
    print(f"  [Step 1 Ready] 6s Pika P1={dt_p1_pika:.1f}s -> 158f (17*9+5 exact legal H3!) uniform hold=4 (12fps <-> 48fps)!", flush=True)

    arms_out: dict[str, Any] = {}
    strip_rows: list[tuple[str, list[Image.Image]]] = []
    crop_rows: list[tuple[str, list[Image.Image]]] = []

    ref_p = turbo_out / f"exp33_h3_temporal_derope/videos/{pk}_base_25s_derope.mp4"
    if ref_p.exists():
        u8_ref = e63.read_mp4_frames(ref_p, WIDTH, HEIGHT)[:LENGTH]
        mr = e63.score_clip(u8_ref, burst, bbox, dino)
        strip_rows.append((f"Gold Ref: 2-Pass DeRoPE (200.7s)\nBurstL {mr['burst_lapRMS']:.1f} | CropL {mr['crop_lapRMS']:.1f}", [Image.fromarray(u8_ref[i]) for i in burst]))
        crop_rows.append((f"Gold Ref: 2-Pass DeRoPE (200.7s)\nCropL {mr['crop_lapRMS']:.1f} | tCos {mr['tCos']:.3f}", [Image.fromarray(u8_ref[i]).crop(bbox) for i in burst]))

    mpk = e63.score_clip(u8_p1_pika, burst, bbox, dino)
    strip_rows.append((f"Step-1 6s Pika R4 Normal ({dt_p1_pika:.1f}s)\nBurstL {mpk['burst_lapRMS']:.1f} | CropL {mpk['crop_lapRMS']:.1f}", [Image.fromarray(u8_p1_pika[i]) for i in burst]))
    crop_rows.append((f"Step-1 6s Pika R4 Normal ({dt_p1_pika:.1f}s)\nCropL {mpk['crop_lapRMS']:.1f} | tCos {mpk['tCos']:.3f}", [Image.fromarray(u8_p1_pika[i]).crop(bbox) for i in burst]))
    arms_out["ctrl_pika6s_p1"] = {**mpk, "wall_s": round(dt_p1_pika, 2), "mp4": "exp76_h3_22s_anime12fps_platos_key_and_rt_combo/videos/swordswoman_cartwheel__ctrl_pika6s_normal_73f.mp4"}

    def rec(ak: str, lbl: str, u8: np.ndarray, aud, wall_s: float):
        mp4_p = vid_dir / f"{pk}__{ak}.mp4"
        e63.write_mp4(u8, aud, mp4_p, fps=FPS)
        m = e63.score_clip(u8, burst, bbox, dino)
        m["spin_min_vel_cos"] = e73.compute_spin_chirality_continuity(u8, burst, bbox)
        m.update({"label": lbl, "mp4": f"exp77_h3_k3_anime48fps_2step_benchmark/videos/{mp4_p.name}", "wall_s": round(wall_s, 2), "peak_frame": int(peak_f)})
        arms_out[ak] = m
        print(f"  [{ak:38s}] {wall_s:5.1f}s | BurstL={m['burst_lapRMS']:5.2f} CropL={m['crop_lapRMS']:5.2f} FullL={m['full_lapRMS']:5.2f} Mot={m['motion_L1']:.2f} tCos={m['tCos']:.4f} SpinCos={m['spin_min_vel_cos']:+.3f}", flush=True)
        strip_rows.append((f"{lbl}\n{wall_s:.1f}s | BurstL {m['burst_lapRMS']:.1f} | CropL {m['crop_lapRMS']:.1f}", [Image.fromarray(u8[i]) for i in burst]))
        crop_rows.append((f"{lbl}\n{wall_s:.1f}s | CropL {m['crop_lapRMS']:.1f} | tCos {m['tCos']:.3f}", [Image.fromarray(u8[i]).crop(bbox) for i in burst]))

    # 1. Arm 1: 1-Pass 21s 6s-Pika 12fps (121f) upgraded to K=3 + handoff=0.65 (tests curing f41 white flash!)
    mp_1p_k3 = attach_k3_clock_and_damped_rys(m_pika_r4, t_scale=0.58, keep_fine_bands=3, handoff_sigma=0.65, rys_alpha=0.0)
    with torch.no_grad():
        lat_121, _ = _empty_av_latent(WIDTH, HEIGHT, 121)
        g1 = n_cs.BasicGuider.execute(model=mp_1p_k3, conditioning=cond).result[0]
        n1 = n_cs.RandomNoise.execute(noise_seed=seed).result[0]
        torch.cuda.synchronize()
        t_a1 = time.perf_counter()
        out_a1, _ = n_cs.SamplerCustomAdvanced.execute(noise=n1, guider=g1, sampler=samp_eu, sigmas=sig_pika6, latent_image=lat_121).result
        torch.cuda.synchronize()
        dt_a1 = time.perf_counter() - t_a1
        mm.soft_empty_cache()
        imgs_a1 = vae_dec.decode(vae=vvae, samples=out_a1)[0]
        u8_a1_raw = (imgs_a1.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)[:121]
        del out_a1, imgs_a1, mp_1p_k3
        mm.soft_empty_cache()
    rec("arm1_k3_pika6s_1pass_12fps", "★ 1-Pass 21s Pika 12fps w/ K=3 + Handoff 0.65 (Anti-Flash!)", e74.extract_token_center_cels(u8_a1_raw, LENGTH), aud_pika, dt_a1)

    # Exact MATLOWAI Pika Two-Pass Split @ handoff=0.65:
    # Enter sigma=0.923 -> Pass 1 (0.923 -> 0.80 -> 0.571, 2 steps) + Pass 2 stock (0.571 -> 0.333 -> 0.0, 2 steps, DisableNoise)!
    sig_pk_p1 = torch.tensor([0.923077, 0.80, 0.571429], dtype=torch.float32)
    sig_pk_p2 = torch.tensor([0.571429, 0.333333, 0.0], dtype=torch.float32)

    # 2. Arm 2: Lightweight 2-Step 158f Uniform hold=4 (12fps<->48fps) K=3 + Damped RYS (NO clock LoRA, untouched native audio!)
    mp_a2_p1 = attach_k3_clock_and_damped_rys(m_pika_r4, t_scale=0.50, keep_fine_bands=3, handoff_sigma=0.65, rys_lo=20, rys_hi=36, rys_alpha=0.20)
    u8_a2, d2_1, d2_2 = run_twopass_k3_stage2(mp_a2_p1, m_pika_r4, cond, vvae, motion_mod, u8_158_pika, seed + 200, sig_pk_p1, sig_pk_p2)
    del mp_a2_p1
    rec("arm2_2step_anime48fps_k3_rys_nolora", "★★ Lightweight 2-Step 48fps->12fps (K=3+RYS, NO LoRA, Native Audio!)", u8_a2, aud_pika, dt_p1_pika + d2_1 + d2_2)

    # 3. Arm 3: Same Lightweight 2-Step 158f hold=4 + MATLOWAI `k3_hisigma_flow_step1000_lateattn_r16` Pass-1 ONLY -> Pure Stock Pass-2!
    mp_a3_p1 = attach_k3_clock_and_damped_rys(m_pika_k3, t_scale=0.50, keep_fine_bands=3, handoff_sigma=0.65, rys_lo=20, rys_hi=36, rys_alpha=0.20)
    u8_a3, d3_1, d3_2 = run_twopass_k3_stage2(mp_a3_p1, m_pika_r4, cond, vvae, motion_mod, u8_158_pika, seed + 200, sig_pk_p1, sig_pk_p2)
    del mp_a3_p1
    rec("arm3_2step_anime48fps_k3_hisigma_lora", "★★ Lightweight 2-Step 48fps->12fps (+MATLOWAI K=3 HiSigma LoRA P1!)", u8_a3, aud_pika, dt_p1_pika + d3_1 + d3_2)

    # 4. Arm 4: Base 25s Quality Ceiling on 158f Uniform hold=4 K=3 + RYS + k3_hisigma_lateattn (Dual-Shift sub-split @ 0.65!)
    sig_full_ds = e71.build_dual_shift_sigmas(25, s_hi=12.0, s_lo=4.5, split_frac=0.40)
    # Enter around sigma=0.88 (~14 steps total -> Pass 1 down to ~0.65, Pass 2 pure stock 0.65 -> 0.0!)
    s_np = sig_full_ds.numpy()
    i_start = int(np.argmin(np.abs(s_np - 0.88)))
    i_mid = int(np.argmin(np.abs(s_np - 0.65)))
    sig_b_p1 = sig_full_ds[i_start : i_mid + 1]
    sig_b_p2 = sig_full_ds[i_mid:]
    mp_a4_p1 = attach_k3_clock_and_damped_rys(m_base_k3, t_scale=0.50, keep_fine_bands=3, handoff_sigma=float(sig_b_p1[-1].item()) - 1e-4, rys_lo=20, rys_hi=36, rys_alpha=0.20)
    u8_a4, d4_1, d4_2 = run_twopass_k3_stage2(mp_a4_p1, base_model, cond, vvae, motion_mod, u8_158_base, seed + 200, sig_b_p1, sig_b_p2)
    del mp_a4_p1
    rec("arm4_2step_anime48fps_base25s_k3_lora", "★★ Base 25s Ceiling: 2-Step 48fps->12fps (158f K=3+RYS+HiSigma LoRA!)", u8_a4, aud_base, dt_ds_base + d4_1 + d4_2)

    col_lbls = [f"f{f:02d}" for f in burst]
    e63.save_strip_sheet(strip_rows, col_lbls, out_dir / "exp77_k3_anime48fps_burst.jpg", title="Exp 77 (SW) · Lightweight 2-Step 12fps<->48fps Uniform hold=4 Anime (MATLOWAI K=3 + Handoff 0.65 + RYS!)", tw=260, th=150)
    e63.save_strip_sheet(crop_rows, col_lbls, out_dir / "exp77_k3_anime48fps_crop1to1.jpg", title="Exp 77 (SW) · 1:1 256px Crop (K=3 Anti-Flash & Lightweight 2-Step 48fps->12fps Anime!)", tw=256, th=256)

    payload = {
        "exp": "exp77_h3_k3_anime48fps_2step_benchmark",
        "elapsed_s": round(time.perf_counter() - t0_all, 1),
        "scene": pk,
        "peak_frame": int(peak_f),
        "burst_frames": burst,
        "bbox": list(bbox),
        "arms": arms_out,
    }
    (out_dir / "exp77_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== EXP 77 COMPLETE in {payload['elapsed_s']:.1f}s | MemAvailable = {e63.check_ram_gb():.1f} GiB ===", flush=True)


if __name__ == "__main__":
    main()
