#!/usr/bin/env python3
"""Exp 69b — Clean Pixel-Prior Round-Trip Upscale (480p -> 768p) Speed-Lock & Anti-Jitter Shootout.

Per 2026-12-13 operator decision: ZERO `H3LatentUpscale` (`bilinear(z)` is off-manifold checkerboard!).
Every arm uses CLEAN pixel-upscaled VAE-encoded `z_pix_hd` (`H3TimeSmear -> Lanczos 1280x704 -> VAEEncode`)
and single-sequence attention (~3 min/arm instead of 12.4 min/arm!).

5 clean, fast arms on `swordswoman_cartwheel` + `knight_sword_arc` (`6s` Pika R4, 480p -> 1280x704):
  1. ctrl_pix_hi_denoise       — Baseline Pixel Round-Trip High Denoise (inject=0.65; sharp, watch speed drift!)
  2. arm1_lowfreq_prior_anchor — ★ High Denoise (0.75) + Early Low-Pass Prior-Latent Trajectory Anchor (σ>=0.65)
  3. arm2_holdmap_softmask_v2  — ★ High Denoise (0.75) + Holdmap Motion-Band Soft noise_mask (0.45 bg / 0.92 fg) + 4MB Guide v2
  4. arm3_inv_dyrope_lp_anchor — ★ Inverted H3DyRoPE (Early B00-27 Physical -> Late B28-49 Compact, fade 0.65) + LP Anchor
  5. arm4_faithful_plus_pass3  — ★ Faithful Pass 2 (inject=0.48) + Tiny 2-Step Native-73f Pass 3 Polish (+14s!) + 4MB Guide v2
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

STUDY_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY_DIR))
from moss_turbo_pipe import env_path  # noqa: E402
from metrics import DinoScorer  # noqa: E402
import exp63_h3_1pass_antispaghetti as e63  # noqa: E402
import exp69_h3_roundtrip_upscale_hybrid as e69  # noqa: E402
import comfyui_h3_onepass_antispaghetti as onepass_nodes  # noqa: E402

COMFY_ROOT = env_path("DETANGLE_COMFYUI")
if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))

import comfy.model_management as mm  # noqa: E402
import comfy.nested_tensor  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
import comfy_extras.nodes_audio as n_aud  # noqa: E402
import comfy_extras.nodes_custom_sampler as n_cs  # noqa: E402
from comfy_extras.nodes_minimax_h3 import MiniMaxH3SigmaShift, _empty_av_latent  # noqa: E402
import folder_paths  # noqa: E402
import nodes as core_nodes  # noqa: E402


W_P1, H_P1 = 832, 480
W_HD, H_HD = 1280, 704
LENGTH = 73
FPS = 24
PIKA_SIGMAS = "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"


def main() -> None:
    t0_all = time.perf_counter()
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    out_dir = turbo_out / "exp69b_h3_clean_roundtrip_hybrid"
    vid_dir = out_dir / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    print(f"[SYS] Start Exp 69b Clean Pixel-Prior Round-Trip | MemAvailable = {e63.check_ram_gb():.1f} GiB", flush=True)
    render_mod, dials_nodes = e63.load_mainodes_dials_and_render(COMFY_ROOT)
    motion_mod = importlib.import_module("mai_root.motion")

    n_oracle = motion_mod.H3JerkOracle()
    n_smear = motion_mod.H3TimeSmear()
    n_asmear = motion_mod.H3AudioSmear()
    n_recover = motion_mod.H3ExactRecover()
    n_arecover = motion_mod.H3AudioRecover()
    n_v2v = motion_mod.H3V2VInit()
    n_dyrope = motion_mod.H3DyRoPE()
    vae_enc = core_nodes.VAEEncode()
    vae_dec = core_nodes.VAEDecode()

    unet_path = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    vvae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_video_vae_fp16.safetensors")
    avae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_audio_vae_fp32.safetensors")

    base_unshifted = comfy.sd.load_diffusion_model(unet_path)
    base_shifted = MiniMaxH3SigmaShift.execute(model=base_unshifted, shift_video=12.0, shift_audio=3.0).result[0]
    vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vvae_path))
    avae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(avae_path))

    lora_pika_r4 = "minimax_h3-lightx2v/minimal_r1/pika_h3_flex_fl2va_r4_B20_49_bf16.safetensors"
    m_pika_r4 = dials_nodes.TurboUnclamp.execute(
        model=base_shifted, lora_name=lora_pika_r4, strength=1.0, mean_clamp=0.0, gate_steps=0,
        max_rank=4, min_block=20,
    ).result[0]

    v2_ckpt = str(models_root / "loras/dials/jerk_guides/h3_mini_jerk_guide_v2_B30_38_44_multidomain_bf16.safetensors")
    assert Path(v2_ckpt).exists(), f"Missing packaged Guide v2: {v2_ckpt}"

    def attach_v2(mp_in, strength: float = 0.85):
        return onepass_nodes.H3MiniJerkGuide.execute(
            model=mp_in, guide_file=v2_ckpt, strength=strength, bell_anneal=False, max_rel_norm=0.40,
        ).result[0]

    ms_pika = m_pika_r4.get_model_object("model_sampling")
    sig_pika_full = render_mod.stage_sigmas(ms_pika, "manual", PIKA_SIGMAS, 6)
    sig_hi65 = render_mod.derope_sigmas(ms_pika, sig_pika_full, 0.65, steps=0)
    sig_hi75 = render_mod.derope_sigmas(ms_pika, sig_pika_full, 0.75, steps=0)
    sig_faith48 = render_mod.derope_sigmas(ms_pika, sig_pika_full, 0.48, steps=0)
    sig_p3_2step = torch.tensor([0.571429, 0.333333, 0.0], dtype=torch.float32)

    dino = DinoScorer(device=mm.get_torch_device())
    cond_dir = turbo_out / "exp63_h3_1pass_antispaghetti/cond_cache"
    sampler_lcm = n_cs.KSamplerSelect.execute(sampler_name="lcm").result[0]
    sampler_euler = n_cs.KSamplerSelect.execute(sampler_name="euler").result[0]

    @torch.no_grad()
    def sample_and_recover(mp, cond, lat_in, seed: int, samp, sigs, hold_used: str, p1_aud):
        noise_obj = n_cs.RandomNoise.execute(noise_seed=seed).result[0]
        guider = n_cs.BasicGuider.execute(model=mp, conditioning=cond).result[0]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_lat, _ = n_cs.SamplerCustomAdvanced.execute(
            noise=noise_obj, guider=guider, sampler=samp, sigmas=sigs, latent_image=lat_in,
        ).result
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        mm.soft_empty_cache()
        dil_imgs_t = vae_dec.decode(vae=vvae, samples=out_lat)[0]
        dil_aud = n_aud.VAEDecodeAudio.execute(samples=out_lat, vae=avae).result[0]
        rec_imgs_t = n_recover.recover(images=dil_imgs_t, hold_map=hold_used)[0]
        rec_aud = n_arecover.recover(
            audio=dil_aud, hold_map=hold_used, fps=FPS, reference=p1_aud, reference_mix=1.0,
            audio_source="keep the original performance (safe default)",
        )[0]
        u8 = (rec_imgs_t.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)[:LENGTH]
        del dil_imgs_t, dil_aud, out_lat
        mm.soft_empty_cache()
        return u8, rec_imgs_t, rec_aud, dt

    results: dict[str, Any] = {}
    for pk in ("swordswoman_cartwheel", "knight_sword_arc"):
        print(f"\n================ EXP 69b SCENE: {pk} (Clean Pixel-Prior 480p -> 768p) ================", flush=True)
        cond = torch.load(cond_dir / f"{pk}.pt", map_location="cpu", weights_only=False)
        seed_p1 = e63.PROMPTS[pk]["seed"]
        seed_p2 = seed_p1 + 77

        with torch.no_grad():
            lat_p1_init, actual_len = _empty_av_latent(W_P1, H_P1, LENGTH)
            noise1 = n_cs.RandomNoise.execute(noise_seed=seed_p1).result[0]
            guider1 = n_cs.BasicGuider.execute(model=m_pika_r4, conditioning=cond).result[0]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            p1_lat, _ = n_cs.SamplerCustomAdvanced.execute(
                noise=noise1, guider=guider1, sampler=sampler_euler, sigmas=sig_pika_full, latent_image=lat_p1_init,
            ).result
            torch.cuda.synchronize()
            t_p1 = time.perf_counter() - t0
            p1_imgs_t = vae_dec.decode(vae=vvae, samples=p1_lat)[0]
            p1_aud = n_aud.VAEDecodeAudio.execute(samples=p1_lat, vae=avae).result[0]
            u8_p1 = (p1_imgs_t.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)[:LENGTH]
            p1_mp4 = vid_dir / f"{pk}__p1_480p_baseline.mp4"
            e63.write_mp4(u8_p1, p1_aud, p1_mp4, fps=FPS)

            u8_p1_up = np.stack([
                np.array(Image.fromarray(u8_p1[i]).resize((W_HD, H_HD), Image.Resampling.LANCZOS))
                for i in range(len(u8_p1))
            ], axis=0)
            peak_f, burst, bbox_hd = e63.find_peak_burst_and_bbox(u8_p1_up, count=6, step=2, crop_sz=384)

            hold_map, _, _, _, _, _ = n_oracle.read(
                samples=p1_lat, length=actual_len, q=0.75, d_max=4, ramp=True, preset="custom", bridge=8,
            )
            smeared_imgs, hold_used, dil_f, _ = n_smear.smear(
                images=p1_imgs_t, dilation=4, hold_map=hold_map, expand_to_end=True,
            )
            smeared_aud = n_asmear.smear(audio=p1_aud, hold_map=hold_used, fps=FPS)[0]
            dil_alat = n_aud.VAEEncodeAudio.execute(audio=smeared_aud, vae=avae).result[0]

            # CLEAN on-manifold 768p prior latent (ZERO H3LatentUpscale!)
            sm_u8 = (smeared_imgs.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
            sm_hd_t = torch.from_numpy(np.stack([
                np.array(Image.fromarray(sm_u8[i]).resize((W_HD, H_HD), Image.Resampling.LANCZOS))
                for i in range(len(sm_u8))
            ], axis=0).astype(np.float32) / 255.0)
            dil_vlat_pix = vae_enc.encode(vae=vvae, pixels=sm_hd_t)[0]
            z_pix_hd = dil_vlat_pix["samples"]
            v2v_pix = n_v2v.build(
                samples=dil_vlat_pix, audio_latent=dil_alat,
                audio_mode="follow the original performance (0.5)", audio_strength=0.5,
            )[0]
            t_dil = int(z_pix_hd.shape[2])
            holds_list = json.loads(hold_used)["holds"]
            hold_per_tok = e69.holds_to_token_holds(holds_list, t_dil)
            del sm_u8, sm_hd_t, smeared_imgs, smeared_aud
            gc.collect()
            mm.soft_empty_cache()
            print(f"  [Clean Init] dil_f={dil_f} ({dil_f/LENGTH:.2f}x) | z_pix_hd={tuple(z_pix_hd.shape)} | Mem={e63.check_ram_gb():.1f}G", flush=True)

        scene_arms: dict[str, Any] = {}
        strip_rows: list[tuple[str, list[Image.Image]]] = []
        crop_rows: list[tuple[str, list[Image.Image]]] = []
        m_p1 = e69.score_roundtrip_clip(u8_p1_up, u8_p1_up, burst, bbox_hd, dino)
        strip_rows.append((f"Ref: Pass-1 480p Lanczos->768p\n({t_p1:.1f}s | CropL {m_p1['crop_lapRMS']:.1f})", [Image.fromarray(u8_p1_up[i]) for i in burst]))
        crop_rows.append((f"Ref: Pass-1 480p Lanczos->768p\nCropL {m_p1['crop_lapRMS']:.1f} | Jit {m_p1['bg_jitter_L1']:.2f}", [Image.fromarray(u8_p1_up[i]).crop(bbox_hd) for i in burst]))

        def record_arm(ak: str, lbl: str, u8: np.ndarray, aud, dt_s: float):
            mp4_p = vid_dir / f"{pk}__{ak}.mp4"
            e63.write_mp4(u8, aud, mp4_p, fps=FPS)
            m = e69.score_roundtrip_clip(u8, u8_p1_up, burst, bbox_hd, dino)
            m.update({
                "label": lbl,
                "mp4": f"exp69b_h3_clean_roundtrip_hybrid/videos/{mp4_p.name}",
                "wall_s": round(dt_s, 2),
                "p1_s": round(t_p1, 2),
                "total_s": round(t_p1 + dt_s, 2),
                "dilated_frames": int(dil_f),
                "dilation_ratio": round(dil_f / float(LENGTH), 2),
                "peak_frame": int(peak_f),
            })
            scene_arms[ak] = m
            print(
                f"  [{ak:26s}] {dt_s:5.1f}s | CropL={m['crop_lapRMS']:5.2f} BurstL={m['burst_lapRMS']:5.2f} "
                f"| SpdCorr={m['p1_speed_corr']:+.3f} Struct={m['p1_struct_cos']:.3f} | BGJit={m['bg_jitter_L1']:.2f} HFFlk={m['bg_hf_flicker']:.2f} tCos={m['tCos']:.4f}",
                flush=True,
            )
            strip_rows.append((f"{lbl}\n{dt_s:.1f}s | CropL {m['crop_lapRMS']:.1f} | Spd {m['p1_speed_corr']:+.2f} | Jit {m['bg_jitter_L1']:.2f}", [Image.fromarray(u8[i]) for i in burst]))
            crop_rows.append((f"{lbl}\nCropL {m['crop_lapRMS']:.1f} | Spd {m['p1_speed_corr']:+.2f} | Jit {m['bg_jitter_L1']:.2f}", [Image.fromarray(u8[i]).crop(bbox_hd) for i in burst]))

        # 1. Control A: Standard Pixel Round-Trip High Denoise (inject=0.65)
        u8, _, aud, dt = sample_and_recover(m_pika_r4, cond, v2v_pix, seed_p2, sampler_lcm, sig_hi65, hold_used, p1_aud)
        record_arm("ctrl_pix_hi_denoise", "Ctrl A: Pixel Round-Trip High Denoise (0.65)", u8, aud, dt)

        # 2. Arm 1: High Denoise (0.75) + Early Low-Pass Prior-Latent Trajectory Anchor (+ 4MB Guide v2)
        mp_a1 = e69.apply_lowfreq_prior_anchor(m_pika_r4, z_pix_hd, hold_per_tok, sigma_min=0.65, alpha_base=0.50, pool_k=4)
        mp_a1 = attach_v2(mp_a1, strength=0.85)
        u8, _, aud, dt = sample_and_recover(mp_a1, cond, v2v_pix, seed_p2, sampler_lcm, sig_hi75, hold_used, p1_aud)
        record_arm("arm1_lowfreq_prior_anchor", "★ Hybrid 1: High-Den + Low-Pass Prior Anchor", u8, aud, dt)

        # 3. Arm 2: Holdmap Motion-Band Soft noise_mask (0.45 bg / 0.92 fg) + 4MB Guide v2
        soft_m = e69.build_holdmap_motion_soft_mask(z_pix_hd, hold_per_tok, bg_min=0.45, fg_max=0.92)
        v2v_soft = dict(v2v_pix)
        nm_orig = v2v_pix.get("noise_mask")
        if nm_orig is not None and getattr(nm_orig, "is_nested", False):
            v2v_soft["noise_mask"] = comfy.nested_tensor.NestedTensor((soft_m.to(nm_orig.tensors[0].dtype), nm_orig.tensors[1]))
        else:
            v2v_soft["noise_mask"] = soft_m
        mp_a2 = attach_v2(m_pika_r4, strength=0.85)
        u8, _, aud, dt = sample_and_recover(mp_a2, cond, v2v_soft, seed_p2, sampler_lcm, sig_hi75, hold_used, p1_aud)
        record_arm("arm2_holdmap_softmask_v2", "★ Hybrid 2: Holdmap Soft-Mask (0.45/0.92) + v2", u8, aud, dt)

        # 4. Arm 3: Inverted H3DyRoPE (Early B00-27 Physical -> Late B28-49 Compact, fade 0.65) + Low-Pass Anchor
        mp_a3_base = e69.apply_lowfreq_prior_anchor(m_pika_r4, z_pix_hd, hold_per_tok, sigma_min=0.65, alpha_base=0.45, pool_k=4)
        mp_a3, samp_a3, _ = n_dyrope.wrap(
            model=mp_a3_base, sampler=sampler_lcm, hold_map=hold_used,
            mode="fade_physical_blocks", block_lo=0, block_hi=27, fade_end=0.65, preset="custom",
        )
        u8, _, aud, dt = sample_and_recover(mp_a3, cond, v2v_pix, seed_p2, samp_a3, sig_hi75, hold_used, p1_aud)
        record_arm("arm3_inv_dyrope_lp_anchor", "★ Hybrid 3: Inv-DyRoPE (B00-27 Phys) + LP Anchor", u8, aud, dt)

        # 5. Arm 4: Faithful Pass 2 (0.48) + Tiny 2-Step Native-73f Pass 3 Polish (+14s!) + 4MB Guide v2!
        u8_f, rec_f_imgs, aud_f, dt_f = sample_and_recover(m_pika_r4, cond, v2v_pix, seed_p2, sampler_lcm, sig_faith48, hold_used, p1_aud)
        with torch.no_grad():
            p3_vlat = vae_enc.encode(vae=vvae, pixels=rec_f_imgs[:LENGTH])[0]
            p3_alat = n_aud.VAEEncodeAudio.execute(audio=p1_aud, vae=avae).result[0]
            v2v_p3 = n_v2v.build(
                samples=p3_vlat, audio_latent=p3_alat,
                audio_mode="pin the original outright (0.0)", audio_strength=0.0,
            )[0]
            mp_p3 = attach_v2(m_pika_r4, strength=0.85)
            noise3 = n_cs.RandomNoise.execute(noise_seed=seed_p2 + 33).result[0]
            guider3 = n_cs.BasicGuider.execute(model=mp_p3, conditioning=cond).result[0]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out_p3, _ = n_cs.SamplerCustomAdvanced.execute(
                noise=noise3, guider=guider3, sampler=sampler_lcm, sigmas=sig_p3_2step, latent_image=v2v_p3,
            ).result
            torch.cuda.synchronize()
            dt_p3 = time.perf_counter() - t0
            p3_imgs = vae_dec.decode(vae=vvae, samples=out_p3)[0]
            u8_p3 = (p3_imgs.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)[:LENGTH]
            del p3_vlat, p3_alat, v2v_p3, out_p3, p3_imgs
            mm.soft_empty_cache()
        record_arm("arm4_faithful_plus_pass3", f"★ Hybrid 4: Faithful 0.48 + 2-Step Pass 3 (+{dt_p3:.1f}s!)", u8_p3, p1_aud, dt_f + dt_p3)

        col_lbls = [f"f{fi}" for fi in burst]
        e63.save_strip_sheet(
            strip_rows, col_lbls, out_dir / f"exp69b_{pk}_burst.jpg",
            f"Exp 69b ({pk}) · Clean Pixel-Prior 480p->768p Round-Trip Hybrid (Speed Lock vs Sharpness vs Anti-Jitter!)",
            tw=280, th=158,
        )
        e63.save_strip_sheet(
            crop_rows, col_lbls, out_dir / f"exp69b_{pk}_crop1to1.jpg",
            f"Exp 69b ({pk}) · 1:1 Peak-Jerk 384px Zoom Crop (Zero H3LatentUpscale!)",
            tw=220, th=220,
        )
        results[pk] = {
            "p1_480p_mp4": f"exp69b_h3_clean_roundtrip_hybrid/videos/{p1_mp4.name}",
            "p1_metrics": m_p1, "peak_frame": int(peak_f), "burst_frames": burst, "bbox_hd": list(bbox_hd),
            "arms": scene_arms,
        }
        del p1_lat, p1_imgs_t, p1_aud, u8_p1, u8_p1_up, v2v_pix, z_pix_hd, rec_f_imgs
        gc.collect()
        mm.soft_empty_cache()

    summary = {"exp": "exp69b_h3_clean_roundtrip_hybrid", "elapsed_s": round(time.perf_counter() - t0_all, 1), "scenes": results}
    (out_dir / "exp69b_metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"\n=== EXP 69b COMPLETE in {summary['elapsed_s']}s | MemAvailable = {e63.check_ram_gb():.1f} GiB ===", flush=True)


if __name__ == "__main__":
    main()
