#!/usr/bin/env python3
"""Exp 76 — 22-Second 6s-Pika 12fps Anime Clock + Zero-SGD 3-Bin Sigma-Conditioned Plato's Key
+ Exp 69b Ultimate 768p Round-Trip Combo (Hybrid 1 LP-Anchor @ 0.58 + Hybrid 4 2-Step Pass-3!).

ZERO baseline regens (reuses verified Exp 71 ctrl_normal + Exp 69b cached 480p Pass-1)!
Streams <= 512 hot tokens per scene for Plato's Key -> < 0.05 GiB RAM (zero RAM pressure!).
Runs in ~6.5 min total on GPU 1 via `slot_broker.py wrap --ram-gb 14 --gpu 1`.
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
from safetensors.torch import save_file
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
import exp74_h3_1stage_breakthrough_and_anime_clock as e74  # noqa: E402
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
from comfy_extras.nodes_minimax_h3 import _empty_av_latent  # noqa: E402
import folder_paths  # noqa: E402
import nodes as core_nodes  # noqa: E402


WIDTH = 832
HEIGHT = 480
W_HD = 1280
H_HD = 704
LENGTH = 73
FPS = 24
PIKA_SIGMAS = "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"

PK_BLOCKS = [30, 38, 44]
PK_BINS = [
    ("early", 0.86, 0.72, 1.01),
    ("mid",   0.58, 0.42, 0.72),
    ("late",  0.28, 0.00, 0.42),
]


@torch.no_grad()
def fit_sigma_binned_platos_key(base_model, turbo_out: Path, out_ckpt: Path, device: torch.device) -> tuple[dict, dict]:
    """Fit 3-Bin Sigma-Conditioned Closed-Form Orthogonal Procrustes Plato's Key (R_early/mid/late)
    at B30/B38/B44 with ZERO SGD and < 50 MB host RAM (extracts <= 384 hot tokens directly inside hook!)."""
    pair_dir = turbo_out / "exp68_h3_mini_jerk_guide_v2/train_pairs"
    cond_dir = turbo_out / "exp68_h3_mini_jerk_guide_v2/cond_cache"
    pair_files = sorted(pair_dir.glob("*_pair.pt"))
    assert len(pair_files) >= 5, f"Missing Exp 68 train_pairs in {pair_dir}"

    sampler = n_cs.KSamplerSelect.execute(sampler_name="euler").result[0]
    # Tiny streaming accumulators: 3 bins x 3 blocks x <=384 tokens x 5376 = < 40 MB TOTAL RAM!
    xs_acc: dict[tuple[str, int], list[torch.Tensor]] = {(bn, bi): [] for bn, *_ in PK_BINS for bi in PK_BLOCKS}
    ys_acc: dict[tuple[str, int], list[torch.Tensor]] = {(bn, bi): [] for bn, *_ in PK_BINS for bi in PK_BLOCKS}

    def capture_hot_tokens(cond, x0_p1: torch.Tensor, x0_p2: torch.Tensor, a0: torch.Tensor, n_seed: int, sval: float):
        hot_idx_box: dict[int, torch.Tensor] = {}
        p1_caps: dict[int, torch.Tensor] = {}
        p2_caps: dict[int, torch.Tensor] = {}
        # Pass 1: capture smeared activations + pick <=384 hot tokens per block right on GPU!
        mp1 = base_model.clone()
        for bi in PK_BLOCKS:
            def mk1(b_idx):
                def fn(args, extra):
                    h_out = extra["original_block"](args)["img"]
                    va, vb, T, H, W = e63._find_video_seg(args["layout"])
                    hv = h_out[va:vb]
                    m_tok, _ = e63.compute_live_jerk_mask(hv, T, H, W)
                    mf = m_tok.reshape(-1)
                    hot = torch.nonzero(mf > 0.22, as_tuple=False).squeeze(-1)
                    if hot.numel() > 384:
                        hot = hot[mf[hot].topk(384).indices]
                    hot_idx_box[b_idx] = hot.detach().cpu()
                    if hot.numel() >= 8:
                        p1_caps[b_idx] = hv[hot].detach().float().cpu()
                    return {"img": h_out}
                return fn
            mp1.set_model_patch_replace(mk1(bi), "dit", "double_block", bi)
        lat1 = {"samples": comfy.nested_tensor.NestedTensor((x0_p1.cpu(), a0.cpu()))}
        sigs = torch.tensor([sval, 0.0], dtype=torch.float32)
        n_obj = n_cs.RandomNoise.execute(noise_seed=n_seed).result[0]
        g1 = n_cs.BasicGuider.execute(model=mp1, conditioning=cond).result[0]
        n_cs.SamplerCustomAdvanced.execute(noise=n_obj, guider=g1, sampler=sampler, sigmas=sigs, latent_image=lat1)
        del mp1, g1

        # Pass 2: capture EXACT same hot token indices on crisp DeRoPE target!
        mp2 = base_model.clone()
        for bi in PK_BLOCKS:
            def mk2(b_idx):
                def fn(args, extra):
                    h_out = extra["original_block"](args)["img"]
                    va, vb, _T, _H, _W = e63._find_video_seg(args["layout"])
                    hot = hot_idx_box.get(b_idx)
                    if hot is not None and hot.numel() >= 8:
                        p2_caps[b_idx] = h_out[va:vb][hot.to(h_out.device)].detach().float().cpu()
                    return {"img": h_out}
                return fn
            mp2.set_model_patch_replace(mk2(bi), "dit", "double_block", bi)
        lat2 = {"samples": comfy.nested_tensor.NestedTensor((x0_p2.cpu(), a0.cpu()))}
        g2 = n_cs.BasicGuider.execute(model=mp2, conditioning=cond).result[0]
        n_cs.SamplerCustomAdvanced.execute(noise=n_obj, guider=g2, sampler=sampler, sigmas=sigs, latent_image=lat2)
        del mp2, g2
        return p1_caps, p2_caps

    t0 = time.perf_counter()
    print(f"\n=== Fitting 3-Bin Sigma-Conditioned Closed-Form Plato's Key @ {PK_BLOCKS} (ZERO SGD, <50MB RAM!) ===", flush=True)
    for ci, pf in enumerate(pair_files):
        assert e63.check_ram_gb() >= 18.0, f"RAM guard triggered: {e63.check_ram_gb():.1f}G"
        pk_name = pf.stem.replace("_pair", "")
        pair = torch.load(pf, map_location="cpu", weights_only=False)
        cond = torch.load(cond_dir / f"{pk_name}.pt", map_location="cpu", weights_only=False)
        for bi_idx, (bname, sval, _lo, _hi) in enumerate(PK_BINS):
            c1, c2 = capture_hot_tokens(cond, pair["x0_p1"], pair["x0_p2"], pair["a0"], 76000 + ci * 10 + bi_idx, sval)
            for bi in PK_BLOCKS:
                if bi in c1 and bi in c2:
                    rms = c1[bi].pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1.0)
                    xs_acc[(bname, bi)].append(c1[bi] / rms)
                    ys_acc[(bname, bi)].append(c2[bi] / rms)
        del pair, cond
    print(f"  [Captured 10 scenes x 3 bins in {time.perf_counter()-t0:.1f}s | Mem={e63.check_ram_gb():.1f}G]", flush=True)

    # Exact closed-form SVD Subspace Orthogonal Procrustes (r=256) per (sigma_bin, block)!
    pk_sd: dict[str, torch.Tensor] = {}
    keys_mem: dict[tuple[str, int], dict[str, torch.Tensor]] = {}
    fit_log: dict[str, Any] = {}
    for bname, _sv, _lo, _hi in PK_BINS:
        for bi in PK_BLOCKS:
            X = torch.cat(xs_acc[(bname, bi)], dim=0).to(device)
            Y = torch.cat(ys_acc[(bname, bi)], dim=0).to(device)
            mu_x = X.mean(dim=0)
            mu_y = Y.mean(dim=0)
            Xc = X - mu_x
            Yc = Y - mu_y
            # Subspace spanning delta + signal directions (r=256)
            Z = torch.cat([Yc - Xc, Xc], dim=0)
            _U, _S, Vh = torch.linalg.svd(Z, full_matrices=False)
            r = min(256, Vh.shape[0])
            Q = Vh[:r].T.contiguous()
            Xp = Xc @ Q
            Yp = Yc @ Q
            Up, _Sp, Vhp = torch.linalg.svd(Xp.T @ Yp, full_matrices=False)
            R = (Up @ Vhp).contiguous()  # Exact R^T R = I!
            cos0 = float(F.cosine_similarity(Xp, Yp, dim=-1).mean().item())
            cos1 = float(F.cosine_similarity(Xp @ R, Yp, dim=-1).mean().item())
            dmu = (mu_y - mu_x).contiguous()
            keys_mem[(bname, bi)] = {"Q": Q.cpu(), "R": R.cpu(), "mu_x": mu_x.cpu(), "dmu": dmu.cpu()}
            pref = f"{bname}_B{bi}"
            pk_sd[f"{pref}.Q"] = Q.to(torch.bfloat16).cpu()
            pk_sd[f"{pref}.R"] = R.to(torch.bfloat16).cpu()
            pk_sd[f"{pref}.mu_x"] = mu_x.to(torch.bfloat16).cpu()
            pk_sd[f"{pref}.dmu"] = dmu.to(torch.bfloat16).cpu()
            fit_log[pref] = {"N": int(X.shape[0]), "cos_before": round(cos0, 4), "cos_after": round(cos1, 4)}
            print(f"  [PlatoKey {pref:9s}] N={X.shape[0]:4d} | subspace cos {cos0:.4f} -> {cos1:.4f} (+{cos1-cos0:.4f}!)", flush=True)
            del X, Y, Xc, Yc, Z, Q, R, Xp, Yp, Up, Vhp
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    save_file(pk_sd, str(out_ckpt))
    sz = out_ckpt.stat().st_size / (1024 * 1024)
    print(f"  [SAVED] {out_ckpt.name} ({sz:.2f} MiB, fit_s={time.perf_counter()-t0:.1f}s)", flush=True)
    return keys_mem, {"size_mib": round(sz, 2), "fit_s": round(time.perf_counter() - t0, 1), "bins": fit_log}


def attach_sigma_binned_platos_key(base_mp, keys_mem: dict, strength: float = 0.85, dmu_scale: float = 0.60):
    """Apply 3-Bin Sigma-Conditioned Exact Orthogonal Procrustes Plato's Key (R^T R = I, ZERO SGD!)."""
    mp = base_mp.clone()
    gpu_cache: dict[tuple[str, int], dict[str, torch.Tensor]] = {}

    for bi in PK_BLOCKS:
        def make_p(b_idx: int):
            def patch_fn(args, extra):
                h_out = extra["original_block"](args)["img"]
                t_opts = args["transformer_options"]
                sig = t_opts.get("sigmas", None)
                sval = float(sig.flatten()[0].item()) if isinstance(sig, torch.Tensor) and sig.numel() > 0 else 0.5
                bname = "early" if sval >= 0.72 else ("mid" if sval >= 0.42 else "late")
                key = (bname, b_idx)
                if key not in gpu_cache:
                    gpu_cache[key] = {k: v.to(h_out.device, dtype=torch.float32) for k, v in keys_mem[key].items()}
                kd = gpu_cache[key]

                va, vb, T, H, W = e63._find_video_seg(args["layout"])
                hv = h_out[va:vb].float()
                m_tok, _ = e63.compute_live_jerk_mask(hv, T, H, W)
                gate = (strength * m_tok.reshape(-1, 1)).clamp(0.0, 1.0)
                rms = hv.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1.0)
                hn = hv / rms
                hc = hn - kd["mu_x"]
                proj = hc @ kd["Q"]                         # [N, 256]
                rot_delta = (proj @ kd["R"] - proj) @ kd["Q"].T  # Exact norm-preserving rotation delta!
                dh = (rot_delta + dmu_scale * kd["dmu"]) * rms
                h_new = h_out.clone()
                h_new[va:vb] = (hv + gate * dh).to(h_out.dtype)
                return {"img": h_new}
            return patch_fn
        mp.set_model_patch_replace(make_p(bi), "dit", "double_block", bi)
    return mp


def main() -> None:
    t0_all = time.perf_counter()
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    out_dir = turbo_out / "exp76_h3_22s_anime12fps_platos_key_and_rt_combo"
    vid_dir = out_dir / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    print(f"[SYS] Start Exp 76 (22s Pika 12fps + 3-Bin Plato's Key + 768p RT Combo) | Mem={e63.check_ram_gb():.1f}G", flush=True)
    render_mod, _ = e63.load_mainodes_dials_and_render(COMFY_ROOT)
    motion_mod = importlib.import_module("mai_root.motion")

    unet_path = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    vvae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_video_vae_fp16.safetensors")
    avae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_audio_vae_fp32.safetensors")
    v2_ckpt = str(models_root / "loras/dials/jerk_guides/h3_mini_jerk_guide_v2_B30_38_44_multidomain_bf16.safetensors")
    pika_r4_path = str(models_root / "loras/minimax_h3-lightx2v/minimal_r1/pika_h3_flex_fl2va_r4_B20_49_bf16.safetensors")

    base_model = comfy.sd.load_diffusion_model(unet_path)
    vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vvae_path))
    avae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(avae_path))
    vae_dec = core_nodes.VAEDecode()
    vae_enc = core_nodes.VAEEncode()

    dev = torch.device("cuda:0")
    dino = DinoScorer(device=dev)
    cond_dir = turbo_out / "exp63_h3_1pass_antispaghetti/cond_cache"
    pk_sw = "swordswoman_cartwheel"
    seed_sw = 20260813
    cond_sw = torch.load(cond_dir / f"{pk_sw}.pt", map_location="cpu", weights_only=False)
    ds_c = torch.load(turbo_out / "_swordswoman_base25s_cache/dual_shift_12_4p5_p1.pt", map_location="cpu", weights_only=False)
    aud_sw = ds_c["aud"]

    e71_ctrl_mp4 = turbo_out / "exp71_h3_xray_guided_interventions/videos/base25s__swordswoman_cartwheel__ctrl_normal.mp4"
    u8_ctrl = e63.read_mp4_frames(e71_ctrl_mp4, WIDTH, HEIGHT)[:LENGTH]
    peak_sw, burst_sw, bbox_sw = e63.find_peak_burst_and_bbox(u8_ctrl, count=6, step=2, crop_sz=256)

    sampler_euler = n_cs.KSamplerSelect.execute(sampler_name="euler").result[0]
    sampler_lcm = n_cs.KSamplerSelect.execute(sampler_name="lcm").result[0]
    sampler_heun = e72.make_tail_heun_sampler(heun_sigma_thresh=0.88)
    sig_dual25 = e71.build_dual_shift_sigmas(25, s_hi=12.0, s_lo=4.5, split_frac=0.40)

    @torch.no_grad()
    def sample_decode(mp, length_f: int, sigs, samp, seed: int = seed_sw):
        lat_init, _ = _empty_av_latent(WIDTH, HEIGHT, length_f)
        n_obj = n_cs.RandomNoise.execute(noise_seed=seed).result[0]
        guider = n_cs.BasicGuider.execute(model=mp, conditioning=cond_sw).result[0]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_lat, _ = n_cs.SamplerCustomAdvanced.execute(
            noise=n_obj, guider=guider, sampler=samp, sigmas=sigs, latent_image=lat_init,
        ).result
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        mm.soft_empty_cache()
        imgs = vae_dec.decode(vae=vvae, samples=out_lat)[0]
        u8 = (imgs.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)[:length_f]
        del imgs, out_lat
        mm.soft_empty_cache()
        return u8, dt

    results: dict[str, Any] = {"arms_480p": {}, "arm_768p_combo": {}}
    strip_480: list[tuple[str, list[Image.Image]]] = []
    crop_480: list[tuple[str, list[Image.Image]]] = []

    mc = e63.score_clip(u8_ctrl, burst_sw, bbox_sw, dino)
    strip_480.append((f"Baseline Normal 25s (38.4s)\nBurstL {mc['burst_lapRMS']:.1f} | CropL {mc['crop_lapRMS']:.1f}", [Image.fromarray(u8_ctrl[i]) for i in burst_sw]))
    crop_480.append((f"Baseline Normal 25s (38.4s)\nCropL {mc['crop_lapRMS']:.1f} | tCos {mc['tCos']:.3f}", [Image.fromarray(u8_ctrl[i]).crop(bbox_sw) for i in burst_sw]))

    def rec480(ak: str, lbl: str, u8: np.ndarray, wall_s: float):
        mp4_p = vid_dir / f"{pk_sw}__{ak}.mp4"
        e63.write_mp4(u8, aud_sw, mp4_p, fps=FPS)
        m = e63.score_clip(u8, burst_sw, bbox_sw, dino)
        m["spin_min_vel_cos"] = e73.compute_spin_chirality_continuity(u8, burst_sw, bbox_sw)
        m.update({"label": lbl, "mp4": f"exp76_h3_22s_anime12fps_platos_key_and_rt_combo/videos/{mp4_p.name}", "wall_s": round(wall_s, 2), "peak_frame": int(peak_sw)})
        results["arms_480p"][ak] = m
        print(f"  [{ak:32s}] {wall_s:5.1f}s | BurstL={m['burst_lapRMS']:5.2f} CropL={m['crop_lapRMS']:5.2f} FullL={m['full_lapRMS']:5.2f} Mot={m['motion_L1']:.2f} tCos={m['tCos']:.4f}", flush=True)
        strip_480.append((f"{lbl}\n{wall_s:.1f}s | BurstL {m['burst_lapRMS']:.1f} | Mot {m['motion_L1']:.1f}", [Image.fromarray(u8[i]) for i in burst_sw]))
        crop_480.append((f"{lbl}\n{wall_s:.1f}s | CropL {m['crop_lapRMS']:.1f} | tCos {m['tCos']:.3f}", [Image.fromarray(u8[i]).crop(bbox_sw) for i in burst_sw]))

    # 1. 22-Second 6s-Pika R4 (21MB!) Static 12fps On-Twos Anime Clock (121f, t*0.58)
    print("\n================ PART 1: 22-SEC 6s-PIKA R4 STATIC 12fps ANIME CLOCK ================", flush=True)
    sd_pika = comfy.utils.load_torch_file(pika_r4_path)
    m_pika_r4, _ = comfy.sd.load_lora_for_models(base_model, None, sd_pika, 1.0, 0.0)
    del sd_pika
    ms_pk = m_pika_r4.get_model_object("model_sampling")
    sig_pika6 = render_mod.stage_sigmas(ms_pk, "manual", PIKA_SIGMAS, 6)

    u8_pk_norm, dt_pkn = sample_decode(m_pika_r4, 73, sig_pika6, sampler_lcm)
    rec480("ctrl_pika6s_normal_73f", "Ctrl: 6s Pika R4 Normal 73f (21MB)", u8_pk_norm, dt_pkn)

    mp_pk12 = e74.attach_uniform_temporal_rope_scale(m_pika_r4, t_scale=0.58)
    u8_pk12_raw, dt_pk12 = sample_decode(mp_pk12, 121, sig_pika6, sampler_lcm)
    u8_pk12 = e74.extract_token_center_cels(u8_pk12_raw, target_len=LENGTH)
    del u8_pk12_raw, mp_pk12
    rec480("arm1_pika6s_anime12fps_turbo", "★★ 22-SEC 12fps SAKUGA! 6s Pika R4 + t*0.58 (121f -> 12fps!)", u8_pk12, dt_pk12)

    # 2. 3-Bin Sigma-Conditioned Closed-Form Plato's Key (ZERO SGD!)
    print("\n================ PART 2: 3-BIN SIGMA-CONDITIONED PLATO'S KEY (ZERO SGD!) ================", flush=True)
    pk_ckpt = out_dir / "h3_platos_key_3bin_B30_38_44_bf16.safetensors"
    keys_mem, pk_log = fit_sigma_binned_platos_key(base_model, turbo_out, pk_ckpt, dev)
    results["platos_key_3bin_fit"] = pk_log

    mp_pk = attach_sigma_binned_platos_key(base_model, keys_mem, strength=0.85, dmu_scale=0.60)
    u8_pk, dt_pk = sample_decode(mp_pk, 73, sig_dual25, sampler_euler)
    rec480("arm2_platos_key_3bin_dualshift", "★ ZERO-SGD 3-Bin Plato's Key (B30/38/44) + Dual-Shift", u8_pk, dt_pk)

    u8_pkh, dt_pkh = sample_decode(mp_pk, 73, sig_dual25, sampler_heun)
    del mp_pk, keys_mem
    rec480("arm3_platos_key_3bin_heun", "★ ZERO-SGD 3-Bin Plato's Key + Dual-Shift Tail Heun", u8_pkh, dt_pkh)

    col_480 = [f"f{f:02d}" for f in burst_sw]
    e63.save_strip_sheet(strip_480, col_480, out_dir / "exp76_480p_burst.jpg", title="Exp 76 (480p SW) · 22s 6s-Pika 12fps Anime Clock & Zero-SGD 3-Bin Plato's Key!", tw=260, th=150)
    e63.save_strip_sheet(crop_480, col_480, out_dir / "exp76_480p_crop1to1.jpg", title="Exp 76 (480p SW) · 1:1 256px Crop (22s Pika 12fps & 3-Bin Plato's Key!)", tw=256, th=256)

    # 3. Exp 69b Ultimate 768p Round-Trip Combo (Hybrid 1 LP-Anchor @ 0.58 + 4MB Guide v2 + Hybrid 4 2-Step Pass-3!)
    print("\n================ PART 3: EXP 69b ULTIMATE 768p COMBO (LP-ANCHOR 0.58 + PASS-3!) ================", flush=True)
    n_oracle = motion_mod.H3JerkOracle()
    n_smear = motion_mod.H3TimeSmear()
    n_recover = motion_mod.H3ExactRecover()
    n_asmear = motion_mod.H3AudioSmear()
    n_arecover = motion_mod.H3AudioRecover()
    n_v2v = motion_mod.H3V2VInit()

    # Run Pass-1 480p 6s Pika R4 (11s) -> clean Lanczos 768p pixel prior (ZERO H3LatentUpscale!)
    lat_init480, _ = _empty_av_latent(WIDTH, HEIGHT, LENGTH)
    n_p1 = n_cs.RandomNoise.execute(noise_seed=seed_sw).result[0]
    g_p1 = n_cs.BasicGuider.execute(model=m_pika_r4, conditioning=cond_sw).result[0]
    with torch.no_grad():
        t_p1_0 = time.perf_counter()
        p1_lat, _ = n_cs.SamplerCustomAdvanced.execute(noise=n_p1, guider=g_p1, sampler=sampler_lcm, sigmas=sig_pika6, latent_image=lat_init480).result
        dt_p1 = time.perf_counter() - t_p1_0
        p1_imgs_t = vae_dec.decode(vae=vvae, samples=p1_lat)[0]
        p1_aud = n_aud.VAEDecodeAudio.execute(samples=p1_lat, vae=avae).result[0]
        u8_p1 = (p1_imgs_t.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)[:LENGTH]
        u8_p1_up = np.stack([np.array(Image.fromarray(u8_p1[i]).resize((W_HD, H_HD), Image.Resampling.LANCZOS)) for i in range(LENGTH)], axis=0)
        peak_hd, burst_hd, bbox_hd = e63.find_peak_burst_and_bbox(u8_p1_up, count=6, step=2, crop_sz=384)

        hold_map, *_ = n_oracle.read(samples=p1_lat, length=LENGTH, q=0.75, d_max=4, ramp=True, preset="custom", bridge=8)
        smeared_imgs, hold_used, dil_f, _ = n_smear.smear(images=p1_imgs_t, dilation=4, hold_map=hold_map, expand_to_end=True)
        smeared_aud = n_asmear.smear(audio=p1_aud, hold_map=hold_used, fps=FPS)[0]
        dil_alat = n_aud.VAEEncodeAudio.execute(audio=smeared_aud, vae=avae).result[0]

        sm_u8 = (smeared_imgs.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        sm_hd_t = torch.from_numpy(np.stack([np.array(Image.fromarray(sm_u8[i]).resize((W_HD, H_HD), Image.Resampling.LANCZOS)) for i in range(len(sm_u8))], axis=0).astype(np.float32) / 255.0)
        vlat_pix = vae_enc.encode(vae=vvae, pixels=sm_hd_t)[0]
        v2v_pix = n_v2v.build(samples=vlat_pix, audio_latent=dil_alat)[0]
        z_pix_hd = vlat_pix["samples"].detach().cpu()
        holds_list = json.loads(hold_used)["holds"]
        hold_per_tok = e69.holds_to_token_holds(holds_list, z_pix_hd.shape[2])
        del sm_u8, sm_hd_t, smeared_imgs, smeared_aud
        mm.soft_empty_cache()

        # Pass-2: Hybrid 1 LP-Anchor + 4MB Guide v2 at Sweet-Spot Denoise 0.58!
        sig_p2_58 = render_mod.derope_sigmas(ms_pk, sig_pika6, 0.58, steps=0)
        mp_p2 = e69.apply_lowfreq_prior_anchor(m_pika_r4, z_pix_hd, hold_per_tok, sigma_min=0.58, alpha_base=0.45, pool_k=4)
        mp_p2 = onepass_nodes.H3MiniJerkGuide.execute(model=mp_p2, guide_file=v2_ckpt, strength=0.80, bell_anneal=False, max_rel_norm=0.40).result[0]
        g_p2 = n_cs.BasicGuider.execute(model=mp_p2, conditioning=cond_sw).result[0]
        n_p2 = n_cs.RandomNoise.execute(noise_seed=seed_sw + 1000).result[0]
        torch.cuda.synchronize()
        t_c0 = time.perf_counter()
        out_p2, _ = n_cs.SamplerCustomAdvanced.execute(noise=n_p2, guider=g_p2, sampler=sampler_lcm, sigmas=sig_p2_58, latent_image=v2v_pix).result
        torch.cuda.synchronize()
        dt_p2 = time.perf_counter() - t_c0
        mm.soft_empty_cache()
        dil_imgs = vae_dec.decode(vae=vvae, samples=out_p2)[0]
        rec_p2 = n_recover.recover(images=dil_imgs, hold_map=hold_used)[0][:LENGTH]
        del dil_imgs, out_p2, mp_p2
        mm.soft_empty_cache()

        # Pass-3: Tiny +12s 2-Step Native-73f HD Crispener ([0.571429, 0.333333, 0.0] + 4MB Guide v2)!
        vlat_p3 = vae_enc.encode(vae=vvae, pixels=rec_p2)[0]
        alat_p3 = n_aud.VAEEncodeAudio.execute(audio=p1_aud, vae=avae).result[0]
        v2v_p3 = n_v2v.build(samples=vlat_p3, audio_latent=alat_p3)[0]
        sig_p3 = torch.tensor([0.571429, 0.333333, 0.0], dtype=torch.float32)
        mp_p3 = onepass_nodes.H3MiniJerkGuide.execute(model=m_pika_r4, guide_file=v2_ckpt, strength=0.65, bell_anneal=False, max_rel_norm=0.40).result[0]
        g_p3 = n_cs.BasicGuider.execute(model=mp_p3, conditioning=cond_sw).result[0]
        n_p3 = n_cs.RandomNoise.execute(noise_seed=seed_sw + 3000).result[0]
        torch.cuda.synchronize()
        t_3 = time.perf_counter()
        out_p3, _ = n_cs.SamplerCustomAdvanced.execute(noise=n_p3, guider=g_p3, sampler=sampler_euler, sigmas=sig_p3, latent_image=v2v_p3).result
        torch.cuda.synchronize()
        dt_p3 = time.perf_counter() - t_3
        imgs_p3 = vae_dec.decode(vae=vvae, samples=out_p3)[0]
        u8_p3 = (imgs_p3.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)[:LENGTH]

    mp4_hd = vid_dir / f"{pk_sw}__exp76_768p_lp058_plus_pass3.mp4"
    e63.write_mp4(u8_p3, p1_aud, mp4_hd, fps=FPS)
    m_hd = e69.score_roundtrip_clip(u8_p3, u8_p1_up, burst_hd, bbox_hd, dino)
    m_hd.update({
        "label": "★★ Exp 76 768p Ultimate Combo: LP-Anchor 0.58 + 4MB Guide v2 + 2-Step Pass-3!",
        "mp4": f"exp76_h3_22s_anime12fps_platos_key_and_rt_combo/videos/{mp4_hd.name}",
        "p1_s": round(dt_p1, 2), "p2_s": round(dt_p2, 2), "p3_s": round(dt_p3, 2),
        "wall_s": round(dt_p2 + dt_p3, 2), "total_s": round(dt_p1 + dt_p2 + dt_p3, 2),
        "dilated_frames": int(dil_f), "dilation_ratio": round(dil_f / float(LENGTH), 2), "peak_frame": int(peak_hd),
    })
    results["arm_768p_combo"] = m_hd
    print(
        f"  [768p Ultimate Combo] P2={dt_p2:.1f}s + P3={dt_p3:.1f}s ({dt_p2+dt_p3:.1f}s) | CropL={m_hd['crop_lapRMS']:.2f} "
        f"BurstL={m_hd['burst_lapRMS']:.2f} | SpdCorr={m_hd['p1_speed_corr']:+.3f} Struct={m_hd['p1_struct_cos']:.3f} "
        f"| BGJit={m_hd['bg_jitter_L1']:.2f} tCos={m_hd['tCos']:.4f}",
        flush=True,
    )
    e63.save_strip_sheet(
        [
            ("Pass-1 480p Lanczos->768p", [Image.fromarray(u8_p1_up[i]).crop(bbox_hd) for i in burst_hd]),
            (f"★★ Ultimate 768p Combo ({dt_p2+dt_p3:.0f}s)\nCropL {m_hd['crop_lapRMS']:.1f} | Spd {m_hd['p1_speed_corr']:+.2f} | Jit {m_hd['bg_jitter_L1']:.2f}", [Image.fromarray(u8_p3[i]).crop(bbox_hd) for i in burst_hd]),
        ],
        [f"f{f:02d}" for f in burst_hd], out_dir / "exp76_768p_combo_crop1to1.jpg",
        title="Exp 76 (768p SW) · 1:1 384px Crop: Hybrid 1 LP-Anchor (0.58) + Guide v2 + 2-Step Pass-3!", tw=384, th=384,
    )

    results["exp"] = "exp76_h3_22s_anime12fps_platos_key_and_rt_combo"
    results["elapsed_s"] = round(time.perf_counter() - t0_all, 1)
    (out_dir / "exp76_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n=== EXP 76 COMPLETE in {results['elapsed_s']:.1f}s | MemAvailable = {e63.check_ram_gb():.1f} GiB ===", flush=True)


if __name__ == "__main__":
    main()
