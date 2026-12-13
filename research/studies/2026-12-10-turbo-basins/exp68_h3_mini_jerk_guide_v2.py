#!/usr/bin/env python3
"""Exp 68 — Production Multi-Domain ~4 MiB `H3 Mini Neural Jerk-Guide v2` (B30 + B38 + B44, Single File!).

Scales up Exp 65's jaw-dropping 25-second prototype (+21% OOD anime BurstL, +17.4% OOD CropL,
+11.7% zero-shot Native HD 768p CropL!) into a production-ready, multi-domain, single-file
(~4.0 MiB BF16) 1-pass anti-spaghetti neural guide for MiniMax-H3:

  1. 10 Diverse Paired (Pass-1, Pass-2 DeRoPE) Training Scenes (reusing Exp 65's 5 cached pairs +
     5 brand-new multi-domain pairs: 2D cel anime shonen dash, wildlife cheetah sprint, high-speed
     tennis jump serve, cinematic rock drummer solo, and rain-soaked contemporary water-splash dancer!).
  2. STRICTLY HELD OUT for 100% Unseen OOD Testing (NEVER seen in training!):
       - `swordswoman_cartwheel` (s20260813 — unseen anime cartwheel + 4 golden swords!)
       - `gymnast_backflip` (s7001 — unseen photoreal aerial backflip + 360° twist!)
       - `parkour_rooftop_flip` (s7901 — brand-new unseen urban parkour vault + frontflip!)
  3. 3-Block Bottleneck-64 Architecture (`B30` mid-kinematic + `B38` + `B44` late de-smear =
     ONLY ~4.05 MiB BF16 in ONE unified `.safetensors` file!) with:
       - Dense 6-sigma supervision `[0.95, 0.85, 0.72, 0.57, 0.40, 0.25]` across BOTH Normal Base
         25s AND 6s Pika trajectories (120 full-video paired hidden-state snapshots — 6x richer than Exp 65!)
       - Cosine-bell step annealing + token-norm safety cap (eliminates 1.5x over-push limb splitting!)
  4. Full OOD Evaluation on Normal 25-Step Base H3 (480p + Native HD 1280x704 768p!) AND Fast 6s Pika R4,
     both standalone (`0.85x`, `1.0x`) AND stacked with `Bell-Annealed Virtual Micro-DeRoPE`!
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
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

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
    PIKA_SIGMAS,
    PROMPTS as EXP63_PROMPTS,
    WIDTH,
    _find_video_seg,
    _step_progress,
    check_ram_gb,
    compute_live_jerk_mask,
    find_peak_burst_and_bbox,
    read_mp4_frames,
    save_strip_sheet,
    score_clip,
    write_mp4,
)
from exp65_h3_mini_jerk_guide import (  # noqa: E402
    TRAIN_PROMPTS as EXP65_TRAIN_PROMPTS,
    load_mainodes_full,
)
from exp66a_h3_virtual_derope_and_hd768p import HD_HEIGHT, HD_WIDTH  # noqa: E402
from exp67_h3_virtual_derope_ood6_and_bell import bell_weight, build_virtual_micro_derope_v3  # noqa: E402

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
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo, MiniMaxH3SigmaShift, _empty_av_latent  # noqa: E402
import folder_paths  # noqa: E402
import nodes as core_nodes  # noqa: E402


NEW_TRAIN_PROMPTS: dict[str, dict[str, Any]] = {
    "anime_shonen_dash": {
        "seed_p1": 7501, "seed_p2": 7599,
        "prompt": (
            "integrated_multimodal_description: [Shot 1] 2D cel-shaded anime action sakuga, static wide camera on "
            "a moonlit bamboo forest bridge. A young anime samurai in a billowing indigo haori coat and white scarf "
            "sprints explosively from left to right, leaps into a rapid mid-air spinning draw-slash with a glowing "
            "cyan-edged katana that cleaves three falling bamboo leaves in crisp sharp arcs, scarf tails and coat "
            "sleeves snapping cleanly behind him before landing in a low crouch. Ultra-high shutter speed, razor-sharp "
            "anime ink lineart on every finger, blade edge, and flying leaf.\n\n"
            "overall_soundscape: Fast wooden sandals pounding bridge planks, crisp metallic blade unsheathe, sharp "
            "whooshing slash, rustling bamboo leaves.\n\nnon_diegetic_music: N/A"
        ),
    },
    "cheetah_sprint": {
        "seed_p1": 7601, "seed_p2": 7699,
        "prompt": (
            "integrated_multimodal_description: [Shot 1] Photorealistic National Geographic 35mm telephoto wildlife "
            "cinema, static side-tracking wide frame across golden sunlit African savanna grass at sunset. A sleek "
            "spotted cheetah bursts at full top-speed gallop across dry dirt and tall grass, spine flexing and "
            "extending violently with all four paws cycling fast and long spotted tail whipping straight out for "
            "balance, kicking up crisp clods of reddish dust and dry grass blades in sharp golden rim light. "
            "Ultra-high shutter speed, every black coat spot, flexing paw, and flying dust grain tack-sharp.\n\n"
            "overall_soundscape: Rapid thudding paws on dry earth, swishing savanna grass, warm wind.\n\n"
            "non_diegetic_music: N/A"
        ),
    },
    "tennis_serve": {
        "seed_p1": 7701, "seed_p2": 7799,
        "prompt": (
            "integrated_multimodal_description: [Shot 1] Photorealistic 35mm sports cinematography, static wide court "
            "camera behind baseline on a sunlit clay tennis stadium court. A male pro tennis player in white athletic "
            "shirt and dark shorts tosses a bright neon yellow tennis ball high, coils backward, launches explosively "
            "upward off both shoes, and whips his carbon racquet overhead in a blistering 130mph smash serve, kicking "
            "up a crisp spray of red clay dust as his wrist snaps forward on impact. Ultra-high shutter speed, crisp "
            "racquet strings, sharp spinning ball, zero arm blur.\n\n"
            "overall_soundscape: Sliding court shoes on clay, sharp athletic grunt, explosive crisp racquet crack, "
            "distant stadium hush.\n\nnon_diegetic_music: N/A"
        ),
    },
    "drummer_solo": {
        "seed_p1": 7801, "seed_p2": 7899,
        "prompt": (
            "integrated_multimodal_description: [Shot 1] Photorealistic 35mm concert cinema, static medium camera "
            "in a moody spotlighted wooden studio. A passionate rock drummer in a vintage black t-shirt unleashes "
            "a lightning-fast double-time drum fill across snare, rack toms, and shimmering brass crash cymbals, "
            "wooden drumsticks whipping rapidly up and down while bright bronze cymbals vibrate and flex cleanly "
            "in warm golden backlight. Ultra-high shutter speed, crisp solid wooden drumsticks, sharp fingers and "
            "cymbal edges with zero ghost trails.\n\n"
            "overall_soundscape: Explosive crisp rapid snare roll, punchy tom hits, bright shimmering crash cymbal "
            "bursts.\n\nnon_diegetic_music: N/A"
        ),
    },
    "water_splash_dancer": {
        "seed_p1": 7851, "seed_p2": 7899,
        "prompt": (
            "integrated_multimodal_description: [Shot 1] Photorealistic 35mm cinema, static wide camera at low ankle "
            "height in a dark backlit warehouse with shallow mirror-still water across concrete floor. A contemporary "
            "dancer in a flowing burnt-orange silk dress leaps barefoot into a rapid soaring spinning pirouette, "
            "kicking a dramatic shimmering arc of crystal-clear water droplets and crisp ribbons of silk through "
            "bright rim lighting before landing cleanly in a splash. Ultra-high shutter speed, every airborne water "
            "droplet, bare foot, and flying silk edge razor-sharp.\n\n"
            "overall_soundscape: Loud splash of bare feet kicking water, crisp spraying water droplets hitting "
            "concrete, rustling wet silk.\n\nnon_diegetic_music: N/A"
        ),
    },
}

UNSEEN_OOD_NEW = {
    "parkour_rooftop_flip": {
        "seed": 7901,
        "prompt": (
            "integrated_multimodal_description: [Shot 1] Photorealistic 35mm action cinema, static wide rooftop "
            "camera at golden hour overlooking a city skyline. An agile traceur in a charcoal hoodie, cargo pants, "
            "and bright white sneakers sprints across a concrete roof, plants one hand cleanly on a waist-high steel "
            "ventilation unit for a fast speed-vault, immediately launches into a crisp mid-air tucked frontflip "
            "clearing a rooftop gap, and lands smoothly into a tight forward shoulder roll on gravel. Ultra-high "
            "shutter speed, razor-sharp sneakers, fingers, hoodie folds, and kicked-up gravel.\n\n"
            "overall_soundscape: Sneakers pounding concrete, metallic hand slap on steel vent, swift air whoosh "
            "during the flip, crisp gravel landing roll.\n\nnon_diegetic_music: N/A"
        ),
    },
}

HOOK_BLOCKS_V2 = [30, 38, 44]
BOTTLENECK_V2 = 64  # ~1.35 MiB per block x 3 = ~4.05 MiB total in ONE unified safetensors!


class MiniJerkGuideBlockV2(nn.Module):
    """~1.35 MiB BF16 per block: bottleneck=64, 3D temporal+spatial depthwise-separable convs, RMS + norm-cap."""

    def __init__(self, hidden_dim: int = 5376, bottleneck: int = BOTTLENECK_V2):
        super().__init__()
        self.in_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.proj_in = nn.Linear(hidden_dim, bottleneck, bias=False)
        self.meta_proj = nn.Linear(2, bottleneck, bias=True)  # [sigma, m_jerk]
        self.t_conv1 = nn.Conv3d(bottleneck, bottleneck, kernel_size=(3, 1, 1), padding=(1, 0, 0), groups=bottleneck)
        self.s_conv1 = nn.Conv3d(bottleneck, bottleneck, kernel_size=(1, 3, 3), padding=(0, 1, 1), groups=bottleneck)
        self.pw1 = nn.Conv3d(bottleneck, bottleneck, kernel_size=1)
        self.t_conv2 = nn.Conv3d(bottleneck, bottleneck, kernel_size=(3, 1, 1), padding=(1, 0, 0), groups=bottleneck)
        self.s_conv2 = nn.Conv3d(bottleneck, bottleneck, kernel_size=(1, 3, 3), padding=(0, 1, 1), groups=bottleneck)
        self.pw2 = nn.Conv3d(bottleneck, bottleneck, kernel_size=1)
        self.proj_out = nn.Linear(bottleneck, hidden_dim, bias=False)
        nn.init.zeros_(self.proj_out.weight)

    def forward(self, h_vid: torch.Tensor, T: int, H: int, W: int, m_tok: torch.Tensor, sigma_val: float, max_rel_norm: float = 0.45) -> torch.Tensor:
        dtype = h_vid.dtype
        hf = h_vid.float()
        rms_h = hf.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1.0)
        x = self.proj_in(self.in_norm(hf))
        sig_col = torch.full_like(m_tok.reshape(-1, 1), float(sigma_val))
        x = x + self.meta_proj(torch.cat([sig_col, m_tok.reshape(-1, 1).float()], dim=-1))
        C = x.shape[-1]
        x5 = x.view(T, H, W, C).permute(3, 0, 1, 2).unsqueeze(0)
        r1 = F.silu(self.s_conv1(F.silu(self.t_conv1(x5))))
        x5 = x5 + self.pw1(r1)
        r2 = F.silu(self.s_conv2(F.silu(self.t_conv2(x5))))
        x5 = x5 + self.pw2(r2)
        out_n = self.proj_out(x5.squeeze(0).permute(1, 2, 3, 0).reshape(T * H * W, C))
        gate = 0.12 + 0.88 * m_tok.reshape(-1, 1).float()
        dh = out_n * rms_h * gate
        # Soft norm-ratio safety guard (prevents limb splitting at high strengths!)
        if max_rel_norm > 0.0:
            h_norm = hf.norm(dim=-1, keepdim=True).clamp(min=1.0)
            dh_norm = dh.norm(dim=-1, keepdim=True).clamp(min=1e-5)
            cap = (max_rel_norm * h_norm / dh_norm).clamp(max=1.0)
            dh = dh * cap
        return dh.to(dtype)


def attach_guide_v2(
    base_mp,
    guides: dict[int, MiniJerkGuideBlockV2],
    strength: float = 1.0,
    use_bell: bool = True,
    p_range: tuple[float, float] = (0.08, 0.90),
):
    """Attach unified 3-block MiniJerkGuideBlockV2 cleanly via double_block (chains existing patches!)."""
    mp = base_mp.clone()
    if strength <= 0.0:
        return mp
    existing_dit = mp.model_options.get("transformer_options", {}).get("patches_replace", {}).get("dit", {})
    for bi, gmod in guides.items():
        gmod.eval()
        prev_patch = existing_dit.get(("double_block", bi))

        def make_patch(gm, prev_fn):
            def fn(args, extra):
                h_out = prev_fn(args, extra)["img"] if prev_fn is not None else extra["original_block"](args)["img"]
                t_opts = args["transformer_options"]
                prog = _step_progress(t_opts)
                if use_bell:
                    w_step = bell_weight(prog, p_range[0], p_range[1])
                    if w_step < 1e-3:
                        return {"img": h_out}
                else:
                    if not (p_range[0] <= prog <= p_range[1]):
                        return {"img": h_out}
                    w_step = 1.0
                sig = t_opts.get("sigmas", None)
                sval = float(sig.flatten()[0].item()) if isinstance(sig, torch.Tensor) and sig.numel() > 0 else 0.5
                va, vb, T, H, W = _find_video_seg(args["layout"])
                m_tok, _ = compute_live_jerk_mask(h_out[va:vb], T, H, W)
                with torch.no_grad():
                    dh = gm(h_out[va:vb], T, H, W, m_tok, sval, max_rel_norm=0.40)
                h_new = h_out.clone()
                h_new[va:vb] = h_out[va:vb] + (strength * w_step) * dh
                return {"img": h_new}
            return fn

        mp.set_model_patch_replace(make_patch(gmod, prev_patch), "dit", "double_block", bi)
    return mp


def main() -> None:
    t0_all = time.perf_counter()
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    out_dir = turbo_out / "exp68_h3_mini_jerk_guide_v2"
    vid_dir = out_dir / "videos"
    pair_dir = out_dir / "train_pairs"
    cond_dir = out_dir / "cond_cache"
    ckpt_dir = out_dir / "guides"
    for d in (out_dir, vid_dir, pair_dir, cond_dir, ckpt_dir):
        d.mkdir(parents=True, exist_ok=True)

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    print(f"[SYS] Start Exp 68 (4 MiB Multi-Domain Mini Neural Jerk-Guide v2) | RAM={check_ram_gb():.1f}G", flush=True)
    motion_mod, render_mod, dials_nodes = load_mainodes_full(COMFY_ROOT)

    e65_cond_dir = turbo_out / "exp65_h3_mini_jerk_guide" / "cond_cache"
    e65_pair_dir = turbo_out / "exp65_h3_mini_jerk_guide" / "train_pairs"
    e66_hd_conds = turbo_out / "exp66a_h3_virtual_derope_and_hd768p" / "hd_cond_cache"

    all_train = {**EXP65_TRAIN_PROMPTS, **NEW_TRAIN_PROMPTS}
    all_ood = {
        "swordswoman_cartwheel": EXP63_PROMPTS["swordswoman_cartwheel"],
        "gymnast_backflip": EXP63_PROMPTS["gymnast_backflip"],
        "parkour_rooftop_flip": UNSEEN_OOD_NEW["parkour_rooftop_flip"],
    }
    all_needed_texts = {k: v["prompt"] for k, v in {**all_train, **all_ood}.items()}

    # 1. Symlink existing conds & encode only the 6 brand-new prompts with Qwen3-VL-32B, then unload completely!
    missing = []
    for pk in all_needed_texts:
        if (cond_dir / f"{pk}.pt").exists():
            continue
        if (e65_cond_dir / f"{pk}.pt").exists():
            os.symlink(e65_cond_dir / f"{pk}.pt", cond_dir / f"{pk}.pt")
            continue
        missing.append(pk)

    if missing:
        te_path = str(models_root / "text_encoders" / "minimax_h3" / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
        print(f"=== Encoding {len(missing)} new multi-domain prompts with Qwen3-VL-32B ===", flush=True)
        with torch.no_grad():
            clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.MINIMAX)
            for pk in missing:
                c, _ = MiniMaxH3ImageToVideo.execute(
                    clip=clip, vae=None, prompt=all_needed_texts[pk], width=WIDTH, height=HEIGHT, length=LENGTH
                ).result
                torch.save(c, cond_dir / f"{pk}.pt")
                print(f"  [COND] Cached {pk}.pt", flush=True)
        del clip
        mm.unload_all_models()
        mm.soft_empty_cache()
        gc.collect()
        torch.cuda.empty_cache()

    conds = {pk: torch.load(cond_dir / f"{pk}.pt", map_location="cpu", weights_only=False) for pk in all_needed_texts}
    conds_hd = {pk: torch.load(e66_hd_conds / f"{pk}_hd.pt", map_location="cpu", weights_only=False) for pk in ("swordswoman_cartwheel", "knight_sword_arc")}

    # 2. Load MiniMax-H3 FL2VA (int8_convrot) + Video/Audio VAEs strictly on GPU 1
    unet_path = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    vvae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_video_vae_fp16.safetensors")
    avae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_audio_vae_fp32.safetensors")

    base_unshifted = comfy.sd.load_diffusion_model(unet_path)
    base_shifted = MiniMaxH3SigmaShift.execute(model=base_unshifted, shift_video=12.0, shift_audio=3.0).result[0]
    vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vvae_path))
    avae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(avae_path))

    lora_pika_r4 = "minimax_h3-lightx2v/minimal_r1/pika_h3_flex_fl2va_r4_B20_49_bf16.safetensors"
    m_pika_p1 = dials_nodes.TurboUnclamp.execute(
        model=base_shifted, lora_name=lora_pika_r4, strength=1.0, mean_clamp=0.0, gate_steps=2,
        max_rank=4, min_block=20,
    ).result[0]
    m_pika_p2 = dials_nodes.TurboUnclamp.execute(
        model=base_shifted, lora_name=lora_pika_r4, strength=1.0, mean_clamp=1.0, gate_steps=1,
        max_rank=4, min_block=20,
    ).result[0]

    n_oracle = motion_mod.H3JerkOracle()
    n_smear = motion_mod.H3TimeSmear()
    n_asmear = motion_mod.H3AudioSmear()
    n_v2v = motion_mod.H3V2VInit()
    n_recover = motion_mod.H3ExactRecover()
    vae_dec_node = core_nodes.VAEDecode()
    vae_enc_node = core_nodes.VAEEncode()

    ms_pika = m_pika_p1.get_model_object("model_sampling")
    sig_pika = render_mod.stage_sigmas(ms_pika, "manual", PIKA_SIGMAS, 6)
    sig_pika_p2 = render_mod.derope_sigmas(ms_pika, sig_pika, 0.48, steps=0)
    ms_base = base_unshifted.get_model_object("model_sampling")
    sig_base25 = render_mod.stage_sigmas(ms_base, "simple", "", 25)

    @torch.no_grad()
    def run_sampler(mp, cond, lat_dict, seed: int, sampler_name: str, sigs: torch.Tensor):
        noise_obj = n_cs.RandomNoise.execute(noise_seed=seed).result[0]
        guider = n_cs.BasicGuider.execute(model=mp, conditioning=cond).result[0]
        sampler = n_cs.KSamplerSelect.execute(sampler_name=sampler_name).result[0]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_lat, _ = n_cs.SamplerCustomAdvanced.execute(
            noise=noise_obj, guider=guider, sampler=sampler, sigmas=sigs, latent_image=lat_dict,
        ).result
        torch.cuda.synchronize()
        return out_lat, time.perf_counter() - t0

    @torch.no_grad()
    def decode_av(lat_dict):
        imgs_t = vae_dec_node.decode(vae=vvae, samples=lat_dict)[0]
        aud = n_aud.VAEDecodeAudio.execute(samples=lat_dict, vae=avae).result[0]
        u8 = (imgs_t.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        return imgs_t, u8, aud

    # ==================== STAGE 1: COLLECT 10 MULTI-DOMAIN PAIRED (PASS-1, PASS-2 DEROPE) LATENTS ====================
    print("\n================ STAGE 1: 10 Multi-Domain Paired DeRoPE Latents (5 Reused + 5 New!) ================", flush=True)
    train_latents: dict[str, dict[str, torch.Tensor]] = {}
    for pk, pinfo in all_train.items():
        pair_pt = pair_dir / f"{pk}_pair.pt"
        if not pair_pt.exists() and (e65_pair_dir / f"{pk}_pair.pt").exists():
            os.symlink(e65_pair_dir / f"{pk}_pair.pt", pair_pt)
        if pair_pt.exists():
            train_latents[pk] = torch.load(pair_pt, map_location="cpu", weights_only=False)
            print(f"  [REUSE] {pk:22s}", flush=True)
            continue
        if check_ram_gb() < 15.0:
            raise RuntimeError(f"RAM guard: {check_ram_gb():.1f} GiB")
        init_lat, actual_len = _empty_av_latent(WIDTH, HEIGHT, LENGTH)
        p1_lat, t1 = run_sampler(m_pika_p1, conds[pk], init_lat, pinfo["seed_p1"], "lcm", sig_pika)
        p1_imgs, _u8, p1_aud = decode_av(p1_lat)
        hold_map, *_ = n_oracle.read(samples=p1_lat, length=actual_len, q=0.75, d_max=4, ramp=True, preset="custom", bridge=8)
        sm_imgs, hold_used, dil_len, _ = n_smear.smear(images=p1_imgs, dilation=4, hold_map=hold_map, expand_to_end=True)
        sm_aud = n_asmear.smear(audio=p1_aud, hold_map=hold_used, fps=FPS)[0]
        with torch.no_grad():
            dil_vlat = vae_enc_node.encode(vae=vvae, pixels=sm_imgs)[0]
            dil_alat = n_aud.VAEEncodeAudio.execute(audio=sm_aud, vae=avae).result[0]
        v2v_lat = n_v2v.build(samples=dil_vlat, audio_latent=dil_alat, audio_mode="follow the original performance (0.5)", audio_strength=0.5)[0]
        p2_lat, t2 = run_sampler(m_pika_p2, conds[pk], v2v_lat, pinfo["seed_p2"], "lcm", sig_pika_p2)
        p2_dil_imgs, _, _ = decode_av(p2_lat)
        rec_imgs = n_recover.recover(images=p2_dil_imgs, hold_map=hold_used)[0]
        with torch.no_grad():
            x0_p1 = vae_enc_node.encode(vae=vvae, pixels=p1_imgs)[0]["samples"].detach().float().cpu()
            x0_p2 = vae_enc_node.encode(vae=vvae, pixels=rec_imgs)[0]["samples"].detach().float().cpu()
            a0 = p1_lat["samples"].unbind()[1].detach().float().cpu()
        payload = {"x0_p1": x0_p1, "x0_p2": x0_p2, "a0": a0}
        torch.save(payload, pair_pt)
        train_latents[pk] = payload
        print(f"  [PAIR] {pk:22s} | P1={t1:.1f}s P2={t2:.1f}s (dil={dil_len}f) | diffL1={(x0_p2-x0_p1).abs().mean():.4f} | RAM={check_ram_gb():.1f}G", flush=True)
        del p1_lat, p1_imgs, _u8, p1_aud, sm_imgs, sm_aud, dil_vlat, dil_alat, v2v_lat, p2_lat, p2_dil_imgs, rec_imgs
        torch.cuda.empty_cache()

    # ==================== STAGE 2 & 3: CAPTURE DENSE 6-SIGMA BASE+PIKA TARGETS & TRAIN UNIFIED ~4 MiB GUIDE V2 ====================
    unified_ckpt = ckpt_dir / "h3_mini_jerk_guide_v2_B30_38_44_bf16.safetensors"
    dev = torch.device("cuda:0")
    guides_v2: dict[int, MiniJerkGuideBlockV2] = {}
    train_log: dict[str, Any] = {}

    if unified_ckpt.exists():
        print(f"\n=== [RESUME] Loading unified {unified_ckpt.name} from disk! ===", flush=True)
        sd_all = load_file(str(unified_ckpt))
        for bi in HOOK_BLOCKS_V2:
            g = MiniJerkGuideBlockV2(hidden_dim=5376, bottleneck=BOTTLENECK_V2).to(dev)
            pref = f"block_{bi}."
            g.load_state_dict({k[len(pref):]: v.float() for k, v in sd_all.items() if k.startswith(pref)})
            g.eval()
            guides_v2[bi] = g
        train_log["resumed"] = True
    else:
        TRAIN_SIGMAS = [0.95, 0.85, 0.72, 0.57, 0.40, 0.25]
        print(f"\n================ STAGE 2: Capturing 60 Paired Multi-Model (Base + Pika) Targets @ {HOOK_BLOCKS_V2} ================", flush=True)
        snap_hidden: dict[int, list[dict[str, Any]]] = {b: [] for b in HOOK_BLOCKS_V2}

        def capture_one(mp, cond, x0_v: torch.Tensor, a0_t: torch.Tensor, noise_seed: int, sigma_val: float):
            from comfy.nested_tensor import NestedTensor
            captured: dict[int, torch.Tensor] = {}
            thw_box: dict[str, tuple[int, int, int]] = {}
            mp_c = mp.clone()
            for bi in HOOK_BLOCKS_V2:
                def make_c(b_idx):
                    def fn(args, extra):
                        h_out = extra["original_block"](args)["img"]
                        va, vb, T, H, W = _find_video_seg(args["layout"])
                        captured[b_idx] = h_out[va:vb].detach().to(torch.bfloat16).cpu()
                        thw_box["thw"] = (T, H, W)
                        return {"img": h_out}
                    return fn
                mp_c.set_model_patch_replace(make_c(bi), "dit", "double_block", bi)
            lat_in = {"samples": NestedTensor((x0_v.cpu(), a0_t.cpu()))}
            sigs_1s = torch.tensor([sigma_val, 0.0], dtype=torch.float32)
            noise_obj = n_cs.RandomNoise.execute(noise_seed=noise_seed).result[0]
            guider = n_cs.BasicGuider.execute(model=mp_c, conditioning=cond).result[0]
            samp = n_cs.KSamplerSelect.execute(sampler_name="euler").result[0]
            with torch.no_grad():
                n_cs.SamplerCustomAdvanced.execute(noise=noise_obj, guider=guider, sampler=samp, sigmas=sigs_1s, latent_image=lat_in)
            del mp_c
            return captured, thw_box["thw"]

        # Capture half on Normal Base (base_unshifted) and half on 6s Pika (m_pika_p1) -> dual-model generalization!
        for ci, (pk, pair) in enumerate(train_latents.items()):
            x0_p1, x0_p2, a0 = pair["x0_p1"], pair["x0_p2"], pair["a0"]
            for si, sval in enumerate(TRAIN_SIGMAS):
                n_seed = 20000 + ci * 100 + si
                # Alternate Base vs Pika so every scene teaches BOTH Normal Base 25s AND Fast Turbo trajectories!
                use_base = ((ci + si) % 2 == 0)
                mp_src = base_unshifted if use_base else m_pika_p1
                cap_sm, thw = capture_one(mp_src, conds[pk], x0_p1, a0, n_seed, sval)
                cap_cl, _ = capture_one(mp_src, conds[pk], x0_p2, a0, n_seed, sval)
                for bi in HOOK_BLOCKS_V2:
                    snap_hidden[bi].append({"h_in": cap_sm[bi], "h_tgt": cap_cl[bi], "thw": thw, "sigma": sval})
            print(f"  [CAP] {pk:22s} | 6 sigmas done | total snaps/blk={len(snap_hidden[38])} | RAM={check_ram_gb():.1f}G", flush=True)

        mm.unload_all_models()
        mm.soft_empty_cache()
        gc.collect()
        torch.cuda.empty_cache()

        print("\n================ STAGE 3: Training Unified ~4.05 MiB MiniJerkGuideBlockV2 (B30, B38, B44) ================", flush=True)
        unified_sd: dict[str, torch.Tensor] = {}
        rng = np.random.default_rng(2026)
        for bi in HOOK_BLOCKS_V2:
            guide = MiniJerkGuideBlockV2(hidden_dim=5376, bottleneck=BOTTLENECK_V2).to(dev)
            n_steps = 900
            opt = torch.optim.AdamW(guide.parameters(), lr=2e-3, weight_decay=2e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-4)
            snaps = snap_hidden[bi]
            losses = []
            t_tr = time.perf_counter()
            for step in range(n_steps):
                idx = int(rng.integers(0, len(snaps)))
                item = snaps[idx]
                h_in, h_tgt = item["h_in"].to(dev), item["h_tgt"].to(dev)
                T, H, W = item["thw"]
                sval = item["sigma"]
                m_tok, _ = compute_live_jerk_mask(h_in, T, H, W)
                rms_h = h_in.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1.0)
                dh_tgt_n = (h_tgt.float() - h_in.float()) / rms_h
                # Train with max_rel_norm=0.45 cap active so network calibrates smoothly under safety cap!
                dh_pred_n = guide(h_in, T, H, W, m_tok, sval, max_rel_norm=0.45).float() / rms_h
                w = 1.0 + 5.0 * m_tok.reshape(-1, 1).float()
                l_huber = (w * F.smooth_l1_loss(dh_pred_n, dh_tgt_n, reduction="none", beta=0.25)).mean()
                hot = (m_tok.reshape(-1) > 0.25)
                l_cos = (1.0 - F.cosine_similarity(dh_pred_n[hot], dh_tgt_n[hot], dim=-1)).mean() if hot.any() else torch.tensor(0.0, device=dev)
                # Gentle L2 magnitude regularizer to prevent runaway sharpening on OOD scenes
                l_reg = 0.01 * dh_pred_n.pow(2).mean()
                loss = l_huber + 0.15 * l_cos + l_reg
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(guide.parameters(), 1.0); opt.step(); sched.step()
                losses.append(float(loss.item()))
                if (step + 1) in (1, 150, 450, 900):
                    print(f"  [V2 B{bi}] step {step+1:3d}/{n_steps} | loss={np.mean(losses[-30:]):.4f} (huber_n={l_huber.item():.4f}, cos={l_cos.item():.4f})", flush=True)
            guide.eval()
            for k, v in guide.state_dict().items():
                unified_sd[f"block_{bi}.{k}"] = v.detach().to(torch.bfloat16).cpu()
            guides_v2[bi] = guide
            train_log[f"v2_B{bi}"] = {"loss_start": round(losses[0], 4), "loss_end": round(float(np.mean(losses[-30:])), 4), "train_s": round(time.perf_counter() - t_tr, 1)}

        save_file(unified_sd, str(unified_ckpt), metadata={
            "model_family": "minimax_h3", "blocks": "30,38,44", "bottleneck": str(BOTTLENECK_V2),
            "version": "h3_mini_jerk_guide_v2", "train_scenes": str(len(all_train)),
        })
        sz_mib = unified_ckpt.stat().st_size / (1024 * 1024)
        train_log["unified_size_mib"] = round(sz_mib, 2)
        print(f"  [SAVED UNIFIED] {unified_ckpt.name} ({sz_mib:.2f} MiB total across 3 blocks!)", flush=True)
        del snap_hidden

    del train_latents
    gc.collect()
    torch.cuda.empty_cache()

    # ==================== STAGE 4: 100% UNSEEN OOD EVALUATION (3 SCENES x BASE 25s + PIKA 6s + NATIVE HD 768p!) ====================
    eval_out: dict[str, Any] = {"train_log": train_log, "ood_base25s": {}, "ood_pika6s": {}, "hd768p": {}}
    ood_arms = [
        ("ctrl_normal", "Baseline: Normal 1-Pass (0 Guide)", 0.0, False, None),
        ("v2_bell_085", "★ Guide v2 (4.0 MiB, 3-blk) Bell @ 0.85x (+0.1s!)", 0.85, True, None),
        ("v2_bell_110", "★ Guide v2 (4.0 MiB, 3-blk) Bell @ 1.10x (+0.1s!)", 1.10, True, None),
        ("v2_const_085", "Guide v2 (4.0 MiB, 3-blk) Const @ 0.85x (+0.1s!)", 0.85, False, None),
        ("v2_plus_micro_derope", "★ SYNERGY: Guide v2 Bell 0.85x + Bell Per-Token Micro-DeRoPE t=0.80!", 0.85, True, {"t_tok_beta": 0.80, "use_bell": True, "bell_range": (0.08, 0.88), "t_b_range": (16, 45)}),
    ]

    print("\n================ STAGE 4A: 3 Unseen OOD Scenes (Normal Base 25s & Fast 6s Pika R4) ================", flush=True)
    for phase_k, prefix, base_m, samp_name, sigs in [
        ("ood_base25s", "base25s", base_unshifted, "res_multistep", sig_base25),
        ("ood_pika6s", "pika6s", m_pika_p1, "lcm", sig_pika),
    ]:
        for pk, pinfo in all_ood.items():
            eval_out[phase_k][pk] = {}
            for ak, albl, gstr, ubell, rope_cfg in ood_arms:
                if check_ram_gb() < 15.0:
                    raise RuntimeError(f"RAM guard: {check_ram_gb():.1f} GiB")
                mp4 = vid_dir / f"{prefix}__{pk}__{ak}.mp4"
                if not mp4.exists():
                    mp_run = base_m.clone()
                    if rope_cfg:
                        mp_run = build_virtual_micro_derope_v3(mp_run, rope_cfg)
                    if gstr > 0.0:
                        mp_run = attach_guide_v2(mp_run, guides_v2, strength=gstr, use_bell=ubell)
                    init_lat, _ = _empty_av_latent(WIDTH, HEIGHT, LENGTH)
                    out_lat, dt = run_sampler(mp_run, conds[pk], init_lat, pinfo["seed"], samp_name, sigs)
                    _, u8, aud = decode_av(out_lat)
                    write_mp4(u8, aud, mp4, FPS)
                    eval_out[phase_k][pk][ak] = {"label": albl, "mp4": str(mp4.relative_to(turbo_out)), "wall_s": round(dt, 2)}
                    print(f"  [68|{prefix:7s}|{pk[:12]:12s}] {ak:22s} | {dt:5.1f}s | RAM={check_ram_gb():.1f}G", flush=True)
                    del mp_run, out_lat, u8, aud
                else:
                    eval_out[phase_k][pk][ak] = {"label": albl, "mp4": str(mp4.relative_to(turbo_out)), "wall_s": 0.0}

    print("\n================ STAGE 4B: ZERO-SHOT NATIVE HD 1280x704 (768p) GUIDE v2 ================", flush=True)
    hd_arms = [
        ("hd_v2_bell_085", "★ HD 768p Zero-Shot: Guide v2 (4.0 MiB) Bell @ 0.85x (+1s!)", 0.85, True, None),
        ("hd_v2_plus_derope", "★ HD 768p Synergy: Guide v2 Bell 0.85x + Per-Token Micro-DeRoPE t=0.80!", 0.85, True, {"t_tok_beta": 0.80, "use_bell": False, "t_b_range": (16, 45)}),
    ]
    for pk, seed in (("swordswoman_cartwheel", 20260813), ("knight_sword_arc", 6001)):
        eval_out["hd768p"][pk] = {}
        for ak, albl, gstr, ubell, rope_cfg in hd_arms:
            if check_ram_gb() < 15.0:
                raise RuntimeError(f"RAM guard: {check_ram_gb():.1f} GiB")
            mp4 = vid_dir / f"b25_hd768__{pk}__{ak}.mp4"
            if not mp4.exists():
                mp_run = base_unshifted.clone()
                if rope_cfg:
                    mp_run = build_virtual_micro_derope_v3(mp_run, rope_cfg)
                mp_run = attach_guide_v2(mp_run, guides_v2, strength=gstr, use_bell=ubell)
                init_lat, _ = _empty_av_latent(HD_WIDTH, HD_HEIGHT, LENGTH)
                out_lat, dt = run_sampler(mp_run, conds_hd[pk], init_lat, seed, "res_multistep", sig_base25)
                _, u8, aud = decode_av(out_lat)
                write_mp4(u8, aud, mp4, FPS)
                eval_out["hd768p"][pk][ak] = {"label": albl, "mp4": str(mp4.relative_to(turbo_out)), "wall_s": round(dt, 2)}
                print(f"  [68-HD|{pk[:12]:12s}] {ak:20s} | {dt:5.1f}s | RAM={check_ram_gb():.1f}G", flush=True)
                del mp_run, out_lat, u8, aud
            else:
                eval_out["hd768p"][pk][ak] = {"label": albl, "mp4": str(mp4.relative_to(turbo_out)), "wall_s": 0.0}

    del base_unshifted, base_shifted, m_pika_p1, m_pika_p2, vvae, avae, guides_v2
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== Scoring Exp 68 (3 Unseen OOD Scenes + Native HD 768p) ===", flush=True)
    dino = DinoScorer(device="cuda:0")
    e33_vids = turbo_out / "exp33_h3_temporal_derope" / "videos"
    e66_vids = turbo_out / "exp66a_h3_virtual_derope_and_hd768p" / "videos"

    for phase_k, prefix in (("ood_base25s", "base25s"), ("ood_pika6s", "pika6s")):
        for pk in all_ood:
            ctrl_f = read_mp4_frames(vid_dir / f"{prefix}__{pk}__ctrl_normal.mp4", WIDTH, HEIGHT)
            peak_f, burst_idxs, bbox = find_peak_burst_and_bbox(ctrl_f, count=6, step=2, crop_sz=256)
            col_labels = [f"f{fi:02d}" for fi in burst_idxs]
            rows_full, rows_crop = [], []
            if pk == "swordswoman_cartwheel":
                e33_n = "swordswoman_cartwheel_base_25s_derope.mp4" if prefix == "base25s" else "swordswoman_cartwheel_pika_r4_unclamp_derope.mp4"
                ref_p = e33_vids / e33_n
                if ref_p.exists():
                    rf = read_mp4_frames(ref_p, WIDTH, HEIGHT)
                    rm = score_clip(rf, burst_idxs, bbox, dino)
                    eval_out[phase_k][pk]["ref_exp33_derope"] = {"label": "Gold Ref: 2-Pass DeRoPE", **rm}
                    rlbl = f"★ Gold Ref: 2-Pass DeRoPE\nBurstL={rm['burst_lapRMS']} CropL={rm['crop_lapRMS']} tCos={rm['tCos']}"
                    rows_full.append((rlbl, [Image.fromarray(rf[i]) for i in burst_idxs]))
                    rows_crop.append((rlbl, [Image.fromarray(rf[i]).crop(bbox) for i in burst_idxs]))
            for ak, albl, *_ in ood_arms:
                fr = read_mp4_frames(vid_dir / f"{prefix}__{pk}__{ak}.mp4", WIDTH, HEIGHT)
                m = score_clip(fr, burst_idxs, bbox, dino)
                rec = eval_out[phase_k][pk][ak]
                rec.update(m)
                ws = rec.get("wall_s", 0.0)
                rlbl = f"{albl} ({ws:.1f}s)\nBurstL={m['burst_lapRMS']} CropL={m['crop_lapRMS']} Mot={m['motion_L1']} tCos={m['tCos']}"
                rows_full.append((rlbl, [Image.fromarray(fr[i]) for i in burst_idxs]))
                rows_crop.append((rlbl, [Image.fromarray(fr[i]).crop(bbox) for i in burst_idxs]))
                print(f"  [68|{prefix:7s}|{pk[:12]:12s}] {ak:22s} | BurstL={m['burst_lapRMS']:5.2f} | CropL={m['crop_lapRMS']:5.2f} | Mot={m['motion_L1']:5.2f} | tCos={m['tCos']:.4f}", flush=True)
            save_strip_sheet(rows_full, col_labels, out_dir / f"exp68_{prefix}_{pk}_burst.jpg",
                             f"Exp 68 ({prefix}) · Unseen OOD 4 MiB Guide v2 (B30+38+44) | {pk} (Peak f{peak_f})")
            save_strip_sheet(rows_crop, col_labels, out_dir / f"exp68_{prefix}_{pk}_crop1to1.jpg",
                             f"Exp 68 ({prefix}) · 1:1 Peak-Jerk Crop {bbox} | {pk}", tw=256, th=256)

    for pk in ("swordswoman_cartwheel", "knight_sword_arc"):
        hn_f = read_mp4_frames(e66_vids / f"b25_hd768__{pk}__hd_normal.mp4", HD_WIDTH, HD_HEIGHT)
        peak_f, burst_idxs, bbox = find_peak_burst_and_bbox(hn_f, count=6, step=2, crop_sz=360)
        col_labels = [f"f{fi:02d}" for fi in burst_idxs]
        rows_full, rows_crop = [], []
        hd_eval = [
            ("hd_normal", "HD 768p Baseline: Normal 1-Pass (108s)", e66_vids / f"b25_hd768__{pk}__hd_normal.mp4"),
            ("hd_vderope_tok", "Exp 66B: HD Per-Token Micro-DeRoPE t=0.80 (109s)", e66_vids / f"b25_hd768__{pk}__hd_vderope_tok.mp4"),
        ] + [(ak, albl, vid_dir / f"b25_hd768__{pk}__{ak}.mp4") for ak, albl, *_ in hd_arms]
        for ak, albl, mp4p in hd_eval:
            fr = read_mp4_frames(mp4p, HD_WIDTH, HD_HEIGHT)
            m = score_clip(fr, burst_idxs, bbox, dino)
            eval_out["hd768p"][pk].setdefault(ak, {"label": albl}).update(m)
            rlbl = f"{albl}\nBurstL={m['burst_lapRMS']} CropL={m['crop_lapRMS']} Mot={m['motion_L1']} tCos={m['tCos']}"
            rows_full.append((rlbl, [Image.fromarray(fr[i]) for i in burst_idxs]))
            rows_crop.append((rlbl, [Image.fromarray(fr[i]).crop(bbox) for i in burst_idxs]))
            print(f"  [68-HD|{pk[:12]:12s}] {ak:20s} | BurstL={m['burst_lapRMS']:5.2f} | CropL={m['crop_lapRMS']:5.2f} | tCos={m['tCos']:.4f}", flush=True)
        save_strip_sheet(rows_full, col_labels, out_dir / f"exp68_hd768p_{pk}_burst.jpg",
                         f"Exp 68B (Native HD 1280x704) · Zero-Shot 4 MiB Guide v2 | {pk} (Peak f{peak_f})", tw=320, th=176)
        save_strip_sheet(rows_crop, col_labels, out_dir / f"exp68_hd768p_{pk}_crop1to1.jpg",
                         f"Exp 68B (Native HD 1280x704) · 1:1 Peak-Jerk Crop {bbox} | {pk}", tw=300, th=300)

    (out_dir / "exp68_metrics.json").write_text(json.dumps(eval_out, indent=2))
    print(f"\n[DONE] Exp 68 finished in {time.perf_counter() - t0_all:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
