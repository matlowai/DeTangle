#!/usr/bin/env python3
"""Exp 65 — MiniMax-H3 True ~3 MB 'Mini Neural Jerk-Guide' 1-Pass Hook (DeRoPE Distillation!).

Tests Dylan's hypothesis directly: can a tiny (~3 MB) learned 3D spatiotemporal neural guide hooked
into MiniMax-H3 approximate 2-pass DeRoPE's clean, non-spaghetti trajectories on temporally compressed
fast-motion frames in ONE SINGLE PASS (~1.02x runtime, zero V2V re-encode, zero frame dilation)?

Architecture (ZERO int8_convrot backprop — 100% activation/trajectory distillation!):
  1. Generates 5 diverse high-jerk paired (Pass-1 Smeared, Pass-2 DeRoPE Clean) training clips using
     ComfyUI-MAINodes Motion Lab (`knight_sword_arc`, `skateboard_kickflip`, `martial_arts_kick`,
     `fencer_lunge`, `breakdancer_windmill`) — strictly HOLDING OUT `swordswoman_cartwheel` (anime!)
     and `gymnast_backflip` (photoreal sports!) for 100% unseen OOD validation!
  2. Captures exact paired hidden states (h_smeared vs h_clean) at B38 & B44 plus paired latent
     predictions (x0_pred_smeared vs x0_derope) across denoising sigmas using the same noise ε.
  3. Trains two tiny ZeroInit Jerk-Gated 3D Spatiotemporal Residual Guides:
       - Hook A (`HiddenJerkGuide3D` @ B38 & B44, ~3.1 MB BF16): bottleneck 5376->128 + depthwise
         3D temporal/spatial convs + sigma/jerk gating -> predicts Δh* = h_clean - h_smeared;
         frozen B39-B49 + FinalLayer project the corrected features straight onto the crisp VAE manifold!
       - Hook B (`LatentJerkGuide3D` on denoised x0_pred, ~0.8 MB BF16): sees [x0_pred, Δ_t x0,
         Δ²_t x0, M_jerk, σ] across full 60x104 latent resolution -> directly removes intra-latent smear!
  4. Evaluates strictly OUT-OF-DISTRIBUTION on held-out `swordswoman_cartwheel` (s20260813) &
     `gymnast_backflip` (s7001) on BOTH Fast 6s Pika R4 AND Normal 25-Step Base MiniMax-H3!
"""
from __future__ import annotations

import gc
import importlib
import json
import os
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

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
    build_hooked_model,
    check_ram_gb,
    compute_live_jerk_mask,
    find_peak_burst_and_bbox,
    read_mp4_frames,
    save_strip_sheet,
    score_clip,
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
import comfy_extras.nodes_audio as n_aud  # noqa: E402
import comfy_extras.nodes_custom_sampler as n_cs  # noqa: E402
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo, MiniMaxH3SigmaShift, _empty_av_latent  # noqa: E402
import folder_paths  # noqa: E402
import nodes as core_nodes  # noqa: E402


TRAIN_PROMPTS: dict[str, dict[str, Any]] = {
    "knight_sword_arc": {
        "seed_p1": 6001, "seed_p2": 6099,
        "prompt": EXP63_PROMPTS["knight_sword_arc"]["prompt"],
    },
    "skateboard_kickflip": {
        "seed_p1": 7101, "seed_p2": 7199,
        "prompt": (
            "integrated_multimodal_description: [Shot 1] Photorealistic 35mm skate film, static low-angle camera "
            "at a concrete urban skatepark in crisp late afternoon sunlight. A young skater in a faded olive jacket "
            "and black jeans rolls fast from left to right, snaps the tail down hard, and pops a high explosive "
            "kickflip over a concrete pyramid — the skateboard spinning rapidly 360 degrees beneath his sneakers "
            "while his arms flare for balance before catching the deck cleanly and riding away. High shutter speed, "
            "every spinning wheel, sneaker lace, and flying speck of concrete grit crisp and sharp.\n\n"
            "overall_soundscape: Fast urethane wheels roaring on concrete, sharp wooden tail pop, brief spinning "
            "air whirr, solid four-wheel landing slap and roll-away.\n\nnon_diegetic_music: N/A"
        ),
    },
    "martial_arts_kick": {
        "seed_p1": 7201, "seed_p2": 7299,
        "prompt": (
            "integrated_multimodal_description: [Shot 1] Photorealistic 35mm action cinema, static wide camera at "
            "chest height in a sunlit wooden dojo with sliding paper shoji screens. A martial artist in a crisp "
            "white cotton gi and black belt pivots explosively into an airborne 540-degree spinning hook kick, "
            "white fabric sleeves and black belt tails whipping cleanly through the air before landing smoothly "
            "in a balanced fighting stance. Ultra-high shutter speed, crisp anatomy, hands, feet, and belt ends.\n\n"
            "overall_soundscape: Bare feet slapping polished wood floor, loud fabric snap, sharp rushing wind "
            "during the spinning kick, solid landing thump.\n\nnon_diegetic_music: N/A"
        ),
    },
    "fencer_lunge": {
        "seed_p1": 7301, "seed_p2": 7399,
        "prompt": (
            "integrated_multimodal_description: [Shot 1] Photorealistic 35mm sports film, static side-profile wide "
            "camera inside a bright grand hall with tall windows and wood floors. A competitive fencer in white "
            "fencing uniform and dark mesh mask executes a lightning-fast fleche lunge across the metallic piste, "
            "extending their steel foil arm straight forward while back leg kicks sharply off the strip and trailing "
            "arm whips backward for balance. High shutter speed, razor-sharp thin steel blade and crisp gloved hand.\n\n"
            "overall_soundscape: Squeaking rubber court shoes, rapid metallic footsteps on piste, sharp whipping "
            "slice of steel foil through air.\n\nnon_diegetic_music: N/A"
        ),
    },
    "breakdancer_windmill": {
        "seed_p1": 7401, "seed_p2": 7499,
        "prompt": (
            "integrated_multimodal_description: [Shot 1] Photorealistic 35mm street cinema, static medium-wide camera "
            "on a sunlit brick courtyard plaza. A breakdancer in a bright red track jacket, grey joggers, and white "
            "sneakers drops smoothly to his upper back and whips into two blazing-fast continuous windmill spins, "
            "legs scissoring wide in crisp circles above the bricks before popping cleanly back up onto both feet. "
            "High shutter speed, every sneaker, flying jacket fold, and finger completely sharp with zero smear.\n\n"
            "overall_soundscape: Sneakers scuffing brick, rhythmic fabric swish on each windmill rotation, quick "
            "pop-up stomp.\n\nnon_diegetic_music: N/A"
        ),
    },
}

OOD_TEST_PROMPTS = ["swordswoman_cartwheel", "gymnast_backflip"]


def load_mainodes_full(comfy_root: Path):
    from aiohttp import web
    import server
    if getattr(server.PromptServer, "instance", None) is None:
        server.PromptServer.instance = types.SimpleNamespace(routes=web.RouteTableDef())
    pkg_root = comfy_root / "custom_nodes" / "ComfyUI-MAINodes"
    if "mai_root" not in sys.modules:
        root_mod = types.ModuleType("mai_root")
        root_mod.__path__ = [str(pkg_root)]
        sys.modules["mai_root"] = root_mod
        dials_mod = types.ModuleType("mai_root.dials")
        dials_mod.__path__ = [str(pkg_root / "dials")]
        sys.modules["mai_root.dials"] = dials_mod
    motion_mod = importlib.import_module("mai_root.motion")
    render_mod = importlib.import_module("mai_root.render")
    dials_nodes = importlib.import_module("mai_root.dials.nodes")
    return motion_mod, render_mod, dials_nodes


# ==============================================================================
#  TINY ~3 MB MINI NEURAL JERK-GUIDES (HIDDEN-SPACE + LATENT-VELOCITY)
# ==============================================================================

class HiddenJerkGuide3D(nn.Module):
    """~1.55 MB BF16 per hooked block: bottleneck 5376->128 + 3D spatiotemporal convs + sigma/jerk gating."""

    def __init__(self, hidden_dim: int = 5376, bottleneck: int = 128):
        super().__init__()
        self.in_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.proj_in = nn.Linear(hidden_dim, bottleneck, bias=False)
        self.meta_proj = nn.Linear(2, bottleneck, bias=True)  # [sigma, m_jerk]
        # 3D spatiotemporal refinement (temporal k=3 + spatial k=3 depthwise-separable + temporal mix)
        self.t_conv1 = nn.Conv3d(bottleneck, bottleneck, kernel_size=(3, 1, 1), padding=(1, 0, 0), groups=bottleneck)
        self.s_conv1 = nn.Conv3d(bottleneck, bottleneck, kernel_size=(1, 3, 3), padding=(0, 1, 1), groups=bottleneck)
        self.pw1 = nn.Conv3d(bottleneck, bottleneck, kernel_size=1)
        self.t_conv2 = nn.Conv3d(bottleneck, bottleneck, kernel_size=(3, 1, 1), padding=(1, 0, 0), groups=bottleneck)
        self.pw2 = nn.Conv3d(bottleneck, bottleneck, kernel_size=1)
        self.proj_out = nn.Linear(bottleneck, hidden_dim, bias=False)
        nn.init.zeros_(self.proj_out.weight)  # ZeroInit -> exact identity at step 0!

    def forward(self, h_vid: torch.Tensor, T: int, H: int, W: int, m_tok: torch.Tensor, sigma_val: float) -> torch.Tensor:
        """h_vid: [T*H*W, D], m_tok: [T, H, W, 1] -> returns Δh: [T*H*W, D] scaled by live token RMS & masked by m_tok."""
        dtype = h_vid.dtype
        hf = h_vid.float()
        # Scale-invariant RMS matching: H3 hidden norms are ~500-2000; predict normalized delta then rescale!
        rms_h = hf.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1.0)
        x = self.proj_in(self.in_norm(hf))  # [N, C]
        sig_col = torch.full_like(m_tok.reshape(-1, 1), float(sigma_val))
        meta = self.meta_proj(torch.cat([sig_col, m_tok.reshape(-1, 1).float()], dim=-1))
        x = x + meta
        C = x.shape[-1]
        x5 = x.view(T, H, W, C).permute(3, 0, 1, 2).unsqueeze(0)  # [1, C, T, H, W]
        r = F.silu(self.t_conv1(x5))
        r = F.silu(self.s_conv1(r))
        x5 = x5 + self.pw1(r)
        r2 = F.silu(self.t_conv2(x5))
        x5 = x5 + self.pw2(r2)
        out = self.proj_out(x5.squeeze(0).permute(1, 2, 3, 0).reshape(T * H * W, C))
        # Soft residual gating + live RMS scaling so ZeroInit trains cleanly on 1000-scale H3 streams!
        gate = (0.15 + 0.85 * m_tok.reshape(-1, 1).float())
        return (out * rms_h * gate).to(dtype)


class LatentJerkGuide3D(nn.Module):
    """~0.75 MB BF16 full-latent micro-refiner: consumes [x0_pred, v_t, a_t, M_jerk, sigma] -> Δx0."""

    def __init__(self, lat_ch: int = 24, mid_ch: int = 64):
        super().__init__()
        in_ch = lat_ch * 3 + 2  # x0_pred (24) + Δ_t x0 (24) + Δ²_t x0 (24) + M_jerk (1) + sigma (1) = 74
        self.head = nn.Conv3d(in_ch, mid_ch, kernel_size=1)
        self.b1_t = nn.Conv3d(mid_ch, mid_ch, kernel_size=(3, 1, 1), padding=(1, 0, 0), groups=mid_ch)
        self.b1_s = nn.Conv3d(mid_ch, mid_ch, kernel_size=(1, 3, 3), padding=(0, 1, 1), groups=mid_ch)
        self.b1_p = nn.Conv3d(mid_ch, mid_ch, kernel_size=1)
        self.b2_t = nn.Conv3d(mid_ch, mid_ch, kernel_size=(3, 1, 1), padding=(1, 0, 0), groups=mid_ch)
        self.b2_s = nn.Conv3d(mid_ch, mid_ch, kernel_size=(1, 3, 3), padding=(0, 1, 1), groups=mid_ch)
        self.b2_p = nn.Conv3d(mid_ch, mid_ch, kernel_size=1)
        self.tail = nn.Conv3d(mid_ch, lat_ch, kernel_size=1)
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    @staticmethod
    def build_features(x0: torch.Tensor, sigma_val: float) -> tuple[torch.Tensor, torch.Tensor]:
        """x0: [1, 24, T, H, W] float32 -> (feats [1, 74, T, H, W], m_jerk [1, 1, T, H, W])."""
        B, C, T, H, W = x0.shape
        dv = torch.zeros_like(x0)
        da = torch.zeros_like(x0)
        if T >= 2:
            d1 = x0[:, :, 1:] - x0[:, :, :-1]
            dv[:, :, 0] = d1[:, :, 0]
            dv[:, :, -1] = d1[:, :, -1]
            if T >= 3:
                dv[:, :, 1:-1] = 0.5 * (d1[:, :, :-1] + d1[:, :, 1:])
                da[:, :, 1:-1] = x0[:, :, 2:] - 2.0 * x0[:, :, 1:-1] + x0[:, :, :-2]
        v_mag = dv.norm(dim=1, keepdim=True)
        a_mag = da.norm(dim=1, keepdim=True)
        v_med = v_mag.flatten(3).median(dim=3).values.view(B, 1, T, 1, 1)
        a_med = a_mag.flatten(3).median(dim=3).values.view(B, 1, T, 1, 1)
        v_rel = (v_mag - v_med).clamp(min=0.0)
        a_rel = (a_mag - a_med).clamp(min=0.0)
        raw = 0.45 * (v_rel / v_rel.std().clamp(min=1e-5)) + 0.55 * (a_rel / a_rel.std().clamp(min=1e-5))
        m_jerk = ((raw - 0.75) / 1.75).clamp(0.0, 1.0)
        sig_map = torch.full_like(m_jerk, float(sigma_val))
        return torch.cat([x0, dv, da, m_jerk, sig_map], dim=1), m_jerk

    def forward(self, x0: torch.Tensor, sigma_val: float) -> torch.Tensor:
        feats, m_jerk = self.build_features(x0.float(), sigma_val)
        h = F.silu(self.head(feats))
        h = h + self.b1_p(F.silu(self.b1_s(F.silu(self.b1_t(h)))))
        h = h + self.b2_p(F.silu(self.b2_s(F.silu(self.b2_t(h)))))
        dx = self.tail(h)
        return (dx * (0.10 + 0.90 * m_jerk)).to(x0.dtype)


def attach_neural_guides(
    base_mp,
    hidden_guides: dict[int, HiddenJerkGuide3D] | None = None,
    hidden_strength: float = 1.0,
    latent_guide: LatentJerkGuide3D | None = None,
    latent_strength: float = 1.0,
    p_range: tuple[float, float] = (0.15, 0.92),
):
    """Attach trained HiddenJerkGuide3D (via double_block) and/or LatentJerkGuide3D (via unet wrapper)."""
    mp = base_mp.clone()

    if hidden_guides and hidden_strength > 0.0:
        existing_dit = mp.model_options.get("transformer_options", {}).get("patches_replace", {}).get("dit", {})
        for bi, guide in hidden_guides.items():
            guide.eval()
            prev_patch = existing_dit.get(("double_block", bi))
            def make_hpatch(g_mod, prev_fn):
                def patch_fn(args, extra):
                    h_out = prev_fn(args, extra)["img"] if prev_fn is not None else extra["original_block"](args)["img"]
                    t_opts = args["transformer_options"]
                    prog = _step_progress(t_opts)
                    if not (p_range[0] <= prog <= p_range[1]):
                        return {"img": h_out}
                    sig = t_opts.get("sigmas", None)
                    sval = float(sig.flatten()[0].item()) if isinstance(sig, torch.Tensor) and sig.numel() > 0 else 0.5
                    va, vb, T, H, W = _find_video_seg(args["layout"])
                    m_tok, _ = compute_live_jerk_mask(h_out[va:vb], T, H, W)
                    with torch.no_grad():
                        dh = g_mod(h_out[va:vb], T, H, W, m_tok, sval)
                    h_new = h_out.clone()
                    h_new[va:vb] = h_out[va:vb] + hidden_strength * dh
                    return {"img": h_new}
                return patch_fn
            mp.set_model_patch_replace(make_hpatch(guide, prev_patch), "dit", "double_block", bi)

    if latent_guide is not None and latent_strength > 0.0:
        latent_guide.eval()
        def unet_wrapper(apply_model, params):
            out = apply_model(params["input"], params["timestep"], **params["c"])
            t_opts = params["c"].get("transformer_options", {})
            prog = _step_progress(t_opts)
            if not (p_range[0] <= prog <= p_range[1]):
                return out
            # MiniMax-H3 x & out are nested tensors [video, audio]; video is index 0
            x_in = params["input"]
            t_in = params["timestep"]
            raw_t = float(t_in.flatten()[0].item()) if t_in.numel() > 0 else 0.5
            sval = raw_t / 1000.0 if raw_t > 1.5 else raw_t
            denom = max(sval, 0.12)
            # Handle ComfyUI NestedTensor (video + audio) OR plain 5D video tensor cleanly!
            if hasattr(x_in, "tensors") and len(x_in.tensors) >= 2 and hasattr(out, "tensors"):
                xv, xa = x_in.tensors[0], x_in.tensors[1]
                ov, oa = out.tensors[0], out.tensors[1]
                x0_v = xv - sval * ov
                with torch.no_grad():
                    dx0 = latent_guide(x0_v, sval)
                ov_new = ov - (latent_strength / denom) * dx0
                return type(out)((ov_new, oa))
            if isinstance(x_in, torch.Tensor) and x_in.ndim == 5 and isinstance(out, torch.Tensor) and out.ndim == 5:
                x0_v = x_in - sval * out
                with torch.no_grad():
                    dx0 = latent_guide(x0_v, sval)
                return out - (latent_strength / denom) * dx0
            return out
        mp.set_model_unet_function_wrapper(unet_wrapper)

    return mp


def main() -> None:
    t0_all = time.perf_counter()
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    out_dir = turbo_out / "exp65_h3_mini_jerk_guide"
    vid_dir = out_dir / "videos"
    pair_dir = out_dir / "train_pairs"
    cond_dir = out_dir / "cond_cache"
    ckpt_dir = out_dir / "guides"
    for d in (out_dir, vid_dir, pair_dir, cond_dir, ckpt_dir):
        d.mkdir(parents=True, exist_ok=True)

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    print(f"[SYS] Start Exp 65 (Mini Neural Jerk-Guide) | MemAvailable = {check_ram_gb():.1f} GiB", flush=True)
    motion_mod, render_mod, dials_nodes = load_mainodes_full(COMFY_ROOT)

    # 1. Reuse Exp 63 cond cache for shared prompts + encode new training prompts with Qwen3-VL-32B
    e63_cond_dir = turbo_out / "exp63_h3_1pass_antispaghetti" / "cond_cache"
    all_needed: dict[str, str] = {k: v["prompt"] for k, v in TRAIN_PROMPTS.items()}
    for k in OOD_TEST_PROMPTS:
        all_needed[k] = EXP63_PROMPTS[k]["prompt"]

    missing = []
    for pk in all_needed:
        if (cond_dir / f"{pk}.pt").exists():
            continue
        if (e63_cond_dir / f"{pk}.pt").exists():
            os.symlink(e63_cond_dir / f"{pk}.pt", cond_dir / f"{pk}.pt")
            continue
        missing.append(pk)

    if missing:
        te_path = str(models_root / "text_encoders" / "minimax_h3" / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
        print(f"=== Encoding {len(missing)} new high-jerk train prompts with Qwen3-VL-32B ===", flush=True)
        with torch.no_grad():
            clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.MINIMAX)
            for pk in missing:
                c, _ = MiniMaxH3ImageToVideo.execute(
                    clip=clip, vae=None, prompt=all_needed[pk], width=WIDTH, height=HEIGHT, length=LENGTH
                ).result
                torch.save(c, cond_dir / f"{pk}.pt")
                print(f"  [COND] Cached {pk}.pt", flush=True)
        del clip
        mm.unload_all_models()
        mm.soft_empty_cache()
        gc.collect()
        torch.cuda.empty_cache()

    conds = {pk: torch.load(cond_dir / f"{pk}.pt", map_location="cpu", weights_only=False) for pk in all_needed}

    # 2. Load MiniMax-H3 FL2VA (int8_convrot) + Video/Audio VAEs on GPU 1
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

    # ==================== STAGE 1: GENERATE 5 PAIRED (PASS-1, PASS-2 DEROPE) TRAINING LATENTS ====================
    print("\n================ STAGE 1: Collecting 5 Paired (Pass-1, Pass-2 DeRoPE) Latents ================", flush=True)
    train_latents: dict[str, dict[str, torch.Tensor]] = {}
    for pk, pinfo in TRAIN_PROMPTS.items():
        pair_pt = pair_dir / f"{pk}_pair.pt"
        if pair_pt.exists():
            train_latents[pk] = torch.load(pair_pt, map_location="cpu", weights_only=False)
            print(f"  [SKIP] Loaded cached pair {pk}", flush=True)
            continue
        if check_ram_gb() < 15.0:
            raise RuntimeError(f"RAM guard triggered: {check_ram_gb():.1f} GiB")
        init_lat, actual_len = _empty_av_latent(WIDTH, HEIGHT, LENGTH)
        p1_lat, t1 = run_sampler(m_pika_p1, conds[pk], init_lat, pinfo["seed_p1"], "lcm", sig_pika)
        p1_imgs, _p1_u8, p1_aud = decode_av(p1_lat)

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
        # Re-encode BOTH Pass-1 and Recovered Pass-2 through the same Video VAE for exact apples-to-apples latent space!
        with torch.no_grad():
            x0_p1 = vae_enc_node.encode(vae=vvae, pixels=p1_imgs)[0]["samples"].detach().float().cpu()
            x0_p2 = vae_enc_node.encode(vae=vvae, pixels=rec_imgs)[0]["samples"].detach().float().cpu()
            a0 = p1_lat["samples"].unbind()[1].detach().float().cpu() if hasattr(p1_lat["samples"], "unbind") else None
        payload = {"x0_p1": x0_p1, "x0_p2": x0_p2, "a0": a0}
        torch.save(payload, pair_pt)
        train_latents[pk] = payload
        print(f"  [PAIR] {pk:22s} | P1={t1:.1f}s P2={t2:.1f}s (dil={dil_len}f) | diffL1={(x0_p2 - x0_p1).abs().mean():.4f} | RAM={check_ram_gb():.1f}G", flush=True)
        del p1_lat, p1_imgs, _p1_u8, p1_aud, sm_imgs, sm_aud, dil_vlat, dil_alat, v2v_lat, p2_lat, p2_dil_imgs, rec_imgs
        torch.cuda.empty_cache()

    # ==================== STAGE 2 & 3: LOAD SAVED GUIDES IF ALREADY TRAINED, ELSE CAPTURE + TRAIN ====================
    HOOK_BLOCKS = [38, 44]
    TRAIN_SIGMAS = [0.92, 0.80, 0.57, 0.33]
    dev = torch.device("cuda:0")
    hidden_guides: dict[int, HiddenJerkGuide3D] = {}
    train_log: dict[str, Any] = {}
    all_guides_exist = all((ckpt_dir / f"h3_hidden_jerk_guide_B{b}_bf16.safetensors").exists() for b in HOOK_BLOCKS) and (ckpt_dir / "h3_latent_jerk_guide_bf16.safetensors").exists()

    if all_guides_exist:
        from safetensors.torch import load_file
        print("\n=== [RESUME] Loading already-trained HiddenJerkGuide3D (B38, B44) & LatentJerkGuide3D from disk! ===", flush=True)
        for bi in HOOK_BLOCKS:
            g = HiddenJerkGuide3D(hidden_dim=5376, bottleneck=128).to(dev)
            gp = ckpt_dir / f"h3_hidden_jerk_guide_B{bi}_bf16.safetensors"
            g.load_state_dict({k: v.float() for k, v in load_file(str(gp)).items()})
            g.eval()
            hidden_guides[bi] = g
            train_log[f"hidden_B{bi}"] = {"size_mib": round(gp.stat().st_size / (1024 * 1024), 2), "resumed": True}
        lat_guide = LatentJerkGuide3D(lat_ch=24, mid_ch=64).to(dev)
        lp = ckpt_dir / "h3_latent_jerk_guide_bf16.safetensors"
        lat_guide.load_state_dict({k: v.float() for k, v in load_file(str(lp)).items()})
        lat_guide.eval()
        train_log["latent_guide"] = {"size_mib": round(lp.stat().st_size / (1024 * 1024), 2), "resumed": True}
    else:
        print(f"\n================ STAGE 2: Capturing Paired Hidden Targets at {HOOK_BLOCKS} across {TRAIN_SIGMAS} ================", flush=True)
        mm.load_models_gpu([base_unshifted])
        snap_hidden: dict[int, list[dict[str, Any]]] = {b: [] for b in HOOK_BLOCKS}
        snap_latent: list[dict[str, Any]] = []

        def capture_single_forward(mp, cond, x0_v: torch.Tensor, a0_t: torch.Tensor, noise_seed: int, sigma_val: float) -> tuple[dict[int, torch.Tensor], torch.Tensor, tuple[int, int, int]]:
            from comfy.nested_tensor import NestedTensor
            captured: dict[int, torch.Tensor] = {}
            shape_info: dict[str, tuple[int, int, int]] = {}
            mp_cap = mp.clone()
            for bi in HOOK_BLOCKS:
                def make_cap(b_idx):
                    def fn(args, extra):
                        h_out = extra["original_block"](args)["img"]
                        va, vb, T, H, W = _find_video_seg(args["layout"])
                        captured[b_idx] = h_out[va:vb].detach().to(torch.bfloat16).cpu()
                        shape_info["thw"] = (T, H, W)
                        return {"img": h_out}
                    return fn
                mp_cap.set_model_patch_replace(make_cap(bi), "dit", "double_block", bi)
            lat_in = {"samples": NestedTensor((x0_v.cpu(), a0_t.cpu()))}
            sigs_1s = torch.tensor([sigma_val, 0.0], dtype=torch.float32)
            noise_obj = n_cs.RandomNoise.execute(noise_seed=noise_seed).result[0]
            guider = n_cs.BasicGuider.execute(model=mp_cap, conditioning=cond).result[0]
            samp = n_cs.KSamplerSelect.execute(sampler_name="euler").result[0]
            with torch.no_grad():
                out_lat, _ = n_cs.SamplerCustomAdvanced.execute(
                    noise=noise_obj, guider=guider, sampler=samp, sigmas=sigs_1s, latent_image=lat_in,
                ).result
            x0_pred_v = out_lat["samples"].unbind()[0].detach().float().cpu()
            del mp_cap
            return captured, x0_pred_v, shape_info["thw"]

        for ci, (pk, pair) in enumerate(train_latents.items()):
            x0_p1, x0_p2, a0 = pair["x0_p1"], pair["x0_p2"], pair["a0"]
            for si, sval in enumerate(TRAIN_SIGMAS):
                n_seed = 10000 + ci * 100 + si
                cap_sm, x0_pred_sm, thw = capture_single_forward(m_pika_p1, conds[pk], x0_p1, a0, n_seed, sval)
                cap_cl, _x0_pred_cl, _ = capture_single_forward(m_pika_p1, conds[pk], x0_p2, a0, n_seed, sval)
                for bi in HOOK_BLOCKS:
                    snap_hidden[bi].append({"h_in": cap_sm[bi], "h_tgt": cap_cl[bi], "thw": thw, "sigma": sval})
                snap_latent.append({"x0_pred": x0_pred_sm, "x0_tgt": x0_p2, "sigma": sval})
                print(f"  [CAP] {pk:20s} | sig={sval:.2f} | B38_d={(cap_cl[38].float()-cap_sm[38].float()).abs().mean():.4f} | x0_d={(x0_p2-x0_pred_sm).abs().mean():.4f}", flush=True)

        mm.unload_all_models()
        mm.soft_empty_cache()
        gc.collect()
        torch.cuda.empty_cache()

        print("\n================ STAGE 3A: Training HiddenJerkGuide3D @ B38 & B44 (~5.4 MiB Total) ================", flush=True)
        for bi in HOOK_BLOCKS:
            guide = HiddenJerkGuide3D(hidden_dim=5376, bottleneck=128).to(dev)
            n_steps = 600
            opt = torch.optim.AdamW(guide.parameters(), lr=2e-3, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-4)
            snaps = snap_hidden[bi]
            losses = []
            t_tr = time.perf_counter()
            for step in range(n_steps):
                item = snaps[step % len(snaps)]
                h_in, h_tgt = item["h_in"].to(dev), item["h_tgt"].to(dev)
                T, H, W = item["thw"]
                sval = item["sigma"]
                m_tok, _ = compute_live_jerk_mask(h_in, T, H, W)
                rms_h = h_in.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1.0)
                dh_tgt_n = (h_tgt.float() - h_in.float()) / rms_h
                dh_pred_n = guide(h_in, T, H, W, m_tok, sval).float() / rms_h
                w = 1.0 + 5.0 * m_tok.reshape(-1, 1).float()
                l_huber = (w * F.smooth_l1_loss(dh_pred_n, dh_tgt_n, reduction="none", beta=0.25)).mean()
                hot = (m_tok.reshape(-1) > 0.25)
                l_cos = (1.0 - F.cosine_similarity(dh_pred_n[hot], dh_tgt_n[hot], dim=-1)).mean() if hot.any() else torch.tensor(0.0, device=dev)
                loss = l_huber + 0.15 * l_cos
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(guide.parameters(), 1.0); opt.step(); sched.step()
                losses.append(float(loss.item()))
                if (step + 1) in (1, 100, 300, 600):
                    print(f"  [B{bi}] step {step+1:3d}/{n_steps} | loss={np.mean(losses[-20:]):.4f} (huber_n={l_huber.item():.4f}, cos={l_cos.item():.4f})", flush=True)
            guide.eval()
            gp = ckpt_dir / f"h3_hidden_jerk_guide_B{bi}_bf16.safetensors"
            save_file({k: v.detach().to(torch.bfloat16).cpu() for k, v in guide.state_dict().items()}, str(gp))
            sz_mb = gp.stat().st_size / (1024 * 1024)
            print(f"  [SAVED] {gp.name} ({sz_mb:.2f} MiB) in {time.perf_counter() - t_tr:.1f}s", flush=True)
            hidden_guides[bi] = guide
            train_log[f"hidden_B{bi}"] = {"size_mib": round(sz_mb, 2), "loss_start": round(losses[0], 4), "loss_end": round(float(np.mean(losses[-20:])), 4)}

        print("\n================ STAGE 3B: Training LatentJerkGuide3D (~30 KB Total) ================", flush=True)
        lat_guide = LatentJerkGuide3D(lat_ch=24, mid_ch=64).to(dev)
        opt_l = torch.optim.AdamW(lat_guide.parameters(), lr=4e-4, weight_decay=1e-2)
        l_losses = []
        t_trl = time.perf_counter()
        for step in range(300):
            item = snap_latent[step % len(snap_latent)]
            x0_in, x0_tgt, sval = item["x0_pred"].to(dev), item["x0_tgt"].to(dev), item["sigma"]
            _, m_jerk = LatentJerkGuide3D.build_features(x0_in, sval)
            dx_tgt = (x0_tgt - x0_in).float()
            dx_pred = lat_guide(x0_in, sval).float()
            w = 1.0 + 5.0 * m_jerk
            l_l1 = (w * (dx_pred - dx_tgt).abs()).mean()
            pred_x0 = x0_in + dx_pred
            l_grad = 0.5 * ((pred_x0[:, :, :, :, 1:] - pred_x0[:, :, :, :, :-1] - (x0_tgt[:, :, :, :, 1:] - x0_tgt[:, :, :, :, :-1])).abs().mean()
                            + (pred_x0[:, :, :, 1:, :] - pred_x0[:, :, :, :-1, :] - (x0_tgt[:, :, :, 1:, :] - x0_tgt[:, :, :, :-1, :])).abs().mean())
            loss = l_l1 + 0.5 * l_grad
            opt_l.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(lat_guide.parameters(), 1.0); opt_l.step()
            l_losses.append(float(loss.item()))
            if (step + 1) in (1, 50, 150, 300):
                print(f"  [LAT] step {step+1:3d}/300 | loss={np.mean(l_losses[-20:]):.4f} (l1={l_l1.item():.4f}, grad={l_grad.item():.4f})", flush=True)
        lat_guide.eval()
        lp = ckpt_dir / "h3_latent_jerk_guide_bf16.safetensors"
        save_file({k: v.detach().to(torch.bfloat16).cpu() for k, v in lat_guide.state_dict().items()}, str(lp))
        lsz_mb = lp.stat().st_size / (1024 * 1024)
        print(f"  [SAVED] {lp.name} ({lsz_mb:.2f} MiB) in {time.perf_counter() - t_trl:.1f}s", flush=True)
        train_log["latent_guide"] = {"size_mib": round(lsz_mb, 2), "loss_start": round(l_losses[0], 4), "loss_end": round(float(np.mean(l_losses[-20:])), 4)}
        del snap_hidden, snap_latent

    del train_latents
    gc.collect()
    torch.cuda.empty_cache()

    # ==================== STAGE 4: 100% UNSEEN OOD EVALUATION (6s PIKA R4 + NORMAL 25s BASE H3!) ====================
    print("\n================ STAGE 4: Unseen OOD Evaluation (swordswoman_cartwheel & gymnast_backflip) ================", flush=True)
    eval_results: dict[str, Any] = {"train_log": train_log, "ood_pika6s": {}, "ood_base25s": {}}

    ood_arms = [
        ("ctrl_normal", "Baseline: Normal 1-Pass (0 Guide)", False, 0.0, False, 0.0, False),
        ("guide_hidden_10", "★ Mini Neural Guide A: Hidden B38+B44 (~3.1 MB)", True, 1.0, False, 0.0, False),
        ("guide_hidden_15", "Mini Neural Guide A Strong (1.5x, B38+B44)", True, 1.5, False, 0.0, False),
        ("guide_latent_08", "Mini Neural Guide B: Latent Velocity (~0.75 MB)", False, 0.0, True, 0.8, False),
        ("guide_both_ab", "★ Combined Neural Guide A+B (~3.9 MB, 1-Pass!)", True, 1.0, True, 0.6, False),
        ("guide_a_plus_asbg", "★ Synergy: Neural Guide A + Exp 63 ASBG (B36-44)", True, 1.0, False, 0.0, True),
    ]

    for phase_key, prefix, base_model, sampler_name, sigs in [
        ("ood_pika6s", "pika6s", m_pika_p1, "lcm", sig_pika),
        ("ood_base25s", "base25s", base_unshifted, "res_multistep", sig_base25),
    ]:
        for pk in OOD_TEST_PROMPTS:
            eval_results[phase_key][pk] = {}
            seed = EXP63_PROMPTS[pk]["seed"]
            for akey, albl, use_h, h_str, use_l, l_str, use_asbg in ood_arms:
                if check_ram_gb() < 15.0:
                    raise RuntimeError(f"RAM guard triggered: {check_ram_gb():.1f} GiB")
                mp4 = vid_dir / f"{prefix}__{pk}__{akey}.mp4"
                if mp4.exists():
                    eval_results[phase_key][pk][akey] = {"label": albl, "mp4": str(mp4.relative_to(turbo_out)), "wall_s": 0.0}
                    continue
                mp_run = base_model.clone()
                if use_asbg:
                    mp_run = build_hooked_model(mp_run, {"asbg_range": (36, 44), "asbg_gamma": 0.75, "asbg_p_range": (0.20, 0.88)})
                mp_run = attach_neural_guides(
                    mp_run,
                    hidden_guides=hidden_guides if use_h else None,
                    hidden_strength=h_str,
                    latent_guide=lat_guide if use_l else None,
                    latent_strength=l_str,
                )
                init_lat, _ = _empty_av_latent(WIDTH, HEIGHT, LENGTH)
                out_lat, dt = run_sampler(mp_run, conds[pk], init_lat, seed, sampler_name, sigs)
                _, frames_u8, aud = decode_av(out_lat)
                write_mp4(frames_u8, aud, mp4, FPS)
                eval_results[phase_key][pk][akey] = {"label": albl, "mp4": str(mp4.relative_to(turbo_out)), "wall_s": round(dt, 2)}
                print(f"  [65|{prefix:7s}|{pk[:12]:12s}] {akey:18s} | {dt:5.2f}s | RAM={check_ram_gb():.1f}G", flush=True)
                del mp_run, out_lat, frames_u8, aud

    # Unload H3 & guides before DINOv2 scoring
    del base_unshifted, base_shifted, m_pika_p1, m_pika_p2, vvae, avae, hidden_guides, lat_guide
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== Scoring Exp 65 OOD Clips & Building Burst + 1:1 Peak-Jerk Crop Sheets ===", flush=True)
    dino = DinoScorer(device="cuda:0")
    e33_vids = turbo_out / "exp33_h3_temporal_derope" / "videos"

    for phase_key, prefix in [("ood_pika6s", "pika6s"), ("ood_base25s", "base25s")]:
        for pk in OOD_TEST_PROMPTS:
            ctrl_f = read_mp4_frames(vid_dir / f"{prefix}__{pk}__ctrl_normal.mp4")
            peak_f, burst_idxs, bbox = find_peak_burst_and_bbox(ctrl_f, count=6, step=2, crop_sz=256)
            col_labels = [f"f{fi:02d}" for fi in burst_idxs]
            rows_full, rows_crop = [], []

            if pk == "swordswoman_cartwheel":
                e33_name = "swordswoman_cartwheel_pika_r4_unclamp_derope.mp4" if prefix == "pika6s" else "swordswoman_cartwheel_base_25s_derope.mp4"
                ref_mp4 = e33_vids / e33_name
                if ref_mp4.exists():
                    ref_f = read_mp4_frames(ref_mp4)
                    rm = score_clip(ref_f, burst_idxs, bbox, dino)
                    eval_results[phase_key][pk]["ref_exp33_derope"] = {"label": "Gold Ref: Exp 33 2-Pass DeRoPE", **rm}
                    ref_s = "64.0s" if prefix == "pika6s" else "200.7s"
                    rlbl = f"★ Gold Ref: 2-Pass DeRoPE ({ref_s})\nBurstL={rm['burst_lapRMS']} CropL={rm['crop_lapRMS']} tCos={rm['tCos']}"
                    rows_full.append((rlbl, [Image.fromarray(ref_f[i]) for i in burst_idxs]))
                    rows_crop.append((rlbl, [Image.fromarray(ref_f[i]).crop(bbox) for i in burst_idxs]))

            for akey, *_ in ood_arms:
                fr = read_mp4_frames(vid_dir / f"{prefix}__{pk}__{akey}.mp4")
                m = score_clip(fr, burst_idxs, bbox, dino)
                rec = eval_results[phase_key][pk][akey]
                rec.update(m)
                ws = rec.get("wall_s", 0.0)
                rlbl = f"{rec['label']} ({ws:.1f}s)\nBurstL={m['burst_lapRMS']} CropL={m['crop_lapRMS']} Mot={m['motion_L1']} tCos={m['tCos']}"
                rows_full.append((rlbl, [Image.fromarray(fr[i]) for i in burst_idxs]))
                rows_crop.append((rlbl, [Image.fromarray(fr[i]).crop(bbox) for i in burst_idxs]))
                print(f"  [SCORE|{prefix:7s}|{pk[:12]:12s}] {akey:18s} | {ws:5.1f}s | BurstL={m['burst_lapRMS']:5.2f} | CropL={m['crop_lapRMS']:5.2f} | tCos={m['tCos']:.4f}", flush=True)

            save_strip_sheet(rows_full, col_labels, out_dir / f"exp65_{prefix}_{pk}_burst.jpg",
                             f"Exp 65 ({prefix}) · Unseen OOD 3MB Mini Neural Jerk-Guide vs 2-Pass DeRoPE | {pk} (Peak f{peak_f})")
            save_strip_sheet(rows_crop, col_labels, out_dir / f"exp65_{prefix}_{pk}_crop1to1.jpg",
                             f"Exp 65 ({prefix}) · 1:1 Peak-Jerk Crop {bbox} | {pk} (Peak f{peak_f})", tw=256, th=256)

    (out_dir / "exp65_metrics.json").write_text(json.dumps(eval_results, indent=2))
    print(f"\n[DONE] Exp 65 finished in {time.perf_counter() - t0_all:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
