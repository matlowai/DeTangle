#!/usr/bin/env python3
"""Exp 63 — MiniMax-H3 1-Pass Fast-Motion Anti-Spaghetti Physics Showdown (Zero Pass-2 DeRoPE!).

Directly attacks MiniMax-H3's high-acceleration / high-jerk smearing, wispy trails, and limb/weapon
spaghetti on temporally compressed 4x VAE latent frames WITHOUT running 2-stage V2V DeRoPE (3.8x-4.7x cost).

Tests 5 novel, zero-training, 1-pass DiT block hooks (all via native `patches_replace["dit"]`, 0 core edits)
head-to-head on BOTH Fast 6s Pika R4 (Phase 63A, 11 arms) AND Normal 25-Step Base H3 (Phase 63B, 6 arms),
directly benchmarked against saved Exp 33 Pass-2 DeRoPE gold MP4s (`200.7s` Base / `64.0s` Pika):

  1. Early Anti-Anchor Spatial-RoPE Relaxation (uniform & live Jerk-Adaptive per-token) [+0.00s]
  2. 1-Pass Virtual Micro-DeRoPE (live Jerk-Adaptive Temporal-RoPE Dilation on mid-late blocks) [+0.00s]
  3. Dual-Phase Jerk-Adaptive 3D-RoPE (Early Spatial Relax + Late Temporal Stretch) [+0.00s]
  4. Jerk-Gated Hidden-State Block Looping & Loop Guidance (Yan et al., Aug 2026) on B28-37
  5. Zero-Cost Temporal High-Pass Residual Sharpening (Δh unsharp masked by live M_jerk) [+0.00s]
  6. Anti-Smear Temporal-Blur Self-Contrastive Guidance (ASBG, NOVEL!) splitting ONLY B36-44 (+14% time!)
  7. Grand Synergy (Dual-Phase Jerk-RoPE + Block Loop + Late ASBG)

Saves browser-playable 24fps H.264+AAC MP4s, peak-jerk burst contact sheets, automatic 1:1 peak-motion
zoom-crop strips (so spinning swords/limbs are inspected at true 1:1 pixels), and complete metrics JSON.
"""
from __future__ import annotations

import gc
import importlib
import json
import os
import subprocess
import sys
import tempfile
import time
import types
import wave
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

STUDY_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY_DIR))
from moss_turbo_pipe import env_path  # noqa: E402
from metrics import DinoScorer, sharpness_metrics  # noqa: E402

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
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo, MiniMaxH3SigmaShift, _empty_av_latent  # noqa: E402
import folder_paths  # noqa: E402
import nodes as core_nodes  # noqa: E402


WIDTH = 832
HEIGHT = 480
LENGTH = 73  # 5 + 17*4 = 73 frames (3.04s @ 24fps, T_lat = 19)
FPS = 24
PIKA_SIGMAS = "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"

PROMPTS: dict[str, dict[str, Any]] = {
    "swordswoman_cartwheel": {
        "seed": 20260813,
        "exp33_ref": True,
        "prompt": (
            "integrated_multimodal_description: [Shot 1] 2D anime, cel-shaded, cinematic, a medium-wide shot frames "
            "a young battle-mage swordswoman alone on a stone platform before a great vermilion torii gate at a cliff "
            "edge above a rolling sea of dawn clouds, warm gold light breaking across the platform, small white "
            "seabirds far below. She has raven-black hair in two long twin-tails tied with white ribbons that hang "
            "to her waist. She wears a sleeveless crimson and white shrine-battle outfit with a bare back and shoulders, "
            "a short pleated white skirt with a long open crimson half-skirt trailing behind her knees, white ribbon "
            "tassels at both hips, fingerless long black gloves, and lace-topped white thigh-high stockings with red "
            "cord ties; she carries a curved crimson-lacquered blade trailing two long white streamers from its hilt. "
            "She snaps her free hand up and four translucent spectral swords of pale golden light materialize around "
            "her, orbiting her body in a fast level ring at waist height, each trailing thin light. As the ring spins "
            "she launches sideways into a one-handed cartwheel directly through the orbit, her legs sweeping overhead "
            "in turn, twin-tails, ribbons, half-skirt and streamers whipping through the gaps between the circling "
            "spectral blades, and lands back on both feet without breaking the ring's spin. She then drops low and "
            "whirls her real blade in a rising diagonal cut; the four spectral swords break from their orbit, streak "
            "outward away from her in four directions, and shatter against the stone floor of the platform into brief "
            "showers of golden petals of light that fade where they fall. She finishes upright with the blade raised "
            "before the torii gate, streamers and twin-tails swinging once and settling. The camera holds a Static Shot "
            "at chest height for the whole clip; the platform and gate stay fixed while only the swordswoman, her blade, "
            "the spectral swords, her hair, ribbons, skirts and streamers, and the golden petals move. Every frame is "
            "crisp and sharp as if shot at a very high shutter speed, her limbs, each ribbon, streamer and skirt pleat "
            "held in fine clean detail through every instant of the motion, deep depth of field front to back.\n\n"
            "overall_soundscape: A bright ringing shimmer as the four spectral swords materialize and orbit with a low "
            "circling hum, the sharp rustle and snap of ribbons, pleats and streamers through the cartwheel, both soles "
            "landing on stone with a clean double tap, a hard whoosh with the rising cut, four quick glassy bursts as "
            "the spectral blades shatter into petals, and a soft high wind over the sea of clouds with distant seabird cries.\n\n"
            "non_diegetic_music: N/A"
        ),
    },
    "knight_sword_arc": {
        "seed": 6001,
        "exp33_ref": True,
        "prompt": (
            "integrated_multimodal_description: [Shot 1] Photorealistic 35mm cinema, static wide camera at chest height "
            "in a sunlit misty pine forest clearing at dawn. A weathered medieval knight in dented steel plate armor "
            "and a tattered dark crimson cloak sprints forward across pine needles, then whips his two-handed steel "
            "longsword in a fast full-body spinning overhead slash from right to left, sending pine needles, cloak "
            "folds, and sunlit dust motes flying sharply through golden light shafts before dropping into a low guard "
            "stance. High shutter speed, every glint of steel, flying pine needle, and fluttering edge of the cloak "
            "crisp and unblurred.\n\n"
            "overall_soundscape: Heavy armored boots pounding forest floor, clanking plate mail, a violent metallic "
            "whoosh as the longsword cuts the air, fluttering heavy wool cloak, distant dawn wind in pine trees.\n\n"
            "non_diegetic_music: N/A"
        ),
    },
    "gymnast_backflip": {
        "seed": 7001,
        "exp33_ref": False,
        "prompt": (
            "integrated_multimodal_description: [Shot 1] Photorealistic 35mm sports cinematography, static wide camera "
            "at waist height inside a sunlit vintage gymnasium with tall arched windows and floating white chalk dust. "
            "An athletic female gymnast in a deep navy sleeveless leotard with white athletic tape on her wrists "
            "sprints three steps across a blue spring floor mat, punches sharply off both feet, and executes a high "
            "explosive tucked backflip with a crisp full 360-degree mid-air twist, arms snapping tight across her chest "
            "and legs whipping cleanly around before sticking a solid two-foot landing with arms raised. Static camera, "
            "ultra-high shutter speed, every finger, ankle, ponytail strand, and flying burst of white chalk dust "
            "razor-sharp with zero motion blur or limb distortion.\n\n"
            "overall_soundscape: Quick footsteps on spring floor, sharp springboard thump, air whoosh during the rapid "
            "twist, crisp two-foot landing thud, subtle gym echo.\n\n"
            "non_diegetic_music: N/A"
        ),
    },
}


def check_ram_gb() -> float:
    with open("/proc/meminfo") as f:
        for ln in f:
            if ln.startswith("MemAvailable:"):
                return int(ln.split()[1]) / (1024.0 * 1024.0)
    return 99.0


def load_mainodes_dials_and_render(comfy_root: Path):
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
    render_mod = importlib.import_module("mai_root.render")
    dials_nodes = importlib.import_module("mai_root.dials.nodes")
    return render_mod, dials_nodes


def write_mp4(frames_u8: np.ndarray, audio_dict: dict | None, out_mp4: Path, fps: int = FPS) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    T, H, W, _C = frames_u8.shape
    wav_path = None
    try:
        if audio_dict is not None and "waveform" in audio_dict:
            wf = audio_dict["waveform"]
            sr = int(audio_dict.get("sample_rate", 44100))
            if isinstance(wf, torch.Tensor):
                wf = wf.detach().float().cpu().numpy()
            if wf.ndim == 3:
                wf = wf[0]
            if wf.ndim == 1:
                wf = wf[None, :]
            n_ch = wf.shape[0]
            pcm16 = (np.clip(wf.T, -1.0, 1.0) * 32767.0).round().astype(np.int16)
            tf = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            wav_path = tf.name
            tf.close()
            with wave.open(wav_path, "wb") as w:
                w.setnchannels(n_ch)
                w.setsampwidth(2)
                w.setframerate(sr)
                w.writeframes(pcm16.tobytes())
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(fps),
            "-i", "-",
        ]
        if wav_path:
            cmd += ["-i", wav_path, "-c:a", "aac", "-b:a", "128k", "-shortest"]
        cmd += ["-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        proc.communicate(input=frames_u8.tobytes())
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed ({proc.returncode}) writing {out_mp4}")
    finally:
        if wav_path and Path(wav_path).exists():
            Path(wav_path).unlink(missing_ok=True)


def read_mp4_frames(mp4_path: Path, width: int = WIDTH, height: int = HEIGHT) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-i", str(mp4_path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.check_output(cmd)
    arr = np.frombuffer(raw, dtype=np.uint8)
    n = len(arr) // (height * width * 3)
    return arr[: n * height * width * 3].reshape(n, height, width, 3).copy()


# ==============================================================================
#  CORE 1-PASS ANTI-SPAGHETTI HOOK PRIMITIVES (ZERO COMFYUI CORE EDITS!)
# ==============================================================================

def _find_video_seg(layout) -> tuple[int, int, int, int, int]:
    """Return (va, vb, T_lat, H_tok, W_tok) for the target video segment in MiniMax-H3 PackedLayout."""
    _text_len, latent_t, latent_h, latent_w, _audio_t = layout.signature
    ht, wt = latent_h // 2, latent_w // 2
    for a, b, kind in layout.segments:
        if kind == "video":
            assert b - a == latent_t * ht * wt, f"Video seg mismatch: {b-a} vs {latent_t}*{ht}*{wt}"
            return a, b, latent_t, ht, wt
    raise RuntimeError("No 'video' segment found in MiniMax-H3 layout")


def _step_progress(transformer_options: dict) -> float:
    """Return shift-invariant denoising progress p in [0.0, 1.0] (0=Step 1 pure noise, 1=final step)."""
    sig = transformer_options.get("sigmas", None)
    sval = float(sig.flatten()[0].item()) if isinstance(sig, torch.Tensor) and sig.numel() > 0 else 0.5
    ss = transformer_options.get("sample_sigmas", None)
    if isinstance(ss, torch.Tensor) and ss.numel() >= 3:
        n_steps = ss.numel() - 1
        idx = int((ss[:-1] - sval).abs().argmin().item())
        return float(idx) / float(max(1, n_steps - 1))
    # Fallback: invert shift=12 curve approximately -> t_lin = (1 - sig) / (1 - sig + sig/12)
    return float((1.0 - sval) / max(1e-5, (1.0 - sval) + sval / 12.0))


def compute_live_jerk_mask(h_video: torch.Tensor, T: int, H: int, W: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute smooth live per-token spatiotemporal jerk/velocity mask M_jerk in [0, 1] and per-frame jerk [T].

    Subtracts per-frame spatial median to reject global camera pans / uniform noise floor,
    isolating articulated fast-moving limbs, weapons, and ribbons!
    """
    hv = h_video.view(T, H, W, -1).float()
    if T < 3:
        z = torch.zeros((T, H, W, 1), device=h_video.device, dtype=torch.float32)
        return z, torch.zeros(T, device=h_video.device, dtype=torch.float32)

    # First-order temporal velocity magnitude
    dv = (hv[1:] - hv[:-1]).norm(dim=-1)  # [T-1, H, W]
    v_mag = torch.empty((T, H, W), device=h_video.device, dtype=torch.float32)
    v_mag[0] = dv[0]
    v_mag[-1] = dv[-1]
    v_mag[1:-1] = 0.5 * (dv[:-1] + dv[1:])

    # Second-order temporal acceleration / jerk magnitude
    da = (hv[2:] - 2.0 * hv[1:-1] + hv[:-2]).norm(dim=-1)  # [T-2, H, W]
    a_mag = torch.zeros((T, H, W), device=h_video.device, dtype=torch.float32)
    a_mag[1:-1] = da
    a_mag[0] = 0.5 * da[0]
    a_mag[-1] = 0.5 * da[-1]

    # Spatial median subtraction per frame (camera-motion invariant!)
    v_med = v_mag.flatten(1).median(dim=1).values.view(T, 1, 1)
    a_med = a_mag.flatten(1).median(dim=1).values.view(T, 1, 1)
    v_rel = (v_mag - v_med).clamp(min=0.0)
    a_rel = (a_mag - a_med).clamp(min=0.0)

    v_std = v_rel.std().clamp(min=1e-5)
    a_std = a_rel.std().clamp(min=1e-5)
    raw = 0.45 * (v_rel / v_std) + 0.55 * (a_rel / a_std)  # [T, H, W]

    # Mild 3x3 spatial box blur so masks never create hard patch-grid seams
    raw_sm = F.avg_pool2d(raw.unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1)
    m_tok = ((raw_sm - 0.75) / 1.75).clamp(0.0, 1.0)  # [T, H, W]

    # Per-frame overload score (top-10% hottest spatial patches per frame, normalized [0, 1])
    flat = raw_sm.flatten(1)
    k_top = max(1, flat.shape[1] // 10)
    top_mean = flat.topk(k_top, dim=1).values.mean(dim=1)  # [T]
    f_med = top_mean.median()
    f_std = top_mean.std().clamp(min=1e-5)
    m_frame = ((top_mean - f_med) / (1.8 * f_std)).clamp(0.0, 1.0)
    return m_tok.unsqueeze(-1), m_frame


def build_custom_rope(
    dm,
    layout,
    device: torch.device,
    dtype: torch.dtype,
    va: int,
    vb: int,
    T: int,
    H: int,
    W: int,
    hw_scale_uniform: float | None = None,
    hw_jerk_alpha: float = 0.0,
    m_tok: torch.Tensor | None = None,
    t_jerk_beta: float = 0.0,
    m_frame: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build modified MiniMax-H3 RoPE rotation table on the fly (~0.05ms)."""
    pos = layout.position_ids.to(torch.float32).to(device).clone()  # [S, 3] (t, h, w)
    if hw_scale_uniform is not None and hw_scale_uniform != 1.0:
        pos[va:vb, 1:] *= float(hw_scale_uniform)
    if hw_jerk_alpha > 0.0 and m_tok is not None:
        scale = (1.0 - hw_jerk_alpha * m_tok.reshape(-1, 1)).clamp(min=0.30, max=1.0)
        pos[va:vb, 1:] *= scale
    if t_jerk_beta > 0.0 and m_frame is not None and T > 1:
        t_vid = pos[va:vb, 0].view(T, H * W)
        t_orig = t_vid[:, 0]  # [T]
        dt = t_orig[1:] - t_orig[:-1]
        # Stretch temporal spacing across high-jerk intervals (1-Pass Virtual Micro-DeRoPE!)
        pair_j = 0.5 * (m_frame[:-1] + m_frame[1:])
        dt_new = dt * (1.0 + t_jerk_beta * pair_j)
        t_new = torch.empty_like(t_orig)
        t_new[0] = t_orig[0]
        t_new[1:] = t_orig[0] + torch.cumsum(dt_new, dim=0)
        pos[va:vb, 0] = t_new.unsqueeze(1).expand(T, H * W).reshape(-1)

    inv = comfy.model_management.cast_to(dm.rope.inv_freq, device=device)
    per_axis = pos.unsqueeze(-1) * inv.view(1, 1, -1)  # [S, 3, 16]
    t_f, h_f, w_f = per_axis.unbind(dim=1)
    half = torch.cat((t_f, h_f, w_f), dim=-1)  # [S, 48]
    angles = torch.cat((half, half), dim=-1)   # [S, 96]
    return rope_rotation_table(angles, dtype)


def temporal_blur_video_tokens(h_video: torch.Tensor, T: int, H: int, W: int) -> torch.Tensor:
    """Apply a [0.25, 0.50, 0.25] 1D temporal smear along T on [T*H*W, D] video hidden states."""
    if T < 3:
        return h_video
    D = h_video.shape[-1]
    hv = h_video.view(T, H * W, D)
    out = hv.clone()
    out[1:-1] = 0.25 * hv[:-2] + 0.50 * hv[1:-1] + 0.25 * hv[2:]
    out[0] = 0.70 * hv[0] + 0.30 * hv[1]
    out[-1] = 0.70 * hv[-1] + 0.30 * hv[-2]
    return out.reshape(T * H * W, D)


def build_hooked_model(base_mp, cfg: dict[str, Any]):
    """Attach any combination of 1-pass anti-spaghetti hooks cleanly via set_model_patch_replace."""
    mp = base_mp.clone()
    dm = mp.model.diffusion_model
    state: dict[str, Any] = {}

    # Unpack active mechanisms (all step windows in shift-invariant progress p in [0.0, 1.0]!)
    early_sp_u = cfg.get("early_sp_u", None)          # uniform spatial RoPE scale on early steps
    early_sp_jerk = cfg.get("early_sp_jerk", 0.0)     # jerk-adaptive spatial RoPE relax alpha
    early_p_max = cfg.get("early_p_max", 0.36)        # active for p <= early_p_max (Steps 1-2 of 6s / Steps 1-9 of 25s)
    early_b_end = cfg.get("early_b_end", 29)

    late_t_beta = cfg.get("late_t_beta", 0.0)         # jerk-adaptive temporal RoPE dilation beta
    late_t_p_range = cfg.get("late_t_p_range", (0.20, 0.95))
    late_t_b_range = cfg.get("late_t_b_range", (20, 45))

    loop_range = cfg.get("loop_range", None)          # (b0, b1) Yan et al. 2026 block loop
    loop_k = cfg.get("loop_k", 2)
    loop_lam = cfg.get("loop_lam", 1.0)
    loop_guid = cfg.get("loop_guid", 0.0)
    loop_p_range = cfg.get("loop_p_range", (0.20, 0.88))

    unsharp_range = cfg.get("unsharp_range", None)    # (b0, b1) zero-cost Δh temporal unsharp
    unsharp_beta = cfg.get("unsharp_beta", 0.0)
    unsharp_p_range = cfg.get("unsharp_p_range", (0.20, 0.95))

    asbg_range = cfg.get("asbg_range", None)          # (b0, b1) Anti-Smear Temporal-Blur Guidance
    asbg_gamma = cfg.get("asbg_gamma", 0.0)
    asbg_p_range = cfg.get("asbg_p_range", (0.20, 0.88))

    active_blocks: set[int] = set()
    if early_sp_u is not None or early_sp_jerk > 0.0:
        active_blocks.update(range(0, early_b_end + 1))
    if late_t_beta > 0.0:
        active_blocks.update(range(late_t_b_range[0], late_t_b_range[1] + 1))
    if loop_range is not None:
        active_blocks.update(range(loop_range[0], loop_range[1] + 1))
    if unsharp_range is not None and unsharp_beta > 0.0:
        active_blocks.update(range(unsharp_range[0], unsharp_range[1] + 1))
    if asbg_range is not None and asbg_gamma > 0.0:
        active_blocks.update(range(asbg_range[0], asbg_range[1] + 1))

    if not active_blocks:
        return mp

    # Ensure block 0 resets per-forward step cache
    first_blk = min(active_blocks)

    def make_block_patch(bi: int):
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
                # Recompute at key structural boundaries (first active, B20, B32, ASBG start)
                key = bi // 10
                if state.get("jerk_key") != key:
                    m_tok, m_frame = compute_live_jerk_mask(h[va:vb], T, H, W)
                    state["jerk_key"] = key
                    state["m_tok"] = m_tok
                    state["m_frame"] = m_frame
                return state["m_tok"], state["m_frame"]

            # 1. Optional Custom 3D-RoPE (Early Anti-Anchor Spatial Relax &/or Late Virtual Micro-DeRoPE)
            do_early = (bi <= early_b_end) and (prog <= early_p_max) and (early_sp_u is not None or early_sp_jerk > 0.0)
            do_late_t = (late_t_beta > 0.0) and (late_t_b_range[0] <= bi <= late_t_b_range[1]) and (late_t_p_range[0] <= prog <= late_t_p_range[1])

            call_args = args
            if do_early or do_late_t:
                rope_cache_key = (do_early, do_late_t, bi // 10)
                if state.get("rope_key") != rope_cache_key:
                    m_tok, m_frame = get_jerk() if (early_sp_jerk > 0.0 or do_late_t) else (None, None)
                    custom_rope = build_custom_rope(
                        dm, layout, h.device, h.dtype, va, vb, T, H, W,
                        hw_scale_uniform=early_sp_u if do_early else None,
                        hw_jerk_alpha=early_sp_jerk if do_early else 0.0,
                        m_tok=m_tok,
                        t_jerk_beta=late_t_beta if do_late_t else 0.0,
                        m_frame=m_frame,
                    )
                    state["rope_key"] = rope_cache_key
                    state["custom_rope"] = custom_rope
                call_args = {**args, "rope_freqs": state["custom_rope"]}

            # 2. Optional Anti-Smear Temporal-Blur Self-Contrastive Guidance (ASBG) branch
            do_asbg = (
                asbg_range is not None
                and asbg_gamma > 0.0
                and (asbg_range[0] <= bi <= asbg_range[1])
                and (asbg_p_range[0] <= prog <= asbg_p_range[1])
            )
            if do_asbg:
                if bi == asbg_range[0]:
                    m_tok, _ = get_jerk()
                    state["asbg_m_tok"] = m_tok.reshape(-1, 1).to(h.dtype)
                    h_blur = h.clone()
                    h_blur[va:vb] = temporal_blur_video_tokens(h[va:vb], T, H, W)
                    state["asbg_h"] = orig({**call_args, "img": h_blur})["img"]
                elif "asbg_h" in state:
                    state["asbg_h"] = orig({**call_args, "img": state["asbg_h"]})["img"]

            # 3. Main block pass — optionally wrapped in Yan et al. (Aug 2026) Jerk-Gated Block Loop
            do_loop = (
                loop_range is not None
                and (loop_range[0] <= bi <= loop_range[1])
                and (loop_p_range[0] <= prog <= loop_p_range[1])
            )
            h_in = h
            h_out = orig(call_args)["img"]
            if do_loop:
                m_tok, _ = get_jerk()
                m_flat = m_tok.reshape(-1, 1).to(h_out.dtype)
                # Residual-budget normalized inner loop (Yan et al., Aug 2026)
                h_loop = h_in + (loop_lam / loop_k) * (h_out - h_in)
                for _ in range(1, loop_k):
                    h_next = orig({**call_args, "img": h_loop})["img"]
                    h_loop = h_loop + (loop_lam / loop_k) * (h_next - h_loop)
                if loop_guid > 0.0:
                    # Loop Guidance masked by live jerk
                    h_new = h_out.clone()
                    h_new[va:vb] = h_out[va:vb] + loop_guid * m_flat * (h_loop[va:vb] - h_out[va:vb])
                    h_out = h_new
                else:
                    # Direct jerk-blended hidden-state refinement
                    h_new = h_out.clone()
                    h_new[va:vb] = h_out[va:vb] + m_flat * (h_loop[va:vb] - h_out[va:vb])
                    h_out = h_new

            # 4. Optional Zero-Cost Temporal High-Pass Residual Sharpening (Δh unsharp)
            do_unsharp = (
                unsharp_range is not None
                and unsharp_beta > 0.0
                and (unsharp_range[0] <= bi <= unsharp_range[1])
                and (unsharp_p_range[0] <= prog <= unsharp_p_range[1])
            )
            if do_unsharp:
                m_tok, _ = get_jerk()
                m_flat = m_tok.reshape(-1, 1).to(h_out.dtype)
                dh_v = h_out[va:vb] - h_in[va:vb]
                dh_blur = temporal_blur_video_tokens(dh_v, T, H, W)
                h_new = h_out.clone()
                h_new[va:vb] = h_out[va:vb] + unsharp_beta * m_flat * (dh_v - dh_blur)
                h_out = h_new

            # 5. Finish ASBG contrastive push at window end (before B45-49 re-project to VAE manifold!)
            if do_asbg and bi == asbg_range[1] and "asbg_h" in state:
                h_sm = state.pop("asbg_h")
                m_flat = state.pop("asbg_m_tok")
                diff_v = (h_out[va:vb] - h_sm[va:vb]).float()
                # Norm safety clamp: never exceed 45% of base token norm
                base_norm = h_out[va:vb].float().norm(dim=-1, keepdim=True).clamp(min=1e-4)
                diff_norm = diff_v.norm(dim=-1, keepdim=True).clamp(min=1e-4)
                scale_cap = (0.45 * base_norm / diff_norm).clamp(max=1.0)
                diff_v = (diff_v * scale_cap).to(h_out.dtype)
                h_new = h_out.clone()
                h_new[va:vb] = h_out[va:vb] + asbg_gamma * m_flat * diff_v
                h_out = h_new

            return {"img": h_out}

        return patch_fn

    for bi in sorted(active_blocks):
        mp.set_model_patch_replace(make_block_patch(bi), "dit", "double_block", bi)
    return mp


# ==============================================================================
#  METRICS, PEAK-JERK DETECTION & 1:1 ZOOM-CROP CONTACT SHEETS
# ==============================================================================

def find_peak_burst_and_bbox(frames_u8: np.ndarray, count: int = 6, step: int = 2, crop_sz: int = 256) -> tuple[int, list[int], tuple[int, int, int, int]]:
    """Find peak-motion frame window AND the exact (x0, y0, x1, y1) bounding box of peak motion."""
    T, H, W, _ = frames_u8.shape
    f_f = frames_u8.astype(np.float32)
    diff_maps = np.abs(f_f[1:] - f_f[:-1]).mean(axis=-1)  # [T-1, H, W]
    frame_diffs = diff_maps.mean(axis=(1, 2))
    kernel = np.ones(5, dtype=np.float32) / 5.0
    sm = np.convolve(frame_diffs, kernel, mode="same")
    sm[:2] = 0.0
    sm[-2:] = 0.0
    peak_idx = int(np.argmax(sm))
    half = (count // 2) * step
    start = max(0, min(T - 1 - (count - 1) * step, peak_idx - half))
    burst = [min(T - 1, start + i * step) for i in range(count)]

    # Spatial center of peak motion across the burst window
    lo = max(0, burst[0])
    hi = min(len(diff_maps), burst[-1] + 1)
    heat = diff_maps[lo:hi].mean(axis=0)  # [H, W]
    # Center of mass of top-5% hottest pixels
    thresh = np.percentile(heat, 95)
    ys, xs = np.where(heat >= thresh)
    cy = int(np.median(ys)) if len(ys) > 0 else H // 2
    cx = int(np.median(xs)) if len(xs) > 0 else W // 2
    half_c = crop_sz // 2
    x0 = max(0, min(W - crop_sz, cx - half_c))
    y0 = max(0, min(H - crop_sz, cy - half_c))
    return peak_idx, burst, (x0, y0, x0 + crop_sz, y0 + crop_sz)


def score_clip(frames_u8: np.ndarray, burst_idxs: list[int], bbox: tuple[int, int, int, int], dino: DinoScorer) -> dict[str, float]:
    pils = [Image.fromarray(frames_u8[i]) for i in range(len(frames_u8))]
    f_f = frames_u8.astype(np.float32)
    diffs = [float(np.abs(f_f[i + 1] - f_f[i]).mean()) for i in range(len(frames_u8) - 1)]
    burst_laps = [float(sharpness_metrics(pils[i])["lap_rms"]) for i in burst_idxs]
    crop_laps = [float(sharpness_metrics(pils[i].crop(bbox))["lap_rms"]) for i in burst_idxs]
    full_laps = [float(sharpness_metrics(pils[i])["lap_rms"]) for i in range(0, len(pils), 4)]
    t_idxs = np.linspace(0, len(pils) - 1, 9).round().astype(int).tolist()
    embs = dino.embed([pils[i] for i in t_idxs]).detach().float().cpu()
    tcos = float(np.mean([float((embs[i] * embs[i + 1]).sum().item()) for i in range(len(embs) - 1)]))
    return {
        "motion_L1": round(float(np.mean(diffs)), 3),
        "peak_motion_L1": round(float(np.max(diffs)), 3),
        "burst_lapRMS": round(float(np.mean(burst_laps)), 3),
        "crop_lapRMS": round(float(np.mean(crop_laps)), 3),
        "full_lapRMS": round(float(np.mean(full_laps)), 3),
        "tCos": round(tcos, 4),
    }


def save_strip_sheet(rows_data: list[tuple[str, list[Image.Image]]], col_labels: list[str], out_path: Path, title: str, tw: int = 272, th: int = 158):
    lw, pad, top = 340, 6, 44
    W = lw + len(col_labels) * (tw + pad) + pad
    H = top + len(rows_data) * (th + pad) + pad
    canvas = Image.new("RGB", (W, H), (16, 18, 22))
    dr = ImageDraw.Draw(canvas)
    dr.text((10, 10), title, fill=(242, 201, 76))
    for ci, lbl in enumerate(col_labels):
        dr.text((lw + ci * (tw + pad) + 4, top - 16), lbl, fill=(195, 200, 215))
    for ri, (rl, ims) in enumerate(rows_data):
        y = top + ri * (th + pad)
        dr.line([(0, y - 2), (W, y - 2)], fill=(42, 46, 54), width=1)
        lines = rl.split("\n")
        for li, ln in enumerate(lines):
            col = (245, 232, 175) if ("★" in ln or "DeRoPE" in ln) else (222, 226, 236)
            dr.text((8, y + th // 2 - 9 * len(lines) + li * 17), ln, fill=col)
        for ci, im in enumerate(ims):
            canvas.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (lw + ci * (tw + pad), y))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)


def main() -> None:
    t0_all = time.perf_counter()
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    out_dir = turbo_out / "exp63_h3_1pass_antispaghetti"
    vid_dir = out_dir / "videos"
    cond_dir = out_dir / "cond_cache"
    for d in (out_dir, vid_dir, cond_dir):
        d.mkdir(parents=True, exist_ok=True)

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    print(f"[SYS] Start Exp 63 | MemAvailable = {check_ram_gb():.1f} GiB", flush=True)
    render_mod, dials_nodes = load_mainodes_dials_and_render(COMFY_ROOT)

    # 1. Encode or load cached Qwen3-VL-32B prompt embeddings (unload Qwen completely before loading H3!)
    missing_conds = [pk for pk in PROMPTS if not (cond_dir / f"{pk}.pt").exists()]
    if missing_conds:
        te_path = str(models_root / "text_encoders" / "minimax_h3" / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
        print(f"=== Encoding {len(missing_conds)} prompts with Qwen3-VL-32B ===", flush=True)
        with torch.no_grad():
            clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.MINIMAX)
            for pk in missing_conds:
                c, _ = MiniMaxH3ImageToVideo.execute(
                    clip=clip, vae=None, prompt=PROMPTS[pk]["prompt"], width=WIDTH, height=HEIGHT, length=LENGTH
                ).result
                torch.save(c, cond_dir / f"{pk}.pt")
                print(f"  [COND] Cached {pk}.pt", flush=True)
        del clip
        mm.unload_all_models()
        mm.soft_empty_cache()
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[SYS] Qwen unloaded | MemAvailable = {check_ram_gb():.1f} GiB", flush=True)

    conds = {pk: torch.load(cond_dir / f"{pk}.pt", map_location="cpu", weights_only=False) for pk in PROMPTS}

    # 2. Load MiniMax-H3 FL2VA (int8_convrot) + Video/Audio VAEs strictly on GPU 1
    unet_path = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    vvae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_video_vae_fp16.safetensors")
    avae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_audio_vae_fp32.safetensors")

    base_unshifted = comfy.sd.load_diffusion_model(unet_path)
    base_shifted = MiniMaxH3SigmaShift.execute(model=base_unshifted, shift_video=12.0, shift_audio=3.0).result[0]
    vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vvae_path))
    avae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(avae_path))

    lora_pika_r4 = "minimax_h3-lightx2v/minimal_r1/pika_h3_flex_fl2va_r4_B20_49_bf16.safetensors"
    m_pika_r4 = dials_nodes.TurboUnclamp.execute(
        model=base_shifted, lora_name=lora_pika_r4, strength=1.0, mean_clamp=0.0, gate_steps=2,
        max_rank=4, min_block=20,
    ).result[0]
    vae_dec_node = core_nodes.VAEDecode()

    @torch.inference_mode()
    def render_clip(mp, cond, seed: int, sampler_name: str, sigmas_tensor: torch.Tensor) -> tuple[np.ndarray, dict, float]:
        lat, _actual_len = _empty_av_latent(WIDTH, HEIGHT, LENGTH)
        noise_obj = n_cs.RandomNoise.execute(noise_seed=seed).result[0]
        guider = n_cs.BasicGuider.execute(model=mp, conditioning=cond).result[0]
        sampler = n_cs.KSamplerSelect.execute(sampler_name=sampler_name).result[0]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_lat, _ = n_cs.SamplerCustomAdvanced.execute(
            noise=noise_obj, guider=guider, sampler=sampler, sigmas=sigmas_tensor, latent_image=lat,
        ).result
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        imgs_t = vae_dec_node.decode(vae=vvae, samples=out_lat)[0]
        aud = n_aud.VAEDecodeAudio.execute(samples=out_lat, vae=avae).result[0]
        frames_u8 = (imgs_t.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        return frames_u8, aud, dt

    ms_pika = m_pika_r4.get_model_object("model_sampling")
    sig_pika = render_mod.stage_sigmas(ms_pika, "manual", PIKA_SIGMAS, 6)
    ms_base = base_unshifted.get_model_object("model_sampling")
    sig_base25 = render_mod.stage_sigmas(ms_base, "simple", "", 25)

    # 11 1-Pass Physics Arms (shift-invariant step progress p in [0.0, 1.0])!
    hook_arms: list[tuple[str, str, dict[str, Any]]] = [
        ("ctrl_normal", "Baseline: Normal 1-Pass (0 Hooks)", {}),
        ("arm1_sp_rope_u065", "H1: Early Spatial-RoPE Uniform 0.65 (+0s)", {
            "early_sp_u": 0.65, "early_p_max": 0.36, "early_b_end": 29,
        }),
        ("arm2_sp_rope_jerk", "H1b: Live Jerk Spatial-RoPE Relax a=0.45 (+0s)", {
            "early_sp_jerk": 0.45, "early_p_max": 0.40, "early_b_end": 29,
        }),
        ("arm3_t_rope_derope", "H2: 1-Pass Virtual Micro-DeRoPE t-Stretch b=0.55", {
            "late_t_beta": 0.55, "late_t_p_range": (0.20, 0.95), "late_t_b_range": (20, 45),
        }),
        ("arm4_dual_rope", "H3: Dual-Phase Jerk 3D-RoPE (Early HW + Late T)", {
            "early_sp_jerk": 0.40, "early_p_max": 0.36, "early_b_end": 29,
            "late_t_beta": 0.45, "late_t_p_range": (0.22, 0.95), "late_t_b_range": (22, 45),
        }),
        ("arm5_loop_k2", "H4: Yan2026 Jerk Block Loop K=2 (B28-37)", {
            "loop_range": (28, 37), "loop_k": 2, "loop_lam": 1.0, "loop_guid": 0.0,
            "loop_p_range": (0.20, 0.88),
        }),
        ("arm6_loop_guid", "H4b: Yan2026 Loop Guidance g=0.65 (B28-37)", {
            "loop_range": (28, 37), "loop_k": 2, "loop_lam": 1.0, "loop_guid": 0.65,
            "loop_p_range": (0.20, 0.88),
        }),
        ("arm7_unsharp_dh", "H5: Zero-Cost Temporal Δh Unsharp b=0.40 (B32-45)", {
            "unsharp_range": (32, 45), "unsharp_beta": 0.40, "unsharp_p_range": (0.20, 0.95),
        }),
        ("arm8_asbg_late", "H6: ★ ASBG Anti-Smear B36-44 g=0.80 (+14% time!)", {
            "asbg_range": (36, 44), "asbg_gamma": 0.80, "asbg_p_range": (0.20, 0.88),
        }),
        ("arm9_asbg_strong", "H6b: ASBG Strong B34-44 g=1.25 + Δh Unsharp", {
            "asbg_range": (34, 44), "asbg_gamma": 1.25, "asbg_p_range": (0.20, 0.88),
            "unsharp_range": (32, 44), "unsharp_beta": 0.25, "unsharp_p_range": (0.20, 0.95),
        }),
        ("arm10_synergy", "H7: ★ Synergy Dual-RoPE + Loop(B28-33) + ASBG", {
            "early_sp_jerk": 0.35, "early_p_max": 0.36, "early_b_end": 27,
            "late_t_beta": 0.40, "late_t_p_range": (0.22, 0.95), "late_t_b_range": (22, 44),
            "loop_range": (28, 33), "loop_k": 2, "loop_lam": 1.0, "loop_guid": 0.50,
            "loop_p_range": (0.20, 0.88),
            "asbg_range": (36, 44), "asbg_gamma": 0.75, "asbg_p_range": (0.20, 0.88),
        }),
    ]

    results: dict[str, Any] = {"phase63a_pika6s": {}, "phase63b_base25s": {}}

    # ==================== PHASE 63A: FAST 6-STEP PIKA R4 (ALL 11 ARMS x 3 CLIPS) ====================
    print("\n================ PHASE 63A: 6s Pika R4 (11 Arms x 3 High-Jerk Clips) ================", flush=True)
    for pk, pinfo in PROMPTS.items():
        results["phase63a_pika6s"][pk] = {}
        for akey, albl, acfg in hook_arms:
            if check_ram_gb() < 15.0:
                raise RuntimeError(f"RAM guard triggered: MemAvailable={check_ram_gb():.1f} GiB")
            mp4 = vid_dir / f"pika6s__{pk}__{akey}.mp4"
            if mp4.exists():
                print(f"  [SKIP] {mp4.name} exists", flush=True)
                results["phase63a_pika6s"][pk][akey] = {"label": albl, "mp4": str(mp4.relative_to(turbo_out)), "wall_s": 0.0}
                continue
            mp_arm = build_hooked_model(m_pika_r4, acfg)
            frames_u8, aud, dt = render_clip(mp_arm, conds[pk], pinfo["seed"], "lcm", sig_pika)
            write_mp4(frames_u8, aud, mp4, FPS)
            results["phase63a_pika6s"][pk][akey] = {"label": albl, "mp4": str(mp4.relative_to(turbo_out)), "wall_s": round(dt, 2)}
            print(f"  [63A] {pk:22s} | {akey:20s} | {dt:5.2f}s | RAM={check_ram_gb():.1f}G", flush=True)
            del mp_arm, frames_u8, aud

    # ==================== PHASE 63B: NORMAL 25-STEP BASE H3 (6 KEY ARMS x 3 CLIPS) ====================
    # Note: Directly tests Dylan's core request: "minimax h3's normal inference without 2 stage derope"!
    base25_keys = ["ctrl_normal", "arm2_sp_rope_jerk", "arm4_dual_rope", "arm6_loop_guid", "arm8_asbg_late", "arm10_synergy"]
    arm_map = {k: (lbl, cfg) for k, lbl, cfg in hook_arms}
    print("\n================ PHASE 63B: NORMAL 25-STEP BASE H3 (6 Arms x 3 Clips) ================", flush=True)
    for pk, pinfo in PROMPTS.items():
        results["phase63b_base25s"][pk] = {}
        for akey in base25_keys:
            if check_ram_gb() < 15.0:
                raise RuntimeError(f"RAM guard triggered: MemAvailable={check_ram_gb():.1f} GiB")
            albl, acfg = arm_map[akey]
            mp4 = vid_dir / f"base25s__{pk}__{akey}.mp4"
            if mp4.exists():
                print(f"  [SKIP] {mp4.name} exists", flush=True)
                results["phase63b_base25s"][pk][akey] = {"label": albl, "mp4": str(mp4.relative_to(turbo_out)), "wall_s": 0.0}
                continue
            mp_arm = build_hooked_model(base_unshifted, acfg)
            frames_u8, aud, dt = render_clip(mp_arm, conds[pk], pinfo["seed"], "res_multistep", sig_base25)
            write_mp4(frames_u8, aud, mp4, FPS)
            results["phase63b_base25s"][pk][akey] = {"label": albl, "mp4": str(mp4.relative_to(turbo_out)), "wall_s": round(dt, 2)}
            print(f"  [63B] {pk:22s} | {akey:20s} | {dt:5.2f}s | RAM={check_ram_gb():.1f}G", flush=True)
            del mp_arm, frames_u8, aud

    # Unload H3 before DINOv2 scoring & contact sheets
    del base_unshifted, base_shifted, m_pika_r4, vvae, avae
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== Scoring All Exp 63 Clips & Building Burst + 1:1 Peak-Jerk Crop Sheets ===", flush=True)
    dino = DinoScorer(device="cuda:0")
    e33_vids = turbo_out / "exp33_h3_temporal_derope" / "videos"

    for phase_name, prefix, keys_list in [
        ("phase63a_pika6s", "pika6s", [k for k, _, _ in hook_arms]),
        ("phase63b_base25s", "base25s", base25_keys),
    ]:
        for pk, pinfo in PROMPTS.items():
            # Anchor burst window & peak-motion 256x256 bbox on ctrl_normal!
            ctrl_frames = read_mp4_frames(vid_dir / f"{prefix}__{pk}__ctrl_normal.mp4")
            peak_f, burst_idxs, bbox = find_peak_burst_and_bbox(ctrl_frames, count=6, step=2, crop_sz=256)
            col_labels = [f"f{fi:02d}" for fi in burst_idxs]

            rows_full: list[tuple[str, list[Image.Image]]] = []
            rows_crop: list[tuple[str, list[Image.Image]]] = []

            # Prepend Exp 33 Gold Pass-2 DeRoPE Reference if available!
            if pinfo.get("exp33_ref"):
                e33_name = f"{pk}_pika_r4_unclamp_derope.mp4" if prefix == "pika6s" else f"{pk}_base_25s_derope.mp4"
                ref_mp4 = e33_vids / e33_name
                if ref_mp4.exists():
                    ref_f = read_mp4_frames(ref_mp4)
                    rm = score_clip(ref_f, burst_idxs, bbox, dino)
                    results[phase_name][pk]["ref_exp33_derope"] = {"label": "Gold Ref: Exp 33 2-Pass DeRoPE", **rm}
                    ref_s = "64.0s" if prefix == "pika6s" else "200.7s"
                    rlbl = f"★ Gold Ref: 2-Pass DeRoPE ({ref_s})\nBurstL={rm['burst_lapRMS']} CropL={rm['crop_lapRMS']} tCos={rm['tCos']}"
                    rows_full.append((rlbl, [Image.fromarray(ref_f[i]) for i in burst_idxs]))
                    rows_crop.append((rlbl, [Image.fromarray(ref_f[i]).crop(bbox) for i in burst_idxs]))

            for akey in keys_list:
                fr = read_mp4_frames(vid_dir / f"{prefix}__{pk}__{akey}.mp4")
                m = score_clip(fr, burst_idxs, bbox, dino)
                rec = results[phase_name][pk][akey]
                rec.update(m)
                rec["peak_frame"] = peak_f
                rec["burst_frames"] = burst_idxs
                rec["crop_bbox"] = list(bbox)
                ws = rec.get("wall_s", 0.0)
                rlbl = f"{rec['label']} ({ws:.1f}s)\nBurstL={m['burst_lapRMS']} CropL={m['crop_lapRMS']} Mot={m['motion_L1']} tCos={m['tCos']}"
                rows_full.append((rlbl, [Image.fromarray(fr[i]) for i in burst_idxs]))
                rows_crop.append((rlbl, [Image.fromarray(fr[i]).crop(bbox) for i in burst_idxs]))
                print(f"  [{prefix:7s}|{pk[:12]:12s}] {akey:18s} | {ws:5.1f}s | BurstL={m['burst_lapRMS']:5.2f} | CropL={m['crop_lapRMS']:5.2f} | Mot={m['motion_L1']:5.2f} | tCos={m['tCos']:.4f}", flush=True)

            save_strip_sheet(rows_full, col_labels, out_dir / f"exp63_{prefix}_{pk}_burst.jpg",
                             f"Exp 63 ({prefix}) · 1-Pass Anti-Spaghetti vs 2-Pass DeRoPE | {pk} (Peak f{peak_f})")
            save_strip_sheet(rows_crop, col_labels, out_dir / f"exp63_{prefix}_{pk}_crop1to1.jpg",
                             f"Exp 63 ({prefix}) · 1:1 Peak-Jerk Zoom Crop {bbox} | {pk} (Peak f{peak_f})", tw=256, th=256)

    (out_dir / "exp63_metrics.json").write_text(json.dumps(results, indent=2))
    print(f"\n[DONE] Exp 63 finished in {time.perf_counter() - t0_all:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
