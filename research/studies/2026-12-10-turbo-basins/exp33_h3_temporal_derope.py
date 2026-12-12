#!/usr/bin/env python3
"""Q32 / Exp 33: MiniMax-H3 Temporal DeRoPE x Turbo Unclamp, Quality Graft & Spatial Basins A/B Showdown.

Direct head-to-head comparison of:
  1. Normal Video (Pass 1 only — no DeRoPE)
  2. Normal DeRoPE (Standard Motion Lab: H3JerkOracle -> H3TimeSmear -> H3AudioSmear -> H3V2VInit
     -> H3DeropeSigmas / H3InjectSchedule -> H3ExactRecover + H3AudioRecover)
  3. DeRoPE with Our New Goods:
     - 21.4 MB Pruned Pika R4 B20-49 (91x smaller!) + M=0 (g=2) Pass 1 -> 21.4 MB Pika R4 Pass 2 DeRoPE
     - 5s Quality Graft (3.91 MB LX4s R1 M=0 -> 21 MB LX8s R4, 74x smaller!) Pass 1 -> 21 MB LX8s R4 Pass 2 DeRoPE
     - Same-Seed Spatial Basin Steering (c0 vs c7 via MAIDialBasinRack, space='spatial') -> DeRoPE Pass 2!

Saves browser-playable 24fps H.264+AAC MP4 videos, H3JerkHeatmap overlays, peak-jerk burst contact sheets,
and full quantitative metrics (Pass 1/2/Total wall time, dilated frame count, motion_L1, peak-burst lapRMS
before/after DeRoPE, tCos, and c0-vs-c7 basin survival) under `$DETANGLE_TURBO_OUT/exp33_h3_temporal_derope/`.
"""
from __future__ import annotations

import gc
import importlib
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import time
import types
import wave
from pathlib import Path

import numpy as np
import torch
from aiohttp import web
from PIL import Image, ImageDraw

from metrics import DinoScorer, pairwise_dino_diversity, pairwise_patch_layout_div, sharpness_metrics
from moss_turbo_pipe import env_path


PROMPTS = {
    "swordswoman_cartwheel": {
        "seed_p1": 20260813,
        "seed_p2": 20260899,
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
        "seed_p1": 6001,
        "seed_p2": 6099,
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
}

WIDTH = 832
HEIGHT = 480
LENGTH = 73  # 5 + 17*4 = 73 frames (3.04s @ 24fps, legal H3 17k+5 grid)
FPS = 24
PIKA_SIGMAS = "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"


def load_mainodes_modules(comfy_root: Path):
    """Import motion, render, and dials.nodes cleanly without triggering optional snap/route side effects."""
    import server
    server.PromptServer.instance = types.SimpleNamespace(routes=web.RouteTableDef())
    pkg_root = comfy_root / "custom_nodes" / "ComfyUI-MAINodes"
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


def write_mp4(frames_u8: np.ndarray, audio_dict: dict | None, out_mp4: Path, fps: int = 24):
    """Write browser-playable H.264 (yuv420p + faststart) + AAC MP4 via ffmpeg."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    T, H, W, C = frames_u8.shape
    wav_path = None
    try:
        if audio_dict is not None and "waveform" in audio_dict:
            wf = audio_dict["waveform"]
            sr = int(audio_dict.get("sample_rate", 44100))
            if isinstance(wf, torch.Tensor):
                wf = wf.detach().float().cpu().numpy()
            if wf.ndim == 3:
                wf = wf[0]  # [channels, samples]
            if wf.ndim == 1:
                wf = wf[None, :]
            n_ch, n_s = wf.shape
            pcm = np.clip(wf.T, -1.0, 1.0)
            pcm16 = (pcm * 32767.0).round().astype(np.int16)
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
        cmd += [
            "-c:v", "libx264", "-preset", "fast", "-crf", "20",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(out_mp4),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        proc.communicate(input=frames_u8.tobytes())
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed ({proc.returncode}) writing {out_mp4}")
    finally:
        if wav_path and Path(wav_path).exists():
            Path(wav_path).unlink(missing_ok=True)


def parse_hold_map_peak(hold_map_str: str, n_frames: int) -> tuple[int, list[int]]:
    """Find the center frame of the hottest held region in hold_map (or mid-clip fallback)."""
    try:
        holds = json.loads(hold_map_str)
        if isinstance(holds, dict):
            holds = holds.get("holds", holds.get("map", []))
        holds = [int(h) for h in holds]
    except Exception:
        holds = [1] * n_frames
    if not holds:
        holds = [1] * n_frames
    mx = max(holds)
    if mx <= 1:
        return n_frames // 2, holds
    hot = [i for i, h in enumerate(holds) if h == mx]
    peak = hot[len(hot) // 2]
    return int(np.clip(peak, 6, max(6, n_frames - 10))), holds


def burst_window_indices(peak_idx: int, n_frames: int, count: int = 6, step: int = 2) -> list[int]:
    half = (count // 2) * step
    start = max(0, min(n_frames - 1 - (count - 1) * step, peak_idx - half))
    return [min(n_frames - 1, start + i * step) for i in range(count)]


def read_mp4_frames(mp4_path: Path, width: int = WIDTH, height: int = HEIGHT) -> np.ndarray:
    """Decode an MP4 back to [T, H, W, 3] uint8 RGB via ffmpeg."""
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(mp4_path),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.check_output(cmd)
    arr = np.frombuffer(raw, dtype=np.uint8)
    n = len(arr) // (height * width * 3)
    return arr[: n * height * width * 3].reshape(n, height, width, 3).copy()


def peak_motion_window(frames_u8: np.ndarray, count: int = 6, step: int = 2) -> tuple[int, list[int]]:
    """Find the frame index at the center of the highest rolling pixel-motion burst."""
    f_f = frames_u8.astype(np.float32)
    diffs = np.array([float(np.abs(f_f[i + 1] - f_f[i]).mean()) for i in range(len(frames_u8) - 1)], dtype=np.float32)
    if len(diffs) < 5:
        return len(frames_u8) // 2, burst_window_indices(len(frames_u8) // 2, len(frames_u8), count, step)
    kernel = np.ones(5, dtype=np.float32) / 5.0
    sm = np.convolve(diffs, kernel, mode="same")
    # Ignore first 2 and last 2 frames
    sm[:2] = 0.0
    sm[-2:] = 0.0
    peak_idx = int(np.argmax(sm))
    return peak_idx, burst_window_indices(peak_idx, len(frames_u8), count=count, step=step)


def clip_metrics(frames_u8: np.ndarray, burst_idxs: list[int], dino: DinoScorer) -> dict:
    pils = [Image.fromarray(frames_u8[i]) for i in range(len(frames_u8))]
    f_f = frames_u8.astype(np.float32)
    diffs = [float(np.abs(f_f[i + 1] - f_f[i]).mean()) for i in range(len(frames_u8) - 1)]
    motion_mean = float(np.mean(diffs))
    motion_peak = float(np.max(diffs))
    burst_laps = [float(sharpness_metrics(pils[i])["laplacian_rms"]) for i in burst_idxs]
    all_sample = [i for i in range(0, len(pils), 4)]
    full_laps = [float(sharpness_metrics(pils[i])["laplacian_rms"]) for i in all_sample]
    # Temporal DINO coherence across 9 evenly spaced frames
    t_idxs = np.linspace(0, len(pils) - 1, 9).round().astype(int).tolist()
    embs = dino.embed([pils[i] for i in t_idxs]).detach().float().cpu()
    tcos = float(np.mean([float((embs[i] * embs[i + 1]).sum().item()) for i in range(len(embs) - 1)]))
    return {
        "motion_L1": round(motion_mean, 3),
        "peak_motion_L1": round(motion_peak, 3),
        "burst_lapRMS": round(float(np.mean(burst_laps)), 3),
        "full_lapRMS": round(float(np.mean(full_laps)), 3),
        "tCos": round(tcos, 4),
    }


def save_burst_sheet(rows_data: list[tuple[str, list[Image.Image]]], col_labels: list[str], out_path: Path, title: str):
    tw, th = 272, 158
    lw = 300
    pad = 6
    top = 42
    W = lw + len(col_labels) * (tw + pad) + pad
    H = top + len(rows_data) * (th + pad) + pad
    canvas = Image.new("RGB", (W, H), (16, 18, 22))
    dr = ImageDraw.Draw(canvas)
    dr.text((pad, 8), title, fill=(245, 245, 250))
    for ci, lbl in enumerate(col_labels):
        dr.text((lw + ci * (tw + pad) + 4, top - 16), lbl, fill=(195, 200, 215))
    for ri, (rl, ims) in enumerate(rows_data):
        y = top + ri * (th + pad)
        # Support 2-line row labels
        lines = rl.split("\n")
        for li, ln in enumerate(lines):
            col = (240, 232, 195) if "NEW" in ln or "★" in ln or "DeRoPE" in ln else (220, 225, 235)
            dr.text((8, y + th // 2 - 12 * len(lines) // 2 + li * 16), ln, fill=col)
        for ci, im in enumerate(ims):
            canvas.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (lw + ci * (tw + pad), y))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=91)


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp33_h3_temporal_derope"
    vid_dir = out_root / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)
    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True

    import comfy.model_management as mm
    import comfy.samplers
    import comfy.sd
    import comfy.utils
    import comfy_extras.nodes_audio as n_aud
    import comfy_extras.nodes_custom_sampler as n_cs
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo, MiniMaxH3SigmaShift, _empty_av_latent
    import folder_paths
    import nodes as core_nodes

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    motion_mod, render_mod, dials_nodes = load_mainodes_modules(comfy_root)
    device = torch.device("cuda:0")

    # 1. Encode prompts with Qwen3-VL-32B, then unload completely
    te_path = str(models_root / "text_encoders" / "minimax_h3" / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
    print("=== Encoding 2 bursty motion prompts with Qwen3-VL-32B ===")
    with torch.no_grad():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.MINIMAX)
        conds = {}
        for pk, pinfo in PROMPTS.items():
            c, _ = MiniMaxH3ImageToVideo.execute(
                clip=clip, vae=None, prompt=pinfo["prompt"], width=WIDTH, height=HEIGHT, length=LENGTH
            ).result
            conds[pk] = c
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # 2. Load H3 FL2VA + Video VAE (FP16, Motion Lab standard) + Audio VAE (FP32)
    print("=== Loading MiniMax-H3 FL2VA + Video/Audio VAEs ===")
    unet_path = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    vvae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_video_vae_fp16.safetensors")
    avae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_audio_vae_fp32.safetensors")

    base_unshifted = comfy.sd.load_diffusion_model(unet_path)
    base_shifted = MiniMaxH3SigmaShift.execute(model=base_unshifted, shift_video=12.0, shift_audio=3.0).result[0]
    vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vvae_path))
    avae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(avae_path))

    # LoRA relative names (folder_paths loras)
    lora_pika_full = "pika_h3_flex_fl2va_v1_bf16.safetensors"
    lora_pika_r4 = "minimax_h3-lightx2v/minimal_r1/pika_h3_flex_fl2va_r4_B20_49_bf16.safetensors"
    lora_lx4s_full = "minimax_h3-lightx2v/minimax_h3_fl2v_lightx2v_turbo_4step_v0.1_comfy.safetensors"
    lora_lx8s_full = "minimax_h3-lightx2v/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
    basin_file = "dials/basins/h3_b36_40_44_cross_turbo_pca.basin.safetensors"

    # Build model patchers
    print("=== Building model variants (Base, Full Pika, Full LX4s, 21 MB Pika R4, 5s Graft, Spatial Basins) ===")
    sd_pika_full = comfy.utils.load_torch_file(str(models_root / "loras" / lora_pika_full), safe_load=True)
    m_pika_full, _ = comfy.sd.load_lora_for_models(base_shifted, None, sd_pika_full, 1.0, 0.0)
    del sd_pika_full

    sd_lx4s_full = comfy.utils.load_torch_file(str(models_root / "loras" / lora_lx4s_full), safe_load=True)
    m_lx4s_full, _ = comfy.sd.load_lora_for_models(base_shifted, None, sd_lx4s_full, 1.0, 0.0)
    del sd_lx4s_full

    # New Goods A: 21.4 MB Pruned Pika R4 B20-49 (M=0 Pass 1, M=1 Pass 2)
    m_pika_r4_p1 = dials_nodes.TurboUnclamp.execute(
        model=base_shifted, lora_name=lora_pika_r4, strength=1.0, mean_clamp=0.0, gate_steps=2,
        max_rank=4, min_block=20,
    ).result[0]
    m_pika_r4_p2 = dials_nodes.TurboUnclamp.execute(
        model=base_shifted, lora_name=lora_pika_r4, strength=1.0, mean_clamp=1.0, gate_steps=1,
        max_rank=4, min_block=20,
    ).result[0]

    # New Goods B: 5s Quality Graft (3.91 MB R1 M=0 -> 21 MB LX8s R4) Pass 1 + 21 MB LX8s R4 Pass 2
    m_graft5s_p1 = dials_nodes.TurboUnclamp.execute(
        model=base_shifted, lora_name=lora_lx4s_full, strength=1.0, mean_clamp=0.0, gate_steps=2,
        max_rank=1, min_block=28,
        graft_lora_name=lora_lx8s_full, graft_strength=1.0, graft_start_step=3,
        graft_max_rank=4, graft_min_block=20,
    ).result[0]
    m_lx8r4_p2 = dials_nodes.TurboUnclamp.execute(
        model=base_shifted, lora_name=lora_lx8s_full, strength=1.0, mean_clamp=1.0, gate_steps=1,
        max_rank=4, min_block=20,
    ).result[0]

    # New Goods C: 21.4 MB Pika R4 M=0 + Spatial Basin Rack (c0 vs c7 on same seed!) -> 21.4 MB Pika R4 Pass 2
    m_pika_r4_basin_c0 = dials_nodes.BasinDialRack.execute(
        model=m_pika_r4_p1, basin_file=basin_file, strength=2.5,
        permute_corner=0, permute_scale=1.0, auto_spread_radius=0.0,
        space="spatial", gate_steps=2,
    ).result[0]
    m_pika_r4_basin_c7 = dials_nodes.BasinDialRack.execute(
        model=m_pika_r4_p1, basin_file=basin_file, strength=2.5,
        permute_corner=7, permute_scale=1.0, auto_spread_radius=0.0,
        space="spatial", gate_steps=2,
    ).result[0]

    # Motion Lab node instances (exact ComfyUI-MAINodes shipped code)
    n_oracle = motion_mod.H3JerkOracle()
    n_smear = motion_mod.H3TimeSmear()
    n_asmear = motion_mod.H3AudioSmear()
    n_v2v = motion_mod.H3V2VInit()
    n_inject = motion_mod.H3InjectSchedule()
    n_recover = motion_mod.H3ExactRecover()
    n_arecover = motion_mod.H3AudioRecover()
    n_heatmap = motion_mod.H3JerkHeatmap()
    vae_dec_node = core_nodes.VAEDecode()
    vae_enc_node = core_nodes.VAEEncode()

    @torch.no_grad()
    def run_sampler(mp, cond, latent_dict, seed: int, sampler_name: str, sigmas_tensor: torch.Tensor):
        noise_obj = n_cs.RandomNoise.execute(noise_seed=seed).result[0]
        guider = n_cs.BasicGuider.execute(model=mp, conditioning=cond).result[0]
        sampler = n_cs.KSamplerSelect.execute(sampler_name=sampler_name).result[0]
        torch.cuda.synchronize()
        t0 = time.time()
        out_lat, _denoised = n_cs.SamplerCustomAdvanced.execute(
            noise=noise_obj, guider=guider, sampler=sampler, sigmas=sigmas_tensor, latent_image=latent_dict,
        ).result
        torch.cuda.synchronize()
        return out_lat, time.time() - t0

    @torch.no_grad()
    def decode_av(lat_dict):
        imgs_t = vae_dec_node.decode(vae=vvae, samples=lat_dict)[0]  # [T, H, W, 3] float 0..1
        aud = n_aud.VAEDecodeAudio.execute(samples=lat_dict, vae=avae).result[0]
        frames_u8 = (imgs_t.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        return imgs_t, frames_u8, aud

    def make_sigmas(mp, sched_kind: str, steps: int, manual_str: str = ""):
        ms = mp.get_model_object("model_sampling")
        if sched_kind == "manual":
            return render_mod.stage_sigmas(ms, "manual", manual_str, steps)
        return render_mod.stage_sigmas(ms, sched_kind, "", steps)

    def make_p2_sigmas(mp, sched_kind: str, steps: int, inject: float, manual_str: str = "", use_inject_node: bool = False):
        if use_inject_node:
            return n_inject.sigmas(mp, sched_kind, steps, inject)[0]
        ms = mp.get_model_object("model_sampling")
        s1 = make_sigmas(mp, sched_kind, steps, manual_str)
        return render_mod.derope_sigmas(ms, s1, inject, steps=0)

    # Define the 7 arms
    arms = [
        {
            "key": "base_25s",
            "label": "Base 25s Reference (0 MB)",
            "group": "Base Oracle",
            "size_mb": 0.0,
            "m_p1": base_unshifted, "m_p2": base_unshifted,
            "sampler": "res_multistep",
            "p1_sched": ("simple", 25, ""),
            "p2_sched": ("simple", 25, 0.70, "", True),
        },
        {
            "key": "pika_full_6s",
            "label": "Normal Pika Full 6s (1,956 MB)",
            "group": "Normal Standard",
            "size_mb": 1956.0,
            "m_p1": m_pika_full, "m_p2": m_pika_full,
            "sampler": "lcm",
            "p1_sched": ("manual", 6, PIKA_SIGMAS),
            "p2_sched": ("manual", 6, 0.48, PIKA_SIGMAS, False),
        },
        {
            "key": "lx4s_full_4s",
            "label": "Normal LightX2V 4s (1,866 MB)",
            "group": "Normal Turbo",
            "size_mb": 1865.6,
            "m_p1": m_lx4s_full, "m_p2": m_lx4s_full,
            "sampler": "euler",
            "p1_sched": ("simple", 4, ""),
            "p2_sched": ("simple", 4, 0.60, "", False),
        },
        {
            "key": "pika_r4_unclamp",
            "label": "NEW A: 21MB Pika R4 M=0 (91x)",
            "group": "New Goods",
            "size_mb": 21.4,
            "m_p1": m_pika_r4_p1, "m_p2": m_pika_r4_p2,
            "sampler": "lcm",
            "p1_sched": ("manual", 6, PIKA_SIGMAS),
            "p2_sched": ("manual", 6, 0.48, PIKA_SIGMAS, False),
        },
        {
            "key": "graft5s_lx8r4",
            "label": "NEW B: 5s Graft -> 21MB LX8s R4",
            "group": "New Goods",
            "size_mb": 25.3,
            "m_p1": m_graft5s_p1, "m_p2": m_lx8r4_p2,
            "sampler": "euler",
            "p1_sched": ("simple", 5, ""),
            "p2_sched": ("simple", 8, 0.55, "", False),
        },
        {
            "key": "pika_r4_basin_c0",
            "label": "NEW C: 21MB Pika R4 + Basin c0",
            "group": "New Goods + Basin",
            "size_mb": 28.0,
            "m_p1": m_pika_r4_basin_c0, "m_p2": m_pika_r4_p2,
            "sampler": "lcm",
            "p1_sched": ("manual", 6, PIKA_SIGMAS),
            "p2_sched": ("manual", 6, 0.48, PIKA_SIGMAS, False),
        },
        {
            "key": "pika_r4_basin_c7",
            "label": "NEW C: 21MB Pika R4 + Basin c7",
            "group": "New Goods + Basin",
            "size_mb": 28.0,
            "m_p1": m_pika_r4_basin_c7, "m_p2": m_pika_r4_p2,
            "sampler": "lcm",
            "p1_sched": ("manual", 6, PIKA_SIGMAS),
            "p2_sched": ("manual", 6, 0.48, PIKA_SIGMAS, False),
        },
    ]

    # Quick warmup on short 22-frame pass so steady-state timing is accurate
    print("=== Warmup pass ===")
    w_lat, _ = _empty_av_latent(WIDTH, HEIGHT, 22)
    _ = run_sampler(m_pika_r4_p1, conds["knight_sword_arc"], w_lat, 9999, "lcm", make_sigmas(m_pika_r4_p1, "manual", 6, PIKA_SIGMAS))
    del w_lat
    mm.soft_empty_cache()

    results = {"config": {"width": WIDTH, "height": HEIGHT, "length": LENGTH, "fps": FPS}, "prompts": {}}
    stored_frames: dict[str, dict[str, dict[str, np.ndarray]]] = {}

    for pk, pinfo in PROMPTS.items():
        print(f"\n==================== PROMPT: {pk} (seed={pinfo['seed_p1']}) ====================")
        results["prompts"][pk] = {"arms": {}, "basin_survival": {}}
        stored_frames[pk] = {}
        cond = conds[pk]

        for arm in arms:
            ak = arm["key"]
            print(f"\n--- [{pk}] Arm: {ak} ({arm['label']}) ---")

            # PASS 1: Normal Video
            init_lat, actual_len = _empty_av_latent(WIDTH, HEIGHT, LENGTH)
            s1 = make_sigmas(arm["m_p1"], *arm["p1_sched"])
            p1_lat, t_p1 = run_sampler(arm["m_p1"], cond, init_lat, pinfo["seed_p1"], arm["sampler"], s1)
            p1_imgs_t, p1_u8, p1_aud = decode_av(p1_lat)
            p1_mp4 = vid_dir / f"{pk}_{ak}_normal.mp4"
            write_mp4(p1_u8, p1_aud, p1_mp4, fps=FPS)

            # ORACLE + SMEAR (exact ComfyUI-MAINodes Motion Lab pipeline)
            hold_map, segs, w_start, w_len, prof_str, o_rep = n_oracle.read(
                samples=p1_lat, length=actual_len, q=0.75, d_max=4, ramp=True, preset="custom", bridge=8,
            )
            smeared_imgs, hold_used, dil_len, s_rep = n_smear.smear(
                images=p1_imgs_t, dilation=4, hold_map=hold_map, expand_to_end=True,
            )
            smeared_aud = n_asmear.smear(audio=p1_aud, hold_map=hold_used, fps=FPS)[0]

            # Save oracle heatmap overlay video for key comparison arms
            if ak in ("pika_full_6s", "pika_r4_unclamp", "graft5s_lx8r4"):
                hm_t = n_heatmap.overlay(images=p1_imgs_t, samples=p1_lat, alpha=0.55, strip_height=96)[0]
                hm_u8 = (hm_t.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
                write_mp4(hm_u8, p1_aud, vid_dir / f"{pk}_{ak}_oraclemap.mp4", fps=FPS)
                del hm_t, hm_u8

            # PASS 2: DeRoPE Regeneration
            with torch.no_grad():
                dil_vlat = vae_enc_node.encode(vae=vvae, pixels=smeared_imgs)[0]
                dil_alat = n_aud.VAEEncodeAudio.execute(audio=smeared_aud, vae=avae).result[0]
            v2v_lat = n_v2v.build(
                samples=dil_vlat, audio_latent=dil_alat,
                audio_mode="follow the original performance (0.5)", audio_strength=0.5,
            )[0]
            s2 = make_p2_sigmas(arm["m_p2"], *arm["p2_sched"])
            n_p2_steps = max(1, len(s2) - 1)
            p2_lat, t_p2 = run_sampler(arm["m_p2"], cond, v2v_lat, pinfo["seed_p2"], arm["sampler"], s2)
            p2_dil_t, _p2_dil_u8, p2_dil_aud = decode_av(p2_lat)
            del _p2_dil_u8

            # Exact recovery back to 24fps original duration
            rec_imgs_t = n_recover.recover(images=p2_dil_t, hold_map=hold_used)[0]
            rec_aud = n_arecover.recover(
                audio=p2_dil_aud, hold_map=hold_used, fps=FPS,
                reference=p1_aud, reference_mix=1.0,
                audio_source="keep the original performance (safe default)",
            )[0]
            p2_u8 = (rec_imgs_t.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
            p2_mp4 = vid_dir / f"{pk}_{ak}_derope.mp4"
            write_mp4(p2_u8, rec_aud, p2_mp4, fps=FPS)

            peak_f, holds_list = parse_hold_map_peak(hold_used, len(p1_u8))
            b_idxs = burst_window_indices(peak_f, len(p1_u8), count=6, step=2)

            stored_frames[pk][ak] = {"normal": p1_u8, "derope": p2_u8}
            results["prompts"][pk]["arms"][ak] = {
                "label": arm["label"],
                "group": arm["group"],
                "size_mb": arm["size_mb"],
                "p1_steps": arm["p1_sched"][1],
                "p2_steps": n_p2_steps,
                "p1_s": round(t_p1, 2),
                "p2_s": round(t_p2, 2),
                "total_s": round(t_p1 + t_p2, 2),
                "dilated_frames": int(dil_len),
                "dilation_ratio": round(float(dil_len) / float(actual_len), 2),
                "peak_frame": int(peak_f),
                "burst_frames": b_idxs,
                "p2_sigmas": [round(float(x), 4) for x in s2.tolist()],
                "normal_mp4": f"exp33_h3_temporal_derope/videos/{p1_mp4.name}",
                "derope_mp4": f"exp33_h3_temporal_derope/videos/{p2_mp4.name}",
            }
            print(
                f"  [{ak}] P1={t_p1:.2f}s ({arm['p1_sched'][1]}s) | P2={t_p2:.2f}s ({n_p2_steps}s @ {dil_len}f, {dil_len/actual_len:.2f}x) "
                f"| Total={t_p1+t_p2:.2f}s | peak_f={peak_f} | burst={b_idxs}"
            )

            del init_lat, p1_lat, p1_imgs_t, p1_aud, smeared_imgs, smeared_aud, dil_vlat, dil_alat, v2v_lat, p2_lat, p2_dil_t, p2_dil_aud, rec_imgs_t, rec_aud
            mm.soft_empty_cache()
            gc.collect()

    # 3. Unload diffusion models before loading DINOv2 scorer
    del base_unshifted, base_shifted, vvae, avae, m_pika_full, m_lx4s_full, m_pika_r4_p1, m_pika_r4_p2, m_graft5s_p1, m_lx8r4_p2, m_pika_r4_basin_c0, m_pika_r4_basin_c7
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    print("\n=== Scoring sharpness (peak-burst vs full), motion, temporal coherence & basin survival with DINOv2 ===")
    dino = DinoScorer(device=device)

    for pk in PROMPTS:
        # 1. Score every arm (Normal vs DeRoPE) on its own oracle peak-burst window
        rows_burst = []
        col_labels = [f"burst+{i}" for i in range(6)]
        for arm in arms:
            ak = arm["key"]
            entry = results["prompts"][pk]["arms"][ak]
            b_idxs = entry["burst_frames"]
            p1_u8 = stored_frames[pk][ak]["normal"]
            p2_u8 = stored_frames[pk][ak]["derope"]

            m_norm = clip_metrics(p1_u8, b_idxs, dino)
            m_der = clip_metrics(p2_u8, b_idxs, dino)
            # Frame-by-frame fidelity between Normal and DeRoPE at the burst peak (did DeRoPE preserve choreography?)
            p1_pils = [Image.fromarray(p1_u8[i]) for i in b_idxs]
            p2_pils = [Image.fromarray(p2_u8[i]) for i in b_idxs]
            e1 = dino.embed(p1_pils).detach().float().cpu()
            e2 = dino.embed(p2_pils).detach().float().cpu()
            choreo_keep = float(np.mean([float((e1[i] * e2[i]).sum().item()) for i in range(len(b_idxs))]))
            lap_gain_pct = (m_der["burst_lapRMS"] - m_norm["burst_lapRMS"]) / max(1e-6, m_norm["burst_lapRMS"]) * 100.0

            entry["normal"] = m_norm
            entry["derope"] = m_der
            entry["choreo_cos_p1_p2"] = round(choreo_keep, 4)
            entry["burst_lap_gain_pct"] = round(lap_gain_pct, 1)

            # Save key representative peak frame thumbnail for Review Deck A/B slider
            pf = entry["peak_frame"]
            Image.fromarray(p1_u8[pf]).save(out_root / f"peak_{pk}_{ak}_normal.jpg", quality=92)
            Image.fromarray(p2_u8[pf]).save(out_root / f"peak_{pk}_{ak}_derope.jpg", quality=92)

            if ak in ("base_25s", "pika_full_6s", "lx4s_full_4s", "pika_r4_unclamp", "graft5s_lx8r4"):
                rows_burst.append((
                    f"{arm['label']}\nNormal ({entry['p1_s']}s | lap {m_norm['burst_lapRMS']:.1f} | mot {m_norm['motion_L1']:.1f})",
                    p1_pils,
                ))
                rows_burst.append((
                    f"{arm['label']}\nDeRoPE ({entry['total_s']}s {entry['dilated_frames']}f | lap {m_der['burst_lapRMS']:.1f} {lap_gain_pct:+.0f}%)",
                    p2_pils,
                ))

        # Save main Normal vs Normal DeRoPE vs New Goods DeRoPE peak-burst comparison sheet
        save_burst_sheet(
            rows_burst,
            ["Burst f0", "Burst +2", "Peak f", "Peak +2", "Peak +4", "Peak +6"],
            out_root / f"exp33_burst_compare_{pk}.jpg",
            f"Exp 33 ({pk}) - Peak-Jerk Burst Frames: Normal Video vs Normal DeRoPE vs New Goods DeRoPE (832x480, 73f)",
        )

        # 2. Same-Seed Basin Survival Before & After DeRoPE (c0 vs c7)
        c0_n = stored_frames[pk]["pika_r4_basin_c0"]["normal"]
        c0_d = stored_frames[pk]["pika_r4_basin_c0"]["derope"]
        c7_n = stored_frames[pk]["pika_r4_basin_c7"]["normal"]
        c7_d = stored_frames[pk]["pika_r4_basin_c7"]["derope"]
        sample6 = np.linspace(4, LENGTH - 5, 6).round().astype(int).tolist()
        c0_n_p = [Image.fromarray(c0_n[i]) for i in sample6]
        c0_d_p = [Image.fromarray(c0_d[i]) for i in sample6]
        c7_n_p = [Image.fromarray(c7_n[i]) for i in sample6]
        c7_d_p = [Image.fromarray(c7_d[i]) for i in sample6]

        dino_before_l, dino_after_l, pat_before_l, pat_after_l = [], [], [], []
        for a, b in zip(c0_n_p, c7_n_p):
            emb, pat = dino.embed_cls_and_patches([a, b])
            dino_before_l.append(pairwise_dino_diversity(emb)[0])
            pat_before_l.append(pairwise_patch_layout_div(pat))
        for a, b in zip(c0_d_p, c7_d_p):
            emb, pat = dino.embed_cls_and_patches([a, b])
            dino_after_l.append(pairwise_dino_diversity(emb)[0])
            pat_after_l.append(pairwise_patch_layout_div(pat))
        dino_before = float(np.mean(dino_before_l))
        dino_after = float(np.mean(dino_after_l))
        pat_before = float(np.mean(pat_before_l))
        pat_after = float(np.mean(pat_after_l))
        results["prompts"][pk]["basin_survival"] = {
            "c0_vs_c7_dino_before_derope": round(dino_before, 2),
            "c0_vs_c7_dino_after_derope": round(dino_after, 2),
            "c0_vs_c7_patd_before_derope": round(pat_before, 2),
            "c0_vs_c7_patd_after_derope": round(pat_after, 2),
            "retention_ratio": round(dino_after / max(1e-6, dino_before), 3),
        }
        e_c0 = results["prompts"][pk]["arms"]["pika_r4_basin_c0"]
        e_c7 = results["prompts"][pk]["arms"]["pika_r4_basin_c7"]
        save_burst_sheet(
            [
                (f"Same Seed Basin c0 (---)\nNormal P1 ({e_c0['p1_s']}s | lap {e_c0['normal']['burst_lapRMS']:.1f})", c0_n_p),
                (f"Same Seed Basin c0 (---)\nDeRoPE P2 ({e_c0['total_s']}s | lap {e_c0['derope']['burst_lapRMS']:.1f})", c0_d_p),
                (f"Same Seed Basin c7 (+++)\nNormal P1 ({e_c7['p1_s']}s | lap {e_c7['normal']['burst_lapRMS']:.1f})", c7_n_p),
                (f"Same Seed Basin c7 (+++)\nDeRoPE P2 ({e_c7['total_s']}s | lap {e_c7['derope']['burst_lapRMS']:.1f})", c7_d_p),
            ],
            [f"f{i}" for i in sample6],
            out_root / f"exp33_basin_survival_{pk}.jpg",
            f"Exp 33 ({pk}) - Same-Seed Spatial Basin Steering + DeRoPE Survival (c0 vs c7 DINO: {dino_before:.1f} -> {dino_after:.1f})",
        )

    # 4. Print clean summary table & save JSON
    summary_path = out_root / "exp33_summary.json"
    summary_path.write_text(json.dumps(results, indent=2))

    print("\n================ EXP 33 SUMMARY TABLE ================")
    for pk in PROMPTS:
        print(f"\nPrompt: {pk}")
        print(f"{'Arm':20s} | {'MB':>6s} | {'P1 s':>5s} | {'P2 s':>5s} | {'Tot s':>6s} | {'DilF':>4s} | {'Mot':>5s} | {'BurstLap N->D':>15s} | {'tCos N->D':>13s} | {'Keep':>5s}")
        print("-" * 116)
        for arm in arms:
            ak = arm["key"]
            e = results["prompts"][pk]["arms"][ak]
            n, d = e["normal"], e["derope"]
            print(
                f"{ak:20s} | {e['size_mb']:6.1f} | {e['p1_s']:5.1f} | {e['p2_s']:5.1f} | {e['total_s']:6.1f} | "
                f"{e['dilated_frames']:4d} | {n['motion_L1']:5.2f} | "
                f"{n['burst_lapRMS']:5.1f}->{d['burst_lapRMS']:5.1f}({e['burst_lap_gain_pct']:+4.0f}%) | "
                f"{n['tCos']:.3f}->{d['tCos']:.3f} | {e['choreo_cos_p1_p2']:.3f}"
            )
        bs = results["prompts"][pk]["basin_survival"]
        print(f"  Basin c0 vs c7 survival: DINO {bs['c0_vs_c7_dino_before_derope']} -> {bs['c0_vs_c7_dino_after_derope']} ({bs['retention_ratio']:.2f}x) | PatD {bs['c0_vs_c7_patd_before_derope']} -> {bs['c0_vs_c7_patd_after_derope']}")
    print(f"\nALL EXP 33 OUTPUTS SAVED TO: {out_root}")


if __name__ == "__main__":
    main()
