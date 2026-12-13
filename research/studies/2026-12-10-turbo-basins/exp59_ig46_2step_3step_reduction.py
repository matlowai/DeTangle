#!/usr/bin/env python3
"""Exp 59: Ideogram 4.6 Dev (9.3B Zero-Shift) Extreme 2-Step (~0.8 s/img!) & 3-Step (~1.2 s/img!)
Step-Reduction Showdown: Raw 2s vs Sigma-Warped 2s vs Boosted Step-1 Graft vs 847 MB Full vs 820 KB w1+w3!

Why default 2-step fails on Ideogram 4.6:
  `ideogram4_sigmas(2, 1024, 1024, 1.25, 2.25, 0.25)` emits `[0.9999, 0.8315, 0.0]` — Step 1 only
  travels delta_sigma=0.168 while Step 2 tries to jump 0.8315 -> 0.0 in one blind Euler leap!

This experiment compares 17 fast 2-step & 3-step arms (plus Exp 58's cached 12s Native Teacher &
4s 820 KB Winner) across `beach`, `clockmaker`, and `cafe_sign` x 4 seeds (`5001..5004`):
  - Default 2s `[0.9999, 0.8315, 0.0]`: 0 KB Native, 847 MB Full, 6.69 MB R1 All, 820 KB w1+w3
  - Sigma-Warped 2s `[0.9999, 0.65 / 0.52, 0.0]`: 0 KB Native, 847 MB Full, 820 KB w1+w3, `res_multistep`
  - Step-1 Boosted Graft 2s (1.5x–2.0x LoRA on Step 1 -> 0 KB Pure Native Step 2): R1 All, 820 KB w1+w3, 847 MB Full
  - 3-Step Bridge `[0.9999, 0.9286, 0.6519, 0.0]`: 0 KB Native, 847 MB Full, 820 KB w1+w3, 820 KB 3s Graft

Memory Discipline (Blackforge Standing Orders):
  - `args.gpu_only = True, args.disable_pinned_memory = True` BEFORE importing `comfy.model_management`.
"""
from __future__ import annotations

import ctypes
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from metrics import (
    DinoScorer,
    make_contact_sheet,
    pairwise_dino_diversity,
    pairwise_patch_layout_div,
    sharpness_metrics,
    structural_and_color_div,
)
from moss_turbo_pipe import env_path


PROMPTS = {
    "beach": (
        "A candid 35mm photograph of a pretty young woman in her mid-twenties with windswept chestnut hair, "
        "wearing a lightweight cream linen sundress, walking barefoot along the wet shoreline of a wide Pacific beach "
        "at golden sunset. Behind her, a weathered wooden fishing pier stretches into rolling turquoise surf, dramatic "
        "sea stacks and distant coastal cliffs glow amber in the low sun, seabirds wheel above frothy tide lines strewn "
        "with kelp and driftwood, a small white lighthouse sits on the far headland, sailboats dot the violet-orange "
        "horizon, and warm sunset light catches sea spray and footprints in the damp sand, 50mm lens, natural film grain, "
        "shallow depth of field."
    ),
    "clockmaker": (
        "An elderly female clockmaker wearing brass-rimmed magnifying loupes, leaning over a cluttered oak workbench "
        "with tiny gold gears, tweezers, a warm brass banker's lamp on the left, hanging antique cuckoo clocks along "
        "the shadowed wall behind her, and a sleeping tabby cat curled beside a ceramic teacup on the right, shallow "
        "depth of field, 35mm film photograph."
    ),
    "cafe_sign": (
        "A sunlit Parisian corner cafe window at golden hour with an ornate dark green wooden chalkboard sign in the "
        "foreground reading 'OPEN 24H' in crisp chalk lettering above 'FLAT WHITE $4.50', warm pastries on brass trays "
        "visible inside, cobblestone reflections outside, 35mm film photograph."
    ),
}
SEEDS = [5001, 5002, 5003, 5004]
PROJS = ["adaln_modulation", "attention.qkv", "attention.o", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3"]


def trim_host_ram() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def attach_step1_graft(base_mp, lora_sd: dict[str, torch.Tensor], device: torch.device, strength: float = 1.0):
    """Apply `lora_sd` at `strength` ONLY on Step 1; Steps 2..N run pure 0 KB Native IG 4.6 Base."""
    import comfy.patcher_extension as pe

    mp = base_mp.clone()
    dm = mp.model.diffusion_model
    blk_loras: dict[int, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
    for b in range(34):
        for proj in PROJS:
            ka = f"diffusion_model.layers.{b}.{proj}.lora_A.weight"
            kb = f"diffusion_model.layers.{b}.{proj}.lora_B.weight"
            if ka in lora_sd and kb in lora_sd:
                kal = f"diffusion_model.layers.{b}.{proj}.alpha"
                A = lora_sd[ka].to(device=device, dtype=torch.float32)
                B = lora_sd[kb].to(device=device, dtype=torch.float32)
                rank = max(1, A.shape[0])
                alpha = float(lora_sd[kal].item()) if kal in lora_sd else float(rank)
                scale = (alpha / float(rank)) * float(strength)
                if abs(scale - 1.0) > 1e-6:
                    B = B * scale
                blk_loras.setdefault(b, {})[proj] = (A, B)

    state = {"active": False}

    def unet_wrap(executor, x, timesteps, context=None, attention_mask=None, transformer_options={}, **kwargs):
        sig = float(timesteps[0].item()) if torch.is_tensor(timesteps) else float(timesteps)
        s_all = transformer_options.get("sample_sigmas", None)
        if s_all is not None and len(s_all) > 1:
            thr = float(s_all[1].item()) + 1e-4
            state["active"] = sig >= thr
        else:
            state["active"] = sig >= 0.85
        return executor(x, timesteps, context, attention_mask, transformer_options, **kwargs)

    mp.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, "exp59_graft_step1", unet_wrap)

    for b, projs_d in blk_loras.items():
        layer_ref = dm.layers[b]
        orig_fwd = layer_ref.forward

        def make_blk_fwd(lyr, loras_map, orig_fn):
            sub_map = {
                "adaln_modulation": lyr.adaln_modulation,
                "attention.qkv": lyr.attention.qkv,
                "attention.o": lyr.attention.o,
                "feed_forward.w1": lyr.feed_forward.w1,
                "feed_forward.w2": lyr.feed_forward.w2,
                "feed_forward.w3": lyr.feed_forward.w3,
            }

            def _fwd(x, attn_mask, freqs_cis, adaln_input, transformer_options={}):
                if not state["active"]:
                    return orig_fn(x, attn_mask, freqs_cis, adaln_input, transformer_options=transformer_options)
                handles = []
                for pname, (A_g, B_g) in loras_map.items():
                    def make_h(A_t, B_t):
                        def _h(_m, inp, out):
                            h = inp[0].float()
                            d = F.linear(F.linear(h, A_t), B_t).to(out.dtype)
                            return out + d
                        return _h
                    handles.append(sub_map[pname].register_forward_hook(make_h(A_g, B_g)))
                try:
                    return orig_fn(x, attn_mask, freqs_cis, adaln_input, transformer_options=transformer_options)
                finally:
                    for hd in handles:
                        hd.remove()
            return _fwd

        mp.add_object_patch(f"diffusion_model.layers.{b}.forward", make_blk_fwd(layer_ref, projs_d, orig_fwd))

    return mp


class LocalClipScorer:
    def __init__(self, model_dir: Path, device: str):
        from transformers import CLIPModel, CLIPProcessor
        self.device = device
        self.proc = CLIPProcessor.from_pretrained(str(model_dir), local_files_only=True)
        self.model = CLIPModel.from_pretrained(str(model_dir), local_files_only=True).to(device).eval()

    @torch.inference_mode()
    def score_batch(self, images: list[Image.Image], prompt: str) -> float:
        inp = self.proc(
            text=[prompt], images=images, return_tensors="pt", padding=True, truncation=True, max_length=77
        ).to(self.device)
        out = self.model(**inp)
        return float(out.logits_per_image.squeeze(-1).mean().item())


def plot_step_cliff(metrics: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=160)
    fig.patch.set_facecolor("#0f131b")

    colors = {"ref": "#fbbf24", "2s_def": "#f87171", "2s_warp": "#38bdf8", "2s_graft": "#c084fc", "3s": "#4ade80"}
    markers = {"ref": "D", "2s_def": "X", "2s_warp": "o", "2s_graft": "*", "3s": "s"}

    for ax, (yf, ylabel) in zip(axes, [
        ("clip_score", "CLIP-ViT-L/14 Alignment (higher = better)"),
        ("vs_teacher", "DINO Distance vs 12s Native Teacher (lower = closer)"),
    ]):
        ax.set_facecolor("#151b26")
        for ak, m in metrics.items():
            g = m["plot_group"]
            sz = 160 if markers[g] == "*" else 85
            ax.scatter([m["s_per_img"]], [m[yf]], color=colors[g], marker=markers[g], s=sz, edgecolors="#0b0f17", zorder=5)
            ax.annotate(
                m["short"],
                (m["s_per_img"], m[yf]),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=7.3,
                color="#e2e8f0",
            )
        ax.set_xlabel("Generation Latency (s/img at 1024×1024)", color="#e2e8f0", fontsize=9.5)
        ax.set_ylabel(ylabel, color="#e2e8f0", fontsize=9.5)
        ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        ax.grid(True, color="#334155", alpha=0.35, lw=0.6)
        for sp in ax.spines.values():
            sp.set_color("#334155")

    # Legend proxies
    handles = [
        plt.Line2D([0], [0], marker="X", color="w", markerfacecolor="#f87171", markersize=8, ls="", label="2s Default [1.0, 0.83, 0]"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#38bdf8", markersize=8, ls="", label="2s Sigma-Warped [1.0, 0.65/0.52, 0]"),
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="#c084fc", markersize=10, ls="", label="2s Step-1 Graft -> Native S2"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#4ade80", markersize=8, ls="", label="3-Step Bridge [1.0, 0.93, 0.65, 0]"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#fbbf24", markersize=8, ls="", label="4s 820KB / 12s Teacher Reference"),
    ]
    axes[0].legend(handles=handles, loc="lower right", fontsize=7.6, facecolor="#0f131b", edgecolor="#334155", labelcolor="#e2e8f0")
    fig.suptitle(
        "Exp 59 — Ideogram 4.6 Dev (9.3B) Extreme 2-Step (~0.8s!) & 3-Step (~1.2s!) Step-Reduction Showdown",
        color="#f8fafc", fontsize=11.5, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    t_all = time.time()
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    out_root = turbo_out / "exp59_ig46_2step_3step_reduction"
    tile_dir = out_root / "tiles"
    tile_dir.mkdir(parents=True, exist_ok=True)
    e58_tiles = turbo_out / "exp58_ig46_sub1mb_turbo" / "tiles"
    e58_metrics = json.loads((turbo_out / "exp58_ig46_sub1mb_turbo" / "exp58_metrics.json").read_text())["arms"]

    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True
    args.gpu_only = True
    args.disable_pinned_memory = True

    import comfy.model_management as mm
    import comfy.sample
    import comfy.samplers
    import comfy.sd
    import comfy.utils
    from comfy_extras.nodes_ideogram4 import ideogram4_sigmas

    dev = torch.device("cuda:0")

    # 1. Encode prompts with Qwen3-VL-8B and immediately release TE
    te_path = str(models_root / "text_encoders" / "ig4" / "qwen3vl_8b_bf16.safetensors")
    clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.IDEOGRAM4)
    conds = {pid: clip.encode_from_tokens_scheduled(clip.tokenize(ptxt)) for pid, ptxt in PROMPTS.items()}
    neg_cond = clip.encode_from_tokens_scheduled(clip.tokenize(""))
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    torch.cuda.empty_cache()
    trim_host_ram()

    # 2. Load IG 4.6 BF16 + Flux2 VAE (100% GPU-resident)
    base_path = str(models_root / "diffusion_models" / "ig4" / "ideogram_4.6_bf16.safetensors")
    vae_path = str(models_root / "vae" / "flux2-vae.safetensors")
    base_mp = comfy.sd.load_diffusion_model(base_path)
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))

    lora_full_path = str(models_root / "loras" / "ig4" / "ideogram_4_turbotime_v1.safetensors")
    lora_r1_path = str(models_root / "loras" / "ig4" / "minimal_r1" / "ideogram_4_turbotime_r1_all_bf16.safetensors")
    lora_w1w3_path = str(models_root / "loras" / "ig4" / "minimal_r1" / "ideogram_4_6_turbo_sub1mb_B22_33_w1w3_r1_820kb_bf16.safetensors")

    sig_2_def = ideogram4_sigmas(2, 1024, 1024, 1.25, 2.25, 0.25)  # [0.9999, 0.8315, 0.0]
    sig_2_065 = torch.tensor([0.9999, 0.6500, 0.0], dtype=torch.float32)
    sig_2_052 = torch.tensor([0.9999, 0.5200, 0.0], dtype=torch.float32)
    sig_3_def = ideogram4_sigmas(3, 1024, 1024, 1.25, 2.25, 0.25)  # [0.9999, 0.9286, 0.6519, 0.0]

    samplers = {
        "euler": comfy.samplers.sampler_object("euler"),
        "res_multistep": comfy.samplers.sampler_object("res_multistep"),
    }

    @torch.inference_mode()
    def sample_ig46(mp, cond, seed: int, sigmas: torch.Tensor, sampler_name: str = "euler") -> tuple[Image.Image, float]:
        lat = torch.zeros((1, 128, 64, 64), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, seed, None)
        torch.cuda.synchronize()
        t0 = time.time()
        out_lat = comfy.sample.sample_custom(
            mp, noise, 1.0, samplers[sampler_name], sigmas, cond, neg_cond, lat, disable_pbar=True, seed=seed
        )
        torch.cuda.synchronize()
        dt = time.time() - t0
        dec = vae.decode(out_lat)[0].detach().float().cpu().numpy()
        return Image.fromarray((dec * 255.0).round().clip(0, 255).astype(np.uint8)), dt

    # Warmup
    _ = sample_ig46(base_mp, conds["beach"], 9999, sig_2_def)

    arm_plan: list[dict[str, Any]] = [
        # ---- 2-Step Default [0.9999, 0.8315, 0.0] ----
        {"arm": "nat_2s_def", "short": "2s Nat(0.83)", "plot_group": "2s_def", "steps": 2, "size_kb": 0.0,
         "label": "2s Native Default [0.83] (0 KB)", "mode": "native", "lora": None, "strength": 1.0, "sigmas": sig_2_def, "sampler": "euler"},
        {"arm": "full_2s_def", "short": "2s Full(0.83)", "plot_group": "2s_def", "steps": 2, "size_kb": 846800.0,
         "label": "2s 847 MB Full Default [0.83]", "mode": "pure", "lora": lora_full_path, "strength": 1.0, "sigmas": sig_2_def, "sampler": "euler"},
        {"arm": "r1_2s_def", "short": "2s R1(0.83)", "plot_group": "2s_def", "steps": 2, "size_kb": 6687.1,
         "label": "2s 6.69 MB R1 Default [0.83]", "mode": "pure", "lora": lora_r1_path, "strength": 1.0, "sigmas": sig_2_def, "sampler": "euler"},
        {"arm": "w1w3_2s_def", "short": "2s 820KB(0.83)", "plot_group": "2s_def", "steps": 2, "size_kb": 819.6,
         "label": "2s 820 KB w1+w3 Default [0.83]", "mode": "pure", "lora": lora_w1w3_path, "strength": 1.0, "sigmas": sig_2_def, "sampler": "euler"},
        # ---- 2-Step Sigma-Warped [0.9999, 0.65 / 0.52, 0.0] ----
        {"arm": "nat_2s_065", "short": "2s Nat(0.65)", "plot_group": "2s_warp", "steps": 2, "size_kb": 0.0,
         "label": "2s Native Warped [0.65] (0 KB)", "mode": "native", "lora": None, "strength": 1.0, "sigmas": sig_2_065, "sampler": "euler"},
        {"arm": "nat_2s_052", "short": "2s Nat(0.52)", "plot_group": "2s_warp", "steps": 2, "size_kb": 0.0,
         "label": "2s Native Warped [0.52] (0 KB)", "mode": "native", "lora": None, "strength": 1.0, "sigmas": sig_2_052, "sampler": "euler"},
        {"arm": "full_2s_065", "short": "2s Full(0.65)", "plot_group": "2s_warp", "steps": 2, "size_kb": 846800.0,
         "label": "2s 847 MB Full Warped [0.65]", "mode": "pure", "lora": lora_full_path, "strength": 1.0, "sigmas": sig_2_065, "sampler": "euler"},
        {"arm": "w1w3_2s_065", "short": "2s 820KB(0.65)", "plot_group": "2s_warp", "steps": 2, "size_kb": 819.6,
         "label": "2s 820 KB w1+w3 Warped [0.65]", "mode": "pure", "lora": lora_w1w3_path, "strength": 1.0, "sigmas": sig_2_065, "sampler": "euler"},
        {"arm": "w1w3_2s_052", "short": "2s 820KB(0.52)", "plot_group": "2s_warp", "steps": 2, "size_kb": 819.6,
         "label": "2s 820 KB w1+w3 Warped [0.52]", "mode": "pure", "lora": lora_w1w3_path, "strength": 1.0, "sigmas": sig_2_052, "sampler": "euler"},
        {"arm": "w1w3_2s_res_065", "short": "2s 820KB resM(0.65)", "plot_group": "2s_warp", "steps": 2, "size_kb": 819.6,
         "label": "2s 820 KB w1+w3 res_multistep [0.65]", "mode": "pure", "lora": lora_w1w3_path, "strength": 1.0, "sigmas": sig_2_065, "sampler": "res_multistep"},
        # ---- 2-Step Step-1 Graft -> Pure Native Step 2 ----
        {"arm": "graft_full_2s_065", "short": "2s Graft Full(0.65)", "plot_group": "2s_graft", "steps": 2, "size_kb": 846800.0,
         "label": "2s Graft: Full S1 -> Native S2 [0.65]", "mode": "graft", "lora": lora_full_path, "strength": 1.0, "sigmas": sig_2_065, "sampler": "euler"},
        {"arm": "graft_r1_2s_065", "short": "2s Graft R1(0.65)", "plot_group": "2s_graft", "steps": 2, "size_kb": 6687.1,
         "label": "2s Graft: 6.69MB R1 S1 -> Native S2 [0.65]", "mode": "graft", "lora": lora_r1_path, "strength": 1.0, "sigmas": sig_2_065, "sampler": "euler"},
        {"arm": "graft_w1w3_15x_2s_065", "short": "2s Graft 820KB 1.5x", "plot_group": "2s_graft", "steps": 2, "size_kb": 819.6,
         "label": "2s Graft: 820KB 1.5x S1 -> Native S2 [0.65]", "mode": "graft", "lora": lora_w1w3_path, "strength": 1.5, "sigmas": sig_2_065, "sampler": "euler"},
        # ---- 3-Step Bridge [0.9999, 0.9286, 0.6519, 0.0] ----
        {"arm": "nat_3s", "short": "3s Native (0KB)", "plot_group": "3s", "steps": 3, "size_kb": 0.0,
         "label": "3s Native Control (0 KB)", "mode": "native", "lora": None, "strength": 1.0, "sigmas": sig_3_def, "sampler": "euler"},
        {"arm": "full_3s", "short": "3s Full (847MB)", "plot_group": "3s", "steps": 3, "size_kb": 846800.0,
         "label": "3s 847 MB Full TurboTime", "mode": "pure", "lora": lora_full_path, "strength": 1.0, "sigmas": sig_3_def, "sampler": "euler"},
        {"arm": "w1w3_3s", "short": "3s 820KB Pure", "plot_group": "3s", "steps": 3, "size_kb": 819.6,
         "label": "3s 820 KB w1+w3 Pure (LoraLoader)", "mode": "pure", "lora": lora_w1w3_path, "strength": 1.0, "sigmas": sig_3_def, "sampler": "euler"},
        {"arm": "graft_w1w3_3s", "short": "3s 820KB Graft", "plot_group": "3s", "steps": 3, "size_kb": 819.6,
         "label": "3s Graft: 820 KB S1 -> Native S2-3", "mode": "graft", "lora": lora_w1w3_path, "strength": 1.0, "sigmas": sig_3_def, "sampler": "euler"},
    ]

    times_map: dict[str, list[float]] = {}
    for idx, ap in enumerate(arm_plan, 1):
        ak = ap["arm"]
        if ap["mode"] == "native":
            mp_arm = base_mp
        elif ap["mode"] == "pure":
            lsd = comfy.utils.load_torch_file(ap["lora"], safe_load=True)
            mp_arm, _ = comfy.sd.load_lora_for_models(base_mp, None, lsd, ap["strength"], 0.0)
            del lsd
        elif ap["mode"] == "graft":
            lsd = comfy.utils.load_torch_file(ap["lora"], safe_load=True)
            mp_arm = attach_step1_graft(base_mp, lsd, dev, strength=ap["strength"])
            del lsd
        else:
            raise ValueError(ap["mode"])

        dts: list[float] = []
        for pid in PROMPTS:
            for sd in SEEDS:
                im, dt = sample_ig46(mp_arm, conds[pid], sd, ap["sigmas"], ap["sampler"])
                im.save(tile_dir / f"{ak}__{pid}__s{sd}.jpg", quality=92)
                dts.append(round(dt, 3))
        times_map[ak] = dts
        print(f"  [{idx:2d}/{len(arm_plan)}] {ak:24s} | {ap['steps']}s | {np.mean(dts):4.2f} s/img")

        if mp_arm is not base_mp:
            del mp_arm
        torch.cuda.empty_cache()

    del base_mp, vae, conds, neg_cond
    mm.unload_all_models()
    mm.soft_empty_cache()
    torch.cuda.empty_cache()
    trim_host_ram()

    print("\nComputing DINOv2 + CLIP-ViT-L/14 + Sharpness Metrics...")
    dino = DinoScorer(device=str(dev))
    clip_sc = LocalClipScorer(models_root / "text_encoders" / "clip-vit-large-patch14", device=str(dev))

    def load_ref(src_ak: str, pid: str) -> list[Image.Image]:
        return [Image.open(e58_tiles / f"{src_ak}__{pid}__s{sd}.jpg").convert("RGB") for sd in SEEDS]

    def load_cur(ak: str, pid: str) -> list[Image.Image]:
        return [Image.open(tile_dir / f"{ak}__{pid}__s{sd}.jpg").convert("RGB") for sd in SEEDS]

    ref_tea = {pid: dino.embed(load_ref("native_12s", pid)) for pid in PROMPTS}
    metrics: dict[str, Any] = {
        "ref_12s": {
            "label": "Ref: Native IG 4.6 12s Teacher (0 KB)", "short": "12s Teacher", "plot_group": "ref",
            "steps": 12, "size_kb": 0.0, "s_per_img": e58_metrics["native_12s"]["s_per_img"],
            "clip_score": e58_metrics["native_12s"]["clip_score"], "lap_rms": e58_metrics["native_12s"]["lap_rms"],
            "vs_teacher": 0.0, "dino_div": e58_metrics["native_12s"]["dino_div"],
        },
        "ref_4s_820kb": {
            "label": "Ref: 4s 820 KB w1+w3 Winner", "short": "4s 820KB", "plot_group": "ref",
            "steps": 4, "size_kb": 819.6, "s_per_img": e58_metrics["r1_B22_33_w1w3__4s"]["s_per_img"],
            "clip_score": e58_metrics["r1_B22_33_w1w3__4s"]["clip_score"], "lap_rms": e58_metrics["r1_B22_33_w1w3__4s"]["lap_rms"],
            "vs_teacher": e58_metrics["r1_B22_33_w1w3__4s"]["vs_teacher"], "dino_div": e58_metrics["r1_B22_33_w1w3__4s"]["dino_div"],
        },
    }

    for ap in arm_plan:
        ak = ap["arm"]
        per_p: dict[str, Any] = {}
        for pid in PROMPTS:
            ims = load_cur(ak, pid)
            emb, patches = dino.embed_cls_and_patches(ims)
            lum_div, _ = structural_and_color_div(ims)
            lap_mean = float(np.mean([sharpness_metrics(im)["lap_rms"] for im in ims]))
            vs_tea = float((1.0 - (emb * ref_tea[pid]).sum(dim=-1)).mean().item() * 100.0)
            per_p[pid] = {
                "dino_div": round(pairwise_dino_diversity(emb)[0], 2),
                "patch_div": round(pairwise_patch_layout_div(patches), 2),
                "lum_div": round(lum_div, 2),
                "lap_rms": round(lap_mean, 2),
                "clip_score": round(clip_sc.score_batch(ims, PROMPTS[pid]), 2),
                "vs_teacher": round(vs_tea, 2),
            }
        metrics[ak] = {
            "label": ap["label"], "short": ap["short"], "plot_group": ap["plot_group"],
            "steps": ap["steps"], "size_kb": ap["size_kb"],
            "s_per_img": round(float(np.mean(times_map[ak])), 2),
            "clip_score": round(float(np.mean([per_p[p]["clip_score"] for p in PROMPTS])), 2),
            "dino_div": round(float(np.mean([per_p[p]["dino_div"] for p in PROMPTS])), 2),
            "patch_div": round(float(np.mean([per_p[p]["patch_div"] for p in PROMPTS])), 2),
            "lum_div": round(float(np.mean([per_p[p]["lum_div"] for p in PROMPTS])), 2),
            "lap_rms": round(float(np.mean([per_p[p]["lap_rms"] for p in PROMPTS])), 2),
            "vs_teacher": round(float(np.mean([per_p[p]["vs_teacher"] for p in PROMPTS])), 2),
            "per_prompt": per_p,
        }
        m = metrics[ak]
        print(
            f"  {ak:24s} | {m['steps']}s | {m['s_per_img']:4.2f}s | CLIP={m['clip_score']:5.2f} "
            f"| lap={m['lap_rms']:5.2f} | vsTea={m['vs_teacher']:5.2f} | DINO={m['dino_div']:5.2f}"
        )

    # Contact sheets (2-step & 3-step vs 12s & 4s 820KB references)
    for pid in PROMPTS:
        row_imgs = [load_ref("native_12s", pid), load_ref("r1_B22_33_w1w3__4s", pid)] + [load_cur(ap["arm"], pid) for ap in arm_plan]
        row_lbls = [
            f"Ref 12s Teacher (4.72s) | C={metrics['ref_12s']['clip_score']:.1f} L={metrics['ref_12s']['lap_rms']:.1f}",
            f"Ref 4s 820KB (1.59s) | C={metrics['ref_4s_820kb']['clip_score']:.1f} L={metrics['ref_4s_820kb']['lap_rms']:.1f}",
        ] + [
            f"{ap['label']} ({metrics[ap['arm']]['s_per_img']:.2f}s) | C={metrics[ap['arm']]['clip_score']:.1f} L={metrics[ap['arm']]['lap_rms']:.1f} T={metrics[ap['arm']]['vs_teacher']:.1f}"
            for ap in arm_plan
        ]
        make_contact_sheet(
            row_imgs, row_lbls, [f"s{s}" for s in SEEDS],
            out_root / f"exp59_ig46_2s_3s_{pid}.jpg",
            tile_size=260,
            title=f"Exp 59 Ideogram 4.6 Extreme 2-Step (~0.8s!) & 3-Step (~1.2s!) Step-Reduction — {pid}",
        )

    plot_step_cliff(metrics, out_root / "exp59_ig46_2s_3s_pareto.png")
    (out_root / "exp59_metrics.json").write_text(json.dumps({
        "experiment": "exp59_ig46_2step_3step_reduction",
        "elapsed_s": round(time.time() - t_all, 1),
        "arms": metrics,
    }, indent=2))
    print(f"\n[DONE] Exp 59 finished in {time.time()-t_all:.1f}s -> {out_root}")


if __name__ == "__main__":
    main()
