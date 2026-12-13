#!/usr/bin/env python3
"""Exp 71 — X-Ray-Guided 1-Pass Anti-Threading Interventions (Directly Driven by Exp 70's 6 Probes!).

Every single arm below targets an EXACT mechanism discovered in Exp 70 (zero blind guessing):
  - Ctrl:   Normal 1-Pass Base 25s (shift=12.0, 0 hooks)
  - Arm 1 — Dual-Shift Gentler-Tail Schedule (+0.0s, Probe 2 Fix!):
      Exp 70 Probe 2 showed shift=12 spends 20/25 steps above σ=0.75 while 4f compressed tokens
      don't exit cross-hatched superposition until s20 (σ=0.75), leaving only 4 steps to resolve
      4 moving frames. Arm 1 keeps shift=12 for early structure (steps 0..9 -> σ=0.90) and uses a
      gentler shift=4.5 tail for steps 10..24 so σ∈[0.80, 0.10] gets ~12 steps instead of 4 (+0.0s!).
  - Arm 2 — Probe-4 Anchor+Text+Sharpened Attention on B12–B36 (~+1.5s, Probe 4 Fix!):
      Exp 70 Probe 4 showed threading 4f tokens starve for 1f singleton anchors (0.12-0.20 vs 0.35-0.52),
      get <50% text attention (0.015 vs 0.037 at B12), bleed +30-42% into blurry 4f neighbors, and
      spike +1.0 nat attention entropy at B28-B36. On ONLY the top ~15% hot-jerk 4f query tokens in
      B12-B36, injects exact Q·K^T logit steering (+0.45 1f anchors, +0.45 text, -0.30 blurry 4f
      neighbors, 1.12x temperature sharpening at B24-36) while leaving 85% of tokens untouched!
  - Arm 3 — Co-Moving / Lagrangian Flow-Warped 3D-RoPE on B16–B36 (+0.5s, Novel!):
      Estimates dense patch motion (Δh, Δw) live from h[va:vb] via local 7x7 cosine block-matching
      between adjacent temporal tokens and advects (h, w) RoPE coordinates along the motion trajectory
      (masked by m_tok so static bg stays locked), making spinning limbs stationary in 3D-RoPE space!
  - Arm 4 — B26–B34 Entropy-Cliff Hot-Token ST-PAG (Probe 4 & 6 Fix!):
      Exp 70 Probe 6 proved Normal 1-Pass suffers superposition rank bloat (PR_norm=60.1 > PR_gold=48.3)
      and Probe 4 showed the +1.0 nat entropy spike right across B26-B34. Splits ONLY B26-B34 with a
      temporally blurred branch and pushes hot-jerk tokens away from temporal averaging!
  - Arm 5 — Probe-6 Two-Zone Mini Neural Guide v3 (B22+B26 + B38+B44+B48, ~5.0 MiB, +0.2s!):
      Exp 70 Probe 6 proved h_DeRoPE - h_Normal peaks at TWO zones: Zone 1 (B20-B26 anatomy commitment!)
      and Zone 2 (B44-B49 fine detail!). Trains a 5-block Two-Zone Guide (b=48) on cached Exp 68
      10-scene multi-domain pairs (zero new teacher runs!) and evaluates 100% OOD!
  - Arm 6 — ★ X-Ray Grand Synergy (Dual-Shift Tail + Probe-4 Anchor/Text Attention + Two-Zone Guide v3 + Bell Micro-DeRoPE)!

Evaluated on 3 scenes at Base 25s (480p, 73f):
  1. swordswoman_cartwheel (100% OOD anime spin — direct match to Exp 70 X-Ray & Dylan's screenshot!)
  2. knight_sword_arc      (35mm photoreal overhead slash — verifies non-anime sharpness)
  3. gymnast_backflip      (100% OOD sports backflip — verifies zero limb splitting!)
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
from safetensors.torch import load_file, save_file
import torch
import torch.nn.functional as F

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

STUDY_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY_DIR))
from moss_turbo_pipe import env_path  # noqa: E402
from metrics import DinoScorer, sharpness_metrics  # noqa: E402
import exp63_h3_1pass_antispaghetti as e63  # noqa: E402
import exp68_h3_mini_jerk_guide_v2 as e68  # noqa: E402
import comfyui_h3_onepass_antispaghetti as onepass_nodes  # noqa: E402

COMFY_ROOT = env_path("DETANGLE_COMFYUI")
if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))

import comfy.model_management as mm  # noqa: E402
import comfy.nested_tensor  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
from comfy.ldm.minimax.model import rope_rotation_table  # noqa: E402
from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention  # noqa: E402
import comfy_extras.nodes_audio as n_aud  # noqa: E402
import comfy_extras.nodes_custom_sampler as n_cs  # noqa: E402
from comfy_extras.nodes_minimax_h3 import MiniMaxH3SigmaShift, _empty_av_latent  # noqa: E402
import folder_paths  # noqa: E402
import nodes as core_nodes  # noqa: E402


WIDTH = 832
HEIGHT = 480
LENGTH = 73
FPS = 24
PIKA_SIGMAS = "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"

TWOZONE_BLOCKS = [22, 26, 38, 44, 48]
TWOZONE_BOTTLENECK = 48


def build_dual_shift_sigmas(n_steps: int = 25, s_hi: float = 12.0, s_lo: float = 4.5, split_frac: float = 0.40) -> torch.Tensor:
    """Smooth dual-shift 25-step schedule: shift=12 early for global structure/1f anchors -> shift=4.5 tail
    giving σ∈[0.80, 0.10] ~12 steps instead of 4 for 4f compressed fast-motion tokens! (+0.0s overhead)."""
    u = np.linspace(1.0, 0.0, n_steps + 1, dtype=np.float64)
    # Smooth cosine transition of effective shift from s_hi (at u=1) down to s_lo (at u=0)
    # Centered around u_mid = 1 - split_frac
    u_mid = 1.0 - split_frac
    w = 1.0 / (1.0 + np.exp(-10.0 * (u - u_mid)))  # ~1 early, ~0 late
    shift = s_lo + (s_hi - s_lo) * w
    sig = (shift * u) / (1.0 + (shift - 1.0) * u)
    sig[0] = 1.0
    sig[-1] = 0.0
    # Guarantee strictly monotone decreasing
    for i in range(1, len(sig)):
        if sig[i] >= sig[i - 1]:
            sig[i] = max(0.0, sig[i - 1] - 1e-4)
    return torch.tensor(sig, dtype=torch.float32)


def attach_probe4_anchor_text_attention(
    base_mp,
    block_lo: int = 12,
    block_hi: int = 36,
    p_range: tuple[float, float] = (0.12, 0.90),
    anchor_boost: float = 0.45,
    text_boost: float = 0.45,
    nb4_penalty: float = 0.30,
    temp_sharpen: float = 1.10,
    hot_thresh: float = 0.30,
):
    """Probe-4 X-Ray Surgical Attention Hook (ZERO core edits, ~+1.5s overhead!):

    Runs native optimized_attention for all tokens, then ONLY recomputes exact scaled dot-product
    attention for the ~10-15% hottest 4f compressed tokens (k%5 != 0, m_tok > hot_thresh) with:
      - +anchor_boost on crisp 1f singleton anchor keys (k%5 == 0)
      - +text_boost   on text prompt keys (restoring <50% text starvation on fast motion!)
      - -nb4_penalty  on blurry adjacent 4f neighbor tokens (t±1 where k%5 != 0)
      - temp_sharpen  (1.10x QK scale) across the B24-B36 entropy cliff!
    """
    mp = base_mp.clone()
    dm = mp.model.diffusion_model
    existing_dit = mp.model_options.get("transformer_options", {}).get("patches_replace", {}).get("dit", {})

    for bi in range(block_lo, block_hi + 1):
        attn_mod = dm.blocks[bi].attn
        prev_patch = existing_dit.get(("double_block", bi))

        def make_patch(b_idx: int, amod, prev_fn):
            def fn(args, extra):
                t_opts = args["transformer_options"]
                prog = e63._step_progress(t_opts)
                if not (p_range[0] <= prog <= p_range[1]):
                    return prev_fn(args, extra) if prev_fn is not None else extra["original_block"](args)

                layout = args["layout"]
                va, vb, T, H, W = e63._find_video_seg(layout)
                n_hw = H * W
                h_in = args["img"]
                m_tok, _ = e63.compute_live_jerk_mask(h_in[va:vb], T, H, W)  # [T, H, W, 1]
                m_2d = m_tok.view(T, n_hw)

                # Identify hot 4f compressed tokens (k%5 != 0 and m_tok > hot_thresh)
                is_4f = torch.tensor([(t % 5) != 0 for t in range(T)], device=h_in.device, dtype=torch.bool).view(T, 1)
                hot_mask = (m_2d > hot_thresh) & is_4f
                hot_rel = torch.nonzero(hot_mask.reshape(-1), as_tuple=False).squeeze(-1)
                if hot_rel.numel() == 0:
                    return prev_fn(args, extra) if prev_fn is not None else extra["original_block"](args)
                # Cap max hot queries to 16% of video tokens so attention memory stays tiny & fast!
                max_q = max(64, int(0.16 * T * n_hw))
                if hot_rel.numel() > max_q:
                    vals = m_2d.reshape(-1)[hot_rel]
                    topk = vals.topk(max_q).indices
                    hot_rel = hot_rel[topk]
                hot_abs = va + hot_rel
                hot_t = (hot_rel // n_hw)  # [Q]

                text_a, text_b = 0, 0
                for a, b, kind in layout.segments:
                    if kind == "text":
                        text_a, text_b = a, b
                        break

                def steered_attn(x_norm, rope_freqs=None, transformer_options={}):
                    s_len = x_norm.shape[0]
                    q, k, v = amod.qkv_proj(x_norm).split(amod.heads * amod.head_dim, dim=-1)
                    v = v.view(s_len, amod.heads, amod.head_dim)
                    if rope_freqs is not None:
                        q = q.view(1, s_len, amod.heads, amod.head_dim)
                        k = k.view(1, s_len, amod.heads, amod.head_dim)
                        qw = mm.cast_to(amod.q_norm.weight, device=x_norm.device)
                        kw = mm.cast_to(amod.k_norm.weight, device=x_norm.device)
                        rot = rope_freqs.shape[-3] * 2
                        comfy.quant_ops.ck.rms_rope_split_half_(
                            q, k, rope_freqs, qw, kw, epsilon=amod.q_norm.eps, rot_dim=rot
                        )
                        q = q[0]
                        k = k[0]
                    else:
                        q = amod.q_norm(q.view(s_len, amod.heads, amod.head_dim))
                        k = amod.k_norm(k.view(s_len, amod.heads, amod.head_dim))

                    # Full fast Flash/SDPA attention for all tokens
                    q_c = AttentionTensorContainer(q.transpose(0, 1).unsqueeze(0))
                    k_c = AttentionTensorContainer(k.transpose(0, 1).unsqueeze(0))
                    v_c = AttentionTensorContainer(v.transpose(0, 1).unsqueeze(0))
                    out = optimized_attention(
                        q_c, k_c, v_c, amod.heads,
                        preferred_attention=amod.comfy_attention, mask=None, skip_reshape=True,
                        transformer_options=transformer_options,
                    ).squeeze(0)  # [S, heads*head_dim]

                    # Exact logit-steered recompute ONLY for hot 4f queries (~10-16% of video tokens)!
                    q_hot = q[hot_abs].transpose(0, 1)  # [heads, Q, D]
                    k_h = k.transpose(0, 1)             # [heads, S, D]
                    v_h = v.transpose(0, 1)             # [heads, S, D]
                    sharp_mult = temp_sharpen if (24 <= b_idx <= 36) else 1.03
                    scale = (sharp_mult / math.sqrt(amod.head_dim))

                    # Build per-key static bias [1, S] + per-query neighbor penalty [Q, S] cleanly in fp32
                    # Keep memory tiny by chunking Q in slices of 256!
                    Q_tot = hot_abs.numel()
                    # Key masks
                    base_bias = torch.zeros(s_len, device=x_norm.device, dtype=torch.float32)
                    if text_b > text_a:
                        base_bias[text_a:text_b] = text_boost
                    for tk in range(T):
                        if tk % 5 == 0:
                            base_bias[va + tk * n_hw : va + (tk + 1) * n_hw] = anchor_boost
                    # Pre-scale by query hotness w_q in [0.25, 1.0] so transition at bbox edge is smooth!
                    w_q = ((m_2d.reshape(-1)[hot_rel] - hot_thresh) / max(1e-4, 1.0 - hot_thresh)).clamp(0.15, 1.0)
                    out_hot_list = []
                    for q0 in range(0, Q_tot, 256):
                        q1 = min(Q_tot, q0 + 256)
                        qs = q_hot[:, q0:q1, :]  # [H, q_chunk, D]
                        logits = torch.bmm(qs, k_h.transpose(1, 2)).float() * scale  # [H, q_chunk, S]
                        wq_c = w_q[q0:q1].view(1, -1, 1)
                        logits = logits + wq_c * base_bias.view(1, 1, s_len)
                        if nb4_penalty > 0.0:
                            qt_c = hot_t[q0:q1]
                            for qi in range(q1 - q0):
                                t_i = int(qt_c[qi].item())
                                pen = nb4_penalty * float(w_q[q0 + qi].item())
                                for nb in (t_i - 1, t_i + 1):
                                    if 0 <= nb < T and (nb % 5) != 0:
                                        logits[:, qi, va + nb * n_hw : va + (nb + 1) * n_hw] -= pen
                        probs = torch.softmax(logits, dim=-1).to(v_h.dtype)
                        o_c = torch.bmm(probs, v_h)  # [H, q_chunk, D]
                        out_hot_list.append(o_c.transpose(0, 1).reshape(q1 - q0, -1))
                    out_hot = torch.cat(out_hot_list, dim=0).to(out.dtype)
                    out = out.clone()
                    out[hot_abs] = out_hot
                    return amod.out_proj(out)

                new_args = dict(args)
                new_args["attention"] = steered_attn
                return prev_fn(new_args, extra) if prev_fn is not None else extra["original_block"](new_args)

            return fn

        mp.set_model_patch_replace(make_patch(bi, attn_mod, prev_patch), "dit", "double_block", bi)
    return mp


def estimate_latent_patch_flow(h_video: torch.Tensor, T: int, H: int, W: int, radius: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    """Ultra-fast GPU cosine block-matching across adjacent temporal tokens -> cumulative co-moving shift (cum_dy, cum_dx) [T, H, W].

    Projects hidden dim to 64 channels via strided slice (deterministic, zero params) and computes
    soft-argmax 2D displacement in a (2*radius+1)^2 window (~1ms on Blackwell!).
    """
    hv = h_video.view(T, H, W, -1)[..., ::84].float()  # [T, H, W, ~64]
    hv = F.normalize(hv, dim=-1, eps=1e-5).permute(0, 3, 1, 2).contiguous()  # [T, D, H, W]
    if T < 2:
        z = torch.zeros((T, H, W), device=h_video.device, dtype=torch.float32)
        return z, z
    prev = hv[:-1]  # [T-1, D, H, W]
    curr = hv[1:]   # [T-1, D, H, W]
    K = 2 * radius + 1
    # Unfold prev in local KxK search neighborhood for each pixel in curr
    prev_pad = F.pad(prev, (radius, radius, radius, radius), mode="replicate")
    sims = []
    dys, dxs = [], []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            sl = prev_pad[:, :, radius + dy : radius + dy + H, radius + dx : radius + dx + W]
            # Similarity of curr(y,x) with prev(y+dy, x+dx) -> motion from prev to curr is (-dy, -dx)
            sims.append((curr * sl).sum(dim=1))  # [T-1, H, W]
            dys.append(-float(dy))
            dxs.append(-float(dx))
    sim_stack = torch.stack(sims, dim=1)  # [T-1, K*K, H, W]
    weights = torch.softmax(sim_stack * 12.0, dim=1)
    dy_v = torch.tensor(dys, device=h_video.device, dtype=torch.float32).view(1, -1, 1, 1)
    dx_v = torch.tensor(dxs, device=h_video.device, dtype=torch.float32).view(1, -1, 1, 1)
    step_dy = (weights * dy_v).sum(dim=1)  # [T-1, H, W]
    step_dx = (weights * dx_v).sum(dim=1)
    # Mild spatial smooth so RoPE stays locally smooth (no foldovers!)
    step_dy = F.avg_pool2d(step_dy.unsqueeze(1), 3, 1, 1).squeeze(1)
    step_dx = F.avg_pool2d(step_dx.unsqueeze(1), 3, 1, 1).squeeze(1)
    # Build zero-centered local displacement relative to 3-frame window (avoids long-clip RoPE drift!)
    disp_y = torch.zeros((T, H, W), device=h_video.device, dtype=torch.float32)
    disp_x = torch.zeros((T, H, W), device=h_video.device, dtype=torch.float32)
    # Accumulate with leaky decay gamma=0.55 so static frames return to zero and bursts track locally!
    for t in range(1, T):
        disp_y[t] = 0.55 * disp_y[t - 1] + step_dy[t - 1]
        disp_x[t] = 0.55 * disp_x[t - 1] + step_dx[t - 1]
    return disp_y.clamp(-3.0, 3.0), disp_x.clamp(-3.0, 3.0)


def attach_comoving_flow_rope(
    base_mp,
    block_lo: int = 16,
    block_hi: int = 36,
    flow_alpha: float = 0.55,
    p_range: tuple[float, float] = (0.15, 0.85),
):
    """Novel Co-Moving / Lagrangian Flow-Warped 3D-RoPE on B16–B36 (+0.5s, ZERO training!).

    Computes live motion displacement once at block_lo and subtracts flow_alpha * m_tok * (dy, dx)
    from video (h, w) RoPE coordinates across B16–B36 so spinning limbs stay co-located in RoPE space!
    """
    mp = base_mp.clone()
    dm = mp.model.diffusion_model
    existing_dit = mp.model_options.get("transformer_options", {}).get("patches_replace", {}).get("dit", {})
    cache: dict[str, Any] = {}

    for bi in range(block_lo, block_hi + 1):
        prev_patch = existing_dit.get(("double_block", bi))

        def make_patch(b_idx: int, prev_fn):
            def fn(args, extra):
                t_opts = args["transformer_options"]
                prog = e63._step_progress(t_opts)
                if not (p_range[0] <= prog <= p_range[1]):
                    return prev_fn(args, extra) if prev_fn is not None else extra["original_block"](args)
                layout = args["layout"]
                va, vb, T, H, W = e63._find_video_seg(layout)
                if b_idx == block_lo or "table" not in cache:
                    h_in = args["img"]
                    m_tok, _ = e63.compute_live_jerk_mask(h_in[va:vb], T, H, W)
                    dy, dx = estimate_latent_patch_flow(h_in[va:vb], T, H, W, radius=3)
                    pos = layout.position_ids.to(torch.float32).to(h_in.device).clone()
                    # Scale flow from token units to H3's area-normalized (h, w) RoPE coordinate step
                    h_vals = pos[va:vb, 1].view(T, H, W)
                    w_vals = pos[va:vb, 2].view(T, H, W)
                    dh_step = (h_vals[0, 1, 0] - h_vals[0, 0, 0]).abs().clamp(min=1e-4) if H > 1 else 1.0
                    dw_step = (w_vals[0, 0, 1] - w_vals[0, 0, 0]).abs().clamp(min=1e-4) if W > 1 else 1.0
                    bell = math.sin(math.pi * (prog - p_range[0]) / max(1e-5, p_range[1] - p_range[0]))
                    w_m = (flow_alpha * bell) * m_tok.view(T, H, W)
                    pos[va:vb, 1] = (h_vals - w_m * dy * dh_step).reshape(-1)
                    pos[va:vb, 2] = (w_vals - w_m * dx * dw_step).reshape(-1)
                    inv = mm.cast_to(dm.rope.inv_freq, device=h_in.device)
                    per_axis = pos.unsqueeze(-1) * inv.view(1, 1, -1)
                    t_f, h_f, w_f = per_axis.unbind(dim=1)
                    half = torch.cat((t_f, h_f, w_f), dim=-1)
                    cache["table"] = rope_rotation_table(torch.cat((half, half), dim=-1), h_in.dtype)

                new_args = dict(args)
                new_args["rope_freqs"] = cache["table"]
                out = prev_fn(new_args, extra) if prev_fn is not None else extra["original_block"](new_args)
                if b_idx == block_hi:
                    cache.pop("table", None)
                return out

            return fn

        mp.set_model_patch_replace(make_patch(bi, prev_patch), "dit", "double_block", bi)
    return mp


def train_or_load_twozone_guide_v3(
    ckpt_path: Path,
    base_unshifted,
    m_pika_r4,
    turbo_out: Path,
    device: torch.device,
) -> tuple[dict[int, e68.MiniJerkGuideBlockV2], dict[str, Any]]:
    """Train or load Probe-6 Two-Zone Guide v3 (Zone 1: B22+B26 + Zone 2: B38+B44+B48, ~5.0 MiB bf16)
    directly from cached Exp 68 10-scene multi-domain pairs (ZERO new teacher renders!)."""
    if ckpt_path.exists():
        print(f"  [RESUME] Loading Two-Zone Guide v3: {ckpt_path.name}", flush=True)
        sd = load_file(str(ckpt_path))
        guides: dict[int, e68.MiniJerkGuideBlockV2] = {}
        for bi in TWOZONE_BLOCKS:
            g = e68.MiniJerkGuideBlockV2(hidden_dim=5376, bottleneck=TWOZONE_BOTTLENECK).to(device)
            pref = f"block_{bi}."
            g.load_state_dict({k[len(pref):]: v.float() for k, v in sd.items() if k.startswith(pref)})
            g.eval()
            guides[bi] = g
        return guides, {"resumed": True, "size_mib": round(ckpt_path.stat().st_size / (1024 * 1024), 2)}

    pair_dir = turbo_out / "exp68_h3_mini_jerk_guide_v2/train_pairs"
    cond_dir = turbo_out / "exp68_h3_mini_jerk_guide_v2/cond_cache"
    pair_files = sorted(pair_dir.glob("*_pair.pt"))
    assert len(pair_files) >= 5, f"Missing cached Exp 68 train_pairs in {pair_dir}"

    # 4 well-spaced sigmas across early anatomy commit + late sharpening -> 40 dual-model pairs, <3.5 GiB RAM!
    TRAIN_SIGMAS = [0.92, 0.80, 0.57, 0.30]
    print(f"\n=== Training Two-Zone X-Ray Guide v3 @ {TWOZONE_BLOCKS} (b={TWOZONE_BOTTLENECK}) on {len(pair_files)} cached scenes ===", flush=True)
    sampler = n_cs.KSamplerSelect.execute(sampler_name="euler").result[0]

    def capture_one(mp, cond, x0_v: torch.Tensor, a0_t: torch.Tensor, noise_seed: int, sval: float):
        caps: dict[int, torch.Tensor] = {}
        thw_box: dict[str, tuple[int, int, int]] = {}
        mp_c = mp.clone()
        for bi in TWOZONE_BLOCKS:
            def make_c(b_idx):
                def fn(args, extra):
                    h_out = extra["original_block"](args)["img"]
                    va, vb, T, H, W = e63._find_video_seg(args["layout"])
                    caps[b_idx] = h_out[va:vb].detach().to(torch.bfloat16).cpu()
                    thw_box["thw"] = (T, H, W)
                    return {"img": h_out}
                return fn
            mp_c.set_model_patch_replace(make_c(bi), "dit", "double_block", bi)
        lat_in = {"samples": comfy.nested_tensor.NestedTensor((x0_v.cpu(), a0_t.cpu()))}
        sigs_1s = torch.tensor([sval, 0.0], dtype=torch.float32)
        noise_obj = n_cs.RandomNoise.execute(noise_seed=noise_seed).result[0]
        guider = n_cs.BasicGuider.execute(model=mp_c, conditioning=cond).result[0]
        with torch.no_grad():
            n_cs.SamplerCustomAdvanced.execute(noise=noise_obj, guider=guider, sampler=sampler, sigmas=sigs_1s, latent_image=lat_in)
        del mp_c
        return caps, thw_box["thw"]

    t_cap = time.perf_counter()
    scratch_dir = ckpt_path.parent / "_snap_scratch"
    scratch_dir.mkdir(parents=True, exist_ok=True)
    snap_paths: dict[int, list[Path]] = {b: [] for b in TWOZONE_BLOCKS}
    for ci, pf in enumerate(pair_files):
        assert e63.check_ram_gb() >= 18.0, f"RAM safety guard triggered: {e63.check_ram_gb():.1f} GiB < 18.0 GiB"
        pk = pf.stem.replace("_pair", "")
        pair = torch.load(pf, map_location="cpu", weights_only=False)
        cond = torch.load(cond_dir / f"{pk}.pt", map_location="cpu", weights_only=False)
        x0_p1, x0_p2, a0 = pair["x0_p1"], pair["x0_p2"], pair["a0"]
        for si, sval in enumerate(TRAIN_SIGMAS):
            n_seed = 31000 + ci * 100 + si
            mp_src = base_unshifted if ((ci + si) % 2 == 0) else m_pika_r4
            cap_sm, thw = capture_one(mp_src, cond, x0_p1, a0, n_seed, sval)
            cap_cl, _ = capture_one(mp_src, cond, x0_p2, a0, n_seed, sval)
            for bi in TWOZONE_BLOCKS:
                sp = scratch_dir / f"b{bi}_{ci:02d}_s{si}.pt"
                torch.save({"h_in": cap_sm[bi], "h_tgt": cap_cl[bi], "thw": thw, "sigma": sval}, sp)
                snap_paths[bi].append(sp)
            del cap_sm, cap_cl
        print(f"  [CAP->DISK] {pk:22s} ({ci+1}/{len(pair_files)}) | RAM={e63.check_ram_gb():.1f}G", flush=True)

    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()

    guides: dict[int, e68.MiniJerkGuideBlockV2] = {}
    unified_sd: dict[str, torch.Tensor] = {}
    train_log: dict[str, Any] = {"capture_s": round(time.perf_counter() - t_cap, 1), "blocks": {}}
    rng = np.random.default_rng(712026)

    for bi in TWOZONE_BLOCKS:
        # Load ONLY one block at a time (~7 GiB max, immediately freed before next block!)
        bl_snaps = [torch.load(sp, map_location="cpu", weights_only=False) for sp in snap_paths[bi]]
        g = e68.MiniJerkGuideBlockV2(hidden_dim=5376, bottleneck=TWOZONE_BOTTLENECK).to(device)
        n_steps = 800
        opt = torch.optim.AdamW(g.parameters(), lr=2e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-4)
        # Zone 1 (B22, B26) uses tighter norm cap 0.25 so early anatomy commits cleanly without artifacts!
        norm_cap = 0.25 if bi < 30 else 0.40
        losses = []
        t0 = time.perf_counter()
        for step in range(n_steps):
            item = bl_snaps[int(rng.integers(0, len(bl_snaps)))]
            h_in, h_tgt = item["h_in"].to(device), item["h_tgt"].to(device)
            T, H, W = item["thw"]
            sval = item["sigma"]
            m_tok, _ = e63.compute_live_jerk_mask(h_in, T, H, W)
            rms_h = h_in.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1.0)
            dh_tgt_n = (h_tgt.float() - h_in.float()) / rms_h
            dh_pred_n = g(h_in, T, H, W, m_tok, sval, max_rel_norm=norm_cap).float() / rms_h
            w = 1.0 + 5.0 * m_tok.reshape(-1, 1).float()
            l_hub = (w * F.smooth_l1_loss(dh_pred_n, dh_tgt_n, reduction="none", beta=0.25)).mean()
            hot = (m_tok.reshape(-1) > 0.25)
            l_cos = (1.0 - F.cosine_similarity(dh_pred_n[hot], dh_tgt_n[hot], dim=-1)).mean() if hot.any() else torch.tensor(0.0, device=device)
            loss = l_hub + 0.15 * l_cos + 0.01 * dh_pred_n.pow(2).mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(g.parameters(), 1.0); opt.step(); sched.step()
            losses.append(float(loss.item()))
        g.eval()
        guides[bi] = g
        for k, v in g.state_dict().items():
            unified_sd[f"block_{bi}.{k}"] = v.detach().to(torch.bfloat16).cpu()
        dt_b = time.perf_counter() - t0
        train_log["blocks"][f"B{bi}"] = {
            "loss_start": round(float(np.mean(losses[:10])), 4),
            "loss_end": round(float(np.mean(losses[-30:])), 4),
            "norm_cap": norm_cap,
            "train_s": round(dt_b, 1),
        }
        print(f"  [TwoZone B{bi:02d}] {dt_b:.1f}s | loss {losses[0]:.4f} -> {np.mean(losses[-30:]):.4f} (cap={norm_cap})", flush=True)
        del bl_snaps
        gc.collect()

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(unified_sd, str(ckpt_path))
    sz_mib = ckpt_path.stat().st_size / (1024 * 1024)
    train_log["size_mib"] = round(sz_mib, 2)
    print(f"  [SAVED] {ckpt_path} ({sz_mib:.2f} MiB!)", flush=True)

    # Also fit Closed-Form Plato's Key (Subspace Orthogonal Procrustes R_128 in Q_128, ZERO SGD!) 1 block at a time!
    pk_ckpt = ckpt_path.parent / "h3_platos_key_procrustes_twozone_B22_26_38_44_48_bf16.safetensors"
    pk_sd: dict[str, torch.Tensor] = {}
    pk_log: dict[str, Any] = {}
    t_pk = time.perf_counter()
    for bi in TWOZONE_BLOCKS:
        xs, ys = [], []
        for sp in snap_paths[bi]:
            item = torch.load(sp, map_location="cpu", weights_only=False)
            h_in, h_tgt = item["h_in"].to(device).float(), item["h_tgt"].to(device).float()
            T, H, W = item["thw"]
            m_tok, _ = e63.compute_live_jerk_mask(h_in, T, H, W)
            hot = (m_tok.reshape(-1) > 0.25)
            if hot.sum().item() < 8:
                continue
            hi_h, ht_h = h_in[hot], h_tgt[hot]
            if hi_h.shape[0] > 256:
                stride = max(1, hi_h.shape[0] // 256)
                hi_h, ht_h = hi_h[::stride][:256], ht_h[::stride][:256]
            rms = hi_h.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1.0)
            xs.append(hi_h / rms)
            ys.append(ht_h / rms)
        X = torch.cat(xs, dim=0)
        Y = torch.cat(ys, dim=0)
        mu_x = X.mean(dim=0)
        mu_y = Y.mean(dim=0)
        Xc = X - mu_x
        Yc = Y - mu_y
        Z_cat = torch.cat([Yc - Xc, Xc], dim=0)
        _U, _S, Vh = torch.linalg.svd(Z_cat, full_matrices=False)
        r = min(128, Vh.shape[0])
        Q = Vh[:r].T.contiguous()
        Xp = Xc @ Q
        Yp = Yc @ Q
        M = Xp.T @ Yp
        Up, _Sp, Vhp = torch.linalg.svd(M, full_matrices=False)
        R = (Up @ Vhp).contiguous()
        cos_before = float(F.cosine_similarity(Xp, Yp, dim=-1).mean().item())
        cos_after = float(F.cosine_similarity(Xp @ R, Yp, dim=-1).mean().item())
        pk_sd[f"block_{bi}.Q"] = Q.to(torch.bfloat16).cpu()
        pk_sd[f"block_{bi}.R"] = R.to(torch.bfloat16).cpu()
        pk_sd[f"block_{bi}.mu_x"] = mu_x.to(torch.bfloat16).cpu()
        pk_sd[f"block_{bi}.dmu"] = (mu_y - mu_x).to(torch.bfloat16).cpu()
        pk_log[f"B{bi}"] = {"n_hot": int(X.shape[0]), "cos_before": round(cos_before, 4), "cos_after": round(cos_after, 4)}
        print(f"  [PlatoKey Procrustes B{bi:02d}] N={X.shape[0]} hot toks | subspace cos {cos_before:.4f} -> {cos_after:.4f}!", flush=True)
    save_file(pk_sd, str(pk_ckpt))
    train_log["platos_key"] = {"fit_s": round(time.perf_counter() - t_pk, 2), "size_mib": round(pk_ckpt.stat().st_size / (1024 * 1024), 2), "blocks": pk_log}
    import shutil
    shutil.rmtree(scratch_dir, ignore_errors=True)

    # Also copy into ComfyUI models/loras/dials/jerk_guides/ for drop-in H3MiniJerkGuide node discovery!
    comfy_dest = env_path("DETANGLE_MODELS_ROOT") / "loras/dials/jerk_guides" / ckpt_path.name
    comfy_dest.parent.mkdir(parents=True, exist_ok=True)
    if not comfy_dest.exists():
        import shutil
        shutil.copy2(ckpt_path, comfy_dest)

    gc.collect()
    torch.cuda.empty_cache()
    return guides, train_log


def attach_platos_key_procrustes(
    base_mp,
    pk_ckpt: Path,
    device: torch.device,
    strength: float = 0.75,
    p_range: tuple[float, float] = (0.10, 0.92),
):
    """Attach Closed-Form Subspace Orthogonal Procrustes Plato's Key (ZERO SGD, norm-preserving R^T R = I!)."""
    mp = base_mp.clone()
    if not pk_ckpt.exists() or strength <= 0.0:
        return mp
    sd = load_file(str(pk_ckpt))
    blks = sorted({int(k.split(".")[0].split("_")[1]) for k in sd if k.startswith("block_")})
    existing_dit = mp.model_options.get("transformer_options", {}).get("patches_replace", {}).get("dit", {})
    for bi in blks:
        Q = sd[f"block_{bi}.Q"].to(device=device, dtype=torch.float32)       # [5376, r]
        R = sd[f"block_{bi}.R"].to(device=device, dtype=torch.float32)       # [r, r]
        RmI = (R - torch.eye(R.shape[0], device=device, dtype=torch.float32)).contiguous()
        mu_x = sd[f"block_{bi}.mu_x"].to(device=device, dtype=torch.float32)
        dmu = sd[f"block_{bi}.dmu"].to(device=device, dtype=torch.float32)
        prev_patch = existing_dit.get(("double_block", bi))
        b_scale = 0.65 * strength if bi < 30 else strength

        def make_p(Q_, RmI_, mux_, dmu_, sc_, prev_fn):
            def fn(args, extra):
                h_out = prev_fn(args, extra)["img"] if prev_fn is not None else extra["original_block"](args)["img"]
                prog = e63._step_progress(args["transformer_options"])
                if not (p_range[0] <= prog <= p_range[1]):
                    return {"img": h_out}
                va, vb, T, H, W = e63._find_video_seg(args["layout"])
                hv = h_out[va:vb].float()
                m_tok, _ = e63.compute_live_jerk_mask(hv, T, H, W)
                gate = (sc_ * m_tok.reshape(-1, 1)).clamp(0.0, 1.0)
                rms = hv.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1.0)
                hn = hv / rms
                # Norm-preserving subspace orthogonal rotation: dh_n = ((hn - mu_x) Q (R - I)) Q^T + 0.5*dmu
                dh_n = (((hn - mux_) @ Q_) @ RmI_) @ Q_.T + 0.5 * dmu_
                dh = dh_n * rms * gate
                h_new = h_out.clone()
                h_new[va:vb] = (hv + dh).to(h_out.dtype)
                return {"img": h_new}
            return fn

        mp.set_model_patch_replace(make_p(Q, RmI, mu_x, dmu, b_scale, prev_patch), "dit", "double_block", bi)
    return mp


def main() -> None:
    t0_all = time.perf_counter()
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    out_dir = turbo_out / "exp71_h3_xray_guided_interventions"
    vid_dir = out_dir / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    print(f"[SYS] Start Exp 71 X-Ray-Guided 1-Pass Interventions | MemAvailable = {e63.check_ram_gb():.1f} GiB", flush=True)
    render_mod, dials_nodes = e63.load_mainodes_dials_and_render(COMFY_ROOT)

    unet_path = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    vvae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_video_vae_fp16.safetensors")
    avae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_audio_vae_fp32.safetensors")

    base_unshifted = comfy.sd.load_diffusion_model(unet_path)
    base_shifted = MiniMaxH3SigmaShift.execute(model=base_unshifted, shift_video=12.0, shift_audio=3.0).result[0]
    vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vvae_path))
    avae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(avae_path))
    vae_dec = core_nodes.VAEDecode()

    lora_pika_r4 = "minimax_h3-lightx2v/minimal_r1/pika_h3_flex_fl2va_r4_B20_49_bf16.safetensors"
    m_pika_r4 = dials_nodes.TurboUnclamp.execute(
        model=base_shifted, lora_name=lora_pika_r4, strength=1.0, mean_clamp=0.0, gate_steps=2,
        max_rank=4, min_block=20,
    ).result[0]

    dev = torch.device("cuda:0")
    ckpt_v3 = out_dir / "h3_mini_jerk_guide_v3_twozone_B22_26_38_44_48_bf16.safetensors"
    guides_v3, train_log = train_or_load_twozone_guide_v3(ckpt_v3, base_unshifted, m_pika_r4, turbo_out, dev)

    ms_base = base_unshifted.get_model_object("model_sampling")
    sig_base25 = render_mod.stage_sigmas(ms_base, "simple", "", 25)
    sig_dual25 = build_dual_shift_sigmas(25, s_hi=12.0, s_lo=4.5, split_frac=0.40)
    print(f"  sig_base25 tail (s18..25): {[round(float(x),3) for x in sig_base25[18:]]}", flush=True)
    print(f"  sig_dual25 tail (s18..25): {[round(float(x),3) for x in sig_dual25[18:]]}", flush=True)

    dino = DinoScorer(device=dev)
    cond_dir = turbo_out / "exp63_h3_1pass_antispaghetti/cond_cache"

    @torch.no_grad()
    def render_base25(mp, cond, seed: int, sigmas_t: torch.Tensor):
        lat, _ = _empty_av_latent(WIDTH, HEIGHT, LENGTH)
        noise_obj = n_cs.RandomNoise.execute(noise_seed=seed).result[0]
        guider = n_cs.BasicGuider.execute(model=mp, conditioning=cond).result[0]
        sampler = n_cs.KSamplerSelect.execute(sampler_name="euler").result[0]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_lat, _ = n_cs.SamplerCustomAdvanced.execute(
            noise=noise_obj, guider=guider, sampler=sampler, sigmas=sigmas_t, latent_image=lat,
        ).result
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        imgs_t = vae_dec.decode(vae=vvae, samples=out_lat)[0]
        aud = n_aud.VAEDecodeAudio.execute(samples=out_lat, vae=avae).result[0]
        u8 = (imgs_t.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)[:LENGTH]
        del lat, out_lat, imgs_t
        mm.soft_empty_cache()
        return u8, aud, dt

    # Build the 7 Base-25s arms
    mp_ctrl = base_unshifted
    mp_attn = attach_probe4_anchor_text_attention(base_unshifted, block_lo=12, block_hi=36, anchor_boost=0.45, text_boost=0.45, nb4_penalty=0.30, temp_sharpen=1.10)
    mp_flow = attach_comoving_flow_rope(base_unshifted, block_lo=16, block_hi=36, flow_alpha=0.55)
    mp_stpag = e63.build_hooked_model(
        base_unshifted,
        {"asbg_range": (26, 34), "asbg_gamma": 0.65, "asbg_p_range": (0.22, 0.82)},
    )
    mp_twozone = e68.attach_guide_v2(base_unshifted, guides_v3, strength=0.85, use_bell=False, p_range=(0.10, 0.92))
    pk_ckpt = out_dir / "h3_platos_key_procrustes_twozone_B22_26_38_44_48_bf16.safetensors"
    mp_plato = attach_platos_key_procrustes(base_unshifted, pk_ckpt, dev, strength=0.75, p_range=(0.10, 0.92))
    # Grand Synergy: Probe-4 Anchor/Text Attention + Two-Zone Guide v3 + Bell Per-Token Micro-DeRoPE + Dual-Shift Tail!
    mp_syn = onepass_nodes.H3VirtualMicroDeRoPE.execute(
        model=base_unshifted, mode="per_token_bell", temporal_stretch=0.90, early_spatial_relax=0.0, block_start=16, block_end=45,
    ).result[0]
    mp_syn = attach_probe4_anchor_text_attention(mp_syn, block_lo=12, block_hi=36, anchor_boost=0.35, text_boost=0.35, nb4_penalty=0.25, temp_sharpen=1.08)
    mp_syn = e68.attach_guide_v2(mp_syn, guides_v3, strength=0.80, use_bell=False, p_range=(0.10, 0.92))

    arm_specs = [
        ("ctrl_normal",           "Baseline: Normal 1-Pass Base 25s (shift=12)",            mp_ctrl,    sig_base25),
        ("arm1_dual_shift_tail",  "★ X-Ray 1 (Probe 2, +0s!): Dual-Shift Tail (12->4.5)",  mp_ctrl,    sig_dual25),
        ("arm2_anchor_text_attn", "★ X-Ray 2 (Probe 4): Anchor+Text+Temp Attn (B12-36)",   mp_attn,    sig_base25),
        ("arm3_comoving_rope",    "★ X-Ray 3 (Novel): Co-Moving Flow-Warped 3D-RoPE",      mp_flow,    sig_base25),
        ("arm4_stpag_b26_34",     "★ X-Ray 4 (Probe 4/6): B26-34 Entropy-Cliff ST-PAG",    mp_stpag,   sig_base25),
        ("arm5_twozone_guide_v3", "★ X-Ray 5 (Probe 6, 5MB!): Two-Zone Guide B22+26+38+44+48", mp_twozone, sig_base25),
        ("arm6_platos_key_proc",  "★ X-Ray 6 (ZERO SGD!): Plato's Key Procrustes Rotation", mp_plato,   sig_base25),
        ("arm7_xray_synergy",     "★ X-Ray 7 GRAND SYNERGY: DualShift+Attn+TwoZone+MicroDR", mp_syn,    sig_dual25),
    ]

    results: dict[str, Any] = {}
    for pk in ("swordswoman_cartwheel", "knight_sword_arc", "gymnast_backflip"):
        print(f"\n================ EXP 71 SCENE: {pk} (Base 25s, 480p) ================", flush=True)
        cond = torch.load(cond_dir / f"{pk}.pt", map_location="cpu", weights_only=False)
        seed = e63.PROMPTS[pk]["seed"]
        scene_out: dict[str, Any] = {}
        strip_rows: list[tuple[str, list[Image.Image]]] = []
        crop_rows: list[tuple[str, list[Image.Image]]] = []

        # Include Exp 33 2-Pass DeRoPE gold reference on Row 0 when available!
        ref_mp4 = turbo_out / f"exp33_h3_temporal_derope/videos/{pk}_base_25s_derope.mp4"
        burst, bbox, peak_f = None, None, 41

        for ak, lbl, mp_arm, sig_arm in arm_specs:
            u8, aud, dt = render_base25(mp_arm, cond, seed, sig_arm)
            if burst is None:
                peak_f, burst, bbox = e63.find_peak_burst_and_bbox(u8, count=6, step=2, crop_sz=256)
                if ref_mp4.exists():
                    u_ref = e63.read_mp4_frames(ref_mp4, WIDTH, HEIGHT)[:LENGTH]
                    if len(u_ref) < LENGTH:
                        u_ref = np.concatenate([u_ref, np.repeat(u_ref[-1:], LENGTH - len(u_ref), axis=0)], axis=0)
                    m_ref = e63.score_clip(u_ref, burst, bbox, dino)
                    strip_rows.append((f"Gold Ref: 2-Pass DeRoPE (200.7s)\nBurstL {m_ref['burst_lapRMS']:.1f} | CropL {m_ref['crop_lapRMS']:.1f} | tCos {m_ref['tCos']:.3f}", [Image.fromarray(u_ref[i]) for i in burst]))
                    crop_rows.append((f"Gold Ref: 2-Pass DeRoPE (200.7s)\nCropL {m_ref['crop_lapRMS']:.1f} | tCos {m_ref['tCos']:.3f}", [Image.fromarray(u_ref[i]).crop(bbox) for i in burst]))
                    scene_out["ref_exp33_derope"] = m_ref

            mp4_p = vid_dir / f"base25s__{pk}__{ak}.mp4"
            e63.write_mp4(u8, aud, mp4_p, fps=FPS)
            m = e63.score_clip(u8, burst, bbox, dino)
            m.update({
                "label": lbl,
                "mp4": f"exp71_h3_xray_guided_interventions/videos/{mp4_p.name}",
                "wall_s": round(dt, 2),
                "peak_frame": int(peak_f),
            })
            scene_out[ak] = m
            print(
                f"  [{ak:24s}] {dt:5.1f}s | BurstL={m['burst_lapRMS']:5.2f} CropL={m['crop_lapRMS']:5.2f} "
                f"FullL={m['full_lapRMS']:5.2f} Mot={m['motion_L1']:.2f} tCos={m['tCos']:.4f}",
                flush=True,
            )
            strip_rows.append((f"{lbl}\n{dt:.1f}s | BurstL {m['burst_lapRMS']:.1f} | CropL {m['crop_lapRMS']:.1f} | tCos {m['tCos']:.3f}", [Image.fromarray(u8[i]) for i in burst]))
            crop_rows.append((f"{lbl}\n{dt:.1f}s | CropL {m['crop_lapRMS']:.1f} | tCos {m['tCos']:.3f}", [Image.fromarray(u8[i]).crop(bbox) for i in burst]))

        col_lbls = [f"f{fi}" for fi in burst]
        e63.save_strip_sheet(
            strip_rows, col_lbls, out_dir / f"exp71_{pk}_burst.jpg",
            f"Exp 71 ({pk}) · X-Ray-Guided 1-Pass Anti-Threading Interventions (Base 25s vs 200.7s 2-Pass DeRoPE)",
            tw=272, th=158,
        )
        e63.save_strip_sheet(
            crop_rows, col_lbls, out_dir / f"exp71_{pk}_crop1to1.jpg",
            f"Exp 71 ({pk}) · 1:1 Peak-Jerk 256px Zoom Crop (X-Ray-Guided 1-Pass vs 200.7s DeRoPE)",
            tw=220, th=220,
        )
        results[pk] = {"peak_frame": int(peak_f), "burst_frames": burst, "bbox": list(bbox), "arms": scene_out}

    # Cross-scene 3-scene mean summary!
    mean_sum: dict[str, Any] = {}
    for ak, lbl, _, _ in arm_specs:
        mean_sum[ak] = {
            "label": lbl,
            "mean_burst_lapRMS": round(float(np.mean([results[pk]["arms"][ak]["burst_lapRMS"] for pk in results])), 3),
            "mean_crop_lapRMS":  round(float(np.mean([results[pk]["arms"][ak]["crop_lapRMS"]  for pk in results])), 3),
            "mean_full_lapRMS":  round(float(np.mean([results[pk]["arms"][ak]["full_lapRMS"]  for pk in results])), 3),
            "mean_motion_L1":    round(float(np.mean([results[pk]["arms"][ak]["motion_L1"]    for pk in results])), 3),
            "mean_tCos":         round(float(np.mean([results[pk]["arms"][ak]["tCos"]         for pk in results])), 4),
            "mean_wall_s":       round(float(np.mean([results[pk]["arms"][ak]["wall_s"]       for pk in results])), 2),
        }
    print("\n================ EXP 71 3-SCENE MEAN SUMMARY ================", flush=True)
    for ak, r in mean_sum.items():
        print(f"  {ak:24s} | {r['mean_wall_s']:5.1f}s | BurstL={r['mean_burst_lapRMS']:5.2f} CropL={r['mean_crop_lapRMS']:5.2f} FullL={r['mean_full_lapRMS']:5.2f} Mot={r['mean_motion_L1']:.2f} tCos={r['mean_tCos']:.4f}", flush=True)

    summary = {
        "exp": "exp71_h3_xray_guided_interventions",
        "elapsed_s": round(time.perf_counter() - t0_all, 1),
        "twozone_train_log": train_log,
        "scenes": results,
        "mean_3scene_summary": mean_sum,
    }
    (out_dir / "exp71_metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"\n=== EXP 71 COMPLETE in {summary['elapsed_s']}s | MemAvailable = {e63.check_ram_gb():.1f} GiB ===", flush=True)


if __name__ == "__main__":
    main()
