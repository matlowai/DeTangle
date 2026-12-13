#!/usr/bin/env python3
"""Exp 73 — Fast Swordswoman-Only Iteration Lab: Focused Moving-Feature Attention TTC,
Anti-Entropy Self-Guidance, and 1f-Singleton-Only Pinning (ZERO 4f Smear Leak!).

Directly guided by Dylan's 2026-12-13 operator direction:
  - Iterate FAST on `swordswoman_cartwheel` ONLY (the hardest extreme-jerk spinning benchmark;
    only generalize to Knight/Gymnast/HD after an arm visibly crushes Swordswoman at 1:1!).
  - Test deep Test-Time Compute (focused moving-feature attention, anti-entropy self-guidance,
    looping) AND 1x-compression `1f`-singleton-only pinning that refuses to over-inform smeared
    4f intermediates!

Arms (~8-9 min TOTAL on GPU 1 via slot_broker.py wrap --ram-gb 14 --gpu 1):
  0. ctrl_normal                   : Normal 1-Pass Base 25s (shift=12, ~37s)
  1. arm1_focused_attn_loop_heun   : 1-Stage TTC (~62s, 0 MB): Focused Moving-Feature Attention
                                     (4f->1f anchor boost, 4f->text boost, 4f->4f neighbor bleed
                                     suppression, sharp query temp tau=0.80 on hot moving 4f tokens)
                                     + Zone-1 B20-27 K=2 Loop + Dual-Shift (12->4.5) + Tail Heun!
  2. arm2_antientropy_guidance_ttc : 1-Stage TTC (~72s, 0 MB): Moving-Token Anti-Entropy Self-Guidance!
                                     Explicitly runs 2x NFE on sigma in [0.92, 0.22] comparing
                                     v_sharp (focused 4f->1f/text attn) vs v_diffuse (flattened
                                     high-entropy 4f attn in B20-36): v = v_sharp + w*(v_sharp - v_diffuse),
                                     geometrically pushing the ODE AWAY from Probe-4's +1.0 nat smear basin!
  3. arm3_1f_only_highsig_reroll   : 1-Stage TTC (~75s, 0 MB): 1f-Anchor-ONLY Pinned High-Sigma (0.96)
                                     Re-Roll! Locks ONLY crisp 1x-compression 1f singleton tokens
                                     (k%5==0: f0,17,34,51,68) + static BG (noise_mask=0), throws away
                                     smeared 4f intermediates (re-noises hot 4f to sigma=0.96!), and
                                     re-solves 4f motion cleanly with Dual-Shift + Tail Heun!
  4. arm4_surg17f_1f_only_zero_smear: Stage-2 Surgical 17f 4x Burst (~75s, 0 MB, 2.7x faster than DeRoPE):
                                     Takes ONLY crisp 1x-compression endpoints f34 & f51 (noise_mask=0
                                     on endpoints ONLY; inject=0.96 FULL clean re-gen of intermediates —
                                     ZERO 4f smear pixels leaked!) + H3DyRoPE physical clock + gentle
                                     early (sigma>0.82) low-pass motion-envelope hint from Pass-1!
  5. arm5_surg17f_dyrope_dualshift : Stage-2 Surgical 17f 4x Burst A/B control (~70s, 0 MB):
                                     Same H3DyRoPE physical clock on Dual-Shift Pass-1 with inject=0.72
                                     (direct A/B vs arm4 proving whether 1f-only zero-smear pinning beats
                                     smeared-intermediate initialization!).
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

COMFY_ROOT = env_path("DETANGLE_COMFYUI")
if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))

import comfy.model_management as mm  # noqa: E402
import comfy.nested_tensor  # noqa: E402
import comfy.samplers  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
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


# ==============================================================================
#  ARM 1 & 2 CORE: FOCUSED MOVING-FEATURE ATTENTION & ANTI-ENTROPY TEMP CONTROL
# ==============================================================================

def _make_moving_attention_patch(
    block_lo: int,
    block_hi: int,
    mode: str = "sharp",   # "sharp" (focused 4f->1f/text + low temp) or "diffuse" (high-entropy smear counterfactual)
    anchor_bias: float = 1.25,
    text_bias: float = 0.90,
    neighbor4f_pen: float = -1.00,
    hot_temp: float = 0.80,
    diffuse_temp: float = 1.45,
    p_range: tuple[float, float] = (0.08, 0.90),
    loop_blocks: dict[int, int] | None = None,
    loop_alpha: float = 0.45,
    hot_thresh: float = 0.25,
    mode_box: dict[str, str] | None = None,
):
    """Build a ModelPatcher applier using native MiniMax-H3 `args['attention'] = steered_attn`!

    - `mode="sharp"`: On hot moving 4f tokens, scales QK by `1/hot_temp` (sharpening attention off
      Probe 4's diffuse +1.0 nat soup!), boosts crisp 1f singleton anchors (+anchor_bias) and text
      tokens (+text_bias), and suppresses blurry adjacent 4f neighbor bleed (neighbor4f_pen).
    - `mode="diffuse"`: Counterfactual high-entropy smear pass — flattens hot 4f temperature by
      `1/diffuse_temp` and suppresses 1f anchors & text so Self-Guidance `v_sharp + w*(v_sharp - v_diffuse)`
      geometrically cancels wispy superposition trajectories!
    """
    loop_blocks = loop_blocks or {}

    def apply(base_mp):
        mp = base_mp.clone()
        dm = mp.model.diffusion_model
        all_blks = sorted(set(range(block_lo, block_hi + 1)) | set(loop_blocks.keys()))
        if not all_blks:
            return mp

        state: dict[str, Any] = {}
        first_blk = all_blks[0]

        for bi in all_blks:
            amod = dm.blocks[bi].attn
            in_attn = (block_lo <= bi <= block_hi)
            k_loops = int(loop_blocks.get(bi, 1))

            def make_patch(b_idx: int, attn_mod, do_attn: bool, n_loops: int):
                def _build_steered_attn(h_cur: torch.Tensor, layout):
                    va, vb, T, H, W = e63._find_video_seg(layout)
                    n_hw = H * W
                    mkey = b_idx // 8
                    if state.get("mkey") != mkey:
                        m_tok, _ = e63.compute_live_jerk_mask(h_cur[va:vb], T, H, W)
                        state["m_2d"] = m_tok.view(T, n_hw)
                        state["mkey"] = mkey
                    m_2d = state["m_2d"]

                    is_4f = torch.tensor([(t % 5) != 0 for t in range(T)], device=h_cur.device, dtype=torch.bool).view(T, 1)
                    hot_mask = (m_2d > hot_thresh) & is_4f
                    hot_rel = torch.nonzero(hot_mask.reshape(-1), as_tuple=False).squeeze(-1)
                    if hot_rel.numel() < 4:
                        return None
                    max_q = max(64, int(0.18 * T * n_hw))
                    if hot_rel.numel() > max_q:
                        vals = m_2d.reshape(-1)[hot_rel]
                        hot_rel = hot_rel[vals.topk(max_q).indices]
                    hot_abs = va + hot_rel
                    hot_t = hot_rel // n_hw

                    text_a, text_b = 0, 0
                    for a, b, kind in layout.segments:
                        if kind == "text":
                            text_a, text_b = a, b
                            break

                    def steered_attn(x_norm, rope_freqs=None, transformer_options={}):
                        s_len = x_norm.shape[0]
                        q, k, v = attn_mod.qkv_proj(x_norm).split(attn_mod.heads * attn_mod.head_dim, dim=-1)
                        v = v.view(s_len, attn_mod.heads, attn_mod.head_dim)
                        if rope_freqs is not None:
                            q = q.view(1, s_len, attn_mod.heads, attn_mod.head_dim)
                            k = k.view(1, s_len, attn_mod.heads, attn_mod.head_dim)
                            qw = mm.cast_to(attn_mod.q_norm.weight, device=x_norm.device)
                            kw = mm.cast_to(attn_mod.k_norm.weight, device=x_norm.device)
                            rot = rope_freqs.shape[-3] * 2
                            comfy.quant_ops.ck.rms_rope_split_half_(
                                q, k, rope_freqs, qw, kw, epsilon=attn_mod.q_norm.eps, rot_dim=rot
                            )
                            q, k = q[0], k[0]
                        else:
                            q = attn_mod.q_norm(q.view(s_len, attn_mod.heads, attn_mod.head_dim))
                            k = attn_mod.k_norm(k.view(s_len, attn_mod.heads, attn_mod.head_dim))

                        q_c = AttentionTensorContainer(q.transpose(0, 1).unsqueeze(0))
                        k_c = AttentionTensorContainer(k.transpose(0, 1).unsqueeze(0))
                        v_c = AttentionTensorContainer(v.transpose(0, 1).unsqueeze(0))
                        out = optimized_attention(
                            q_c, k_c, v_c, attn_mod.heads,
                            preferred_attention=attn_mod.comfy_attention, mask=None, skip_reshape=True,
                            transformer_options=transformer_options,
                        ).squeeze(0)

                        q_hot = q[hot_abs].transpose(0, 1)  # [H, Q, D]
                        k_h = k.transpose(0, 1)             # [H, S, D]
                        v_h = v.transpose(0, 1)             # [H, S, D]
                        cur_mode = mode_box["mode"] if mode_box is not None else mode
                        temp_mult = (1.0 / max(0.35, float(hot_temp))) if cur_mode == "sharp" else (1.0 / max(0.50, float(diffuse_temp)))
                        scale = temp_mult / math.sqrt(attn_mod.head_dim)

                        base_bias = torch.zeros(s_len, device=x_norm.device, dtype=torch.float32)
                        if cur_mode == "sharp":
                            if text_b > text_a:
                                base_bias[text_a:text_b] = text_bias
                            for tk in range(T):
                                if tk % 5 == 0:
                                    base_bias[va + tk * n_hw : va + (tk + 1) * n_hw] = anchor_bias
                        else:
                            if text_b > text_a:
                                base_bias[text_a:text_b] = -0.80
                            for tk in range(T):
                                if tk % 5 == 0:
                                    base_bias[va + tk * n_hw : va + (tk + 1) * n_hw] = -1.25
                                else:
                                    base_bias[va + tk * n_hw : va + (tk + 1) * n_hw] = +0.45

                        w_q = ((m_2d.reshape(-1)[hot_rel] - hot_thresh) / max(1e-4, 1.0 - hot_thresh)).clamp(0.20, 1.0)
                        Q_tot = hot_abs.numel()
                        out_hot_list = []
                        for q0 in range(0, Q_tot, 256):
                            q1 = min(Q_tot, q0 + 256)
                            qs = q_hot[:, q0:q1, :]
                            logits = torch.bmm(qs, k_h.transpose(1, 2)).float() * scale
                            wq_c = w_q[q0:q1].view(1, -1, 1)
                            logits = logits + wq_c * base_bias.view(1, 1, s_len)
                            if cur_mode == "sharp" and neighbor4f_pen < 0.0:
                                qt_c = hot_t[q0:q1]
                                for qi in range(q1 - q0):
                                    t_i = int(qt_c[qi].item())
                                    pen = (-neighbor4f_pen) * float(w_q[q0 + qi].item())
                                    for nb in (t_i - 1, t_i + 1):
                                        if 0 <= nb < T and (nb % 5) != 0:
                                            logits[:, qi, va + nb * n_hw : va + (nb + 1) * n_hw] -= pen
                            probs = torch.softmax(logits, dim=-1).to(v_h.dtype)
                            o_c = torch.bmm(probs, v_h)
                            out_hot_list.append(o_c.transpose(0, 1).reshape(q1 - q0, -1))
                        out_hot = torch.cat(out_hot_list, dim=0).to(out.dtype)
                        out = out.clone()
                        out[hot_abs] = out_hot
                        return attn_mod.out_proj(out)

                    return steered_attn

                def patch_fn(args, extra):
                    t_opts = args["transformer_options"]
                    prog = e63._step_progress(t_opts)
                    if b_idx == first_blk:
                        state.clear()
                    active_p = (p_range[0] <= prog <= p_range[1])

                    def run_once(h_in: torch.Tensor) -> torch.Tensor:
                        a_call = {**args, "img": h_in}
                        if do_attn and active_p:
                            sa = _build_steered_attn(h_in, args["layout"])
                            if sa is not None:
                                a_call["attention"] = sa
                        return extra["original_block"](a_call)["img"]

                    h_cur = run_once(args["img"])
                    if n_loops > 1 and active_p:
                        va, vb, T, H, W = e63._find_video_seg(args["layout"])
                        m_tok, _ = e63.compute_live_jerk_mask(h_cur[va:vb], T, H, W)
                        m_gate = (loop_alpha * m_tok.reshape(-1, 1)).to(h_cur.dtype)
                        for _ in range(n_loops - 1):
                            h_next = run_once(h_cur)
                            h_blend = h_cur.clone()
                            h_blend[va:vb] = (1.0 - m_gate) * h_cur[va:vb] + m_gate * h_next[va:vb]
                            h_cur = h_blend
                    return {"img": h_cur}

                return patch_fn

            mp.set_model_patch_replace(make_patch(bi, amod, in_attn, k_loops), "dit", "double_block", bi)
        return mp

    return apply


# ==============================================================================
#  ARM 6: CAUSAL-EARLY -> BIDIRECTIONAL-LATE ANTI-180°-INSTAFLIP HOOK (0 MB!)
# ==============================================================================

def attach_causal_early_anti_instaflip(
    base_mp,
    block_lo: int = 8,
    block_hi: int = 28,
    p_end: float = 0.48,
    past_boost: float = 0.65,
    future_suppress: float = 1.15,
    hot_thresh: float = 0.18,
):
    """Zero-weight Anti-180°-InstaFlip (Spin Chirality Domain-Wall) Hook!

    Hypothesis (Dylan 2026-12-13):
      In bidirectional video DiTs, early steps (sigma > 0.72, blocks B8-B28) independently commit
      facing/spin orientation at early vs late frames. When a fast-spinning silhouette reaches a
      front<->back symmetric profile mid-spin, opposing past/future orientations collide into a
      topological domain wall -> instant 180° flip!

    Fix:
      During early orientation-commit steps (prog <= p_end, cosine-tapered to 0), apply a soft
      CAUSAL temporal attention tilt on moving video tokens (+past_boost for t_k <= t_q,
      -future_suppress for t_k > t_q) so facing orientation & spin chirality propagate monotonically
      forward in time (f0 -> f17 -> f34 -> f51 -> f68), then smoothly release to full bidirectional
      attention for late detail steps!
    """
    mp = base_mp.clone()
    dm = mp.model.diffusion_model
    state: dict[str, Any] = {}

    for bi in range(block_lo, block_hi + 1):
        amod = dm.blocks[bi].attn

        def make_patch(b_idx: int, attn_mod):
            def patch_fn(args, extra):
                t_opts = args["transformer_options"]
                prog = e63._step_progress(t_opts)
                if b_idx == block_lo:
                    state.clear()
                if prog > p_end:
                    return extra["original_block"](args)
                # Cosine taper from 1.0 at prog=0 -> 0.0 at prog=p_end
                c_w = 0.5 * (1.0 + math.cos(math.pi * max(0.0, prog) / max(1e-4, p_end)))
                if c_w < 0.05:
                    return extra["original_block"](args)

                layout = args["layout"]
                va, vb, T, H, W = e63._find_video_seg(layout)
                n_hw = H * W
                h_cur = args["img"]
                mkey = b_idx // 7
                if state.get("mkey") != mkey:
                    m_tok, _ = e63.compute_live_jerk_mask(h_cur[va:vb], T, H, W)
                    state["m_2d"] = m_tok.view(T, n_hw)
                    state["mkey"] = mkey
                m_2d = state["m_2d"]

                hot_rel = torch.nonzero((m_2d > hot_thresh).reshape(-1), as_tuple=False).squeeze(-1)
                if hot_rel.numel() < 4:
                    return extra["original_block"](args)
                max_q = max(64, int(0.22 * T * n_hw))
                if hot_rel.numel() > max_q:
                    vals = m_2d.reshape(-1)[hot_rel]
                    hot_rel = hot_rel[vals.topk(max_q).indices]
                hot_abs = va + hot_rel
                hot_t = hot_rel // n_hw

                def causal_attn(x_norm, rope_freqs=None, transformer_options={}):
                    s_len = x_norm.shape[0]
                    q, k, v = attn_mod.qkv_proj(x_norm).split(attn_mod.heads * attn_mod.head_dim, dim=-1)
                    v = v.view(s_len, attn_mod.heads, attn_mod.head_dim)
                    if rope_freqs is not None:
                        q = q.view(1, s_len, attn_mod.heads, attn_mod.head_dim)
                        k = k.view(1, s_len, attn_mod.heads, attn_mod.head_dim)
                        qw = mm.cast_to(attn_mod.q_norm.weight, device=x_norm.device)
                        kw = mm.cast_to(attn_mod.k_norm.weight, device=x_norm.device)
                        rot = rope_freqs.shape[-3] * 2
                        comfy.quant_ops.ck.rms_rope_split_half_(
                            q, k, rope_freqs, qw, kw, epsilon=attn_mod.q_norm.eps, rot_dim=rot
                        )
                        q, k = q[0], k[0]
                    else:
                        q = attn_mod.q_norm(q.view(s_len, attn_mod.heads, attn_mod.head_dim))
                        k = attn_mod.k_norm(k.view(s_len, attn_mod.heads, attn_mod.head_dim))

                    q_c = AttentionTensorContainer(q.transpose(0, 1).unsqueeze(0))
                    k_c = AttentionTensorContainer(k.transpose(0, 1).unsqueeze(0))
                    v_c = AttentionTensorContainer(v.transpose(0, 1).unsqueeze(0))
                    out = optimized_attention(
                        q_c, k_c, v_c, attn_mod.heads,
                        preferred_attention=attn_mod.comfy_attention, mask=None, skip_reshape=True,
                        transformer_options=transformer_options,
                    ).squeeze(0)

                    # Key time index for every token (-1 for non-video so text/audio stay unbiased!)
                    k_time = torch.full((s_len,), -1, device=x_norm.device, dtype=torch.long)
                    vid_t = torch.arange(T, device=x_norm.device).unsqueeze(1).expand(T, n_hw).reshape(-1)
                    k_time[va:vb] = vid_t
                    is_vid_k = (k_time >= 0)

                    q_hot = q[hot_abs].transpose(0, 1)
                    k_h = k.transpose(0, 1)
                    v_h = v.transpose(0, 1)
                    scale = 1.0 / math.sqrt(attn_mod.head_dim)
                    Q_tot = hot_abs.numel()
                    out_hot_list = []
                    for q0 in range(0, Q_tot, 256):
                        q1 = min(Q_tot, q0 + 256)
                        qs = q_hot[:, q0:q1, :]
                        logits = torch.bmm(qs, k_h.transpose(1, 2)).float() * scale
                        qt_c = hot_t[q0:q1].unsqueeze(1)  # [q_c, 1]
                        kt = k_time.unsqueeze(0)           # [1, S]
                        is_future = is_vid_k.unsqueeze(0) & (kt > qt_c)
                        is_past = is_vid_k.unsqueeze(0) & (kt < qt_c)
                        # Soft causal momentum bias (tapered by c_w!)
                        bias = torch.zeros((q1 - q0, s_len), device=x_norm.device, dtype=torch.float32)
                        bias = bias + (c_w * past_boost) * is_past.float()
                        bias = bias - (c_w * future_suppress) * is_future.float()
                        logits = logits + bias.unsqueeze(0)
                        probs = torch.softmax(logits, dim=-1).to(v_h.dtype)
                        o_c = torch.bmm(probs, v_h)
                        out_hot_list.append(o_c.transpose(0, 1).reshape(q1 - q0, -1))
                    out_hot = torch.cat(out_hot_list, dim=0).to(out.dtype)
                    out = out.clone()
                    out[hot_abs] = out_hot
                    return attn_mod.out_proj(out)

                new_args = dict(args)
                new_args["attention"] = causal_attn
                return extra["original_block"](new_args)

            return patch_fn

        mp.set_model_patch_replace(make_patch(bi, amod), "dit", "double_block", bi)
    return mp


def compute_spin_chirality_continuity(u8: np.ndarray, burst_frames: list[int], bbox: tuple[int, int, int, int]) -> float:
    """Measure angular-momentum / direction continuity across burst frames via normalized crop velocity cosine!
    Higher (>0) = smooth continuous rotation; sharp negative dip = 180° insta-flip / velocity snap!"""
    x0, y0, x1, y1 = bbox
    crops = [u8[f, y0:y1, x0:x1].astype(np.float32).reshape(-1) for f in burst_frames]
    vs = [crops[i + 1] - crops[i] for i in range(len(crops) - 1)]
    coses = []
    for i in range(len(vs) - 1):
        n1 = float(np.linalg.norm(vs[i])) + 1e-6
        n2 = float(np.linalg.norm(vs[i + 1])) + 1e-6
        coses.append(float(np.dot(vs[i], vs[i + 1]) / (n1 * n2)))
    return round(float(min(coses)) if coses else 0.0, 4)


# ==============================================================================
#  ARM 2: MOVING-TOKEN ANTI-ENTROPY SELF-GUIDANCE SAMPLER
# ==============================================================================

def run_antientropy_self_guidance(
    mp_dual,
    mode_box: dict[str, str],
    cond,
    seed: int,
    sigmas: torch.Tensor,
    guide_scale: float = 0.70,
    s_hi: float = 0.94,
    s_lo: float = 0.22,
) -> tuple[dict, float]:
    """Explicit Test-Time Compute Anti-Entropy Self-Guidance!

    For sigma in [s_lo, s_hi], toggles `mode_box['mode']` between:
      - "sharp"   (focused 4f->1f/text attention, low query temp tau=0.78)
      - "diffuse" (counterfactual smeared 4f attention, high query temp tau=1.50, suppressed 1f anchors)
    and guides strictly on video tokens:
      v = v_sharp + w(sigma) * (v_sharp - v_diffuse)
    """
    lat_init, _ = _empty_av_latent(WIDTH, HEIGHT, LENGTH)
    guider_s = n_cs.BasicGuider.execute(model=mp_dual, conditioning=cond).result[0]
    noise_obj = n_cs.RandomNoise.execute(noise_seed=seed).result[0]
    rel_diffs: list[float] = []

    def sample_antientropy(model_s, x, sigs, extra_args=None, callback=None, disable=None):
        extra_args = {} if extra_args is None else extra_args
        s_in = x.new_ones([x.shape[0]])
        total = len(sigs) - 1
        for i in range(total):
            sig = sigs[i]
            sig_next = sigs[i + 1]
            sval = float(sig.item())
            mode_box["mode"] = "sharp"
            den_s = model_s(x, sig * s_in, **extra_args)
            if s_lo <= sval <= s_hi and guide_scale > 0.0:
                mode_box["mode"] = "diffuse"
                den_d = model_s(x, sig * s_in, **extra_args)
                mode_box["mode"] = "sharp"
                u = (sval - s_lo) / max(1e-5, (s_hi - s_lo))
                w = guide_scale * math.sin(math.pi * max(0.0, min(1.0, u)))
                if isinstance(den_s, comfy.nested_tensor.NestedTensor):
                    ps = den_s.unbind()
                    pd = den_d.unbind()
                    vs, as_ = ps[0], ps[1]
                    vd = pd[0]
                    diff_v = vs - vd
                    vn = vs.float().norm(dim=1, keepdim=True).clamp(min=1.0)
                    dn = diff_v.float().norm(dim=1, keepdim=True).clamp(min=1e-5)
                    rel_diffs.append(float((dn / vn).mean().item()))
                    scale_cap = (0.35 * vn / dn).clamp(max=1.0).to(vs.dtype)
                    v_out = vs + w * diff_v * scale_cap
                    denoised = comfy.nested_tensor.NestedTensor((v_out, as_))
                else:
                    diff_t = den_s - den_d
                    vn = den_s.float().norm(dim=-1, keepdim=True).clamp(min=1.0)
                    dn = diff_t.float().norm(dim=-1, keepdim=True).clamp(min=1e-5)
                    rel_diffs.append(float((dn / vn).mean().item()))
                    scale_cap = (0.35 * vn / dn).clamp(max=1.0).to(den_s.dtype)
                    denoised = den_s + w * diff_t * scale_cap
            else:
                denoised = den_s

            if callback is not None:
                callback({"x": x, "i": i, "sigma": sig, "sigma_hat": sig, "denoised": denoised})
            d = (x - denoised) / sig.clamp(min=1e-6)
            x = x + d * (sig_next - sig)
        return x

    samp_ae = comfy.samplers.KSAMPLER(sample_antientropy)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out_lat, _ = n_cs.SamplerCustomAdvanced.execute(
        noise=noise_obj, guider=guider_s, sampler=samp_ae, sigmas=sigmas, latent_image=lat_init,
    ).result
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    if rel_diffs:
        print(f"    [Anti-Entropy Guidance] {len(rel_diffs)} guided steps | mean ||v_s-v_d||/||v_s|| = {np.mean(rel_diffs):.4f} ({dt:.1f}s)", flush=True)
    return out_lat, dt


# ==============================================================================
#  ARM 3: 1f-ANCHOR-ONLY PINNED HIGH-SIGMA RE-ROLL (ZERO 4f SMEAR LEAK!)
# ==============================================================================

@torch.no_grad()
def run_1f_anchor_only_high_sigma_reroll(
    mp_p1,
    mp_reroll,
    cond,
    seed: int,
    sig_dual: torch.Tensor,
    reroll_sigma: float = 0.96,
    reroll_steps: int = 16,
    cached_p1_samples=None,
    cached_p1_dt: float = 0.0,
) -> tuple[dict, float]:
    """1-Stage TTC:
    1. Reuses cached Dual-Shift Pass 1 (or runs it once) -> crisp 1x-compression 1f anchors (k%5==0) & static BG.
    2. Build mask pinning ONLY 1f singleton anchors (k%5==0) + static BG (noise_mask=0.0).
    3. Re-noise hot moving 4f tokens almost completely (sigma=0.96, throwing away 96% of smeared 4f latent!)
       and re-solve cleanly with Focused Moving Attention + Tail Heun!
    """
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    if cached_p1_samples is not None:
        lat_p1 = {"samples": cached_p1_samples}
        dt_p1 = float(cached_p1_dt)
    else:
        lat_init, _ = _empty_av_latent(WIDTH, HEIGHT, LENGTH)
        guider1 = n_cs.BasicGuider.execute(model=mp_p1, conditioning=cond).result[0]
        samp_eu = n_cs.KSamplerSelect.execute(sampler_name="euler").result[0]
        noise0 = n_cs.RandomNoise.execute(noise_seed=seed).result[0]
        lat_p1, _ = n_cs.SamplerCustomAdvanced.execute(
            noise=noise0, guider=guider1, sampler=samp_eu, sigmas=sig_dual, latent_image=lat_init,
        ).result
        torch.cuda.synchronize()
        dt_p1 = time.perf_counter() - t0
        t0 = time.perf_counter()

    zv, za = lat_p1["samples"].unbind()
    mask_v = e72.build_4f_hot_restart_mask(zv.detach().cpu(), min_mask=0.0, max_mask=1.0)
    # Sharpen binary mask on hot 4f region so hot moving interior gets full 1.0 re-roll (zero smear!)
    mask_v = torch.where(mask_v > 0.25, torch.ones_like(mask_v), mask_v)
    for k in range(zv.shape[2]):
        if k % 5 == 0:
            mask_v[:, :, k] = 0.0  # 1f singleton anchors HARD-PINNED!
    mask_a = torch.zeros((1, 1, za.shape[2], za.shape[3]), dtype=torch.float32)
    hot_frac = float((mask_v > 0.5).float().mean().item())

    # Dual-shift sub-schedule from reroll_sigma -> 0.0 (shift 9->4)
    u = np.linspace(1.0, 0.0, reroll_steps + 1, dtype=np.float64)
    w_s = 1.0 / (1.0 + np.exp(-8.0 * (u - 0.55)))
    sh = 4.0 + 5.0 * w_s
    sub = reroll_sigma * ((sh * u) / (1.0 + (sh - 1.0) * u))
    sub[0] = reroll_sigma
    sub[-1] = 0.0
    sig_re = torch.tensor(sub, dtype=torch.float32)

    lat_in = {
        "samples": lat_p1["samples"],
        "noise_mask": comfy.nested_tensor.NestedTensor((mask_v.to(zv.dtype), mask_a.to(za.dtype))),
    }
    guider2 = n_cs.BasicGuider.execute(model=mp_reroll, conditioning=cond).result[0]
    samp_heun = e72.make_tail_heun_sampler(heun_sigma_thresh=0.80)
    noise1 = n_cs.RandomNoise.execute(noise_seed=seed + 777).result[0]
    out_lat, _ = n_cs.SamplerCustomAdvanced.execute(
        noise=noise1, guider=guider2, sampler=samp_heun, sigmas=sig_re, latent_image=lat_in,
    ).result
    torch.cuda.synchronize()
    dt = dt_p1 + (time.perf_counter() - t0)
    print(f"    [1f-Only High-Sigma Re-Roll] sigma={reroll_sigma}, {reroll_steps} steps, hot 4f={100*hot_frac:.1f}% ({dt:.1f}s total incl P1={dt_p1:.1f}s)", flush=True)
    return out_lat, dt


# ==============================================================================
#  ARM 4 & 5: SURGICAL 17f SINGLETON-SEAM 4x BURST WITH H3DyRoPE & ZERO SMEAR LEAK!
# ==============================================================================

@torch.no_grad()
def run_surgical_17f_dyrope_burst(
    mp,
    cond,
    vvae,
    motion_mod,
    u8_p1: np.ndarray,
    seed: int,
    inject_sigma: float = 0.96,
    n_steps: int = 18,
    zero_smear_interp: bool = True,
    lowpass_hint_alpha: float = 0.25,
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Surgical 17-Frame Singleton-Seam Local 4x Burst Refiner WITH H3DyRoPE physical clock!

    - Finds hottest 17-frame singleton-bounded window [a0, a1] (e.g. f34..f51, exact 1f I-frames!).
    - Dilates ONLY those 18 frames 4x -> 73 frames (1 single legal H3 clip, 2.7x faster than full DeRoPE!),
      and wraps model+sampler with official `H3DyRoPE` (`fade_physical_blocks`, B0..49 -> compact below 0.55)
      so MiniMax-H3 knows those 73 frames are 0.75s of real-time spinning action (NOT 3.0s slow-mo!).
    - When `zero_smear_interp=True`:
        * NEVER leaks smeared Pass-1 4f interior pixels into the 4x clip!
        * Builds clean init by linearly cross-fading ONLY crisp 1f endpoints f34 & f51 + optional
          heavily low-pass blurred (motion-blob ONLY) Pass-1 cue, pins ONLY endpoints a0 & a1
          (`noise_mask=0.0` at token 0 and token -1), and denoises interior from `inject_sigma=0.96`
          with a gentle early low-pass trajectory anchor (`sigma > 0.82`) so it follows the cartwheel
          arc while generating 100% razor-sharp 1x-compression anatomy!
    """
    T = len(u8_p1)
    f_f = u8_p1.astype(np.float32)
    diffs = np.abs(f_f[1:] - f_f[:-1]).mean(axis=(1, 2, 3))
    best_m, best_sc = 2, -1.0
    for m in range(0, (T - 1) // 17):
        a0, a1 = 17 * m, 17 * (m + 1)
        if a1 >= T:
            continue
        sc = float(diffs[a0:a1].mean())
        if sc > best_sc:
            best_sc, best_m = sc, m
    a0, a1 = 17 * best_m, 17 * (best_m + 1)
    win_u8 = u8_p1[a0 : a1 + 1]  # [18, H, W, 3]

    # Build 4x-dilated 73f clip + exact hold_map JSON for H3DyRoPE
    holds_18 = [4] * 17 + [5]  # sum = 73 exact!
    hold_map_json = json.dumps({"holds": holds_18})

    # True dilated Pass-1 frames (for low-pass trajectory prior or A/B smeared control)
    dil_p1_list = []
    for i, rep in enumerate(holds_18):
        for _ in range(rep):
            dil_p1_list.append(win_u8[i])
    dil_p1_u8 = np.stack(dil_p1_list, axis=0)  # [73, H, W, 3]

    if zero_smear_interp:
        # Build init containing ZERO sharp/smeared Pass-1 4f pixels: pure crisp 1f endpoints a0 & a1,
        # and smooth linear endpoint blend on interior (which gets 96% pure fresh noise anyway!)
        f_start = win_u8[0].astype(np.float32)
        f_end = win_u8[-1].astype(np.float32)
        dil_init_list = []
        for idx in range(73):
            if idx < 4:
                fr = f_start
            elif idx >= 68:
                fr = f_end
            else:
                alpha = float(idx) / 72.0
                fr = (1.0 - alpha) * f_start + alpha * f_end
            dil_init_list.append(fr.round().clip(0, 255).astype(np.uint8))
        dil_init_u8 = np.stack(dil_init_list, axis=0)
    else:
        dil_init_u8 = dil_p1_u8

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
    mv[:, :, 0] = 0.0   # Hard-pin 1f singleton anchor a0 (f34)!
    mv[:, :, -1] = 0.0  # Hard-pin 1f singleton anchor a1 (f51)!
    ma = torch.ones((1, 1, za.shape[2], za.shape[3]), dtype=za.dtype)
    v2v_lat["noise_mask"] = comfy.nested_tensor.NestedTensor((mv, ma))

    mp_run = mp
    if zero_smear_interp and lowpass_hint_alpha > 0.0:
        # Encode Pass-1 dilated video ONLY for heavily 6x spatially low-passed early motion-centroid hint
        # (sigma > 0.82 ONLY — guides WHERE the red skirt/body moves without leaking ANY sharp/smeared texture!)
        z_p1_dil = vae_enc.encode(vae=vvae, pixels=torch.from_numpy(dil_p1_u8.astype(np.float32) / 255.0))[0]["samples"].detach().cpu()
        hold_per_tok = torch.full((z_p1_dil.shape[2],), 4.0, dtype=torch.float32)
        mp_run = e69.apply_lowfreq_prior_anchor(
            mp_run, z_p1_dil, hold_per_tok, sigma_min=0.82, alpha_base=lowpass_hint_alpha, pool_k=6,
        )
        del z_p1_dil

    # Wrap with official H3DyRoPE (fade physical 4x clock down to compact below sigma=0.55!)
    base_samp = e72.make_tail_heun_sampler(heun_sigma_thresh=0.72)
    mp_dy, samp_dy, rep_dy = n_dyrope.wrap(
        model=mp_run, sampler=base_samp, hold_map=hold_map_json,
        mode="fade_physical_blocks", block_lo=0, block_hi=49, fade_end=0.55,
    )

    # Dual-shift schedule from inject_sigma -> 0.0
    u = np.linspace(1.0, 0.0, n_steps + 1, dtype=np.float64)
    w_s = 1.0 / (1.0 + np.exp(-8.0 * (u - 0.55)))
    sh = 4.5 + 7.5 * w_s
    sub = inject_sigma * ((sh * u) / (1.0 + (sh - 1.0) * u))
    sub[0] = inject_sigma
    sub[-1] = 0.0
    sig_ref = torch.tensor(sub, dtype=torch.float32)

    noise_obj = n_cs.RandomNoise.execute(noise_seed=seed + 909).result[0]
    guider = n_cs.BasicGuider.execute(model=mp_dy, conditioning=cond).result[0]
    out_lat, _ = n_cs.SamplerCustomAdvanced.execute(
        noise=noise_obj, guider=guider, sampler=samp_dy, sigmas=sig_ref, latent_image=v2v_lat,
    ).result
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    rec_dil = vae_dec.decode(vae=vvae, samples=out_lat)[0]
    rec_u8 = (rec_dil.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    rec_18 = np.stack([rec_u8[min(72, 4 * i + 1)] if i < 17 else rec_u8[72] for i in range(18)], axis=0)

    out_u8 = u8_p1.copy()
    out_u8[a0 + 1 : a1] = rec_18[1:17]
    del dil_vlat, v2v_lat, out_lat, rec_dil
    mm.soft_empty_cache()
    print(f"    [Surg17f DyRoPE] f{a0}..f{a1} | inject={inject_sigma} zero_smear={zero_smear_interp} ({n_steps}st) +{dt:.1f}s | {rep_dy[:60]}", flush=True)
    return out_u8, dt, (a0, a1)


def main() -> None:
    t0_all = time.perf_counter()
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    out_dir = turbo_out / "exp73_h3_swordswoman_ttc_and_1f_anchor_lab"
    vid_dir = out_dir / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    print(f"[SYS] Start Exp 73 Swordswoman-Only Fast Iteration Lab | MemAvailable = {e63.check_ram_gb():.1f} GiB", flush=True)
    render_mod, _ = e63.load_mainodes_dials_and_render(COMFY_ROOT)
    motion_mod = importlib.import_module("mai_root.motion")

    unet_path = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    vvae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_video_vae_fp16.safetensors")
    avae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_audio_vae_fp32.safetensors")

    base_model = comfy.sd.load_diffusion_model(unet_path)
    vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vvae_path))
    avae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(avae_path))
    vae_dec = core_nodes.VAEDecode()

    ms_base = base_model.get_model_object("model_sampling")
    sig_base25 = render_mod.stage_sigmas(ms_base, "simple", "", 25)
    sig_dual25 = e71.build_dual_shift_sigmas(25, s_hi=12.0, s_lo=4.5, split_frac=0.40)

    cond_dir = turbo_out / "exp63_h3_1pass_antispaghetti/cond_cache"
    pk = "swordswoman_cartwheel"
    seed = 20260813
    cond = torch.load(cond_dir / f"{pk}.pt", map_location="cpu", weights_only=False)
    dino = DinoScorer(device=mm.get_torch_device())
    sampler_euler = n_cs.KSamplerSelect.execute(sampler_name="euler").result[0]
    sampler_heun = e72.make_tail_heun_sampler(heun_sigma_thresh=0.88)

    @torch.no_grad()
    def sample_std(mp, sigs, samp):
        lat_init, _ = _empty_av_latent(WIDTH, HEIGHT, LENGTH)
        noise_obj = n_cs.RandomNoise.execute(noise_seed=seed).result[0]
        guider = n_cs.BasicGuider.execute(model=mp, conditioning=cond).result[0]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_lat, _ = n_cs.SamplerCustomAdvanced.execute(
            noise=noise_obj, guider=guider, sampler=samp, sigmas=sigs, latent_image=lat_init,
        ).result
        torch.cuda.synchronize()
        return out_lat, time.perf_counter() - t0

    @torch.no_grad()
    def decode_av(lat):
        imgs = vae_dec.decode(vae=vvae, samples=lat)[0]
        aud = n_aud.VAEDecodeAudio.execute(samples=lat, vae=avae).result[0]
        u8 = (imgs.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)[:LENGTH]
        del imgs
        mm.soft_empty_cache()
        return u8, aud

    print(f"\n================ EXP 73 FAST SWORDSWOMAN LAB (Base 25s, 480p) ================", flush=True)
    arms_out: dict[str, Any] = {}
    strip_rows: list[tuple[str, list[Image.Image]]] = []
    crop_rows: list[tuple[str, list[Image.Image]]] = []

    # 0. ZERO-REGEN BASELINE CACHE: reuse exact verified Exp 71 ctrl_normal (38.35s) & Gold Exp 33 DeRoPE (200.7s)!
    #    Also cache Pass-1 Dual-Shift latent+audio+frames once under $DETANGLE_TURBO_OUT/_swordswoman_base25s_cache/ so
    #    Exp 73+ NEVER waste 75s regenerating identical baselines!
    cache_dir = turbo_out / "_swordswoman_base25s_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    e71_ctrl_mp4 = turbo_out / "exp71_h3_xray_guided_interventions/videos/base25s__swordswoman_cartwheel__ctrl_normal.mp4"
    e71_ds_mp4 = turbo_out / "exp71_h3_xray_guided_interventions/videos/base25s__swordswoman_cartwheel__arm1_dual_shift_tail.mp4"
    e71_meta = json.loads((turbo_out / "exp71_h3_xray_guided_interventions/exp71_metrics.json").read_text()) if (turbo_out / "exp71_h3_xray_guided_interventions/exp71_metrics.json").exists() else {}
    e71_sw = e71_meta.get("scenes", {}).get(pk, {}).get("arms", {})

    if e71_ctrl_mp4.exists():
        u8_ctrl = e63.read_mp4_frames(e71_ctrl_mp4, WIDTH, HEIGHT)[:LENGTH]
        dt_ctrl = float(e71_sw.get("ctrl_normal", {}).get("wall_s", 38.35))
        ctrl_mp4_rel = "exp71_h3_xray_guided_interventions/videos/base25s__swordswoman_cartwheel__ctrl_normal.mp4"
        print(f"  [CACHE HIT] Reusing verified Exp 71 ctrl_normal ({dt_ctrl:.2f}s, 0.0s spent!)", flush=True)
    else:
        lat_ctrl, dt_ctrl = sample_std(base_model, sig_base25, sampler_euler)
        u8_ctrl, aud_ctrl = decode_av(lat_ctrl)
        del lat_ctrl
        cp = vid_dir / f"base25s__{pk}__ctrl_normal.mp4"
        e63.write_mp4(u8_ctrl, aud_ctrl, cp, fps=FPS)
        ctrl_mp4_rel = f"exp73_h3_swordswoman_ttc_and_1f_anchor_lab/videos/{cp.name}"

    peak_f, burst, bbox = e63.find_peak_burst_and_bbox(u8_ctrl, count=6, step=2, crop_sz=256)

    ref_mp4 = turbo_out / f"exp33_h3_temporal_derope/videos/{pk}_base_25s_derope.mp4"
    if ref_mp4.exists():
        u8_ref = e63.read_mp4_frames(ref_mp4, WIDTH, HEIGHT)[:LENGTH]
        m_ref = e63.score_clip(u8_ref, burst, bbox, dino)
        m_ref["spin_min_vel_cos"] = compute_spin_chirality_continuity(u8_ref, burst, bbox)
        arms_out["ref_exp33_derope"] = m_ref
        strip_rows.append((f"Gold Ref: 2-Pass DeRoPE (200.7s)\nBurstL {m_ref['burst_lapRMS']:.1f} | CropL {m_ref['crop_lapRMS']:.1f}", [Image.fromarray(u8_ref[i]) for i in burst]))
        crop_rows.append((f"Gold Ref: 2-Pass DeRoPE (200.7s)\nCropL {m_ref['crop_lapRMS']:.1f} | tCos {m_ref['tCos']:.3f}", [Image.fromarray(u8_ref[i]).crop(bbox) for i in burst]))

    m_ctrl = e63.score_clip(u8_ctrl, burst, bbox, dino)
    m_ctrl.update({
        "label": "Baseline: Normal 1-Pass Base 25s (Cached Exp 71, +0%)",
        "mp4": ctrl_mp4_rel,
        "wall_s": round(dt_ctrl, 2),
        "overhead_pct": 0.0,
        "peak_frame": int(peak_f),
    })
    arms_out["ctrl_normal"] = m_ctrl
    strip_rows.append((f"Baseline: Normal 1-Pass (cached)\n{dt_ctrl:.1f}s (+0%) | BurstL {m_ctrl['burst_lapRMS']:.1f} | CropL {m_ctrl['crop_lapRMS']:.1f}", [Image.fromarray(u8_ctrl[i]) for i in burst]))
    crop_rows.append((f"Baseline: Normal 1-Pass (cached)\n{dt_ctrl:.1f}s (+0%) | CropL {m_ctrl['crop_lapRMS']:.1f} | tCos {m_ctrl['tCos']:.3f}", [Image.fromarray(u8_ctrl[i]).crop(bbox) for i in burst]))

    def record(ak: str, lbl: str, u8: np.ndarray, aud, wall_s: float, extra: dict | None = None):
        mp4_p = vid_dir / f"base25s__{pk}__{ak}.mp4"
        e63.write_mp4(u8, aud, mp4_p, fps=FPS)
        m = e63.score_clip(u8, burst, bbox, dino)
        m["spin_min_vel_cos"] = compute_spin_chirality_continuity(u8, burst, bbox)
        pct = 100.0 * (wall_s - dt_ctrl) / max(1e-5, dt_ctrl)
        m.update({
            "label": lbl,
            "mp4": f"exp73_h3_swordswoman_ttc_and_1f_anchor_lab/videos/{mp4_p.name}",
            "wall_s": round(wall_s, 2),
            "overhead_pct": round(pct, 1),
            "peak_frame": int(peak_f),
        })
        if extra:
            m.update(extra)
        arms_out[ak] = m
        print(
            f"  [{ak:32s}] {wall_s:5.1f}s ({pct:+5.1f}%) | BurstL={m['burst_lapRMS']:5.2f} CropL={m['crop_lapRMS']:5.2f} "
            f"FullL={m['full_lapRMS']:5.2f} Mot={m['motion_L1']:.2f} tCos={m['tCos']:.4f} SpinCos={m['spin_min_vel_cos']:+.3f}",
            flush=True,
        )
        strip_rows.append((f"{lbl}\n{wall_s:.1f}s ({pct:+.0f}%) | BurstL {m['burst_lapRMS']:.1f} | CropL {m['crop_lapRMS']:.1f}", [Image.fromarray(u8[i]) for i in burst]))
        crop_rows.append((f"{lbl}\n{wall_s:.1f}s ({pct:+.0f}%) | CropL {m['crop_lapRMS']:.1f} | tCos {m['tCos']:.3f}", [Image.fromarray(u8[i]).crop(bbox) for i in burst]))

    # Cache Dual-Shift Pass-1 latent + audio + frames ONCE on disk for Arm 3/4/5 AND all future Exps!
    ds_cache_pt = cache_dir / "dual_shift_12_4p5_p1.pt"
    if ds_cache_pt.exists():
        c_ds = torch.load(ds_cache_pt, map_location="cpu", weights_only=False)
        lat_ds_samples = comfy.nested_tensor.NestedTensor((c_ds["samples_v"], c_ds["samples_a"]))
        u8_ds, aud_ds, dt_ds = c_ds["u8"], c_ds["aud"], float(c_ds["dt"])
        print(f"  [CACHE HIT] Reusing cached Dual-Shift Pass-1 latent+frames ({dt_ds:.1f}s, 0.0s spent!)", flush=True)
    else:
        lat_ds, dt_ds = sample_std(base_model, sig_dual25, sampler_euler)
        u8_ds, aud_ds = decode_av(lat_ds)
        zv_c, za_c = lat_ds["samples"].unbind()
        torch.save({
            "samples_v": zv_c.detach().cpu(),
            "samples_a": za_c.detach().cpu(),
            "u8": u8_ds,
            "aud": aud_ds,
            "dt": dt_ds,
        }, ds_cache_pt)
        lat_ds_samples = comfy.nested_tensor.NestedTensor((zv_c.detach().cpu(), za_c.detach().cpu()))
        del lat_ds
        print(f"  [CACHED] Saved Dual-Shift Pass-1 -> {ds_cache_pt} ({dt_ds:.1f}s) for all future experiments!", flush=True)

    # 1. Arm 1: Focused Moving-Feature Attention (4f->1f/text + tau=0.80) + Zone-1 Loop + Dual-Shift Heun!
    a1_mp4 = vid_dir / f"base25s__{pk}__arm1_focused_attn_loop_heun.mp4"
    if a1_mp4.exists():
        u8_1 = e63.read_mp4_frames(a1_mp4, WIDTH, HEIGHT)[:LENGTH]
        m1 = e63.score_clip(u8_1, burst, bbox, dino)
        m1["spin_min_vel_cos"] = compute_spin_chirality_continuity(u8_1, burst, bbox)
        dt1 = 81.2
        pct1 = 100.0 * (dt1 - dt_ctrl) / max(1e-5, dt_ctrl)
        m1.update({"label": "★ 1-Stage TTC 1: Focused 4f->1f Attn (tau=0.80) + B20-26 Loop + Heun", "mp4": f"exp73_h3_swordswoman_ttc_and_1f_anchor_lab/videos/{a1_mp4.name}", "wall_s": dt1, "overhead_pct": round(pct1, 1), "peak_frame": int(peak_f)})
        arms_out["arm1_focused_attn_loop_heun"] = m1
        strip_rows.append((f"{m1['label']}\n{dt1:.1f}s ({pct1:+.0f}%) | BurstL {m1['burst_lapRMS']:.1f} | CropL {m1['crop_lapRMS']:.1f}", [Image.fromarray(u8_1[i]) for i in burst]))
        crop_rows.append((f"{m1['label']}\n{dt1:.1f}s ({pct1:+.0f}%) | CropL {m1['crop_lapRMS']:.1f} | tCos {m1['tCos']:.3f}", [Image.fromarray(u8_1[i]).crop(bbox) for i in burst]))
        print(f"  [CACHE HIT] Reusing already-rendered arm1_focused_attn_loop_heun ({dt1:.1f}s | CropL={m1['crop_lapRMS']:.2f} tCos={m1['tCos']:.4f}!)", flush=True)
    else:
        mp_sharp_loop = _make_moving_attention_patch(
            block_lo=16, block_hi=36, mode="sharp",
            anchor_bias=1.30, text_bias=0.90, neighbor4f_pen=-1.00, hot_temp=0.80,
            p_range=(0.08, 0.90),
            loop_blocks={20: 2, 22: 2, 24: 2, 26: 2}, loop_alpha=0.45,
        )(base_model)
        lat1, dt1 = sample_std(mp_sharp_loop, sig_dual25, sampler_heun)
        u8_1, aud_1 = decode_av(lat1)
        del lat1, mp_sharp_loop
        record("arm1_focused_attn_loop_heun", "★ 1-Stage TTC 1: Focused 4f->1f Attn (tau=0.80) + B20-26 Loop + Heun", u8_1, aud_1, dt1)

    def try_reuse_arm(ak: str, lbl: str, wall_s: float) -> bool:
        mp4_p = vid_dir / f"base25s__{pk}__{ak}.mp4"
        if not mp4_p.exists():
            return False
        u8_c = e63.read_mp4_frames(mp4_p, WIDTH, HEIGHT)[:LENGTH]
        mc = e63.score_clip(u8_c, burst, bbox, dino)
        mc["spin_min_vel_cos"] = compute_spin_chirality_continuity(u8_c, burst, bbox)
        pct = 100.0 * (wall_s - dt_ctrl) / max(1e-5, dt_ctrl)
        mc.update({"label": lbl, "mp4": f"exp73_h3_swordswoman_ttc_and_1f_anchor_lab/videos/{mp4_p.name}", "wall_s": wall_s, "overhead_pct": round(pct, 1), "peak_frame": int(peak_f)})
        arms_out[ak] = mc
        strip_rows.append((f"{lbl}\n{wall_s:.1f}s ({pct:+.0f}%) | BurstL {mc['burst_lapRMS']:.1f} | CropL {mc['crop_lapRMS']:.1f}", [Image.fromarray(u8_c[i]) for i in burst]))
        crop_rows.append((f"{lbl}\n{wall_s:.1f}s ({pct:+.0f}%) | CropL {mc['crop_lapRMS']:.1f} | tCos {mc['tCos']:.3f}", [Image.fromarray(u8_c[i]).crop(bbox) for i in burst]))
        print(f"  [CACHE HIT] Reusing already-rendered {ak} ({wall_s:.1f}s | CropL={mc['crop_lapRMS']:.2f} tCos={mc['tCos']:.4f}!)", flush=True)
        return True

    # 2. Arm 2: Moving-Token Anti-Entropy Self-Guidance (v_sharp + w*(v_sharp - v_diffuse)) + Dual-Shift!
    mode_box = {"mode": "sharp"}
    mp_dual = _make_moving_attention_patch(
        block_lo=20, block_hi=36, mode="sharp",
        anchor_bias=1.35, text_bias=0.90, neighbor4f_pen=-1.05, hot_temp=0.78, diffuse_temp=1.50,
        p_range=(0.08, 0.92), mode_box=mode_box,
    )(base_model)
    if not try_reuse_arm("arm2_antientropy_guidance_ttc", "★ 1-Stage TTC 2: Moving-Token Anti-Entropy Self-Guidance (B20-36!)", 78.1):
        lat2, dt2 = run_antientropy_self_guidance(
            mp_dual, mode_box, cond, seed, sig_dual25, guide_scale=0.70, s_hi=0.94, s_lo=0.22,
        )
        u8_2, aud_2 = decode_av(lat2)
        del lat2
        record("arm2_antientropy_guidance_ttc", "★ 1-Stage TTC 2: Moving-Token Anti-Entropy Self-Guidance (B20-36!)", u8_2, aud_2, dt2)

    # 3. Arm 3: 1f-Anchor-ONLY Pinned High-Sigma (0.96) Re-Roll of Hot 4f Tokens (ZERO 4f Smear Leak!)
    if not try_reuse_arm("arm3_1f_only_highsig_reroll", "★ 1-Stage TTC 3: 1f-Anchor-ONLY Pinned High-Sigma (0.96) 4f Re-Roll!", 102.6):
        mode_box["mode"] = "sharp"
        lat3, dt3 = run_1f_anchor_only_high_sigma_reroll(
            base_model, mp_dual, cond, seed, sig_dual25, reroll_sigma=0.96, reroll_steps=16,
            cached_p1_samples=lat_ds_samples, cached_p1_dt=dt_ds,
        )
        u8_3, aud_3 = decode_av(lat3)
        del lat3
        record("arm3_1f_only_highsig_reroll", "★ 1-Stage TTC 3: 1f-Anchor-ONLY Pinned High-Sigma (0.96) 4f Re-Roll!", u8_3, aud_3, dt3)
    del mp_dual

    # 4. Arm 4: Surgical 17f 4x Local Burst — 1f-Endpoints-ONLY Pinned (ZERO 4f Smear Pixels, inject=0.96) + H3DyRoPE!
    u8_4, dt4_ref, win4 = run_surgical_17f_dyrope_burst(
        base_model, cond, vvae, motion_mod, u8_ds, seed,
        inject_sigma=0.96, n_steps=18, zero_smear_interp=True, lowpass_hint_alpha=0.25,
    )
    record(
        "arm4_surg17f_1f_only_zero_smear",
        "★ Stage-2 1x-Only: Surg 17f 4x DyRoPE (f34&f51 ONLY, inject=0.96 Zero-Smear!)",
        u8_4, aud_ds, dt_ds + dt4_ref, extra={"burst_window": list(win4)},
    )

    # 5. Arm 5: A/B Control — Same Surgical 17f 4x DyRoPE on Dual-Shift Pass-1 with Smeared Init (inject=0.72)
    u8_5, dt5_ref, win5 = run_surgical_17f_dyrope_burst(
        base_model, cond, vvae, motion_mod, u8_ds, seed,
        inject_sigma=0.72, n_steps=16, zero_smear_interp=False, lowpass_hint_alpha=0.0,
    )
    record(
        "arm5_surg17f_dyrope_dualshift",
        "A/B Control: Surg 17f 4x DyRoPE w/ Smeared DualShift Init (inject=0.72)",
        u8_5, aud_ds, dt_ds + dt5_ref, extra={"burst_window": list(win5)},
    )

    # 6. Arm 6: Causal-Early -> Bidirectional-Late Anti-180°-InstaFlip Hook (0 MB, Dual-Shift + Heun!)
    mp_causal = attach_causal_early_anti_instaflip(
        base_model, block_lo=8, block_hi=28, p_end=0.48, past_boost=0.65, future_suppress=1.15,
    )
    lat6, dt6 = sample_std(mp_causal, sig_dual25, sampler_heun)
    u8_6, aud_6 = decode_av(lat6)
    del lat6, mp_causal
    record(
        "arm6_causal_early_anti_instaflip",
        "★ 1-Stage Anti-Flip (0 MB!): Causal-Early (B8-28) -> Bidir-Late + DualShift Heun",
        u8_6, aud_6, dt6,
    )

    col_lbls = [f"f{f:02d}" for f in burst]
    e63.save_strip_sheet(
        strip_rows, col_lbls, out_dir / f"exp73_{pk}_burst.jpg",
        title=f"Exp 73 ({pk}) · Fast Swordswoman Lab: Focused Attn TTC, Anti-Entropy Guidance & 1f-Anchor-Only Pinning",
        tw=260, th=150,
    )
    e63.save_strip_sheet(
        crop_rows, col_lbls, out_dir / f"exp73_{pk}_crop1to1.jpg",
        title=f"Exp 73 ({pk}) · 1:1 Peak-Jerk 256px Zoom Crop (Focused Attn TTC vs Anti-Entropy vs 1f-Only Zero-Smear!)",
        tw=256, th=256,
    )

    payload = {
        "exp": "exp73_h3_swordswoman_ttc_and_1f_anchor_lab",
        "elapsed_s": round(time.perf_counter() - t0_all, 1),
        "scene": pk,
        "peak_frame": int(peak_f),
        "burst_frames": burst,
        "bbox": list(bbox),
        "arms": arms_out,
    }
    (out_dir / "exp73_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== EXP 73 COMPLETE in {payload['elapsed_s']:.1f}s | MemAvailable = {e63.check_ram_gb():.1f} GiB ===", flush=True)


if __name__ == "__main__":
    main()
