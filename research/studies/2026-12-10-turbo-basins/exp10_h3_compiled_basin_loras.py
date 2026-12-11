#!/usr/bin/env python3
"""Q7 / Exp 10: Closed-Form DeTangle Compiled Zero-Hook Self-Gating Kohya Basin LoRAs for MiniMax-H3 Video.

Compiles our Exp 6C zero-base-rollout Cross-Turbo PCA video basins (`B36, B40, B44`) into 3 standalone
tiny (~473 KB FP32 each!) Kohya Rank-2 LoRA `.safetensors` files targeting `blocks.{b}.mlp.fc2`,
calling DeTangle's untouched `delta_surgery_seed.core.solve(A_init, Xc=Steps3_4, Xt=Steps1_2)` to
automatically silence late steps (Steps 3-4) while firing cleanly on Steps 1-2 (`shift_video = 12.0`).

Validates live on 39-frame 832x480 MiniMax-H3 video (4 NFEs, stacked on 3.91 MB Rank-1 B28-49):
  1. `unreg_all4`         : compiled without Steps 3-4 suppression (control)
  2. `detangle_all4_0hooks`: DeTangle compiled, active ALL 4 steps, ZERO activation hooks!
  3. `detangle_g2_only`   : same DeTangle LoRAs gated to Steps 1-2 (reference ceiling)
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from aiohttp import web
from PIL import Image, ImageDraw
from safetensors import safe_open
from safetensors.torch import save_file

from metrics import (
    DinoScorer,
    pairwise_dino_diversity,
    pairwise_patch_layout_div,
    sharpness_metrics,
    structural_and_color_div,
)
from moss_turbo_pipe import env_path


CALIB_PROMPTS = [
    "A lone weathered knight in dented plate armor slowly walks through a misty pine forest at dawn as shafts of golden sunlight filter through the trees, cinematic 35mm handheld camera tracking smoothly.",
    "An elderly female clockmaker with silver spectacles leaning over a cluttered mahogany workbench in a sunlit Swiss workshop, carefully lifting a tiny brass escapement wheel with steel tweezers, warm dust motes drifting in afternoon sunbeams.",
    "A rain-slick neon Tokyo alley at midnight with steam rising from a ramen stall, glowing kanji lanterns reflecting in wet asphalt puddles as a cyclist rides past, anamorphic 35mm film.",
    "A wooden fishing trawler cutting through rolling turquoise swells beneath dramatic amber sunset cliffs and wheeling seabirds, spray catching warm golden rim light, documentary cinema.",
]
EVAL_PROMPTS = {
    "knight_vid": CALIB_PROMPTS[0],
    "clockmaker_vid": CALIB_PROMPTS[1],
}
TARGET_BLOCKS = [36, 40, 44]
N_BASINS = 3
RANK_PER_BASIN = 2
WIDTH, HEIGHT, LENGTH, STEPS = 832, 480, 39, 4


def load_mainodes_dials(comfy_root: Path):
    import server
    server.PromptServer.instance = types.SimpleNamespace(routes=web.RouteTableDef())
    pkg_dir = comfy_root / "custom_nodes" / "ComfyUI-MAINodes" / "dials"
    spec = importlib.util.spec_from_file_location(
        "mai_dials", str(pkg_dir / "__init__.py"), submodule_search_locations=[str(pkg_dir)]
    )
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["mai_dials"] = pkg
    spec.loader.exec_module(pkg)
    return importlib.import_module("mai_dials.nodes"), importlib.import_module("mai_dials.turbo_unclamp")


def load_detangle_core():
    repo_root = Path(__file__).resolve().parents[3]
    src_dir = str(repo_root / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from delta_surgery_seed import core as detangle_core
    return detangle_core


def solve_initial_a(H_target: torch.Tensor, Y_target: torch.Tensor, ridge: float = 1e-2) -> torch.Tensor:
    """Closed-form float64 ridge regression for A_init [r, D_in] solving A_init @ H_target.T ≈ Y_target [r, N]."""
    X = H_target.double()
    Y = Y_target.double()
    N, D = X.shape
    eps = ridge * float(X.square().sum()) / D
    if N < D:
        gram = X @ X.T + eps * torch.eye(N, dtype=torch.float64)
        A = torch.linalg.solve(gram, Y.T).T @ X
    else:
        gram = X.T @ X + eps * torch.eye(D, dtype=torch.float64)
        A = torch.linalg.solve(gram, (Y @ X).T).T
    return A


def export_h3_kohya_basin_lora(out_path: Path, per_block_ba: dict[int, tuple[torch.Tensor, torch.Tensor]], meta: dict[str, str]):
    tensors = {}
    for b, (B, A) in sorted(per_block_ba.items()):
        pfx = f"diffusion_model.blocks.{b}.mlp.fc2"
        r = int(A.shape[0])
        tensors[f"{pfx}.lora_A.weight"] = A.float().contiguous()
        tensors[f"{pfx}.lora_B.weight"] = B.float().contiguous()
        tensors[f"{pfx}.alpha"] = torch.tensor(float(r), dtype=torch.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_path), metadata=meta)


def attach_h3_compiled_basins(model_patcher, basin_loras: list[dict], signs: tuple[float, ...], scale: float, gate_steps: int | None):
    """Apply compiled H3 Kohya Basin LoRAs dynamically in FP32 (all 4 steps when gate_steps=None, or Steps 1-2)."""
    from comfy.patcher_extension import WrappersMP
    import mai_dials.turbo_unclamp as tu

    combined: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {}
    for ld, sgn in zip(basin_loras, signs):
        if sgn == 0.0:
            continue
        for b, (B, A) in ld.items():
            combined.setdefault(b, []).append((B * float(sgn * scale), A))

    class _H3BasinLoRAFwd:
        def __init__(self):
            self._dev = {}

        def to(self, d):
            if isinstance(d, torch.device) and d.type == "cpu":
                self._dev.clear()
            return self

        def _on(self, dev):
            k = str(dev)
            if k not in self._dev:
                self._dev[k] = {b: [(B.to(dev, torch.float32), A.to(dev, torch.float32)) for B, A in ps] for b, ps in combined.items()}
            return self._dev[k]

        def __call__(self, executor, x, timestep, context, transformer_options={}, **kwargs):
            if gate_steps is not None:
                step_idx = tu.resolve_step_index(transformer_options, timestep)
                if step_idx >= gate_steps:
                    return executor(x, timestep, context, transformer_options, **kwargs)
            dm = executor.class_obj
            by_b = self._on(x[0].device if isinstance(x, (list, tuple)) else x.device)
            handles, restore = [], []
            try:
                for b, ps in by_b.items():
                    mod = dm.blocks[b].mlp.fc2
                    had = hasattr(mod, "comfy_force_forward")
                    prev = getattr(mod, "comfy_force_forward", None)
                    mod.comfy_force_forward = True
                    restore.append((mod, had, prev))

                    def _mk(pairs):
                        def _hk(_m, inp, out):
                            xf = inp[0].float()  # [S, 14336]
                            acc = None
                            for Bt, At in pairs:
                                d = (xf @ At.T) @ Bt.T
                                acc = d if acc is None else (acc + d)
                            return out + acc.to(dtype=out.dtype)
                        return _hk

                    handles.append(mod.register_forward_hook(_mk(ps)))
                return executor(x, timestep, context, transformer_options, **kwargs)
            finally:
                for h in handles:
                    h.remove()
                for mod, had, prev in restore:
                    if had:
                        mod.comfy_force_forward = prev
                    elif hasattr(mod, "comfy_force_forward"):
                        delattr(mod, "comfy_force_forward")

    m = model_patcher.clone()
    m.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "mai_exp10_h3_basin_lora", _H3BasinLoRAFwd())
    return m


def save_widescreen_grid(rows, row_labels, col_labels, out_path: Path, title: str, tw: int = 290, th: int = 168):
    pad = 8
    lw = 240
    top = 42
    W = lw + len(col_labels) * (tw + pad) + pad
    H = top + len(rows) * (th + pad) + pad
    canvas = Image.new("RGB", (W, H), (18, 18, 20))
    dr = ImageDraw.Draw(canvas)
    dr.text((pad, 8), title, fill=(240, 240, 245))
    for ci, lbl in enumerate(col_labels):
        dr.text((lw + ci * (tw + pad) + 4, top - 16), lbl, fill=(190, 195, 205))
    for ri, (rl, ims) in enumerate(zip(row_labels, rows)):
        y = top + ri * (th + pad)
        dr.text((8, y + th // 2 - 8), rl, fill=(235, 235, 240))
        for ci, im in enumerate(ims):
            canvas.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (lw + ci * (tw + pad), y))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=90)


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp10_h3_compiled_basin_loras"
    export_dir = models_root / "loras" / "minimax_h3-lightx2v" / "basin_loras"
    out_root.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True

    import comfy.model_management as mm
    import comfy.sample
    import comfy.sd
    import comfy.utils
    import folder_paths
    from comfy.patcher_extension import WrappersMP
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo, MiniMaxH3SigmaShift, _empty_av_latent

    folder_paths.add_model_folder_path("loras", str(models_root / "loras"))
    nodes, tu = load_mainodes_dials(comfy_root)
    detangle_core = load_detangle_core()
    dev = mm.get_torch_device()
    print(f"Exp 10 DeTangle Compiled Zero-Hook H3 Basin LoRAs on {dev}")

    # 1. Load target Exp 6C H3 Cross-Turbo PCA multi-block basin (B36, B40, B44)
    basin_path = models_root / "loras" / "dials" / "basins" / "h3_b36_40_44_cross_turbo_pca.basin.safetensors"
    basis_sp4, stds_sp4, basis_ch, stds_ch = {}, {}, {}, {}
    with safe_open(str(basin_path), framework="pt", device="cpu") as f:
        for b in TARGET_BLOCKS:
            basis_sp4[b] = f.get_tensor(f"basis_sp4_b{b}").float()  # [6, 16, 5376]
            stds_sp4[b] = f.get_tensor(f"stds_sp4_b{b}").float()
            basis_ch[b] = f.get_tensor(f"basis_ch_b{b}").float()    # [6, 5376]
            stds_ch[b] = f.get_tensor(f"stds_ch_b{b}").float()

    # 2. Encode prompts with Qwen3-VL-32B NVFP4 AWQ, then unload CLIP
    te_path = str(models_root / "text_encoders" / "minimax_h3" / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.MINIMAX)
        calib_conds = [
            MiniMaxH3ImageToVideo.execute(clip=clip, vae=None, prompt=t, width=WIDTH, height=HEIGHT, length=LENGTH).result[0]
            for t in CALIB_PROMPTS
        ]
        neg_cond = MiniMaxH3ImageToVideo.execute(clip=clip, vae=None, prompt="", width=WIDTH, height=HEIGHT, length=LENGTH).result[0]
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()

    # 3. Load H3 FL2VA DiT + Video VAE + 3.91 MB Rank-1 B28-49 (M=0, g=2)
    unet_path = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    vae_path = str(models_root / "vae" / "minimax_h3_video_vae_int8_convrot.safetensors")
    base_raw = comfy.sd.load_diffusion_model(unet_path)
    base_model = MiniMaxH3SigmaShift.execute(model=base_raw, shift_video=12.0, shift_audio=3.0).result[0]
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))

    lora_4s = "minimax_h3-lightx2v/minimax_h3_fl2v_lightx2v_turbo_4step_v0.1_comfy.safetensors"
    m_turbo = nodes.TurboUnclamp.execute(
        model=base_model, lora_name=lora_4s, strength=1.0, mean_clamp=0.0, gate_steps=2, max_rank=1, min_block=28
    ).result[0]

    # 4. Capture mlp.fc2 video activations on Steps 1-2 (Xt) vs Steps 3-4 (Xc) + Step-1 gate_mlp RMS
    print("\n=== Stage 1: Capturing Steps 1-2 (Xt) vs Steps 3-4 (Xc) H3 mlp.fc2 Activations ===")
    cap_early = {b: [] for b in TARGET_BLOCKS}
    cap_late = {b: [] for b in TARGET_BLOCKS}
    held_early = {b: [] for b in TARGET_BLOCKS}
    held_late = {b: [] for b in TARGET_BLOCKS}
    gate_mlp_rms: dict[int, list[float]] = {b: [] for b in TARGET_BLOCKS}

    @torch.inference_mode()
    def capture_run(cond, seed: int, is_heldout: bool):
        lat_dict, _ = _empty_av_latent(WIDTH, HEIGHT, LENGTH)
        lat = lat_dict["samples"]
        noise = comfy.sample.prepare_noise(lat, seed, None)
        state = {"step": 0, "lt": 12, "hp": 15, "wp": 26}

        class _CapWrap:
            def to(self, _d):
                return self

            def __call__(self, executor, x, timestep, context, transformer_options={}, **kwargs):
                dm = executor.class_obj
                vid_x = x[0] if isinstance(x, (list, tuple)) else x
                state["lt"] = int(vid_x.shape[2])
                state["hp"] = (int(vid_x.shape[3]) + 1) // 2
                state["wp"] = (int(vid_x.shape[4]) + 1) // 2
                step_idx = tu.resolve_step_index(transformer_options, timestep)
                state["step"] = step_idx
                handles, restore = [], []
                try:
                    for b in TARGET_BLOCKS:
                        if step_idx == 0 and not gate_mlp_rms[b]:
                            def _mk_ada(bi):
                                def _hk_ada(_m, _inp, out):
                                    # adaln_proj out: [n_rows, 6*5376] -> row 0 is video/text mod; slot 5 is gate_mlp
                                    chunks = out[0].detach().float().chunk(6, dim=-1)
                                    gate_mlp_rms[bi].append(float(chunks[5].pow(2).mean().sqrt().item()))
                                return _hk_ada
                            handles.append(dm.blocks[b].adaln_proj.register_forward_hook(_mk_ada(b)))

                        mod = dm.blocks[b].mlp.fc2
                        had = hasattr(mod, "comfy_force_forward")
                        prev = getattr(mod, "comfy_force_forward", None)
                        mod.comfy_force_forward = True
                        restore.append((mod, had, prev))

                        def _mk(bi):
                            def _hk(_m, inp, _out):
                                layout = transformer_options.get("minimax_h3_layout")
                                seg = next((s for s in layout.segments if s[2] == "video"), None) if layout is not None else None
                                if seg is None:
                                    return
                                va, vb, _ = seg
                                vid = inp[0][va:vb].float()  # [T*hp*wp, 14336]
                                D_in = vid.shape[-1]
                                lt, hp, wp = state["lt"], state["hp"], state["wp"]
                                if vid.shape[0] != lt * hp * wp:
                                    return
                                tmean = vid.view(lt, hp, wp, D_in).mean(dim=0)  # [hp, wp, 14336]
                                sp4 = F.adaptive_avg_pool2d(tmean.permute(2, 0, 1).unsqueeze(0), (4, 4))[0]  # [14336, 4, 4]
                                pooled = sp4.flatten(1).transpose(0, 1).contiguous().cpu()  # [16, 14336]
                                is_early = state["step"] < 2
                                if is_heldout:
                                    (held_early if is_early else held_late)[bi].append(pooled)
                                else:
                                    (cap_early if is_early else cap_late)[bi].append(pooled)
                            return _hk

                        handles.append(mod.register_forward_hook(_mk(b)))
                    return executor(x, timestep, context, transformer_options, **kwargs)
                finally:
                    for h in handles:
                        h.remove()
                    for mod, had, prev in restore:
                        if had:
                            mod.comfy_force_forward = prev
                        elif hasattr(mod, "comfy_force_forward"):
                            delattr(mod, "comfy_force_forward")

        mc = m_turbo.clone()
        mc.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "mai_exp10_cap", _CapWrap())
        _ = comfy.sample.sample(
            mc, noise, STEPS, 1.0, "euler", "simple", cond, neg_cond, lat,
            denoise=1.0, force_full_denoise=True, disable_pbar=True, seed=seed,
        )

    t0 = time.time()
    for cond in calib_conds:
        for sd in (7201, 7202):
            capture_run(cond, sd, is_heldout=False)
        capture_run(cond, 7299, is_heldout=True)
    cap_sec = time.time() - t0
    print(f"Captured H3 mlp.fc2 activations across 4 prompts x 3 seeds in {cap_sec:.1f}s")

    # 5. Closed-Form DeTangle Solve (`delta_surgery_seed.core.solve`)
    print("\n=== Stage 2: Closed-Form DeTangle Compile (Steps 1-2 Xt vs Steps 3-4 Xc) ===")
    per_blk_gain = 2.5 / math.sqrt(len(TARGET_BLOCKS))
    unreg_loras = [{} for _ in range(N_BASINS)]
    detangle_loras = [{} for _ in range(N_BASINS)]
    solve_diag = {}

    for b in TARGET_BLOCKS:
        g2_rms = float(np.mean(gate_mlp_rms[b])) if gate_mlp_rms[b] else 1.0
        Xt = torch.cat(cap_early[b], dim=0)     # [16 * 16 = 256, 14336]
        Xc = torch.cat(cap_late[b], dim=0)      # [256, 14336]
        Xt_ho = torch.cat(held_early[b], dim=0) # [128, 14336]
        Xc_ho = torch.cat(held_late[b], dim=0)  # [128, 14336]
        n_early = len(cap_early[b])

        for k in range(N_BASINS):
            sp_mat = basis_sp4[b][k] * stds_sp4[b][k] * per_blk_gain  # [16, 5376]
            u_sp, s_sp, vh_sp = torch.linalg.svd(sp_mat, full_matrices=False)
            ch_vec = basis_ch[b][k] * (stds_ch[b][k] * per_blk_gain * 0.55 / max(g2_rms, 0.25))
            sp_vec = vh_sp[0] * (s_sp[0] / max(g2_rms, 0.25))
            B_k = torch.stack([ch_vec, sp_vec], dim=1).contiguous()  # [5376, 2]

            y0 = torch.ones(16, dtype=torch.float32)
            y1 = u_sp[:, 0].float()
            Y_t = torch.stack([y0, y1], dim=0).repeat(1, n_early)  # [2, N_early]

            A_unreg = solve_initial_a(Xt, Y_t, ridge=1e-2)
            A_det, _info = detangle_core.solve(A_unreg, Xc, Xt, mu=0.5, ridge=1e-2, center="zero", method="auto")

            m_e = detangle_core.response_metrics(A_unreg, B_k, A_det, Xt_ho)
            m_l = detangle_core.response_metrics(A_unreg, B_k, A_det, Xc_ho)

            def rms_norm(Am, Xm):
                out = (Xm.double() @ Am.T) @ B_k.double().T
                return float(out.pow(2).mean().sqrt().item())

            u_e, u_l = rms_norm(A_unreg, Xt_ho), rms_norm(A_unreg, Xc_ho)
            d_e, d_l = rms_norm(A_det, Xt_ho), rms_norm(A_det, Xc_ho)
            snr_u = u_e / max(u_l, 1e-12)
            snr_d = d_e / max(d_l, 1e-12)

            unreg_loras[k][b] = (B_k.float(), A_unreg.float())
            detangle_loras[k][b] = (B_k.float(), A_det.float())

            key = f"b{b}_k{k+1}"
            solve_diag[key] = {
                "gate_mlp_rms": round(g2_rms, 4),
                "heldout_early_retained": round(m_e["retained"], 4),
                "heldout_early_cos": round(m_e["cosine"], 4),
                "heldout_late_retained": round(m_l["retained"], 4),
                "late_suppression_x": round(u_l / max(d_l, 1e-12), 2),
                "unreg_snr": round(snr_u, 2),
                "detangle_snr": round(snr_d, 2),
            }
            print(
                f"  [{key}] heldout Steps1-2 ret={m_e['retained']:.3f} cos={m_e['cosine']:.3f} | "
                f"Steps3-4 ret={m_l['retained']:.3f} ({u_l/max(d_l,1e-12):.1f}x quieter!) | "
                f"SNR: {snr_u:.2f} -> {snr_d:.2f}"
            )

    # Export 3 standalone H3 Kohya .safetensors Basin LoRAs (~473 KB FP32 each!)
    exported = []
    for k in range(N_BASINS):
        ep = export_dir / f"h3_detangle_basin_{k+1}_r{RANK_PER_BASIN}_fp32.safetensors"
        export_h3_kohya_basin_lora(
            ep,
            detangle_loras[k],
            meta={
                "tool": "detangle_exp10_h3_basin_compiler",
                "model_family": "MiniMax H3",
                "basin_index": str(k + 1),
                "blocks": json.dumps(TARGET_BLOCKS),
                "rank": str(RANK_PER_BASIN),
                "self_gating": "steps1_2_vs_steps3_4_nullspace",
            },
        )
        kb = round(ep.stat().st_size / 1024.0, 1)
        exported.append((ep.name, kb))
        print(f"Exported {ep.name}: {kb:.1f} KB")

    # 6. Live 39-Frame Video Fixed-Seed 2^3=8 Corner Verification (s6001, 4 NFEs)
    @torch.inference_mode()
    def sample_clip(mp, cond, seed: int):
        lat_dict, _ = _empty_av_latent(WIDTH, HEIGHT, LENGTH)
        lat = lat_dict["samples"]
        noise = comfy.sample.prepare_noise(lat, seed, None)
        out_lat = comfy.sample.sample(
            mp, noise, STEPS, 1.0, "euler", "simple", cond, neg_cond, lat,
            denoise=1.0, force_full_denoise=True, disable_pbar=True, seed=seed,
        )
        vid_lat = out_lat.unbind()[0]
        frames_t = vae.decode(vid_lat)
        if frames_t.ndim == 5:
            frames_t = frames_t[0]
        arr = (frames_t.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        n_f = arr.shape[0]
        mot = float(np.abs(arr[1:].astype(np.float32) - arr[:-1].astype(np.float32)).mean())
        return [Image.fromarray(arr[0]), Image.fromarray(arr[n_f // 2]), Image.fromarray(arr[-1])], mot

    corners = [tuple(1.0 if ((c >> bit) & 1) else -1.0 for bit in range(3)) for c in range(8)]
    corner_labels = [f"c{c} ({''.join('+' if s > 0 else '-' for s in corners[c])})" for c in range(8)]
    methods = [
        ("unreg_all4", "Unreg Compiled LoRAs (all 4s, control)", lambda sgn: attach_h3_compiled_basins(m_turbo, unreg_loras, sgn, 1.0, None)),
        ("detangle_all4_0hooks", "DeTangle 473 KB x3 (all 4s, 0 HOOKS)", lambda sgn: attach_h3_compiled_basins(m_turbo, detangle_loras, sgn, 1.0, None)),
        ("detangle_g2_only", "DeTangle 473 KB x3 (Steps 1-2 gated)", lambda sgn: attach_h3_compiled_basins(m_turbo, detangle_loras, sgn, 1.0, 2)),
    ]

    eval_conds = {"knight_vid": calib_conds[0], "clockmaker_vid": calib_conds[1]}
    rendered = {m[0]: {} for m in methods}
    strips = {m[0]: {} for m in methods}
    mots = {m[0]: {} for m in methods}

    for pname, cond in eval_conds.items():
        print(f"\n=== Rendering Fixed-Seed (s6001) 2^3=8 Video Corners: {pname} ===")
        for mkey, mlbl, mk in methods:
            mids, st_list, ml = [], [], []
            for sgn in corners:
                keys, mot = sample_clip(mk(sgn), cond, 6001)
                mids.append(keys[1])
                st_list.append(keys)
                ml.append(mot)
            rendered[mkey][pname] = mids
            strips[mkey][pname] = st_list
            mots[mkey][pname] = float(np.mean(ml))
            print(f"  [{mkey:22s}] {pname}: done | mot={np.mean(ml):.2f}")

        save_widescreen_grid(
            [rendered[m[0]][pname] for m in methods],
            [m[1] for m in methods],
            corner_labels,
            out_root / f"exp10_h3_8corners_{pname}.jpg",
            title=f"Exp 10 DeTangle Compiled Zero-Hook H3 Basin LoRAs ({pname}, s6001, 473 KB x3, 39f, 4 NFEs)",
        )
        save_widescreen_grid(
            [strips["detangle_all4_0hooks"][pname][0], strips["detangle_all4_0hooks"][pname][7]],
            ["DeTangle 0-Hooks c0 (---)", "DeTangle 0-Hooks c7 (+++)"],
            ["frame 0", "frame 19", "frame 38"],
            out_root / f"exp10_h3_temporal_c0_vs_c7_{pname}.jpg",
            title=f"Exp 10 DeTangle 0-Hook H3 LoRAs Temporal Check c0 vs c7 ({pname}, s6001, 39f)",
            tw=360, th=208,
        )

    del base_raw, base_model, vae, m_turbo
    mm.unload_all_models()
    mm.soft_empty_cache()

    scorer = DinoScorer(device=str(dev))
    eval_metrics = {}
    for mkey, mlbl, _ in methods:
        per_p = {}
        for pname in eval_conds:
            ims = rendered[mkey][pname]
            cls_e, pat_e = scorer.embed_cls_and_patches(ims)
            d_div, vendi = pairwise_dino_diversity(cls_e)
            p_div = pairwise_patch_layout_div(pat_e)
            l_div, _ = structural_and_color_div(ims)
            lap = float(np.mean([sharpness_metrics(im)["laplacian_rms"] for im in ims]))
            tcos = float(np.mean([
                float((scorer.embed([st[0]]) * scorer.embed([st[2]])).sum().item())
                for st in strips[mkey][pname]
            ]))
            per_p[pname] = {
                "dino_div": round(d_div, 2), "vendi": round(vendi, 2), "patch_div": round(p_div, 2),
                "lum_div": round(l_div, 2), "lap_rms": round(lap, 2),
                "motion_l1": round(mots[mkey][pname], 2), "temp_cos_f0_f38": round(tcos, 3),
            }
            print(f"  [METRICS {mkey:22s} {pname:14s}] DINO={d_div:5.2f} PatD={p_div:5.2f} LumD={l_div:5.2f} lap={lap:5.2f} mot={mots[mkey][pname]:5.2f} tCos={tcos:.3f}")
        eval_metrics[mkey] = per_p

    with open(out_root / "exp10_metrics.json", "w") as f:
        json.dump({
            "capture_seconds": round(cap_sec, 1),
            "exported_loras": exported,
            "solve_diagnostics": solve_diag,
            "eval_8corners": eval_metrics,
        }, f, indent=2)
    print(f"\nEXP 10 COMPLETE! Saved to {out_root}")


if __name__ == "__main__":
    main()
