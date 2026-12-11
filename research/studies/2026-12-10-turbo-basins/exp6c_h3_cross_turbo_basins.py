#!/usr/bin/env python3
"""Q4 / Exp 6C: Zero-Base-Rollout Cross-Turbo PCA Basins for MiniMax-H3 (50-block AV DiT).

Builds canonical `dials_basin_v1` `.basin.safetensors` files (`model_family="MiniMax H3"`)
purely from cross-adapter Step-1 activation divergence across 7 independent MiniMax-H3 Turbo
LoRAs on disk (zero slow 25-step teacher rollouts!), then verifies fixed-seed `2^3 = 8`
local-minima video navigation live through ComfyUI's shipped `MAIDialBasinRack` +
`MAIDialTurboUnclamp` (`3.91 MB` Rank-1 `B28-49`).
"""
from __future__ import annotations

import importlib.util
import json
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
H3_TURBO_LORAS = [
    ("fl2v_lx2v_4s", "minimax_h3-lightx2v/minimax_h3_fl2v_lightx2v_turbo_4step_v0.1_comfy.safetensors"),
    ("fl2v_4s_sla", "minimax_h3-lightx2v/minimax_h3_fl2v_turbo_4step_v0.1_768p_sla_comfyui_bf16.safetensors"),
    ("fl2v_4s_v10", "minimax_h3-lightx2v/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"),
    ("fl2v_4s_v11", "minimax_h3-lightx2v/minimax_h3_fl2v_turbo_4step_v1.1_768p_comfyui_resized_avg_rank_28_bf16.safetensors"),
    ("fl2v_8s_v10", "minimax_h3-lightx2v/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"),
    ("ref2v_4s_v01", "minimax_h3-lightx2v/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors"),
    ("ref2v_8s_v10", "minimax_h3-lightx2v/minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors"),
    ("turbo_v4_s600", "minimax_h3-lightx2v/minimax_h3_turbo_v4_step600_ema_pruned_comfyui.safetensors"),
]
TARGET_BLOCKS = [36, 40, 44]
CALIB_SEEDS = [7101, 7102]
WIDTH = 832
HEIGHT = 480
LENGTH = 39  # latent_t = 12
STEPS = 4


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
    return importlib.import_module("mai_dials.nodes"), importlib.import_module("mai_dials.basins")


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


def fit_orthogonal_pca(diffs: torch.Tensor, mu_ref: torch.Tensor, k_max: int = 6):
    """Fit top-k PCA directions from [N, F] centered differences, orthogonalized against mu_ref [F]."""
    X = diffs.float()
    if mu_ref is not None and float(mu_ref.norm()) > 1e-8:
        u = mu_ref.float() / (mu_ref.float().norm() + 1e-12)
        X = X - (X @ u).unsqueeze(1) * u.unsqueeze(0)
    U, S, Vh = torch.linalg.svd(X, full_matrices=False)
    k = min(k_max, Vh.shape[0])
    basis = Vh[:k].contiguous()
    stds = (S[:k] / max(np.sqrt(max(X.shape[0] - 1, 1)), 1.0)).contiguous()
    ev = (S[:k] ** 2) / max(float((S ** 2).sum()), 1e-12)
    return basis, stds, [round(float(x), 4) for x in ev]


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp6c_h3_cross_turbo_basins"
    out_root.mkdir(parents=True, exist_ok=True)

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
    nodes, basins_mod = load_mainodes_dials(comfy_root)
    dev = mm.get_torch_device()
    print(f"Exp 6C MiniMax-H3 Cross-Turbo PCA Basins on {dev}")

    # 1. Encode calibration & eval prompts with Qwen3-VL-32B NVFP4 AWQ, unload CLIP
    te_path = str(models_root / "text_encoders" / "minimax_h3" / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.MINIMAX)
        calib_conds = []
        for text in CALIB_PROMPTS:
            c, _ = MiniMaxH3ImageToVideo.execute(clip=clip, vae=None, prompt=text, width=WIDTH, height=HEIGHT, length=LENGTH).result
            calib_conds.append(c)
        neg_cond, _ = MiniMaxH3ImageToVideo.execute(clip=clip, vae=None, prompt="", width=WIDTH, height=HEIGHT, length=LENGTH).result
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()

    # 2. Load H3 FL2VA DiT + Video VAE
    unet_path = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    vae_path = str(models_root / "vae" / "minimax_h3_video_vae_int8_convrot.safetensors")
    base_raw = comfy.sd.load_diffusion_model(unet_path)
    base_model = MiniMaxH3SigmaShift.execute(model=base_raw, shift_video=12.0, shift_audio=3.0).result[0]
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))

    # Filter available adapters
    adapters = []
    for tag, rel in H3_TURBO_LORAS:
        if (models_root / "loras" / rel).is_file():
            adapters.append((tag, rel))
    print(f"Using {len(adapters)} H3 Turbo LoRAs: {[t for t, _ in adapters]}")

    # Helper: single-step capture of B36, B40, B44 video 4x4 spatial + channel activations
    def wrap_capture(mp, sink: dict):
        class _CapPatch:
            def __init__(self, b, hp, wp, lt, prev=None):
                self.b, self.hp, self.wp, self.lt, self.prev = b, hp, wp, lt, prev

            def __call__(self, args_d, extra):
                out = self.prev(args_d, extra) if self.prev is not None else extra["original_block"](args_d)
                if self.b not in sink:
                    h = out["img"]
                    layout = args_d.get("layout")
                    seg = next((s for s in layout.segments if s[2] == "video"), None) if layout is not None else None
                    if seg is not None:
                        va, vb, _ = seg
                        vid = h[va:vb].float()  # [T*hp*wp, D]
                        D = vid.shape[-1]
                        if vid.shape[0] == self.lt * self.hp * self.wp:
                            # Temporal mean -> [hp, wp, D] -> adaptive_avg_pool2d(4, 4) -> [16, D]
                            tmean = vid.view(self.lt, self.hp, self.wp, D).mean(dim=0)  # [hp, wp, D]
                            sp4 = F.adaptive_avg_pool2d(tmean.permute(2, 0, 1).unsqueeze(0), (4, 4))[0]  # [D, 4, 4]
                            sp4 = sp4.flatten(1).transpose(0, 1).contiguous().cpu()  # [16, D]
                            ch = tmean.mean(dim=(0, 1)).contiguous().cpu()  # [D]
                            sink[self.b] = (sp4, ch)
                return out

        class _CapFwd:
            def to(self, d):
                return self

            def __call__(self, executor, x, timestep, context, transformer_options={}, **kwargs):
                vid_x = x[0] if isinstance(x, (list, tuple)) else x
                lt = int(vid_x.shape[2])
                hp = (int(vid_x.shape[3]) + 1) // 2
                wp = (int(vid_x.shape[4]) + 1) // 2
                opts = transformer_options.copy()
                rep = opts["patches_replace"] = dict(opts.get("patches_replace", {}))
                dit = rep["dit"] = dict(rep.get("dit", {}))
                for b in TARGET_BLOCKS:
                    dit[("double_block", b)] = _CapPatch(b, hp, wp, lt, dit.get(("double_block", b)))
                return executor(x, timestep, context, opts, **kwargs)

        m = mp.clone()
        m.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "exp6c_cap", _CapFwd())
        return m

    @torch.inference_mode()
    def run_step1_capture(mp, cond, seed: int):
        sink = {}
        mc = wrap_capture(mp, sink)
        lat_dict, _ = _empty_av_latent(WIDTH, HEIGHT, LENGTH)
        lat = lat_dict["samples"]
        noise = comfy.sample.prepare_noise(lat, seed, None)
        _ = comfy.sample.sample(
            mc, noise, STEPS, 1.0, "euler", "simple", cond, neg_cond, lat,
            denoise=1.0, start_step=0, last_step=1, force_full_denoise=False, disable_pbar=True, seed=seed,
        )
        return sink

    # 3. Capture Step-1 activations: base (for mean shift mu_b orthogonalization) + all 7 Turbo LoRAs
    t_cap0 = time.time()
    states = [(pi, sd) for pi in range(len(CALIB_PROMPTS)) for sd in CALIB_SEEDS]
    print(f"Capturing {len(states)} states x (1 base + {len(adapters)} Turbo adapters)...")
    base_caps = {b: [] for b in TARGET_BLOCKS}
    for pi, sd in states:
        s = run_step1_capture(base_model, calib_conds[pi], sd)
        for b in TARGET_BLOCKS:
            base_caps[b].append(s[b])

    adapter_caps = {tag: {b: [] for b in TARGET_BLOCKS} for tag, _ in adapters}
    for tag, rel in adapters:
        # Use on-the-fly pruned Rank-4 B20-49 so capture is fast (~1s/pass) while preserving every adapter's basin!
        mp = nodes.TurboUnclamp.execute(model=base_model, lora_name=rel, strength=1.0, mean_clamp=1.0, max_rank=4, min_block=20).result[0]
        for pi, sd in states:
            s = run_step1_capture(mp, calib_conds[pi], sd)
            for b in TARGET_BLOCKS:
                adapter_caps[tag][b].append(s[b])
        print(f"  captured {tag}")
    cap_sec = time.time() - t_cap0
    print(f"Capture done in {cap_sec:.1f}s (0 slow 25-step base rollouts!)")

    # 4. Compute cross-turbo centered PCA orthogonal to Turbo mean shift mu_b
    per_block = {}
    pca_stats = {}
    for b in TARGET_BLOCKS:
        sp_all = torch.stack([torch.stack([adapter_caps[t][b][i][0] for i in range(len(states))]) for t, _ in adapters])  # [M, S, 16, D]
        ch_all = torch.stack([torch.stack([adapter_caps[t][b][i][1] for i in range(len(states))]) for t, _ in adapters])  # [M, S, D]
        base_sp = torch.stack([base_caps[b][i][0] for i in range(len(states))])  # [S, 16, D]
        base_ch = torch.stack([base_caps[b][i][1] for i in range(len(states))])  # [S, D]

        D = ch_all.shape[-1]
        mu_sp = (sp_all.mean(dim=0) - base_sp).mean(dim=0).reshape(-1)  # [16*D]
        mu_ch = (ch_all.mean(dim=0) - base_ch).mean(dim=0)  # [D]

        # Center across the M Turbo adapters per (prompt, seed) state
        sp_c = (sp_all - sp_all.mean(dim=0, keepdim=True)).reshape(-1, 16 * D)
        ch_c = (ch_all - ch_all.mean(dim=0, keepdim=True)).reshape(-1, D)

        bsp_flat, std_sp, ev_sp = fit_orthogonal_pca(sp_c, mu_sp, k_max=6)
        bch, std_ch, ev_ch = fit_orthogonal_pca(ch_c, mu_ch, k_max=6)
        bsp = bsp_flat.view(-1, 16, D).contiguous()

        per_block[b] = {
            "basis_sp": bsp,
            "stds_sp": std_sp,
            "basis_ch": bch,
            "stds_ch": std_ch,
        }
        pca_stats[f"B{b}"] = {
            "ev_sp_top6": ev_sp,
            "ev_sp_top2_cum": round(sum(ev_sp[:2]), 4),
            "ev_sp_top3_cum": round(sum(ev_sp[:3]), 4),
            "ev_ch_top6": ev_ch,
            "std_sp_top3": [round(float(x), 4) for x in std_sp[:3]],
            "std_ch_top3": [round(float(x), 4) for x in std_ch[:3]],
        }
        print(f"  B{b}: Spatial PC1+2={sum(ev_sp[:2])*100:.1f}%, PC1-3={sum(ev_sp[:3])*100:.1f}% | Channel PC1+2={sum(ev_ch[:2])*100:.1f}%")

    # 5. Export canonical dials_basin_v1 files directly into models/loras/dials/basins/
    basins_dir = models_root / "loras" / "dials" / "basins"
    b44_path = basins_dir / "h3_b44_cross_turbo_pca.basin.safetensors"
    multi_path = basins_dir / "h3_b36_40_44_cross_turbo_pca.basin.safetensors"

    basins_mod.save_basin_file(
        str(b44_path),
        {44: per_block[44]},
        model_family="MiniMax H3",
        method="cross_turbo_pca_zero_rollout",
        collapsed_block=44,
        axis_labels=[f"H3 Cross-Turbo PC{i+1}" for i in range(6)],
        extra_meta={"n_adapters": str(len(adapters)), "adapters": json.dumps([t for t, _ in adapters])},
    )
    basins_mod.save_basin_file(
        str(multi_path),
        per_block,
        model_family="MiniMax H3",
        method="cross_turbo_pca_zero_rollout",
        collapsed_block=44,
        axis_labels=[f"H3 Cross-Turbo PC{i+1}" for i in range(6)],
        extra_meta={"n_adapters": str(len(adapters)), "adapters": json.dumps([t for t, _ in adapters])},
    )
    print(f"Saved H3 basins: {b44_path.name} ({b44_path.stat().st_size/1e6:.2f} MB), {multi_path.name} ({multi_path.stat().st_size/1e6:.2f} MB)")

    # 6. Live Video 2^3=8 Fixed-Seed Corner Verification through MAIDialBasinRack!
    lora_4s = "minimax_h3-lightx2v/minimax_h3_fl2v_lightx2v_turbo_4step_v0.1_comfy.safetensors"
    m_base_r1 = nodes.TurboUnclamp.execute(
        model=base_model, lora_name=lora_4s, strength=1.0, mean_clamp=0.0, gate_steps=2, max_rank=1, min_block=28
    ).result[0]

    @torch.inference_mode()
    def sample_clip(mp, cond, seed: int):
        lat_dict, _ = _empty_av_latent(WIDTH, HEIGHT, LENGTH)
        lat = lat_dict["samples"]
        noise = comfy.sample.prepare_noise(lat, seed, None)
        t0 = time.time()
        out_lat = comfy.sample.sample(
            mp, noise, STEPS, 1.0, "euler", "simple", cond, neg_cond, lat,
            denoise=1.0, force_full_denoise=True, disable_pbar=True, seed=seed,
        )
        dt = time.time() - t0
        vid_lat = out_lat.unbind()[0]
        frames_t = vae.decode(vid_lat)
        if frames_t.ndim == 5:
            frames_t = frames_t[0]
        arr = (frames_t.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        n_f = arr.shape[0]
        mot = float(np.abs(arr[1:].astype(np.float32) - arr[:-1].astype(np.float32)).mean())
        return [Image.fromarray(arr[0]), Image.fromarray(arr[n_f // 2]), Image.fromarray(arr[-1])], dt, mot

    corner_labels = [
        f"c{c} ({''.join('+' if ((c >> b) & 1) else '-' for b in range(3))})" for c in range(8)
    ]
    eval_methods = [
        ("b44_s25_g2", "H3 Cross-Turbo B44 (s=2.5, g=2)", "dials/basins/h3_b44_cross_turbo_pca.basin.safetensors", 2.5, 2),
        ("b36_40_44_s25_g2", "H3 Cross-Turbo B36+40+44 (s=2.5, g=2)", "dials/basins/h3_b36_40_44_cross_turbo_pca.basin.safetensors", 2.5, 2),
    ]

    rendered = {m[0]: {} for m in eval_methods}
    strips = {m[0]: {} for m in eval_methods}
    mot_log = {m[0]: {} for m in eval_methods}

    eval_conds = {"knight_vid": calib_conds[0], "clockmaker_vid": calib_conds[1]}
    for pname, cond in eval_conds.items():
        print(f"\n=== Rendering Fixed-Seed (s6001) 2^3=8 Video Corners: {pname} ===")
        for mkey, mlbl, bfile, st, gs in eval_methods:
            mids, st_list, mots = [], [], []
            for c in range(8):
                mp = nodes.BasinDialRack.execute(
                    model=m_base_r1, basin_file=bfile, strength=st, space="both", gate_steps=gs,
                    permute_corner=c, permute_scale=1.0
                ).result[0]
                keys, dt, mot = sample_clip(mp, cond, 6001)
                mids.append(keys[1])
                st_list.append(keys)
                mots.append(mot)
            rendered[mkey][pname] = mids
            strips[mkey][pname] = st_list
            mot_log[mkey][pname] = float(np.mean(mots))
            print(f"  [{mkey:18s}] {pname}: 8 corners done | motion_L1={np.mean(mots):.2f}")

        save_widescreen_grid(
            [rendered[m[0]][pname] for m in eval_methods],
            [m[1] for m in eval_methods],
            corner_labels,
            out_root / f"exp6c_h3_8corners_{pname}.jpg",
            title=f"Exp 6C MiniMax-H3 Zero-Base-Rollout Cross-Turbo PCA 2^3=8 Corners ({pname}, s6001, 39f, 4 NFEs)",
        )
        # Also save f0/f19/f38 temporal strip of c0 (---) vs c7 (+++) on B36+40+44
        save_widescreen_grid(
            [strips["b36_40_44_s25_g2"][pname][0], strips["b36_40_44_s25_g2"][pname][7]],
            ["B36+40+44 c0 (---)", "B36+40+44 c7 (+++)"],
            ["frame 0", "frame 19", "frame 38"],
            out_root / f"exp6c_h3_temporal_c0_vs_c7_{pname}.jpg",
            title=f"Exp 6C MiniMax-H3 Temporal Check c0 vs c7 ({pname}, s6001, 39f)",
            tw=360, th=208,
        )

    # Free H3 + VAE before DINOv2 scoring
    del base_raw, base_model, vae, m_base_r1
    mm.unload_all_models()
    mm.soft_empty_cache()

    scorer = DinoScorer(device=str(dev))
    eval_metrics = {}
    for mkey, mlbl, _, _, _ in eval_methods:
        per_p = {}
        for pname in eval_conds:
            ims = rendered[mkey][pname]
            cls_e, pat_e = scorer.embed_cls_and_patches(ims)
            dino_d, vendi = pairwise_dino_diversity(cls_e)
            pat_d = pairwise_patch_layout_div(pat_e)
            lum_d, _ = structural_and_color_div(ims)
            lap = float(np.mean([sharpness_metrics(im)["laplacian_rms"] for im in ims]))
            tcos = float(np.mean([
                float((scorer.embed([st[0]]) * scorer.embed([st[2]])).sum().item())
                for st in strips[mkey][pname]
            ]))
            per_p[pname] = {
                "dino_div": round(dino_d, 2),
                "vendi": round(vendi, 2),
                "patch_div": round(pat_d, 2),
                "lum_div": round(lum_d, 2),
                "lap_rms": round(lap, 2),
                "motion_l1": round(mot_log[mkey][pname], 2),
                "temp_cos_f0_f38": round(tcos, 3),
            }
            print(f"  [METRICS {mkey:18s} {pname:14s}] DINO={dino_d:5.2f} PatD={pat_d:5.2f} LumD={lum_d:5.2f} lap={lap:5.2f} mot={mot_log[mkey][pname]:5.2f} tCos={tcos:.3f}")
        eval_metrics[mkey] = per_p

    summary = {
        "capture_seconds": round(cap_sec, 1),
        "n_adapters": len(adapters),
        "adapters": [t for t, _ in adapters],
        "pca_stats": pca_stats,
        "exported_basins": {
            "b44_mb": round(b44_path.stat().st_size / 1e6, 2),
            "b36_40_44_mb": round(multi_path.stat().st_size / 1e6, 2),
        },
        "eval_8corners": eval_metrics,
    }
    with open(out_root / "exp6c_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nEXP 6C COMPLETE! Saved to {out_root}")


if __name__ == "__main__":
    main()
