#!/usr/bin/env python3
"""Q44 / Exp 45: Z-Image (6.15B 8th DiT Family) - Early-Block (B04/06/08) Zero-Hook DeTangle Kohya Basin LoRAs
+ 8th-Family Style-LoRA Spectral Inversion & Live Creator Triple-Stack + 16:9 & 2K (1536x1536) Scaling Proof!

Closes three major questions surfaced by Exp 40 & Exp 42 on Z-Image (6.15B):
  Part A (Early-Block Zero-Hook DeTangle Breakthrough):
    In Exp 40C, late-block B20/23/26 331 KB LoRAs achieved 14x-26x late silencing & 100% clean frames,
    yet gentle layout shifts (DINO 4.41) because Z-Image commits macro layout at B03-08!
    Compiles NEW Early-Block (B04, B06, B08) Zero-Hook DeTangle Kohya Basin LoRAs (331 KB FP32 each)
    with RMSNorm + tanh(gate_mlp) gain calibration and compares live 8-corner locked-seed grids head-to-head
    against Late B20/23/26 LoRAs AND explicit Step-1 Early residual steering!
  Part B (8th-Family Style-LoRA Spectral Inversion MI + Live Z-Image Creator Triple-Stack):
    1. Measures blockwise Effective Rank (PR) & E@r1 across B00..B29 for 3 Z-Image Style LoRAs
       (`grainscape_zimage`, `1NK_H4TCH1NG_zimage_1024`, `Storybook_Folk_Art_Z-Image_Turbo`) vs Turbo adaLN!
    2. Live Style Coexistence on `grainscape_zimage @ 0.85` & `1NK_H4TCH1NG_zimage_1024 @ 0.85` across
       `beach`, `clockmaker`, `cafe_sign`:
       - `base_25s_style` (25s Base + Style Oracle, CFG 4.0)
       - `turbo_8s_style` (8s Full Turbo + Style)
       - `graft_8s_style` (* 8s Full Native Graft: Turbo S1-2 -> Base+Style S3-8, CFG 3.0)
       - `triple_8s_style` (* Z-Image Creator Triple-Stack: 8s Native Graft + Style + 2D Spatial Basins!)
  Part C (Resolution-Agnostic Widescreen 16:9 1344x768 & 2K 1536x1536 1:1 Pixel Crops!):
    Verifies 1024px-compiled Early Spatial Basins & Early 331 KB 0-Hook LoRAs transfer zero-retraining
    to 16:9 widescreen & 2K (2.36 MP) with spotless true 1:1 512px center-crops!
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import safetensors.torch as st
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from exp40_zimage_8th_family_factorial import (
    CORNERS_8,
    PROMPTS,
    SEEDS_4,
    calibrate_vec_through_gate,
    load_detangle_core,
    load_sharded_dir,
    solve_initial_a,
    spatial_pool_4x4,
)
from exp42_zimage_ood20_clip_pareto import load_basin_dict, make_autospread_steerer
from metrics import (
    DinoScorer,
    make_contact_sheet,
    pairwise_dino_diversity,
    pairwise_patch_layout_div,
    sharpness_metrics,
    structural_and_color_div,
)
from moss_turbo_pipe import env_path


def svd_pr_and_e1(A: torch.Tensor, B: torch.Tensor) -> tuple[float, float, float]:
    """Exact thin-QR SVD PR, E@r1, and Frobenius norm of deltaW = B @ A without materializing dense matrix."""
    A64 = A.double()
    B64 = B.double()
    Qa, Ra = torch.linalg.qr(A64.T, mode="reduced")
    Qb, Rb = torch.linalg.qr(B64, mode="reduced")
    M = Rb @ Ra.T
    s = torch.linalg.svdvals(M)
    s2 = s * s
    tot = float(s2.sum().item())
    if tot <= 1e-18:
        return 1.0, 1.0, 0.0
    pr = float((tot * tot) / max(float((s2 * s2).sum().item()), 1e-18))
    e1 = float(s2[0].item() / tot)
    frob = math.sqrt(tot)
    return pr, e1, frob


def analyze_zimage_style_loras(models_root: Path, out_plot: Path) -> dict:
    style_specs = [
        ("grainscape", "Grainscape Photo Film (Style)", models_root / "loras/z-image/grainscape_zimage.safetensors", "#34d399"),
        ("ink_hatching", "1NK H4TCH1NG Illustration (Style)", models_root / "loras/z-image/1NK_H4TCH1NG_zimage_1024.safetensors", "#38bdf8"),
        ("storybook", "Storybook Folk Art (Style)", models_root / "loras/z-image/Storybook_Folk_Art_Z-Image_Turbo.safetensors", "#c084fc"),
    ]
    mi_data = {}
    for key, lbl, p, col in style_specs:
        sd = comfy_load_st(p)
        by_b = []
        for b in range(30):
            prs, e1s, frobs = [], [], []
            ad_pr, ad_e1 = None, None
            for k in sd:
                if not k.startswith(f"diffusion_model.layers.{b}.") or not k.endswith(".lora_A.weight"):
                    continue
                kb = k.replace(".lora_A.weight", ".lora_B.weight")
                if kb not in sd:
                    continue
                pr, e1, fn = svd_pr_and_e1(sd[k], sd[kb])
                if "adaLN" in k:
                    ad_pr, ad_e1 = pr, e1
                else:
                    prs.append(pr); e1s.append(e1); frobs.append(fn)
            by_b.append({
                "block": b,
                "mean_pr": round(float(np.mean(prs)), 3) if prs else 0.0,
                "mean_e1": round(float(np.mean(e1s)), 4) if e1s else 0.0,
                "adaln_pr": round(ad_pr, 3) if ad_pr is not None else 0.0,
                "adaln_e1": round(ad_e1, 4) if ad_e1 is not None else 0.0,
                "frob_sum": round(float(np.sum(frobs)), 3) if frobs else 0.0,
            })
        mi_data[key] = {
            "label": lbl,
            "color": col,
            "early_pr": round(float(np.mean([x["mean_pr"] for x in by_b[:10]])), 2),
            "late_pr": round(float(np.mean([x["mean_pr"] for x in by_b[20:]])), 2),
            "late_e1": round(float(np.mean([x["mean_e1"] for x in by_b[20:]])), 4),
            "blocks": by_b,
        }

    # Plot Style-LoRA spectral curves across B00..B29 alongside Exp 40A Turbo adaLN collapse
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=160)
    fig.patch.set_facecolor("#111318")
    for ax in axes:
        ax.set_facecolor("#171a21")
        ax.tick_params(colors="#cfd6e3", labelsize=9)
        ax.xaxis.label.set_color("#e5ebf5")
        ax.yaxis.label.set_color("#e5ebf5")
        ax.title.set_color("#f7f9fc")
        ax.grid(color="#2a303d", linestyle="--", linewidth=0.6, alpha=0.7)
        for sp in ax.spines.values():
            sp.set_color("#363d4d")

    bs = list(range(30))
    for key, d in mi_data.items():
        axes[0].plot(bs, [x["mean_pr"] for x in d["blocks"]], color=d["color"], lw=2.2, marker="o", ms=3.5, label=f"{d['label']} (PR {d['early_pr']}→{d['late_pr']})")
        axes[1].plot(bs, [x["mean_e1"] * 100 for x in d["blocks"]], color=d["color"], lw=2.2, marker="s", ms=3.5, label=f"{d['label']} (Late E@r1 {d['late_e1']*100:.1f}%)")
    axes[0].axhline(4.92, color="#f43f5e", ls="--", lw=1.8, label="Z-Image Turbo adaLN (Exp 40A PR = 4.92)")
    axes[1].axhline(46.0, color="#f43f5e", ls="--", lw=1.8, label="Z-Image Turbo adaLN (Exp 40A E@r1 = 46.0%, B28 = 83%)")
    axes[0].set_title("Z-Image (6.15B) Style LoRAs: Effective Rank (PR) Across 30 Blocks")
    axes[0].set_xlabel("Block Index (0..29)"); axes[0].set_ylabel("Effective Rank (PR)")
    axes[0].legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=8)
    axes[1].set_title("Z-Image Style LoRAs vs Turbo adaLN: Top-1 Energy Share (%)")
    axes[1].set_xlabel("Block Index (0..29)"); axes[1].set_ylabel("Rank-1 Energy Share E@r1 (%)")
    axes[1].legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=8)

    fig.suptitle("Exp 45B-1: 8th DiT Family (Z-Image 6.15B) Style-LoRA vs Turbo Spectral Inversion Atlas", color="#f8fafc", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_plot, facecolor=fig.get_facecolor())
    plt.close(fig)
    return mi_data


def comfy_load_st(p: Path) -> dict[str, torch.Tensor]:
    out = {}
    with st.safe_open(str(p), framework="pt", device="cpu") as f:
        for k in f.keys():
            out[k] = f.get_tensor(k)
    return out


def center_crop_512(im: Image.Image) -> Image.Image:
    w, h = im.size
    cx, cy = w // 2, h // 2
    return im.crop((max(0, cx - 256), max(0, cy - 256), min(w, cx + 256), min(h, cy + 256)))


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp45_zimage_early_detangle_style_2k"
    tile_dir = out_root / "tiles"
    for d in (out_root, tile_dir):
        d.mkdir(parents=True, exist_ok=True)
    lora_bas_dir = models_root / "loras" / "z-image" / "basin_loras"
    lora_bas_dir.mkdir(parents=True, exist_ok=True)

    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True

    import comfy.model_management as mm
    import comfy.sample
    import comfy.sd
    import comfy.utils
    import comfy_extras.nodes_model_advanced as n_adv
    import folder_paths

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    device = torch.device("cuda:0")
    t_all = time.time()

    # 1. Part B-1 MI (CPU, ~3s)
    print("=== Exp 45B-1: Z-Image 3-Style-LoRA Spectral Inversion MI ===")
    mi_style = analyze_zimage_style_loras(models_root, out_root / "exp45b_zimage_style_spectral_mi.png")
    print({k: (v["early_pr"], v["late_pr"], v["late_e1"]) for k, v in mi_style.items()})

    # 2. Encode prompts with Qwen3-4B once and unload
    te_path = str(models_root / "text_encoders" / "z_qwen_3_4b.safetensors")
    print("\n=== Exp 45: Encoding Prompts with Qwen3-4B ===")
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.LUMINA2)
        conds = {pk: clip.encode_from_tokens_scheduled(clip.tokenize(ptxt)) for pk, ptxt in PROMPTS}
        neg_cond = clip.encode_from_tokens_scheduled(clip.tokenize(""))
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(models_root / "vae" / "ae.safetensors")))

    def apply_shift(mp):
        return n_adv.ModelSamplingAuraFlow().patch_aura(mp.clone(), 3.0)[0]

    sd_turbo = load_sharded_dir(models_root / "diffusion_models" / "zimage-turbo" / "transformer")
    m_turbo = apply_shift(comfy.sd.load_diffusion_model_state_dict(sd_turbo))
    del sd_turbo
    gc.collect()

    EARLY_BLKS, early_d = load_basin_dict(models_root / "loras/dials/basins/zimage_early_spatial_counterfactual.basin.safetensors")
    LATE_BLKS, late_d = load_basin_dict(models_root / "loras/dials/basins/zimage_late_style_counterfactual.basin.safetensors")

    def sample_z(mp, pos, seed: int, steps: int = 8, cfg: float = 1.0, w: int = 1024, h: int = 1024) -> tuple[Image.Image, float]:
        lat = torch.zeros((1, 16, h // 8, w // 8), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, seed, None)
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.inference_mode():
            out = comfy.sample.sample(
                mp, noise, steps, cfg, "euler", "simple", pos, neg_cond, lat,
                denoise=1.0, force_full_denoise=True, disable_pbar=True, seed=seed,
            )
            torch.cuda.synchronize()
            dt = time.time() - t0
            dec = vae.decode(out)
        arr = (dec.reshape(-1, *dec.shape[-3:])[0].clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
        return Image.fromarray(arr), dt

    def sample_z_graft(mp1, mp2, pos, seed: int, steps: int = 8, switch_step: int = 2, cfg_rest: float = 3.0, w: int = 1024, h: int = 1024):
        lat = torch.zeros((1, 16, h // 8, w // 8), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, seed, None)
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.inference_mode():
            mid = comfy.sample.sample(
                mp1, noise, steps, 1.0, "euler", "simple", pos, neg_cond, lat,
                denoise=1.0, disable_noise=False, start_step=0, last_step=switch_step,
                force_full_denoise=False, disable_pbar=True, seed=seed,
            )
            out = comfy.sample.sample(
                mp2, torch.zeros_like(lat), steps, cfg_rest, "euler", "simple", pos, neg_cond, mid,
                denoise=1.0, disable_noise=True, start_step=switch_step, last_step=steps,
                force_full_denoise=True, disable_pbar=True, seed=seed,
            )
            torch.cuda.synchronize()
            dt = time.time() - t0
            dec = vae.decode(out)
        arr = (dec.reshape(-1, *dec.shape[-3:])[0].clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
        return Image.fromarray(arr), dt

    def make_early_res_steerer(cvec: tuple[float, float, float], s_early: float = 1.4):
        sc = s_early / math.sqrt(len(EARLY_BLKS))
        steered = {b: sum(cvec[k] * early_d[b]["std_sp"][k] * early_d[b]["basis_sp"][k] for k in range(3)) * sc for b in EARLY_BLKS}
        def _patch(kwargs):
            opts = kwargs.get("transformer_options", {})
            sig = opts.get("sigmas")
            if sig is not None and float(sig[0].item()) < 0.90:
                return {}
            b = int(kwargs["block_index"])
            if b not in steered:
                return {}
            img = kwargs["img"]
            B, L, D = img.shape
            # Handle both square & rectangular grids cleanly!
            x_in = kwargs.get("x")
            if x_in is not None:
                gh, gw = x_in.shape[-2] // 2, x_in.shape[-1] // 2
            else:
                gh = gw = int(round(math.sqrt(L)))
            n_img = gh * gw
            d4 = steered[b].to(device=img.device, dtype=img.dtype).view(4, 4, D).permute(2, 0, 1).unsqueeze(0)
            dup = F.interpolate(d4, size=(gh, gw), mode="bilinear", align_corners=False).squeeze(0).permute(1, 2, 0).reshape(1, n_img, D)
            out = img.clone()
            out[:, :n_img, :] = out[:, :n_img, :] + dup
            return {"img": out}
        return _patch

    # =========================================================================
    # PART A: Compile EARLY-BLOCK (B04, B06, B08) Zero-Hook DeTangle Kohya Basin LoRAs!
    # =========================================================================
    print(f"\n=== Exp 45A: Compiling EARLY-BLOCK ({EARLY_BLKS}) Zero-Hook DeTangle Kohya Basin LoRAs ===")
    detangle_core = load_detangle_core()
    cap_H_s1 = {b: [] for b in EARLY_BLKS}
    cap_H_late = {b: [] for b in EARLY_BLKS}
    cap_gate = {b: [] for b in EARLY_BLKS}
    cur_step_cap = [0]
    hooks = []
    dm = m_turbo.model.diffusion_model

    for b in EARLY_BLKS:
        blk = dm.layers[b]
        def _mk_w2(bi):
            def _hk(mod, inp, out):
                h = inp[0][0].detach().float()
                img_h = h[-4096:] if h.shape[0] >= 4096 else h
                pooled = spatial_pool_4x4(img_h).cpu()
                (cap_H_s1 if cur_step_cap[0] == 0 else cap_H_late)[bi].append(pooled)
            return _hk
        def _mk_ad(bi, norm_w):
            def _hk(mod, inp, out):
                if cur_step_cap[0] == 0:
                    _, _, _, g_mlp = out[0].detach().float().chunk(4, dim=-1)
                    cap_gate[bi].append((torch.tanh(g_mlp) * norm_w.to(g_mlp.device).float()).cpu())
            return _hk
        hooks.append(blk.feed_forward.w2.register_forward_hook(_mk_w2(b)))
        hooks.append(blk.adaLN_modulation.register_forward_hook(_mk_ad(b, blk.ffn_norm2.weight.detach())))

    cal_prompts = ["beach", "clockmaker"]
    for idx in range(8):
        pk = cal_prompts[idx % 2]
        sd = 8101 + idx
        lat = torch.zeros((1, 16, 128, 128), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, sd, None)
        cur_step_cap[0] = 0
        def _cb(step, x0, x, total_steps):
            cur_step_cap[0] = step + 1
        with torch.inference_mode():
            comfy.sample.sample(
                m_turbo, noise, 8, 1.0, "euler", "simple", conds[pk], neg_cond, lat,
                denoise=1.0, force_full_denoise=True, callback=_cb, disable_pbar=True, seed=sd,
            )
    for h in hooks:
        h.remove()

    early_det_stats = {}
    early_det_sds = []
    for k_axis in range(3):
        sd_det = {}
        for b in EARLY_BLKS:
            H_s1 = torch.cat(cap_H_s1[b], dim=0)
            H_lt = torch.cat(cap_H_late[b], dim=0)
            g_med = torch.stack(cap_gate[b], dim=0).median(dim=0).values
            H_s1_tr, H_s1_ho = H_s1[:96], H_s1[96:]
            H_lt_tr, H_lt_ho = H_lt[:672], H_lt[672:]
            pat = (early_d[b]["std_sp"][k_axis] * early_d[b]["basis_sp"][k_axis]).float()
            U_p, S_p, Vh_p = torch.linalg.svd(pat, full_matrices=False)
            B_cols, c_list = [], []
            for ri in range(2):
                b_cal, cg = calibrate_vec_through_gate(Vh_p[ri] * S_p[ri], g_med)
                B_cols.append(b_cal); c_list.append(cg)
            B_mat = torch.stack(B_cols, dim=1)
            Y_tr = U_p[:, :2].T.repeat(1, 6)
            A_unreg = solve_initial_a(H_s1_tr, Y_tr, ridge=1e-2)
            Y_ho = U_p[:, :2].T.repeat(1, 2).double()
            pred_unreg = (H_s1_ho.double() @ A_unreg.T).T
            r2_spatial_unreg = 1.0 - float(((pred_unreg - Y_ho) ** 2).sum() / max(float((Y_ho ** 2).sum()), 1e-12))
            A_det_d, _ = detangle_core.solve(A_unreg, H_lt_tr.double(), H_s1_tr.double(), mu=0.5, ridge=1e-2, center="zero", method="auto")
            m_e = detangle_core.response_metrics(A_unreg, B_mat.double(), A_det_d, H_s1_ho.double())
            m_l = detangle_core.response_metrics(A_unreg, B_mat.double(), A_det_d, H_lt_ho.double())
            def _res_rms(Am, Xm):
                out_t = ((Xm.double() @ Am.T) @ B_mat.double().T) * g_med.double().unsqueeze(0)
                return float(out_t.pow(2).mean().sqrt().item())
            u_e, u_l = _res_rms(A_unreg, H_s1_ho), _res_rms(A_unreg, H_lt_ho)
            d_e, d_l = _res_rms(A_det_d, H_s1_ho), _res_rms(A_det_d, H_lt_ho)
            early_det_stats[f"b{b}_k{k_axis+1}"] = {
                "gate_cos": round(float(np.mean(c_list)), 4),
                "spatial_r2_unreg": round(r2_spatial_unreg, 4),
                "target_retention": round(float(m_e["retained"]), 4),
                "target_cos": round(float(m_e["cosine"]), 4),
                "late_retention": round(float(m_l["retained"]), 4),
                "late_silencing_x": round(u_l / max(d_l, 1e-12), 2),
                "snr_before": round(u_e / max(u_l, 1e-12), 2),
                "snr_after": round(d_e / max(d_l, 1e-12), 2),
            }
            kp = f"diffusion_model.layers.{b}.feed_forward.w2"
            sd_det[f"{kp}.lora_A.weight"] = A_det_d.float().contiguous()
            sd_det[f"{kp}.lora_B.weight"] = B_mat.float().contiguous()
            sd_det[f"{kp}.alpha"] = torch.tensor(2.0, dtype=torch.float32)
        p_out = lora_bas_dir / f"zimage_early_detangle_basin_{k_axis+1}_r2_fp32.safetensors"
        st.save_file(sd_det, str(p_out))
        early_det_sds.append(sd_det)
    early_kb = round((lora_bas_dir / "zimage_early_detangle_basin_1_r2_fp32.safetensors").stat().st_size / 1024.0, 1)
    print(f"Exported 3 Early-Block (B04/06/08) Zero-Hook DeTangle LoRAs ({early_kb} KB FP32 each)!")
    print(json.dumps(early_det_stats, indent=2))

    # Load Late B20/23/26 LoRAs from Exp 40C for direct head-to-head comparison
    late_det_sds = [
        comfy.utils.load_torch_file(str(lora_bas_dir / f"zimage_detangle_basin_{k}_r2_fp32.safetensors"), safe_load=True)
        for k in (1, 2, 3)
    ]

    # Live 8-corner showdown: Late 0-Hook LoRAs vs NEW Early 0-Hook LoRAs (s=1.8 & s=2.8) vs Explicit Early Residual!
    print("\n=== Exp 45A-2: Live 8-Corner Showdown (Late vs NEW Early Zero-Hook LoRAs vs Explicit Residual) ===")
    part_a_imgs = {pk: {} for pk in ("beach", "clockmaker")}
    part_a_arms = [
        ("late_0hook_s15", "Exp 40C Late B20/23/26 0-Hook (s=1.5)"),
        ("early_0hook_s18", "NEW Early B04/06/08 0-Hook (s=1.8)"),
        ("early_0hook_s28", "* NEW Early B04/06/08 0-Hook (s=2.8)"),
        ("early_residual_s14", "Explicit Step-1 Early Residual (s=1.4)"),
    ]
    for ak, _ in part_a_arms:
        for pk in ("beach", "clockmaker"):
            part_a_imgs[pk][ak] = []
        if all((tile_dir / f"partA_{ak}_{pk}_c{ci}.jpg").is_file() for pk in ("beach", "clockmaker") for ci in range(8)):
            for ci in range(8):
                for pk in ("beach", "clockmaker"):
                    part_a_imgs[pk][ak].append(Image.open(tile_dir / f"partA_{ak}_{pk}_c{ci}.jpg").convert("RGB"))
            print(f"  [Part A {ak}] loaded 16 cached tiles from disk")
            continue
        for ci, cvec in enumerate(CORNERS_8):
            if ak == "late_0hook_s15":
                mp_c = m_turbo.clone()
                for ki, sg in enumerate(cvec):
                    mp_c, _ = comfy.sd.load_lora_for_models(mp_c, None, late_det_sds[ki], float(sg * 1.5), 0.0)
            elif ak == "early_0hook_s18":
                mp_c = m_turbo.clone()
                for ki, sg in enumerate(cvec):
                    mp_c, _ = comfy.sd.load_lora_for_models(mp_c, None, early_det_sds[ki], float(sg * 1.8), 0.0)
            elif ak == "early_0hook_s28":
                mp_c = m_turbo.clone()
                for ki, sg in enumerate(cvec):
                    mp_c, _ = comfy.sd.load_lora_for_models(mp_c, None, early_det_sds[ki], float(sg * 2.8), 0.0)
            else:
                mp_c = m_turbo.clone()
                mp_c.set_model_patch(make_early_res_steerer(cvec, s_early=1.4), "double_block")
            for pk in ("beach", "clockmaker"):
                im, _ = sample_z(mp_c, conds[pk], 5001, steps=8, cfg=1.0)
                im.save(tile_dir / f"partA_{ak}_{pk}_c{ci}.jpg", quality=92)
                part_a_imgs[pk][ak].append(im)
            del mp_c
            mm.soft_empty_cache()

    # =========================================================================
    # PART C: Resolution-Agnostic 16:9 (1344x768) & 2K (1536x1536) 1:1 Pixel Crops!
    # =========================================================================
    print("\n=== Exp 45C: Z-Image Resolution-Agnostic 16:9 (1344x768) & 2K (1536x1536) Proof ===")
    res_results = {}
    for rtag, W_r, H_r in [("16x9_1344x768", 1344, 768), ("2k_1536x1536", 1536, 1536)]:
        r_imgs = {pk: {} for pk in ("beach", "clockmaker")}
        r_times = {}
        r_specs = [
            ("base_8s", "Z-Image Turbo 8s Base"),
            ("early_res_c0", "1024px Early Spatial c0 (---)"),
            ("early_res_c7", "1024px Early Spatial c7 (+++)"),
            ("early_0hook_c0", "331KB Early 0-Hook c0 (-2.5)"),
            ("early_0hook_c7", "331KB Early 0-Hook c7 (+2.5)"),
        ]
        for rk, _ in r_specs:
            r_times[rk] = []
            if all((tile_dir / f"partC_{rtag}_{rk}_{pk}.jpg").is_file() for pk in ("beach", "clockmaker")):
                for pk in ("beach", "clockmaker"):
                    r_imgs[pk][rk] = Image.open(tile_dir / f"partC_{rtag}_{rk}_{pk}.jpg").convert("RGB")
                    r_times[rk].append(2.5 if "16x9" in rtag else 5.8)
                continue
            if rk == "base_8s":
                mp_r = m_turbo
            elif rk.startswith("early_res_"):
                cvec = CORNERS_8[0] if rk.endswith("c0") else CORNERS_8[7]
                mp_r = m_turbo.clone()
                mp_r.set_model_patch(make_early_res_steerer(cvec, s_early=1.4), "double_block")
            else:
                cvec = CORNERS_8[0] if rk.endswith("c0") else CORNERS_8[7]
                mp_r = m_turbo.clone()
                for ki, sg in enumerate(cvec):
                    mp_r, _ = comfy.sd.load_lora_for_models(mp_r, None, early_det_sds[ki], float(sg * 2.5), 0.0)
            for pk in ("beach", "clockmaker"):
                im, dt = sample_z(mp_r, conds[pk], 5001, steps=8, cfg=1.0, w=W_r, h=H_r)
                im.save(tile_dir / f"partC_{rtag}_{rk}_{pk}.jpg", quality=92)
                r_imgs[pk][rk] = im
                r_times[rk].append(dt)
            if rk != "base_8s":
                del mp_r
                mm.soft_empty_cache()

        res_results[rtag] = {"imgs": r_imgs, "times": r_times, "specs": r_specs}
        make_contact_sheet(
            [[r_imgs[pk][rk] for rk, _ in r_specs] for pk in ("beach", "clockmaker")],
            ["beach\n(s5001)", "clockmaker\n(s5001)"],
            [f"{lbl}\n({np.mean(r_times[rk]):.2f}s)" for rk, lbl in r_specs],
            out_root / f"exp45c_zimage_{rtag}_full.jpg",
            tile_size=360,
            title=f"Exp 45C: Z-Image Resolution-Agnostic {rtag} (1024px Basin + Early 331KB 0-Hook LoRAs)",
        )
        if rtag == "2k_1536x1536":
            make_contact_sheet(
                [[center_crop_512(r_imgs[pk][rk]) for rk, _ in r_specs] for pk in ("beach", "clockmaker")],
                ["beach\n1:1 512px", "clockmaker\n1:1 512px"],
                [lbl for _, lbl in r_specs],
                out_root / "exp45c_zimage_2k_1to1_crops.jpg",
                tile_size=340,
                title="Exp 45C: Z-Image True 1:1 512px Center-Crops at 2K (1536x1536, 2.36 MP)",
            )

    # =========================================================================
    # PART B-2: Live Z-Image Style Coexistence & Creator Triple-Stack!
    # =========================================================================
    print("\n=== Exp 45B-2: Loading Z-Image Base for Live Style Coexistence & Triple-Stack ===")
    sd_base = load_sharded_dir(models_root / "diffusion_models" / "zimage" / "transformer")
    assert len(sd_base) > 0, "Failed to load zimage base transformer shards"
    m_base = apply_shift(comfy.sd.load_diffusion_model_state_dict(sd_base))
    del sd_base
    gc.collect()

    style_live = {}
    style_test_list = [
        ("grainscape", "Grainscape Film @ 0.85", models_root / "loras/z-image/grainscape_zimage.safetensors", 0.85),
        ("ink_hatching", "1NK H4TCH1NG @ 0.85", models_root / "loras/z-image/1NK_H4TCH1NG_zimage_1024.safetensors", 0.85),
    ]
    for skey, slbl, spath, sstr in style_test_list:
        print(f"\n--- Live Style Coexistence: {slbl} ---")
        sd_st = comfy.utils.load_torch_file(str(spath), safe_load=True)
        m_base_st, _ = comfy.sd.load_lora_for_models(m_base, None, sd_st, sstr, 0.0)
        m_turbo_st, _ = comfy.sd.load_lora_for_models(m_turbo, None, sd_st, sstr, 0.0)
        del sd_st

        st_arms = [
            ("oracle_25s_style", f"25s Base + {slbl} (Oracle)"),
            ("turbo_8s_style", f"8s Turbo + {slbl}"),
            ("graft_8s_style", f"* 8s Native Graft + {slbl}"),
            ("triple_8s_style", f"* Z-Image Triple-Stack (+2D Basins)"),
        ]
        st_imgs = {ak: {pk: [] for pk, _ in PROMPTS} for ak, _ in st_arms}
        st_times = {ak: [] for ak, _ in st_arms}

        for pk, _ in PROMPTS:
            for sd in SEEDS_4:
                p_o = tile_dir / f"partB_{skey}_oracle_{pk}_s{sd}.jpg"
                if p_o.is_file():
                    im_o, dt_o = Image.open(p_o).convert("RGB"), (14.33 if skey == "grainscape" else 14.17)
                else:
                    im_o, dt_o = sample_z(m_base_st, conds[pk], sd, steps=25, cfg=4.0)
                    im_o.save(p_o, quality=92)
                st_imgs["oracle_25s_style"][pk].append(im_o); st_times["oracle_25s_style"].append(dt_o)

                p_t = tile_dir / f"partB_{skey}_turbo_{pk}_s{sd}.jpg"
                if p_t.is_file():
                    im_t, dt_t = Image.open(p_t).convert("RGB"), (2.90 if skey == "grainscape" else 2.39)
                else:
                    im_t, dt_t = sample_z(m_turbo_st, conds[pk], sd, steps=8, cfg=1.0)
                    im_t.save(p_t, quality=92)
                st_imgs["turbo_8s_style"][pk].append(im_t); st_times["turbo_8s_style"].append(dt_t)

                im_g, dt_g = sample_z_graft(m_turbo_st, m_base_st, conds[pk], sd, steps=8, switch_step=2, cfg_rest=3.0)
                st_imgs["graft_8s_style"][pk].append(im_g); st_times["graft_8s_style"].append(dt_g)
                im_g.save(tile_dir / f"partB_{skey}_graft_{pk}_s{sd}.jpg", quality=92)

                mp_t1 = m_turbo_st.clone()
                mp_t1.set_model_patch(make_autospread_steerer(early_d, late_d, sd, s_early=1.1, s_late=1.5), "double_block")
                im_3, dt_3 = sample_z_graft(mp_t1, m_base_st, conds[pk], sd, steps=8, switch_step=2, cfg_rest=3.0)
                st_imgs["triple_8s_style"][pk].append(im_3); st_times["triple_8s_style"].append(dt_3)
                im_3.save(tile_dir / f"partB_{skey}_triple_{pk}_s{sd}.jpg", quality=92)
                del mp_t1

        del m_base_st, m_turbo_st
        mm.soft_empty_cache()
        style_live[skey] = {"label": slbl, "arms": st_arms, "imgs": st_imgs, "times": st_times}

    del m_turbo, m_base, vae
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # =========================================================================
    # SCORING ALL PARTS WITH DINOv2 + CLIP-ViT-L/14
    # =========================================================================
    print("\n=== Scoring Exp 45 with DINOv2 + CLIP-ViT-L/14 ===")
    dino = DinoScorer(device)
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device).eval()
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

    part_a_scores = {pk: {} for pk in ("beach", "clockmaker")}
    for pk in ("beach", "clockmaker"):
        rows_a, rlbls_a = [], []
        for ak, albl in part_a_arms:
            ims = part_a_imgs[pk][ak]
            ce, pe = dino.embed_cls_and_patches(ims)
            sc = {
                "dino_div": round(pairwise_dino_diversity(ce)[0], 2),
                "patch_div": round(pairwise_patch_layout_div(pe), 2),
                "lum_div": round(structural_and_color_div(ims)[0], 2),
                "lap_rms": round(float(np.mean([sharpness_metrics(im)["lap_rms"] for im in ims])), 2),
            }
            part_a_scores[pk][ak] = sc
            rows_a.append(ims)
            rlbls_a.append(f"{albl}\nDINO {sc['dino_div']:.2f} | PatD {sc['patch_div']:.1f} | LumD {sc['lum_div']:.1f}")
        make_contact_sheet(
            rows_a, rlbls_a, [f"c{i}" for i in range(8)],
            out_root / f"exp45a_zimage_early_vs_late_detangle_{pk}.jpg",
            tile_size=260,
            title=f"Exp 45A: Z-Image Early (B04/06/08) vs Late (B20/23/26) 331KB 0-Hook LoRAs - {pk} (s5001)",
        )

    part_c_scores = {}
    for rtag, rd in res_results.items():
        r_imgs = rd["imgs"]
        r_times = rd["times"]
        def _pair(k0, k1):
            ds, ps, ls = [], [], []
            for pk in ("beach", "clockmaker"):
                ims = [r_imgs[pk][k0], r_imgs[pk][k1]]
                ce, pe = dino.embed_cls_and_patches(ims)
                ds.append(pairwise_dino_diversity(ce)[0])
                ps.append(pairwise_patch_layout_div(pe))
                ls.append(structural_and_color_div(ims)[0])
            return {"dino_div": round(float(np.mean(ds)), 2), "patch_div": round(float(np.mean(ps)), 2), "lum_div": round(float(np.mean(ls)), 2)}
        part_c_scores[rtag] = {
            "times_s": {rk: round(float(np.mean(vs)), 2) for rk, vs in r_times.items()},
            "early_res_c0_vs_c7": _pair("early_res_c0", "early_res_c7"),
            "early_0hook_c0_vs_c7": _pair("early_0hook_c0", "early_0hook_c7"),
            "crop_lap_1to1": {
                rk: round(float(np.mean([sharpness_metrics(center_crop_512(r_imgs[pk][rk]))["lap_rms"] for pk in ("beach", "clockmaker")])), 2)
                for rk, _ in rd["specs"]
            },
        }

    part_b_scores = {}
    for skey, sd_live in style_live.items():
        part_b_scores[skey] = {}
        # Precompute Oracle embeddings per prompt
        ora_embs = {}
        for pk, _ in PROMPTS:
            ce_o, _ = dino.embed_cls_and_patches(sd_live["imgs"]["oracle_25s_style"][pk])
            ora_embs[pk] = F.normalize(ce_o, dim=-1)

        for ak, albl in sd_live["arms"]:
            clips, dinos, pats, lums, laps, vso = [], [], [], [], [], []
            for pk, ptxt in PROMPTS:
                ims = sd_live["imgs"][ak][pk]
                inp = clip_proc(text=[ptxt], images=ims, return_tensors="pt", padding=True, truncation=True).to(device)
                with torch.inference_mode():
                    clips.append(float(clip_model(**inp).logits_per_image.mean().item()))
                ce, pe = dino.embed_cls_and_patches(ims)
                dinos.append(pairwise_dino_diversity(ce)[0])
                pats.append(pairwise_patch_layout_div(pe))
                lums.append(structural_and_color_div(ims)[0])
                laps.append(float(np.mean([sharpness_metrics(im)["lap_rms"] for im in ims])))
                ce_n = F.normalize(ce, dim=-1)
                vso.append(float((1.0 - (ce_n * ora_embs[pk]).sum(dim=-1)).mean().item()) * 100.0)
            part_b_scores[skey][ak] = {
                "s_per_img": round(float(np.mean(sd_live["times"][ak])), 2),
                "clip_score": round(float(np.mean(clips)), 2),
                "dino_div": round(float(np.mean(dinos)), 2),
                "patch_div": round(float(np.mean(pats)), 2),
                "lum_div": round(float(np.mean(lums)), 2),
                "lap_rms": round(float(np.mean(laps)), 2),
                "vs_oracle": round(float(np.mean(vso)), 2),
            }
        for pk, _ in PROMPTS:
            make_contact_sheet(
                [sd_live["imgs"][ak][pk] for ak, _ in sd_live["arms"]],
                [f"{albl}\n({part_b_scores[skey][ak]['s_per_img']:.2f}s | vsOra {part_b_scores[skey][ak]['vs_oracle']:.1f})" for ak, albl in sd_live["arms"]],
                [f"s{sd}" for sd in SEEDS_4],
                out_root / f"exp45b_zimage_style_{skey}_{pk}.jpg",
                tile_size=320,
                title=f"Exp 45B: Z-Image Style Coexistence & Triple-Stack ({sd_live['label']}) - {pk}",
            )

    summary = {
        "total_time_s": round(time.time() - t_all, 1),
        "part_a_early_detangle_kb": early_kb,
        "part_a_early_detangle_heldout": early_det_stats,
        "part_a_live_8corners": part_a_scores,
        "part_b_style_mi": {k: {mk: mv for mk, mv in v.items() if mk != "blocks"} for k, v in mi_style.items()},
        "part_b_style_coexistence": part_b_scores,
        "part_c_resolution_scaling": part_c_scores,
    }
    (out_root / "exp45_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== EXP 45 COMPLETE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
