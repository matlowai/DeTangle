#!/usr/bin/env python3
"""Q9: Export ready-to-drop Krea 2 Micro-Turbo LoRAs (9.0 MB R1 & 30.9 MB R4 BF16) + live MAIDialTurboUnclamp parity test.

Exports zero-retraining extracted Krea 2 Turbo LoRAs from `krea-2-raw-plus-distill-s71 - krea-2-raw`
into `$DETANGLE_MODELS_ROOT/loras/krea2/minimal_r1/` and verifies end-to-end execution through the
shipped `MAIDialTurboUnclamp` V3 ComfyUI node on exact BF16 `krea-2-raw.safetensors`.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from aiohttp import web
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file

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
}
SEEDS = [5001, 5002, 5003, 5004]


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
    return importlib.import_module("mai_dials.nodes")


@torch.inference_mode()
def export_krea2_micro_loras(p_raw: Path, p_distill: Path, out_dir: Path, device: torch.device):
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sd_r1: dict[str, torch.Tensor] = {}
    sd_r4: dict[str, torch.Tensor] = {}

    with safe_open(str(p_raw), framework="pt", device="cpu") as fr, safe_open(str(p_distill), framework="pt", device="cpu") as fd:
        for k in sorted(fr.keys()):
            if k not in fd.keys():
                continue
            wr = fr.get_tensor(k).to(device=device, dtype=torch.float32)
            wd = fd.get_tensor(k).to(device=device, dtype=torch.float32)
            dw = wd - wr
            if float(dw.abs().max().item()) < 1e-7:
                del wr, wd, dw
                continue

            is_blk_lin = k.startswith("blocks.") and k.endswith(".weight") and dw.ndim == 2
            is_aux_lin = (
                dw.ndim == 2
                and min(dw.shape) > 128
                and k.endswith(".weight")
                and (k.startswith("txtfusion.") or k.startswith("txtmlp.") or k.startswith("tmlp.") or k.startswith("tproj."))
            )
            if is_blk_lin or is_aux_lin:
                q = min(20, min(dw.shape))
                U, S, V = torch.svd_lowrank(dw, q=q, niter=4)
                pfx = f"diffusion_model.{k[:-7]}"
                for r, dst in ((1, sd_r1), (4, sd_r4)):
                    rr = min(r, int(S.shape[0]))
                    sq = S[:rr].clamp_min(0.0).sqrt()
                    B = (U[:, :rr] * sq.unsqueeze(0)).to(torch.bfloat16).contiguous().cpu()
                    A = (sq.unsqueeze(1) * V[:, :rr].T).to(torch.bfloat16).contiguous().cpu()
                    dst[f"{pfx}.lora_A.weight"] = A
                    dst[f"{pfx}.lora_B.weight"] = B
                    dst[f"{pfx}.alpha"] = torch.tensor(float(rr), dtype=torch.float32)
            else:
                key_out = f"diffusion_model.{k}.diff"
                t_cpu = dw.to(torch.bfloat16).contiguous().cpu()
                sd_r1[key_out] = t_cpu
                sd_r4[key_out] = t_cpu
            del wr, wd, dw
    torch.cuda.synchronize()

    p_r1 = out_dir / "krea2_turbo_s71_r1_bf16.safetensors"
    p_r4 = out_dir / "krea2_turbo_s71_r4_bf16.safetensors"
    save_file(sd_r1, str(p_r1), metadata={"model_family": "Krea 2", "rank": "1", "method": "zero_retrain_svd_diff"})
    save_file(sd_r4, str(p_r4), metadata={"model_family": "Krea 2", "rank": "4", "method": "zero_retrain_svd_diff"})
    print(f"Exported Krea 2 Micro-Turbo LoRAs in {time.time() - t0:.1f}s: "
          f"{p_r1.name} ({p_r1.stat().st_size/1e6:.2f} MB), {p_r4.name} ({p_r4.stat().st_size/1e6:.2f} MB)")
    return p_r1, p_r4


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "q9_krea2_node_parity"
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

    folder_paths.add_model_folder_path("loras", str(models_root / "loras"))
    nodes = load_mainodes_dials(comfy_root)
    dev = mm.get_torch_device()

    krea_dir = models_root / "diffusion_models" / "krea2"
    export_dir = models_root / "loras" / "krea2" / "minimal_r1"
    p_r1 = export_dir / "krea2_turbo_s71_r1_bf16.safetensors"
    p_r4 = export_dir / "krea2_turbo_s71_r4_bf16.safetensors"
    if not (p_r1.is_file() and p_r4.is_file()):
        p_r1, p_r4 = export_krea2_micro_loras(
            krea_dir / "krea-2-raw.safetensors",
            krea_dir / "krea-2-raw-plus-distill-s71.safetensors",
            export_dir,
            dev,
        )
    else:
        print(f"Using already-exported Krea 2 Micro-Turbo LoRAs: {p_r1.name} ({p_r1.stat().st_size/1e6:.2f} MB), {p_r4.name} ({p_r4.stat().st_size/1e6:.2f} MB)")

    # Encode prompts with Qwen3-VL-4B (CLIPType.KREA2), unload CLIP
    te_path = str(models_root / "text_encoders" / "krea2" / "qwen3vl_4b_fp8_scaled.safetensors")
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.KREA2)
        conds = {k: clip.encode_from_tokens_scheduled(clip.tokenize(t)) for k, t in PROMPTS.items()}
        neg_cond = clip.encode_from_tokens_scheduled(clip.tokenize(""))
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()

    base_model = comfy.sd.load_diffusion_model(str(krea_dir / "krea-2-raw.safetensors"))
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(models_root / "vae" / "krea2" / "qwen_image_vae.safetensors")))

    r1_rel = "krea2/minimal_r1/krea2_turbo_s71_r1_bf16.safetensors"
    r4_rel = "krea2/minimal_r1/krea2_turbo_s71_r4_bf16.safetensors"

    # Configure directly via shipped MAIDialTurboUnclamp V3 Node!
    arm_cfgs = [
        ("node_krea2_r1_M100", "MAIDialTurboUnclamp: 9.0 MB R1 (M=1.0)",
         nodes.TurboUnclamp.execute(model=base_model, lora_name=r1_rel, strength=1.0, mean_clamp=1.0).result[0]),
        ("node_krea2_r4_M100", "MAIDialTurboUnclamp: 30.9 MB R4 (M=1.0)",
         nodes.TurboUnclamp.execute(model=base_model, lora_name=r4_rel, strength=1.0, mean_clamp=1.0).result[0]),
        ("node_krea2_r4_M025", "MAIDialTurboUnclamp: 30.9 MB R4 (M=0.25)",
         nodes.TurboUnclamp.execute(model=base_model, lora_name=r4_rel, strength=1.0, mean_clamp=0.25).result[0]),
    ]

    @torch.inference_mode()
    def sample_one(mp, cond, seed: int):
        lat = torch.zeros((1, 16, 1, 128, 128), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, seed, None)
        t0 = time.time()
        out_lat = comfy.sample.sample(
            mp, noise, 4, 1.0, "euler", "simple", cond, neg_cond, lat,
            denoise=1.0, force_full_denoise=True, disable_pbar=True, seed=seed,
        )
        dt = time.time() - t0
        img = vae.decode(out_lat)
        arr = img.reshape(-1, *img.shape[-3:])[0].detach().float().cpu().numpy()
        return Image.fromarray((arr * 255.0).round().clip(0, 255).astype(np.uint8)), dt

    _ = sample_one(arm_cfgs[0][2], conds["beach"], 9999)

    rendered = {k: {} for k, _, _ in arm_cfgs}
    timings = {k: [] for k, _, _ in arm_cfgs}
    for pname, cond in conds.items():
        for akey, albl, mp in arm_cfgs:
            ims = []
            for s in SEEDS:
                im, dt = sample_one(mp, cond, s)
                ims.append(im)
                timings[akey].append(dt)
            rendered[akey][pname] = ims
            print(f"  [{akey:20s}] {pname:11s}: {np.mean(timings[akey][-4:]):.2f} s/img")

        make_contact_sheet(
            [rendered[k][pname] for k, _, _ in arm_cfgs],
            [lbl for _, lbl, _ in arm_cfgs],
            [f"s{s}" for s in SEEDS],
            out_root / f"q9_krea2_node_{pname}.jpg",
            tile_size=320,
            title=f"Q9 Live ComfyUI MAIDialTurboUnclamp on Krea 2 ({pname}, 4 NFEs)",
        )

    del base_model, vae, arm_cfgs
    mm.unload_all_models()
    mm.soft_empty_cache()

    scorer = DinoScorer(device=str(dev))
    summary = {"exported": {"r1_mb": round(p_r1.stat().st_size / 1e6, 2), "r4_mb": round(p_r4.stat().st_size / 1e6, 2)}, "arms": {}}
    for akey in rendered:
        per_p = {}
        for p in PROMPTS:
            ims = rendered[akey][p]
            cls_e, pat_e = scorer.embed_cls_and_patches(ims)
            d_div, _ = pairwise_dino_diversity(cls_e)
            p_div = pairwise_patch_layout_div(pat_e)
            l_div, _ = structural_and_color_div(ims)
            lap = float(np.mean([sharpness_metrics(im)["laplacian_rms"] for im in ims]))
            per_p[p] = {"dino_div": round(d_div, 2), "patch_div": round(p_div, 2), "lum_div": round(l_div, 2), "lap_rms": round(lap, 2)}
        summary["arms"][akey] = {
            "s_per_img": round(float(np.mean(timings[akey])), 2),
            "dino_div": round(float(np.mean([per_p[p]["dino_div"] for p in PROMPTS])), 2),
            "patch_div": round(float(np.mean([per_p[p]["patch_div"] for p in PROMPTS])), 2),
            "lum_div": round(float(np.mean([per_p[p]["lum_div"] for p in PROMPTS])), 2),
            "lap_rms": round(float(np.mean([per_p[p]["lap_rms"] for p in PROMPTS])), 2),
            "per_prompt": per_p,
        }
        r = summary["arms"][akey]
        print(f"  [METRICS {akey:20s}] {r['s_per_img']:5.2f}s | DINO={r['dino_div']:5.2f} PatD={r['patch_div']:5.2f} LumD={r['lum_div']:5.2f} lap={r['lap_rms']:5.2f}")

    with open(out_root / "q9_krea2_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nQ9 KREA 2 NODE PARITY COMPLETE! Saved to {out_root}")


if __name__ == "__main__":
    main()
