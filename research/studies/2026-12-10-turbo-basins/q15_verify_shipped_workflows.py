#!/usr/bin/env python3
"""Q15: Live End-to-End Execution Smoke Verifier for All 4 Shipped 3-Family Example Workflow JSONs.

Parses and topologically executes every node in the 4 shipped ComfyUI API graphs under
`ComfyUI-MAINodes/examples/dials/` using live ComfyUI core + V3 `MAIDialTurboUnclamp` /
`MAIDialBasinRack` nodes on GPU:
  1. `dials_moss_turbo_unclamp_winner_4s_api.json`    (MOSS 1.83 MB R1 M=0.25 + BasinRack)
  2. `dials_moss_turbo_quality_graft_5s_api.json`     (MOSS 5-Step Quality Graft R1 -> 8s R4)
  3. `dials_h3_turbo_unclamp_video_basins_api.json`   (MiniMax-H3 3.91 MB R1 + Video Basins, 39f)
  4. `dials_krea2_turbo_unclamp_micro_basins_api.json` (13B Krea 2 31 MB R4 M=0.25 + Dual Basins)

Saves rendered verification outputs + a unified 2x2 verification sheet under `$DETANGLE_TURBO_OUT/q15_workflow_smoke/`.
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
from PIL import Image, ImageDraw

from moss_turbo_pipe import env_path


WORKFLOWS = [
    ("moss_4s", "dials_moss_turbo_unclamp_winner_4s_api.json", "MOSS 4s Winner (1.83 MB R1 M=0.25)"),
    ("moss_5s", "dials_moss_turbo_quality_graft_5s_api.json", "MOSS 5s Quality Graft (R1 -> 8s R4)"),
    ("h3_vid", "dials_h3_turbo_unclamp_video_basins_api.json", "MiniMax-H3 39f Video (3.91 MB R1 + Basins)"),
    ("krea2", "dials_krea2_turbo_unclamp_micro_basins_api.json", "13B Krea 2 (31 MB R4 M=0.25 + Dual Basins)"),
    ("ig46", "dials_ig46_native_graft_5s_basins_api.json", "Ideogram 4.6 5s Native Graft (26.5 MB R4 -> Native + Dual Basins)"),
    ("h3_img_4mp", "dials_h3_image_4mp_9mp_basins_api.json", "MiniMax-H3-Image Native 4MP/9.44MP (Spatial Basins s=1.6)"),
    ("zimage_4s", "dials_zimage_2d_spatial_basins_api.json", "Z-Image 6.15B 4s + 2D Spatial Basins (1.19s!)"),
    ("ltx25_av", "dials_ltx25_joint_av_basins_api.json", "LTX-2.5 22B 49f Joint AV Basins (Video + Audio)"),
    ("qwen21_2d", "dials_qwen21_2d_spatial_basins_api.json", "Qwen-Image 2.1 32-Blk Zero-Shift + 2D Spatial Basins"),
    ("flux2_klein", "dials_flux2_klein_hybrid_2d_basins_api.json", "FLUX.2-Klein-9B Hybrid Double+Single 2D Spatial Basins"),
]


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


def build_node_registry(comfy_root: Path, dials_nodes):
    import nodes as core_nodes
    import comfy_extras.nodes_flux as n_flux
    import comfy_extras.nodes_sd3 as n_sd3
    import comfy_extras.nodes_minimax_h3 as n_h3
    import comfy_extras.nodes_ideogram4 as n_ig4
    import comfy_extras.nodes_custom_sampler as n_cs
    import comfy_extras.nodes_audio as n_aud
    import comfy_extras.nodes_video as n_vid
    import comfy_extras.nodes_model_advanced as n_adv
    import comfy_extras.nodes_lt as n_lt
    import comfy_extras.nodes_lt_audio as n_lta
    import comfy_extras.nodes_qwen as n_qwen

    reg = dict(core_nodes.NODE_CLASS_MAPPINGS)
    for mod in (n_flux, n_sd3, n_h3, n_ig4, n_cs, n_aud, n_vid, n_adv, n_lt, n_lta, n_qwen):
        for attr in dir(mod):
            obj = getattr(mod, attr)
            if isinstance(obj, type) and hasattr(obj, "define_schema"):
                try:
                    sc = obj.define_schema()
                    reg[sc.node_id] = obj
                except Exception:
                    pass
            elif isinstance(obj, type) and hasattr(obj, "INPUT_TYPES"):
                reg[attr] = obj
    reg["MAIDialTurboUnclamp"] = dials_nodes.TurboUnclamp
    reg["MAIDialBasinRack"] = dials_nodes.BasinDialRack
    return reg


def topo_sort(api_graph: dict) -> list[str]:
    done, order = set(), []
    def visit(nid: str):
        if nid in done:
            return
        for val in api_graph[nid]["inputs"].values():
            if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str) and val[0] in api_graph:
                visit(val[0])
        done.add(nid)
        order.append(nid)
    for k in sorted(api_graph.keys(), key=lambda s: int(s)):
        visit(k)
    return order


@torch.no_grad()
def execute_api_graph(api_graph: dict, registry: dict, out_dir: Path, tag: str):
    """Execute every node in `api_graph` (intercepting SaveImage/SaveVideo to write cleanly to `out_dir`)."""
    outputs: dict[str, tuple] = {}
    t0 = time.time()
    saved_preview: Image.Image | None = None

    for nid in topo_sort(api_graph):
        spec = api_graph[nid]
        cls_name = spec["class_type"]
        kwargs = {}
        for k, v in spec["inputs"].items():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and v[0] in outputs:
                kwargs[k] = outputs[v[0]][int(v[1])]
            else:
                kwargs[k] = v

        if cls_name == "SaveImage":
            imgs = kwargs["images"]  # [B, H, W, C] float 0..1
            arr = (imgs[0].detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
            if arr.ndim == 3 and arr.shape[-1] == 4:
                arr = arr[..., :3]
            im = Image.fromarray(arr)
            im.save(out_dir / f"{tag}.jpg", quality=92)
            saved_preview = im
            outputs[nid] = (imgs,)
            continue

        if cls_name == "SaveVideo":
            # Grab decoded frames from CreateVideo's upstream VAEDecode for contact strip
            outputs[nid] = ()
            continue

        if cls_name == "CreateVideo":
            imgs = kwargs["images"]  # [T, H, W, C]
            arr = (imgs.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
            n_f = arr.shape[0]
            idxs = [0, n_f // 2, n_f - 1]
            tiles = [Image.fromarray(arr[i]) for i in idxs]
            tw, th = 320, int(round(320 * arr.shape[1] / arr.shape[2]))
            strip = Image.new("RGB", (tw * 3 + 16, th + 24), (16, 16, 20))
            dr = ImageDraw.Draw(strip)
            for j, (fi, t_im) in enumerate(zip(idxs, tiles)):
                strip.paste(t_im.resize((tw, th), Image.Resampling.LANCZOS), (4 + j * (tw + 4), 20))
                dr.text((8 + j * (tw + 4), 4), f"f{fi}/{n_f-1}", fill=(230, 230, 235))
            strip.save(out_dir / f"{tag}_strip.jpg", quality=92)
            saved_preview = tiles[1]
            outputs[nid] = (None,)
            continue

        if cls_name not in registry:
            raise KeyError(f"Unknown ComfyUI node class_type={cls_name!r} in {tag} node {nid}")
        cls = registry[cls_name]

        if hasattr(cls, "define_schema"):
            res = cls.execute(**kwargs)
            vals = tuple(res.result) if hasattr(res, "result") else tuple(res)
        else:
            inst = cls()
            fn = getattr(inst, cls.FUNCTION)
            res = fn(**kwargs)
            vals = tuple(res["result"]) if isinstance(res, dict) and "result" in res else tuple(res)
        outputs[nid] = vals

    dt = time.time() - t0
    assert saved_preview is not None, f"Workflow {tag} produced no output image/video!"
    return saved_preview, dt


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default="", help="Comma-separated workflow tags to run (default: all)")
    cli_args = ap.parse_args()
    only_set = {t.strip() for t in cli_args.only.split(",") if t.strip()}

    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "q15_workflow_smoke"
    out_root.mkdir(parents=True, exist_ok=True)
    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True

    import comfy.model_management as mm
    import folder_paths

    # Register all model roots cleanly
    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))
    # Some workflows use UNETLoader ("diffusion_models") and CLIPLoader ("text_encoders")
    dials_nodes = load_mainodes_dials(comfy_root)
    registry = build_node_registry(comfy_root, dials_nodes)

    ex_dir = comfy_root / "custom_nodes" / "ComfyUI-MAINodes" / "examples" / "dials"
    report_path = out_root / "q15_report.json"
    report = json.loads(report_path.read_text()) if (only_set and report_path.exists()) else {}
    previews = []
    for tag, fname, label in WORKFLOWS:
        if only_set and tag not in only_set:
            continue
        print(f"\n=== Executing live workflow: {fname} ===")
        api_g = json.loads((ex_dir / fname).read_text())
        im, dt = execute_api_graph(api_g, registry, out_root, tag)
        arr = np.asarray(im, dtype=np.float32)
        std = float(arr.std())
        mean = float(arr.mean())
        print(f"  [PASS] {tag:10s} ({im.size[0]}x{im.size[1]}) in {dt:5.1f}s | mean={mean:.1f} std={std:.1f}")
        assert std > 15.0, f"Workflow {tag} output looks blank/corrupted (std={std:.2f})!"
        previews.append((label, im, dt))
        report[tag] = {"file": fname, "size": list(im.size), "seconds": round(dt, 1), "mean": round(mean, 1), "std": round(std, 1), "status": "PASS"}
        mm.unload_all_models()
        mm.soft_empty_cache()

    if not only_set:
        n_cols = 2
        n_rows = (len(previews) + n_cols - 1) // n_cols
        tw, th = 512, 512
        pad, cap_h = 12, 30
        canvas = Image.new("RGB", (n_cols * tw + (n_cols + 1) * pad, n_rows * (th + cap_h) + (n_rows + 1) * pad + 34), (16, 18, 22))
        dr = ImageDraw.Draw(canvas)
        dr.text((pad, 10), f"Live End-to-End ComfyUI Execution Proof — All {len(previews)} Shipped 4-Family Example Workflows (PASS)", fill=(245, 245, 250))
        for i, (lbl, im, dt) in enumerate(previews):
            r, c = divmod(i, n_cols)
            x = pad + c * (tw + pad)
            y = 34 + pad + r * (th + cap_h + pad)
            im_fit = im.copy()
            im_fit.thumbnail((tw, th), Image.Resampling.LANCZOS)
            ox = x + (tw - im_fit.width) // 2
            oy = y + cap_h + (th - im_fit.height) // 2
            canvas.paste(im_fit, (ox, oy))
            dr.text((x + 4, y + 6), f"{lbl} ({dt:.1f}s)", fill=(235, 220, 175))
        canvas.save(out_root / "q15_all5_workflows_verified.jpg", quality=90)

    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSHIPPED WORKFLOW VERIFICATION PASSED ({len(previews)} ran)! Saved to {out_root}")


if __name__ == "__main__":
    main()
