#!/usr/bin/env python3
"""Fetch public MOSS-Image community Turbo LoRAs (.safetensors + README.md only) for weight MI & Exp 3-5.

Writes exclusively under `$DETANGLE_MODELS_ROOT/loras/moss_image/community_turbo/` (or `--out-dir`).
Strictly rejects non-safetensors weight files (.pt/.pth/.bin/.ckpt) and verifies every downloaded
`.safetensors` header via `safetensors.safe_open`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List

from huggingface_hub import HfApi, hf_hub_download
from safetensors import safe_open

REPOS = [
    # (repo_id, slug, max_total_gb, max_files)
    ("PotatoForge/moss-image-sft-mini-turbo-loras", "potatoforge_mini", 1.5, 40),
    ("akhaliq/MOSS-Image-SFT-4-steps", "akhaliq_4step", 4.5, 10),
    ("lvladikov/MOSS-SFT-Distill-4step-LoRA", "lvladikov_4step", 5.0, 10),
    ("darask0/MOSS-Image_4-step_adapter_lora", "darask0_4step", 2.5, 6),
]


def inspect_safetensors(path: Path) -> Dict:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = list(f.keys())
        meta = f.metadata() or {}
        sample = {}
        for k in keys[:6]:
            t = f.get_tensor(k)
            sample[k] = {"shape": list(t.shape), "dtype": str(t.dtype)}
        # Detect ranks from lora_down / lora_A tensors
        ranks = set()
        for k in keys:
            if "lora_down" in k or "lora_A" in k:
                sh = f.get_slice(k).get_shape()
                if len(sh) == 2:
                    ranks.add(min(sh))
    return {
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "n_keys": len(keys),
        "ranks": sorted(ranks),
        "sample_keys": keys[:6],
        "metadata_keys": list(meta.keys())[:10],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Destination directory (default: $DETANGLE_MODELS_ROOT/loras/moss_image/community_turbo)",
    )
    args = ap.parse_args()

    out_root = args.out_dir
    if out_root is None:
        models_root = os.environ.get("DETANGLE_MODELS_ROOT")
        if not models_root:
            raise RuntimeError("Set --out-dir or DETANGLE_MODELS_ROOT")
        out_root = Path(models_root) / "loras" / "moss_image" / "community_turbo"
    out_root.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    manifest: Dict[str, List[Dict]] = {}

    for repo_id, slug, max_total_gb, max_files in REPOS:
        repo_dir = out_root / slug
        repo_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== Fetching {repo_id} -> {repo_dir} ===", flush=True)
        try:
            info = api.repo_info(repo_id=repo_id, repo_type="model", files_metadata=True)
        except Exception as e:
            print(f"  [WARN] repo_info failed for {repo_id}: {e}", flush=True)
            manifest[slug] = [{"error": str(e)}]
            continue

        siblings = info.siblings or []
        candidates = []
        for s in siblings:
            fn = s.rfilename
            sz = s.size or 0
            if fn.lower().endswith(".safetensors") or fn.lower() == "readme.md":
                candidates.append((fn, sz))

        # Prefer README.md and smaller/comfyui/v2 files first if cap applies
        def sort_key(item):
            fn, sz = item
            low = fn.lower()
            if low == "readme.md":
                return (0, sz, fn)
            pref = 1
            if "comfy" in low or "v2" in low or "3step" in low or "4step" in low or "r1" in low or "r4" in low:
                pref = 0
            return (1, pref, sz, fn)

        candidates.sort(key=sort_key)
        print(f"  Found {len(candidates)} candidate files (.safetensors / README.md):", flush=True)
        for fn, sz in candidates:
            print(f"    {sz / (1024 * 1024):8.2f} MB  {fn}", flush=True)

        downloaded = []
        acc_bytes = 0
        sft_count = 0
        max_bytes = int(max_total_gb * (1024**3))

        for fn, sz in candidates:
            is_sft = fn.lower().endswith(".safetensors")
            if is_sft:
                if sft_count >= max_files:
                    print(f"  [SKIP max_files] {fn}", flush=True)
                    continue
                if acc_bytes + sz > max_bytes and sft_count > 0:
                    print(f"  [SKIP size_cap {max_total_gb}GB] {fn} ({sz / (1024**3):.2f} GB)", flush=True)
                    continue
            try:
                local_path = Path(
                    hf_hub_download(
                        repo_id=repo_id,
                        filename=fn,
                        local_dir=str(repo_dir),
                    )
                )
                rec = {"repo_id": repo_id, "filename": fn, "local_path": str(local_path)}
                if is_sft:
                    acc_bytes += local_path.stat().st_size
                    sft_count += 1
                    rec.update(inspect_safetensors(local_path))
                    print(f"  [OK] {fn} ({rec['size_mb']:.1f} MB, keys={rec['n_keys']}, ranks={rec['ranks']})", flush=True)
                else:
                    print(f"  [OK] {fn}", flush=True)
                downloaded.append(rec)
            except Exception as e:
                print(f"  [WARN] failed {fn}: {e}", flush=True)

        manifest[slug] = downloaded

    man_path = out_root / "manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2))
    print(f"\nManifest saved to {man_path}", flush=True)


if __name__ == "__main__":
    main()
