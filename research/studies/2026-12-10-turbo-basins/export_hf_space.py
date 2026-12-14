#!/usr/bin/env python3
"""Bundle a curated, self-contained Hugging Face Static Space (`sdk: static`) from the Review Deck.

Usage:
  1. Open `http://127.0.0.1:8780/review_deck.html`, use the 1-click ✓ Keep / ✕ Hide buttons (or
     Tab 5 presets) to prune any oops/off-scope suites or arms, and click `Download hf_curation.json`.
  2. Stage the clean public Space locally (ZERO automatic push!):
       python export_hf_space.py --curation /path/to/hf_curation.json --out $DETANGLE_TURBO_OUT/hf_space_staging
     Or quick-stage Core Models (Ideogram 4.6 + MiniMax-H3 + MOSS-Image) directly:
       python export_hf_space.py --core-only --out $DETANGLE_TURBO_OUT/hf_space_staging
  3. Preview locally with `python -m http.server 8782 --directory $DETANGLE_TURBO_OUT/hf_space_staging`,
     then upload to a Hugging Face Static Space whenever you're ready!
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import build_review_deck as brd
from moss_turbo_pipe import env_path


CORE_PREFIXES = ("Ideogram 4.6", "MiniMax-H3", "Pika H3", "MOSS-Image")

SPACE_README = """---
title: Turbo Shrink — Interactive A/B Deck & Methodology
emoji: ⚡
colorFrom: yellow
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
short_description: A/B wipes & 600 HD videos across 10 DiT models (Exp 0-88)
---

# ⚡ Turbo Shrink — Interactive A/B Deck & Complete Methodology (`Exp 0–88`)

Browse **82 interactive A/B Wipe / Side-by-Side / Blink suites** across **10 DiT model families**, **600 synced slow-motion video comparisons** (MiniMax-H3 `480p` & Native HD `1280×704` `Exp 83/84/87/88` Anime `12fps hold=4` + Live-Action Fantasy `24fps hold=2`, HyperFlow `14B`, LTX-2.5 `22B` Joint 2× HD), **cross-architecture speedup & compression tables**, **262 full contact sheets & MI plots**, and the **complete white-box methodology & equations** directly in `index.html`.

Supports direct deep-links from every model card in the **MATLOWAI Turbo Shrink** Hugging Face Collection:
- `#tab=t-gems` — opens the curated **💎 DeRoPE & 1-Stage Gems** showcase (`Exp 83/84/87/88` Native HD `55–70s` Anime & Live-Action Fantasy winners!)
- `#suite=<suite_id>` — jumps directly to an exact A/B Wipe slider (e.g. `#suite=ig46_exp58_sub1mb_4s`, `#suite=ig46_exp64_2s_loop_ood3`)
- `#tab=t-derope&derope=hd768` — opens the synced slow-motion HD video player
- `#tab=t-method` — opens the complete Methodology, Story & Equations reference tab
"""


def is_core_model(name: str) -> bool:
    return any(name.startswith(p) for p in CORE_PREFIXES)


def filter_manifest(
    manifest: dict[str, Any],
    hidden_suites: set[str],
    hidden_arms: set[str],
    hidden_atlas: set[str],
    core_only: bool = False,
    drop_ltx_derope: bool = False,
) -> dict[str, Any]:
    out = dict(manifest)
    out["public_mode"] = True

    kept_suites = []
    for s in manifest["suites"]:
        sid = s["id"]
        if sid in hidden_suites:
            continue
        if core_only and not is_core_model(s["model"]):
            continue
        kept_arms = [a for a in s["arms"] if f"{sid}:{a['arm']}" not in hidden_arms]
        if len(kept_arms) < 1:
            continue
        arm_keys = {a["arm"] for a in kept_arms}
        new_imgs = {
            pid: {ak: cols for ak, cols in amap.items() if ak in arm_keys}
            for pid, amap in s["images"].items()
        }
        ns = dict(s)
        ns["arms"] = kept_arms
        ns["images"] = new_imgs
        if ns.get("default_a") not in arm_keys:
            ns["default_a"] = kept_arms[0]["arm"]
        if ns.get("default_b") not in arm_keys:
            ns["default_b"] = kept_arms[min(1, len(kept_arms) - 1)]["arm"]
        kept_suites.append(ns)

    kept_suite_ids = {s["id"] for s in kept_suites}
    kept_models = ["All Models"] + sorted({s["model"] for s in kept_suites})
    kept_classes = ["All Classes"] + [c for c in manifest["exp_classes"] if c != "All Classes" and any(s["exp_class"] == c for s in kept_suites)]

    kept_atlas = []
    for r in manifest["atlas_rows"]:
        if r["id"] in hidden_atlas:
            continue
        if core_only and not (is_core_model(r["model"]) or r["model"].startswith("All ")):
            continue
        kept_atlas.append(r)

    kept_speed = [
        r for r in manifest["speedup_rows"]
        if (not r.get("suite") or r["suite"] in kept_suite_ids)
        and (not core_only or is_core_model(r["model"]) or r["model"].startswith("DeTangle"))
    ]

    derope = manifest.get("derope_video")
    if derope and (core_only or drop_ltx_derope):
        new_dr = dict(derope)
        new_dr["prompts"] = {
            pk: pv for pk, pv in derope.get("prompts", {}).items()
            if "ltx25" not in pk
        }
        derope = new_dr

    out["models"] = kept_models
    out["exp_classes"] = kept_classes
    out["suites"] = kept_suites
    out["atlas_rows"] = kept_atlas
    out["speedup_rows"] = kept_speed
    out["derope_video"] = derope
    return out


MEDIA_EXTS = (".mp4", ".png", ".jpg", ".jpeg", ".webp", ".gif")


def collect_referenced_files(manifest: dict[str, Any]) -> set[str]:
    refs: set[str] = set()

    def _walk(obj: Any) -> None:
        if isinstance(obj, dict):
            for v in obj.values():
                _walk(v)
        elif isinstance(obj, list):
            for v in obj:
                _walk(v)
        elif isinstance(obj, str) and not obj.startswith(("http://", "https://", "/")):
            if obj.lower().endswith(MEDIA_EXTS):
                refs.add(obj)

    _walk(manifest)
    return refs


def rewrite_media_urls(obj: Any, media_base_url: str) -> Any:
    base = media_base_url.rstrip("/") + "/"
    if isinstance(obj, dict):
        return {k: rewrite_media_urls(v, media_base_url) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rewrite_media_urls(v, media_base_url) for v in obj]
    if isinstance(obj, str) and not obj.startswith(("http://", "https://", "/")):
        if obj.lower().endswith(MEDIA_EXTS):
            return base + obj.lstrip("/")
    return obj


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage a curated Hugging Face Static Space bundle locally.")
    parser.add_argument("--curation", type=str, default="", help="Path to hf_curation.json downloaded from Review Deck Tab 5")
    parser.add_argument("--core-only", action="store_true", help="Keep only Core Models (Ideogram 4.6, MiniMax-H3, MOSS-Image)")
    parser.add_argument("--out", type=str, default="", help="Output staging directory (defaults to $DETANGLE_TURBO_OUT/hf_space_staging)")
    parser.add_argument("--media-out", type=str, default="", help="Optional separate directory for media files (e.g. companion HF Dataset to keep Static Space < 1 GB)")
    parser.add_argument("--media-base-url", type=str, default="", help="Optional CDN base URL prefix for all media paths in index.html (e.g. https://huggingface.co/datasets/MATLOWAI/turbo-shrink-media/resolve/main)")
    parser.add_argument("--hardlink", action="store_true", help="Use hardlinks instead of copies (instant on same filesystem; safe for git/hf upload)")
    args = parser.parse_args()

    out_root = env_path("DETANGLE_TURBO_OUT")
    stage_dir = Path(args.out) if args.out else (out_root / "hf_space_staging")
    media_dir = Path(args.media_out) if args.media_out else stage_dir

    hidden_suites: set[str] = set()
    hidden_arms: set[str] = set()
    hidden_atlas: set[str] = set()
    if args.curation:
        cur = json.loads(Path(args.curation).read_text(encoding="utf-8"))
        hidden_suites = set(cur.get("hidden_suites", []))
        hidden_arms = set(cur.get("hidden_arms", []))
        hidden_atlas = set(cur.get("hidden_atlas", []))

    full_manifest = brd.build_manifest(out_root)
    pub_manifest = filter_manifest(
        full_manifest,
        hidden_suites=hidden_suites,
        hidden_arms=hidden_arms,
        hidden_atlas=hidden_atlas,
        core_only=args.core_only,
    )
    refs = collect_referenced_files(pub_manifest)

    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    if media_dir != stage_dir:
        if media_dir.exists():
            shutil.rmtree(media_dir)
        media_dir.mkdir(parents=True, exist_ok=True)

    missing: list[str] = []
    total_bytes = 0
    for rel in sorted(refs):
        src = out_root / rel
        if not src.is_file():
            missing.append(rel)
            continue
        dst = media_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if args.hardlink:
            dst.hardlink_to(src)
        else:
            shutil.copy2(src, dst)
        total_bytes += src.stat().st_size

    assert not missing, f"Missing referenced media files: {missing[:10]}"

    render_manifest = (
        rewrite_media_urls(pub_manifest, args.media_base_url)
        if args.media_base_url
        else pub_manifest
    )
    html_out = brd.HTML_TEMPLATE.replace("__MANIFEST__", json.dumps(render_manifest))
    (stage_dir / "index.html").write_text(html_out, encoding="utf-8")
    (stage_dir / "README.md").write_text(SPACE_README, encoding="utf-8")

    print(
        f"[HF SPACE STAGED] {stage_dir} (media -> {media_dir})\n"
        f"  Suites: {len(pub_manifest['suites'])} across {len(pub_manifest['models'])-1} models\n"
        f"  Atlas sheets/plots: {len(pub_manifest['atlas_rows'])}\n"
        f"  DeRoPE scenes: {len(pub_manifest['derope_video']['prompts']) if pub_manifest.get('derope_video') else 0}\n"
        f"  Media files staged: {len(refs)} ({total_bytes / 1e6:.1f} MB) | missing=0 | base_url={args.media_base_url or '(relative)'}\n"
        f"  Ready for local preview or `hf upload` when approved!"
    )


if __name__ == "__main__":
    main()
