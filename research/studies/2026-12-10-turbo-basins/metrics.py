"""Evaluation metrics and contact-sheet helpers for the Turbo Basins study.

Metrics:
  - DINOv2 pairwise diversity (mean pairwise cosine distance x 100, ReDiverse scale)
  - Vendi score on the DINOv2 cosine similarity kernel (effective number of distinct modes)
  - Sharpness proxy (Laplacian RMS and high-frequency luminance energy)
  - MOSS vertical color-banding fingerprint (`local_score`) and orientation-free
    high-frequency chroma power (`hf_chroma_power`) adapted from MOSS-DeBand.
"""

from __future__ import annotations

import glob
import math
import os
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


CYCLES = 48  # MOSS-Image SFT stripe band (~48 cycles across image width)


def _resolve_dino_path() -> str:
    env = os.environ.get("DETANGLE_DINO_PATH")
    if env:
        return env
    hf_home = os.environ.get("HF_HOME", "")
    if hf_home:
        snaps = sorted(glob.glob(os.path.join(hf_home, "hub", "models--facebook--dinov2-base", "snapshots", "*")))
        if snaps:
            return snaps[0]
    return "facebook/dinov2-base"


class DinoScorer:
    def __init__(self, device: str = "cuda:0", model_path: str | None = None):
        from transformers import AutoImageProcessor, AutoModel

        path = model_path or _resolve_dino_path()
        local_only = os.path.isdir(path)
        self.device = device
        self.proc = AutoImageProcessor.from_pretrained(path, local_files_only=local_only)
        self.model = AutoModel.from_pretrained(path, local_files_only=local_only).to(device).eval()

    @torch.inference_mode()
    def embed_images(self, images: Sequence[Image.Image], batch_size: int = 16, return_patches: bool = False):
        cls_outs, patch_outs = [], []
        for i in range(0, len(images), batch_size):
            batch = [im.convert("RGB") for im in images[i:i + batch_size]]
            inp = self.proc(images=batch, return_tensors="pt")
            inp = {k: v.to(self.device) for k, v in inp.items()}
            hs = self.model(**inp).last_hidden_state.float()
            cls_outs.append(torch.nn.functional.normalize(hs[:, 0], dim=-1).cpu())
            if return_patches:
                patch_outs.append(torch.nn.functional.normalize(hs[:, 1:], dim=-1).cpu())
        cls_t = torch.cat(cls_outs, dim=0)
        if return_patches:
            return cls_t, torch.cat(patch_outs, dim=0)
        return cls_t

    def embed(self, images: Sequence[Image.Image], batch_size: int = 16) -> torch.Tensor:
        return self.embed_images(images, batch_size=batch_size, return_patches=False)

    def embed_cls_and_patches(self, images: Sequence[Image.Image], batch_size: int = 16) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.embed_images(images, batch_size=batch_size, return_patches=True)

    def embed_paths(self, paths: Sequence[str | Path], batch_size: int = 16, return_patches: bool = False):
        ims = [Image.open(p).convert("RGB") for p in paths]
        return self.embed_images(ims, batch_size=batch_size, return_patches=return_patches)


def pairwise_patch_layout_div(patches: torch.Tensor) -> float:
    """Spatial-layout diversity: mean pairwise (1 - per-patch cosine) x 100 on [N, P, D] normalized patch tokens."""
    n = patches.shape[0]
    if n < 2:
        return 0.0
    p = patches.shape[1]
    sim = torch.einsum("ipd,jpd->ij", patches.float(), patches.float()) / p
    triu = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
    return float((1.0 - sim[triu].clamp(-1.0, 1.0)).mean().item()) * 100.0


def structural_and_color_div(paths: Sequence[Image.Image | str | Path]) -> Tuple[float, float]:
    """Return (lum_struct_div, color_hist_div) separating framing/lighting layout from palette shift."""
    lums, hists = [], []
    for p in paths:
        im = p.convert("RGB") if isinstance(p, Image.Image) else Image.open(p).convert("RGB")
        small = np.asarray(im.resize((16, 16), Image.Resampling.BILINEAR), dtype=np.float32)
        lum = (0.299 * small[..., 0] + 0.587 * small[..., 1] + 0.114 * small[..., 2]).reshape(-1)
        lum = lum - lum.mean()
        lum = lum / max(float(np.linalg.norm(lum)), 1e-6)
        lums.append(lum)
        arr = np.asarray(im.resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        h = np.concatenate([np.histogram(arr[..., c], bins=16, range=(0.0, 1.0), density=True)[0] for c in range(3)])
        h = h / max(float(np.linalg.norm(h)), 1e-6)
        hists.append(h)
    n = len(paths)
    if n < 2:
        return 0.0, 0.0
    L = np.stack(lums, axis=0)
    H = np.stack(hists, axis=0)
    iu = np.triu_indices(n, k=1)
    lum_div = float((1.0 - np.clip((L @ L.T)[iu], -1.0, 1.0)).mean()) * 100.0
    col_div = float((1.0 - np.clip((H @ H.T)[iu], -1.0, 1.0)).mean()) * 100.0
    return lum_div, col_div


def pairwise_dino_diversity(embs: torch.Tensor) -> Tuple[float, float]:
    """Return (mean_pairwise_distance_x100, vendi_score) for L2-normalized embeddings [N, D]."""
    n = embs.shape[0]
    if n < 2:
        return 0.0, 1.0
    sim = (embs.double() @ embs.double().T).clamp(-1.0, 1.0)
    triu = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
    mean_dist = float((1.0 - sim[triu]).mean().item()) * 100.0
    evals = torch.linalg.eigvalsh(sim / n).clamp_min(0.0)
    evals = evals[evals > 1e-12]
    vendi = float(torch.exp(-(evals * torch.log(evals)).sum()).item())
    return mean_dist, vendi


def pairwise_cosine_div(embs: torch.Tensor) -> float:
    return pairwise_dino_diversity(embs)[0]


def vendi_score(embs: torch.Tensor) -> float:
    return pairwise_dino_diversity(embs)[1]


def mean_cosine_drift(embs_a: torch.Tensor, embs_b: torch.Tensor) -> float:
    """Mean matched-seed (1 - cosine) x 100 between two [N, D] L2-normalized embedding batches."""
    cos = (embs_a.double() * embs_b.double()).sum(dim=-1).clamp(-1.0, 1.0)
    return float((1.0 - cos).mean().item()) * 100.0


def sharpness_metrics(img: Image.Image | str | Path) -> Dict[str, float]:
    """Luminance Laplacian RMS (edge crispness) and RGB std (contrast)."""
    im = Image.open(img).convert("RGB") if not isinstance(img, Image.Image) else img.convert("RGB")
    a = np.asarray(im, dtype=np.float32)
    lum = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    lap = (
        -4.0 * lum[1:-1, 1:-1]
        + lum[:-2, 1:-1] + lum[2:, 1:-1]
        + lum[1:-1, :-2] + lum[1:-1, 2:]
    )
    val = float(np.sqrt(np.mean(lap * lap)))
    return {
        "lap_rms": val,
        "laplacian_rms": val,
        "rgb_std": float(a.std()),
    }


def banding_local_score(img: Image.Image | str | Path, wobble: int = 6) -> float:
    """Near-vertical opponent-color stripe score at ~48 cycles/width (~1.0 = clean)."""
    im = Image.open(img).convert("RGB") if not isinstance(img, Image.Image) else img.convert("RGB")
    a = np.asarray(im, dtype=np.float32)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    W = a.shape[1]
    prof = 0.0
    for ch in (R - G, B - (R + G) / 2.0):
        F = np.abs(np.fft.fft2(ch - ch.mean()))
        prof = prof + np.concatenate([F[:wobble + 1], F[-wobble:]], axis=0).sum(0)[:W // 2]
    k0 = round(CYCLES * W / a.shape[1])
    peak = prof[k0 - 1:k0 + 2].max()
    ring = np.r_[prof[k0 - 12:k0 - 2], prof[k0 + 3:k0 + 13]]
    return float(peak / max(float(np.median(ring)), 1e-12))


def hf_chroma_power(img: Image.Image | str | Path) -> float:
    """Orientation-free high-frequency opponent-chroma power (periods < 40 px, center 512 crop)."""
    im = Image.open(img).convert("RGB") if not isinstance(img, Image.Image) else img.convert("RGB")
    a = np.asarray(im, dtype=np.float32)
    H, W = a.shape[:2]
    sz = min(512, H, W)
    y0, x0 = (H - sz) // 2, (W - sz) // 2
    a = a[y0:y0 + sz, x0:x0 + sz]
    win = np.outer(np.hanning(sz), np.hanning(sz))
    k = np.hypot(*np.meshgrid(np.fft.fftfreq(sz) * sz, np.fft.fftfreq(sz) * sz))
    total = 0.0
    for ch in (a[..., 0] - a[..., 1], a[..., 2] - (a[..., 0] + a[..., 1]) / 2.0):
        total += float((np.abs(np.fft.fft2((ch - ch.mean()) * win)) ** 2)[k >= sz / 40.0].sum())
    return total


def make_contact_sheet(
    rows,
    col_labels_or_row_labels,
    out_path_or_col_labels,
    out_path_opt=None,
    tile_size: int = 256,
    title: str = "",
    thumb: int | None = None,
) -> Path:
    """Render a labelled grid supporting both `(rows_tuples, col_labels, out_path)` and `(rows_imgs, row_labels, col_labels, out_path)`."""
    if thumb is not None:
        tile_size = thumb
    if out_path_opt is not None:
        paired_rows = list(zip(col_labels_or_row_labels, rows))
        col_labels = out_path_or_col_labels
        out_path = out_path_opt
    else:
        paired_rows = list(rows)
        col_labels = col_labels_or_row_labels
        out_path = out_path_or_col_labels
    n_rows = len(paired_rows)
    n_cols = len(col_labels)
    pad = 8
    left_w = 240
    top_h = 56 if title else 30
    W = left_w + n_cols * (tile_size + pad) + pad
    H = top_h + n_rows * (tile_size + pad) + pad
    canvas = Image.new("RGB", (W, H), (18, 18, 20))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    if title:
        draw.text((pad, 8), title, fill=(240, 240, 245), font=font)
    for c, lbl in enumerate(col_labels):
        x = left_w + c * (tile_size + pad) + 4
        draw.text((x, top_h - 18), lbl, fill=(190, 195, 205), font=font)
    for r, (row_lbl, imgs) in enumerate(paired_rows):
        y = top_h + r * (tile_size + pad)
        draw.text((8, y + tile_size // 2 - 12), row_lbl, fill=(235, 235, 240), font=font)
        for c, src in enumerate(imgs):
            im = Image.open(src).convert("RGB") if not isinstance(src, Image.Image) else src.convert("RGB")
            im = im.resize((tile_size, tile_size), Image.Resampling.LANCZOS)
            x = left_w + c * (tile_size + pad)
            canvas.paste(im, (x, y))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, quality=92)
    return out
