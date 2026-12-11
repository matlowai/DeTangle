#!/usr/bin/env python3
"""DeTangle Turbo Basins offline CLI: minimal Rank-1 pruner, MI inspector, and Basin Dial compiler.

Runs cleanly on CPU (with thin-QR exact SVD, no GPU needed):

  # 1. Export a minimal Rank-1 pruned Turbo LoRA (e.g. 1.13 GB -> 1.79-4.4 MB on MOSS, 1.87 GB -> 3.91 MB on H3)
  python turbo_basin_cli.py prune-r1 --in <lora.safetensors> --out <out.safetensors> \
      --family moss --rank 1 --min-block 21 --dtype fp32

  # 2. Compile a canonical `dials_basin_v1` .basin.safetensors for ComfyUI Basin Dial Rack
  python turbo_basin_cli.py compile-basin --from-atlas <atlas_stats.safetensors> \
      --blocks 26,30,34 --k 8 --out <moss_b26_30_34.basin.safetensors>

  python turbo_basin_cli.py compile-basin --from-cross-turbo <cross_turbo_basins.safetensors> \
      --out <moss_b34_cross_turbo.basin.safetensors>

  # 3. Inspect any MOSS-Image or MiniMax H3 Turbo LoRA via zero-sampling weight-space MI
  python turbo_basin_cli.py inspect-mi --in <lora.safetensors> --family auto
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


MOSS_KEY_RE = re.compile(
    r"^(?:(?:diffusion_model|transformer|model)\.)?layers\.(\d+)\.proj\."
    r"(q|k|v|qkv|o|ffn_up_gate|ffn_down)\.(lora_down|lora_up|lora_A|lora_B)\.weight$"
)
MOSS_KOHYA_RE = re.compile(
    r"^lora_unet_layers_(\d+)_proj_(q|k|v|qkv|o|ffn_up_gate|ffn_down)\.(lora_down|lora_up)\.weight$"
)
H3_KEY_RE = re.compile(
    r"^(?:(?:diffusion_model|transformer|model)\.)?blocks\.(\d+)\."
    r"(attn\.(?:qkv_proj|out_proj)|mlp\.(?:fc1|fc2))\.(lora_down|lora_up|lora_A|lora_B)\.weight$"
)
KREA2_KEY_RE = re.compile(
    r"^(?:(?:diffusion_model|transformer|model)\.)?blocks\.(\d+)\."
    r"(attn\.(?:wq|wk|wv|wo|gate)|mlp\.(?:gate|up|down))\.(lora_down|lora_up|lora_A|lora_B)\.weight$"
)
WAN_KEY_RE = re.compile(
    r"^(?:(?:diffusion_model|transformer|model)\.)?blocks\.(\d+)\."
    r"((?:self_attn|cross_attn)\.(?:q|k|v|o)|ffn\.(?:0|2))\.(lora_down|lora_up|lora_A|lora_B)\.weight$"
)
QWEN_KEY_RE = re.compile(
    r"^(?:(?:diffusion_model|transformer|model)\.)?transformer_blocks\.(\d+)\."
    r"(attn\.(?:to_q|to_k|to_v|to_out\.0|add_q_proj|add_k_proj|add_v_proj|to_add_out)|"
    r"(?:img_mlp|txt_mlp)\.net\.(?:0\.proj|2))\.(lora_down|lora_up|lora_A|lora_B)\.weight$"
)
IG46_KEY_RE = re.compile(
    r"^(?:(?:diffusion_model|transformer|model)\.)?layers\.(\d+)\."
    r"(adaln_modulation|attention\.(?:qkv|o|to_q|to_k|to_v|to_out\.0)|feed_forward\.w[123])\."
    r"(lora_down|lora_up|lora_A|lora_B)\.weight$"
)

MOSS_PROJS = {"all": {"q", "k", "v", "qkv", "o", "ffn_up_gate", "ffn_down"},
              "ffn_only": {"ffn_up_gate", "ffn_down"},
              "attn_only": {"q", "k", "v", "qkv", "o"}}
H3_PROJS = {"all": {"attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"},
            "ffn_only": {"mlp.fc1", "mlp.fc2"},
            "attn_only": {"attn.qkv_proj", "attn.out_proj"}}
KREA2_PROJS = {"all": {"attn.wq", "attn.wk", "attn.wv", "attn.wo", "attn.gate", "mlp.gate", "mlp.up", "mlp.down"},
               "ffn_only": {"mlp.gate", "mlp.up", "mlp.down"},
               "attn_only": {"attn.wq", "attn.wk", "attn.wv", "attn.wo", "attn.gate"}}
WAN_PROJS = {"all": {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
                     "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o", "ffn.0", "ffn.2"},
             "ffn_only": {"ffn.0", "ffn.2"},
             "attn_only": {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
                           "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o"}}
QWEN_PROJS = {"all": {"attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0",
                      "attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj", "attn.to_add_out",
                      "img_mlp.net.0.proj", "img_mlp.net.2", "txt_mlp.net.0.proj", "txt_mlp.net.2"},
              "ffn_only": {"img_mlp.net.0.proj", "img_mlp.net.2", "txt_mlp.net.0.proj", "txt_mlp.net.2"},
              "attn_only": {"attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0",
                            "attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj", "attn.to_add_out"}}
IG46_PROJS = {"all": {"adaln_modulation", "attention.qkv", "attention.o", "attention.to_q", "attention.to_k",
                      "attention.to_v", "attention.to_out.0", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3"},
              "ffn_only": {"feed_forward.w1", "feed_forward.w2", "feed_forward.w3"},
              "attn_only": {"adaln_modulation", "attention.qkv", "attention.o", "attention.to_q", "attention.to_k",
                            "attention.to_v", "attention.to_out.0"}}
FAMILY_PROJS = {"moss": MOSS_PROJS, "h3": H3_PROJS, "krea2": KREA2_PROJS, "wan": WAN_PROJS, "qwen": QWEN_PROJS, "ig46": IG46_PROJS}
FAMILY_LABELS = {"moss": "MOSS-Image", "h3": "MiniMax H3", "krea2": "Krea 2", "wan": "Wan 14B", "qwen": "Qwen-Image", "ig46": "Ideogram 4.6"}
FAMILY_FOCUS = {"moss": "ffn_up_gate", "h3": "mlp.fc1", "krea2": "mlp.up", "wan": "ffn.0", "qwen": "img_mlp.net.0.proj", "ig46": "adaln_modulation"}


def _match_family(k: str, family: str):
    if family == "moss":
        return MOSS_KEY_RE.match(k) or MOSS_KOHYA_RE.match(k)
    if family == "h3":
        return H3_KEY_RE.match(k)
    if family == "krea2":
        return KREA2_KEY_RE.match(k)
    if family == "wan":
        return WAN_KEY_RE.match(k)
    if family == "qwen":
        return QWEN_KEY_RE.match(k)
    if family == "ig46":
        return IG46_KEY_RE.match(k)
    return None


def detect_lora_family(keys: list[str]) -> str:
    counts = {fam: sum(1 for k in keys if _match_family(k, fam)) for fam in ("moss", "h3", "krea2", "wan", "qwen", "ig46")}
    best = max(counts, key=lambda f: counts[f])
    if counts[best] == 0:
        raise ValueError("Could not detect MOSS-Image, MiniMax H3, Krea 2, Wan, Qwen-Image, or Ideogram 4.6 LoRA keys")
    return best


def qr_svd_exact(B: torch.Tensor, A: torch.Tensor, scale: float):
    """Exact thin-QR SVD of scale * (B @ A); returns (U, S, Vh) where B @ A * scale == (U * S) @ Vh."""
    Bf = B.float()
    Af = A.float()
    qb, rb = torch.linalg.qr(Bf, mode="reduced")
    qa, ra = torch.linalg.qr(Af.T, mode="reduced")
    core = (rb @ ra.T) * float(scale)
    u_c, s, vh_c = torch.linalg.svd(core, full_matrices=False)
    U = qb @ u_c
    Vh = vh_c @ qa.T
    return U, s, Vh


def parse_pairs(path: str, family: str):
    with safe_open(path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
    if family == "auto":
        family = detect_lora_family(keys)
    key_set = set(keys)
    grouped: dict[tuple[int, str], dict[str, str]] = {}
    for k in keys:
        m = _match_family(k, family)
        if not m:
            continue
        b, proj, kind = int(m.group(1)), m.group(2), m.group(3)
        slot = "A" if kind in ("lora_down", "lora_A") else "B"
        entry = grouped.setdefault((b, proj), {})
        entry[slot] = k
        entry["style"] = "peft" if kind in ("lora_A", "lora_B") else "kohya"
        prefix = k.rsplit(".", 2)[0]
        if f"{prefix}.alpha" in key_set:
            entry["alpha"] = f"{prefix}.alpha"
    pairs = {k: v for k, v in sorted(grouped.items()) if "A" in v and "B" in v}
    return family, pairs


def cmd_prune_r1(args):
    family, pairs = parse_pairs(args.input, args.family)
    allowed = FAMILY_PROJS[family][args.proj_mode]
    out_dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16

    out_tensors: dict[str, torch.Tensor] = {}
    retained_energies: list[float] = []
    kept = 0
    total_src_bytes = os.path.getsize(args.input)

    with safe_open(args.input, framework="pt", device="cpu") as f:
        for (b, proj), spec in pairs.items():
            if b < args.min_block:
                continue
            if args.max_block >= 0 and b > args.max_block:
                continue
            if proj not in allowed:
                continue
            A = f.get_tensor(spec["A"]).float()
            B = f.get_tensor(spec["B"]).float()
            r_in = A.shape[0]
            scale = float(f.get_tensor(spec["alpha"]).item()) / r_in if "alpha" in spec else 1.0
            U, s, Vh = qr_svd_exact(B, A, scale)
            k = min(int(args.rank), int(s.numel()))
            e_tot = float((s * s).sum().item())
            e_kept = float((s[:k] * s[:k]).sum().item())
            retained_energies.append(e_kept / e_tot if e_tot > 0 else 1.0)

            sqrt_s = s[:k].clamp_min(0.0).sqrt()
            B_out = (U[:, :k] * sqrt_s.unsqueeze(0)).to(out_dtype).contiguous()
            A_out = (sqrt_s.unsqueeze(1) * Vh[:k, :]).to(out_dtype).contiguous()

            fmt = spec["style"] if args.format == "auto" else args.format
            if family == "moss":
                pfx = f"diffusion_model.layers.{b}.proj.{proj}"
            elif family == "qwen":
                pfx = f"transformer_blocks.{b}.{proj}"
            else:
                pfx = f"diffusion_model.blocks.{b}.{proj}"
            if fmt == "peft":
                out_tensors[f"{pfx}.lora_A.weight"] = A_out
                out_tensors[f"{pfx}.lora_B.weight"] = B_out
            else:
                out_tensors[f"{pfx}.lora_down.weight"] = A_out
                out_tensors[f"{pfx}.lora_up.weight"] = B_out
            out_tensors[f"{pfx}.alpha"] = torch.tensor(float(k), dtype=torch.float32)
            kept += 1

    if kept == 0:
        raise RuntimeError("No layers survived pruning filters")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    mean_ret = sum(retained_energies) / len(retained_energies)
    meta = {
        "tool": "detangle_turbo_basin_cli",
        "source_file": os.path.basename(args.input),
        "model_family": FAMILY_LABELS[family],
        "rank": str(args.rank),
        "min_block": str(args.min_block),
        "max_block": str(args.max_block),
        "proj_mode": args.proj_mode,
        "dtype": args.dtype,
        "kept_layers": str(kept),
        "mean_retained_energy": f"{mean_ret:.5f}",
    }
    tmp = args.out + ".tmp"
    save_file(out_tensors, tmp, metadata=meta)
    os.replace(tmp, args.out)
    out_bytes = os.path.getsize(args.out)
    print(
        f"Exported {args.out}: {kept}/{len(pairs)} layers | rank={args.rank} | blocks>={args.min_block} | "
        f"proj={args.proj_mode} | {args.dtype} | mean E_retained={mean_ret:.4f} | "
        f"{total_src_bytes/(1024*1024):.1f} MB -> {out_bytes/(1024*1024):.2f} MB ({total_src_bytes/max(out_bytes,1):.1f}x)"
    )


def _ortho_pca_spatial(samples: torch.Tensor, mu: torch.Tensor | None, k: int):
    """Compute top-k principal directions of spatial samples [N, G*G, D], orthogonalized against mu."""
    N, S, D = samples.shape
    X = samples.float().reshape(N, S * D)
    X = X - X.mean(dim=0, keepdim=True)
    if mu is not None:
        m = mu.float().reshape(-1)
        mn = float(m.norm().item())
        if mn > 1e-8:
            u_mu = m / mn
            X = X - (X @ u_mu).unsqueeze(1) * u_mu.unsqueeze(0)
    # Thin SVD on [N, S*D] (N <= 256, super fast on CPU!)
    _, s, vh = torch.linalg.svd(X, full_matrices=False)
    k_use = min(int(k), vh.shape[0])
    basis = vh[:k_use].reshape(k_use, S, D).contiguous()
    stds = (s[:k_use] / math.sqrt(max(N - 1, 1))).contiguous()
    return basis, stds


def _ortho_eigh_channel(cov: torch.Tensor, mu: torch.Tensor | None, k: int):
    """Top-k eigenvectors of channel covariance [D, D], projected orthogonal to mu."""
    C = cov.float()
    if mu is not None:
        m = mu.float().reshape(-1)
        mn = float(m.norm().item())
        if mn > 1e-8:
            u = m / mn
            # P C P where P = I - u u^T
            Cu = C @ u
            C = C - torch.outer(u, Cu) - torch.outer(Cu, u) + float(u @ Cu) * torch.outer(u, u)
    C = 0.5 * (C + C.T)
    evals, evecs = torch.linalg.eigh(C)
    k_use = min(int(k), evals.numel())
    top_vals = evals[-k_use:].flip(0).clamp_min(0.0)
    top_vecs = evecs[:, -k_use:].flip(1).T.contiguous()
    return top_vecs, top_vals.sqrt().contiguous()


def cmd_compile_basin(args):
    tensors: dict[str, torch.Tensor] = {}
    blocks: list[int] = []

    if args.from_atlas:
        req_blocks = [int(x.strip()) for x in args.blocks.split(",") if x.strip()]
        with safe_open(args.from_atlas, framework="pt", device="cpu") as f:
            keys = set(f.keys())
            mu_sp4_all = f.get_tensor("mu_sp4").float() if "mu_sp4" in keys else None
            mu_ch_all = f.get_tensor("mu_ch").float() if "mu_ch" in keys else None
            cov_ch_all = f.get_tensor("cov_ch_tau").float() if "cov_ch_tau" in keys else (
                f.get_tensor("cov_ch_base").float() if "cov_ch_base" in keys else None
            )
            for b in req_blocks:
                sp_key = f"sp4_tau_b{b}" if f"sp4_tau_b{b}" in keys else f"sp4_base_b{b}"
                if sp_key not in keys:
                    raise KeyError(f"Atlas missing {sp_key}")
                samples = f.get_tensor(sp_key).float()
                mu_sp = mu_sp4_all[b] if mu_sp4_all is not None else None
                bsp, ssp = _ortho_pca_spatial(samples, mu_sp, args.k)
                tensors[f"basis_sp4_b{b}"] = bsp
                tensors[f"stds_sp4_b{b}"] = ssp
                if cov_ch_all is not None:
                    mu_c = mu_ch_all[b] if mu_ch_all is not None else None
                    bch, sch = _ortho_eigh_channel(cov_ch_all[b], mu_c, args.k)
                    tensors[f"basis_ch_b{b}"] = bch
                    tensors[f"stds_ch_b{b}"] = sch
                blocks.append(b)
        method = "counterfactual_rollout"
        collapsed = blocks[-1]
    elif args.from_cross_turbo:
        with safe_open(args.from_cross_turbo, framework="pt", device="cpu") as f:
            keys = set(f.keys())
            b = int(f.get_tensor("b_star").item()) if "b_star" in keys else int(args.blocks.split(",")[0])
            bsp = f.get_tensor("basis_sp4").float().contiguous()
            ssp = f.get_tensor("stds_sp4").float().contiguous()
            k_use = min(int(args.k), bsp.shape[0])
            tensors[f"basis_sp4_b{b}"] = bsp[:k_use].contiguous()
            tensors[f"stds_sp4_b{b}"] = ssp[:k_use].contiguous()
            blocks = [b]
        method = "cross_turbo_pca"
        collapsed = blocks[0]
    else:
        raise ValueError("Provide either --from-atlas or --from-cross-turbo")

    tensors["blocks"] = torch.tensor(blocks, dtype=torch.int64)
    meta = {
        "format": "dials_basin_v1",
        "model_family": args.model_family,
        "method": method,
        "collapsed_block": str(collapsed),
        "blocks": json.dumps(blocks),
        "axis_labels": json.dumps([f"Basin {i+1}" for i in range(args.k)]),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    save_file(tensors, tmp, metadata=meta)
    os.replace(tmp, args.out)
    kb = os.path.getsize(args.out) / 1024.0
    print(f"Compiled dials_basin_v1 -> {args.out} ({kb:.1f} KB | family={args.model_family} | method={method} | blocks={blocks})")


def cmd_inspect_mi(args):
    family, pairs = parse_pairs(args.input, args.family)
    focus_proj = FAMILY_FOCUS[family]
    rows = []
    with safe_open(args.input, framework="pt", device="cpu") as f:
        for (b, proj), spec in pairs.items():
            if proj != focus_proj:
                continue
            A = f.get_tensor(spec["A"]).float()
            B = f.get_tensor(spec["B"]).float()
            r_in = A.shape[0]
            scale = float(f.get_tensor(spec["alpha"]).item()) / r_in if "alpha" in spec else 1.0
            _, s, _ = qr_svd_exact(B, A, scale)
            e = s * s
            tot = float(e.sum().item())
            er1 = float(e[0].item() / tot) if tot > 0 else 0.0
            pr = float((tot * tot) / float((e * e).sum().item())) if tot > 0 else 0.0
            rows.append((b, r_in, er1, pr, math.sqrt(tot)))

    rows.sort()
    cliff = next((b for b, _, er1, _, _ in rows if er1 >= 0.70), rows[0][0] if rows else 0)
    print(f"=== Weight-Space MI: {os.path.basename(args.input)} ({family}, focus={focus_proj}) ===")
    print(f"Blocks={len(rows)} | Recommended min_block (E@r1 >= 0.70): B{cliff:02d}")
    for b, r_in, er1, pr, frob in rows:
        bar = "#" * int(round(er1 * 20))
        print(f"  B{b:02d} (r={r_in:3d}): E@r1={er1:.3f} | PR={pr:5.2f} | ||dW||F={frob:6.2f} | {bar}")


def cmd_remap_blocks(args):
    """Physically remap block indices in a .basin.safetensors or Kohya Basin LoRA for pruned transformers (e.g. HyperFlow 14B)."""
    dropped = sorted({int(x.strip()) for x in args.dropped_blocks.split(",") if x.strip()})
    dropped_set = set(dropped)
    if not dropped:
        raise ValueError("Provide at least one dropped block index via --dropped-blocks (e.g. 6,21,22)")

    def shift_idx(b: int) -> int | None:
        if b in dropped_set:
            return None
        return b - sum(1 for d in dropped if d < b)

    basin_re = re.compile(r"^((?:basis|stds)_(?:sp\d+|ch)_b)(\d+)$")
    lora_re = re.compile(r"^(.*?(?:blocks|layers)\.)(\d+)(\..*)$")

    out_tensors = {}
    remapped_pairs: list[tuple[int, int]] = []
    seen_pairs: set[tuple[int, int]] = set()
    with safe_open(args.input, framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        for k in f.keys():
            t = f.get_tensor(k)
            if k == "blocks":
                old_blks = [int(x) for x in t.tolist()]
                new_blks = [nb for b in old_blks if (nb := shift_idx(b)) is not None]
                out_tensors[k] = torch.tensor(new_blks, dtype=t.dtype)
                continue
            mb = basin_re.match(k)
            if mb:
                ob = int(mb.group(2))
                nb = shift_idx(ob)
                if nb is not None:
                    out_tensors[f"{mb.group(1)}{nb}"] = t
                    if (ob, nb) not in seen_pairs:
                        seen_pairs.add((ob, nb)); remapped_pairs.append((ob, nb))
                continue
            ml = lora_re.match(k)
            if ml:
                ob = int(ml.group(2))
                nb = shift_idx(ob)
                if nb is not None:
                    out_tensors[f"{ml.group(1)}{nb}{ml.group(3)}"] = t
                    if (ob, nb) not in seen_pairs:
                        seen_pairs.add((ob, nb)); remapped_pairs.append((ob, nb))
                continue
            out_tensors[k] = t

    remapped_pairs.sort()
    meta["dropped_blocks"] = json.dumps(dropped)
    meta["remapped_from"] = os.path.basename(args.input)
    if "blocks" in meta:
        meta["blocks"] = json.dumps([nb for _, nb in remapped_pairs])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    save_file(out_tensors, tmp, metadata=meta)
    os.replace(tmp, args.out)
    kb = os.path.getsize(args.out) / 1024.0
    print(f"Remapped {os.path.basename(args.input)} -> {args.out} ({kb:.1f} KB | dropped={dropped} | blocks={remapped_pairs})")


def main():
    ap = argparse.ArgumentParser(description="DeTangle Turbo Basins offline CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("prune-r1", help="Export a minimal pruned Rank-1/Rank-k Turbo LoRA")
    p1.add_argument("--in", dest="input", required=True)
    p1.add_argument("--out", required=True)
    p1.add_argument("--family", choices=["auto", "moss", "h3", "krea2", "wan", "qwen", "ig46"], default="auto")
    p1.add_argument("--rank", type=int, default=1)
    p1.add_argument("--min-block", type=int, default=21)
    p1.add_argument("--max-block", type=int, default=-1)
    p1.add_argument("--proj-mode", choices=["all", "ffn_only", "attn_only"], default="all")
    p1.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    p1.add_argument("--format", choices=["auto", "kohya", "peft"], default="auto")
    p1.set_defaults(func=cmd_prune_r1)

    p2 = sub.add_parser("compile-basin", help="Compile a dials_basin_v1 .basin.safetensors file")
    p2.add_argument("--from-atlas", default="")
    p2.add_argument("--from-cross-turbo", default="")
    p2.add_argument("--blocks", default="26,30,34")
    p2.add_argument("--k", type=int, default=8)
    p2.add_argument("--model-family", default="MOSS-Image")
    p2.add_argument("--out", required=True)
    p2.set_defaults(func=cmd_compile_basin)

    p3 = sub.add_parser("inspect-mi", help="Zero-sampling weight-space MI block profile")
    p3.add_argument("--in", dest="input", required=True)
    p3.add_argument("--family", choices=["auto", "moss", "h3", "krea2", "wan", "qwen", "ig46"], default="auto")
    p3.set_defaults(func=cmd_inspect_mi)

    p4 = sub.add_parser("remap-blocks", help="Remap block indices in a .basin.safetensors or Basin LoRA for pruned transformers")
    p4.add_argument("--in", dest="input", required=True)
    p4.add_argument("--out", required=True)
    p4.add_argument("--dropped-blocks", required=True, help="Comma-separated dropped block indices (e.g. 6,21,22 for HyperFlow 14B)")
    p4.set_defaults(func=cmd_remap_blocks)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
