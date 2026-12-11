"""In-process MOSS-Image Turbo research pipeline with dynamic FP32 LoRA, AdaLN split, & block hooks.

Environment variables (no hardcoded local paths):
  DETANGLE_COMFYUI      Path to ComfyUI checkout containing `comfy/ldm/moss_image/model.py`
  DETANGLE_MODELS_ROOT  Root containing `diffusion_models/moss_image/`, `loras/moss_image/`,
                        `text_encoders/moss_image/`, and `vae/`
  DETANGLE_TURBO_OUT    Output root for renders, metrics, and cached probes

Key design choices verified against ComfyUI's `MOSSImage` (`comfy/ldm/moss_image/model.py`):
  1. `proj["ffn_down"]` is invoked via `comfy.ops.linear_input_act(..., "situ")`, which bypasses
     `nn.Module.__call__` on `QuantizedTensor` weights unless `comfy_force_forward = True`.
     We set `comfy_force_forward = True` whenever dynamic LoRA hooks are attached so all 6
     projections (`q, k, v, o, ffn_up_gate, ffn_down`) fire cleanly in FP32.
  2. Dynamic FP32 LoRA hooks avoid INT8 re-quantization noise on `int8_convrot` checkpoints and
     allow 0 ms switching across per-step, per-block, per-projection, per-rank (`R1`, `R2..4`,
     `R2..128`), and exact AdaLN Term-1/Term-2 interventions.
  3. Block hooks use `("single_block", i)` and always `.clone()` image rows `[:, :H*W]` before
     `original_block` because `MOSSImage.Block` updates the residual stream in place.
"""

from __future__ import annotations

import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image


def env_path(name: str) -> Path:
    val = os.environ.get(name)
    if not val:
        raise RuntimeError(f"Required environment variable {name} is not set")
    return Path(val)


@dataclass
class AdalnSplitSpec:
    """Exact algebraic decomposition of a LoRA delta on AdaLN-modulated inputs on gated steps.

    For `q, k, v` (receiving `shift1`) and `ffn_up_gate` (receiving `shift2`):
      h_img = shift(sigma) + mean_img(h_img - shift) + dev_img(h_img - shift)
      delta = U_s @ [alpha_shift*(V^T shift) + alpha_mean*(V^T mean) + alpha_dev*(V^T dev)]
    Setting all alphas to 1.0 is algebraically identical to the unmodified LoRA output.
    """

    alpha_shift: float = 1.0
    alpha_mean: float = 1.0
    alpha_dev: float = 1.0
    alpha_txt: float = 1.0
    # How to treat non-AdaLN projections (`o`, `ffn_down`):
    #   If `split_o_ffndown` is True, splits their image tokens into `alpha_mean * mean + alpha_dev * dev`.
    #   Otherwise scales them uniformly by `alpha_other`.
    split_o_ffndown: bool = False
    alpha_other: float = 1.0
    min_block: int = 21
    rank_mode: str = "r1"  # usually "r1" or "all"


@dataclass
class LoraPolicy:
    """Per-step / per-block / per-rank / AdaLN-split gating policy for an SVD-factored MOSS LoRA."""

    name: str = "full"
    # Default scale on steps >= gate_steps
    late_scale: float = 1.0
    late_rank_max: Optional[int] = None  # None = full rank
    # Gated early steps: step_idx < gate_steps
    gate_steps: int = 1
    early_scale_front: float = 1.0       # blocks < split_block
    early_scale_back: float = 1.0        # blocks >= split_block
    split_block: int = 21
    # Rank filtering on gated early steps:
    #   "all", "r1", "r4", "drop_r1", "r2_4", "flip_r24", "none"
    early_rank_mode_front: str = "all"
    early_rank_mode_back: str = "all"
    # Optional CFG override for gated early steps
    early_cfg: Optional[float] = None
    # Optional per-block custom callback: (step_idx, block_idx, proj) -> (scale, rank_mode)
    custom_fn: Optional[Callable[[int, int, str], Tuple[float, str]]] = None
    # Optional exact AdaLN Term-1 / Term-2 split active on step_idx < gate_steps
    adaln_split: Optional[AdalnSplitSpec] = None
    # Optional secondary scale on R2..end when adaln_split operates on R1
    adaln_residual_scale: float = 1.0


def _parse_lora_sd(sd: Dict[str, torch.Tensor], n_blocks: int = 42) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]]:
    """Universal MOSS LoRA parser supporting Kohya (`lora_down`/`lora_up`), PEFT (`lora_A`/`lora_B`),
    `diffusion_model.layers.N.proj.P` or `layers.N.proj.P`, and fused `qkv` slicing.
    """
    projs = ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")
    by_mod: Dict[Tuple[int, str], Dict[str, torch.Tensor]] = {}
    pat = re.compile(r"(?:^|\.)layers\.(\d+)\.proj\.(qkv|q|k|v|o|ffn_up_gate|ffn_down)\.(lora_down\.weight|lora_up\.weight|lora_A\.weight|lora_B\.weight|alpha)$")
    pat_kohya = re.compile(r"lora_unet_layers_(\d+)_proj_(qkv|q|k|v|o|ffn_up_gate|ffn_down)\.(lora_down\.weight|lora_up\.weight|alpha)$")

    for k, v in sd.items():
        m = pat.search(k) or pat_kohya.search(k)
        if not m:
            continue
        b = int(m.group(1))
        p = m.group(2)
        kind = m.group(3)
        slot = by_mod.setdefault((b, p), {})
        if kind in ("lora_down.weight", "lora_A.weight"):
            slot["down"] = v
        elif kind in ("lora_up.weight", "lora_B.weight"):
            slot["up"] = v
        elif kind == "alpha":
            slot["alpha"] = v

    parsed: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]] = {}
    for b in range(n_blocks):
        if (b, "qkv") in by_mod and (b, "q") not in by_mod:
            slot = by_mod[(b, "qkv")]
            A = slot["down"]
            B = slot["up"]
            alpha = float(slot["alpha"].item()) if "alpha" in slot else float(A.shape[0])
            chunks = B.chunk(3, dim=0)
            for p, Bc in zip(("q", "k", "v"), chunks):
                parsed[(b, p)] = (A, Bc, alpha)
        for p in projs:
            if (b, p) in by_mod:
                slot = by_mod[(b, p)]
                A = slot["down"]
                B = slot["up"]
                alpha = float(slot["alpha"].item()) if "alpha" in slot else float(A.shape[0])
                parsed[(b, p)] = (A, B, alpha)
    return parsed


class FactoredMossLora:
    """Exact QR+SVD decomposition of a MOSS LoRA on GPU.

    For each `(block_idx, proj)` stores:
      U_s: [out_dim, r]  (left singular vectors scaled by (alpha/r) * singular_values)
      V:   [in_dim, r]   (right singular vectors)
      svals: [r]         (effective singular values `(alpha/r) * sigma_k` on CPU!)
    so `y += (x @ V[:, sel]) @ U_s[:, sel].T` is algebraically exact to float32 precision.
    """

    PROJS = ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")

    def __init__(self, lora_path: str | Path, device: torch.device, n_blocks: int = 42):
        from safetensors.torch import load_file

        t0 = time.time()
        self.path = Path(lora_path)
        sd = load_file(str(lora_path), device=str(device))
        parsed = _parse_lora_sd(sd, n_blocks=n_blocks)
        if not parsed:
            raise RuntimeError(f"No recognized MOSS LoRA projection keys in {lora_path} (sample: {list(sd.keys())[:6]})")
        self.device = device
        self.n_blocks = n_blocks
        self.factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
        self.svals: Dict[Tuple[int, str], torch.Tensor] = {}
        self.eff_svals: Dict[Tuple[int, str], torch.Tensor] = {}
        self.ranks: Dict[Tuple[int, str], int] = {}

        for (b, p), (A_raw, B_raw, alpha) in parsed.items():
            A = A_raw.float()  # [r, in]
            B = B_raw.float()  # [out, r]
            r = A.shape[0]
            scale = alpha / r
            if r == 1:
                na = float(A.norm().item())
                nb = float(B.norm().item())
                s_val = na * nb
                if s_val > 1e-30:
                    V = (A.T / na).contiguous()             # [in, 1]
                    U = (B / nb).contiguous()               # [out, 1]
                    U_s = (U * (s_val * scale)).contiguous()
                else:
                    V = torch.zeros((A.shape[1], 1), device=device, dtype=torch.float32)
                    U_s = torch.zeros((B.shape[0], 1), device=device, dtype=torch.float32)
                s_cpu = torch.tensor([s_val], dtype=torch.float32)
            else:
                Qb, Rb = torch.linalg.qr(B, mode="reduced")
                Qa, Ra = torch.linalg.qr(A.T, mode="reduced")
                U, s, Vh = torch.linalg.svd(Rb @ Ra.T, full_matrices=False)
                U_s = (Qb @ U) * (s * scale).unsqueeze(0)   # [out, r]
                V = (Qa @ Vh.T).contiguous()                # [in, r]
                s_cpu = s.detach().cpu()
            self.factors[(b, p)] = (U_s.contiguous(), V.contiguous())
            self.svals[(b, p)] = s_cpu
            self.eff_svals[(b, p)] = s_cpu * scale
            self.ranks[(b, p)] = r
        del sd, parsed
        torch.cuda.empty_cache()
        self.load_seconds = time.time() - t0

    def _slice(self, b: int, p: str, mode: str) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        if (b, p) not in self.factors:
            return None
        U_s, V = self.factors[(b, p)]
        r = V.shape[1]
        if mode == "all":
            return U_s, V
        if mode == "r1":
            return U_s[:, :1], V[:, :1]
        if mode == "r4":
            return U_s[:, :min(4, r)], V[:, :min(4, r)]
        if mode == "drop_r1":
            if r <= 1:
                return None
            return U_s[:, 1:], V[:, 1:]
        if mode == "r2_4":
            if r <= 1:
                return None
            return U_s[:, 1:min(4, r)], V[:, 1:min(4, r)]
        raise ValueError(f"Unknown rank mode: {mode}")

    def delta_out(self, x: torch.Tensor, b: int, p: str, scale: float, mode: str) -> Optional[torch.Tensor]:
        if scale == 0.0 or mode == "none" or (b, p) not in self.factors:
            return None
        xf = x.float()
        if mode == "flip_r24":
            U_s, V = self.factors[(b, p)]
            k = min(4, V.shape[1])
            c = xf @ V[:, :k]
            if k > 1:
                c[..., 1:k] = -c[..., 1:k]
            return (c @ U_s[:, :k].T) * scale
        sl = self._slice(b, p, mode)
        if sl is None:
            return None
        U_s, V = sl
        return ((xf @ V) @ U_s.T) * scale

    def delta_out_adaln(
        self,
        x: torch.Tensor,
        b: int,
        p: str,
        scale: float,
        spec: AdalnSplitSpec,
        shift: Optional[torch.Tensor],
        img_tokens: int,
        residual_scale: float = 1.0,
    ) -> Optional[torch.Tensor]:
        if scale == 0.0 or (b, p) not in self.factors:
            return None
        sl = self._slice(b, p, spec.rank_mode)
        if sl is None:
            return None
        U_s, V = sl
        xf = x.float()
        x_img = xf[:, :img_tokens]
        x_txt = xf[:, img_tokens:]

        if shift is not None:
            # Exact subtraction form: guarantees bit-for-bit 0.0 error at (1, 1, 1, 1)!
            #   x_img = sh + x_mean + x_dev
            #   c_img = (x_img @ V) - (1-a_sh)*(sh @ V) - (1-a_mn)*(x_mean @ V) - (1-a_dv)*(x_dev @ V)
            if spec.alpha_shift == 1.0 and spec.alpha_mean == 1.0 and spec.alpha_dev == 1.0 and spec.alpha_txt == 1.0:
                out = ((xf @ V) @ U_s.T) * scale
            else:
                sh = shift.to(xf.device, torch.float32)  # [B, 1, D]
                x_inp = x_img - sh
                x_mean = x_inp.mean(dim=1, keepdim=True)
                x_dev = x_inp - x_mean
                c_img = (
                    spec.alpha_shift * (sh @ V)
                    + spec.alpha_mean * (x_mean @ V)
                    + spec.alpha_dev * (x_dev @ V)
                )
                c_txt = spec.alpha_txt * (x_txt @ V)
                out = (torch.cat([c_img, c_txt], dim=1) @ U_s.T) * scale
        elif spec.split_o_ffndown:
            if spec.alpha_mean == 1.0 and spec.alpha_dev == 1.0 and spec.alpha_txt == 1.0:
                out = ((xf @ V) @ U_s.T) * scale
            else:
                x_mean = x_img.mean(dim=1, keepdim=True)
                x_dev = x_img - x_mean
                c_img = spec.alpha_mean * (x_mean @ V) + spec.alpha_dev * (x_dev @ V)
                c_txt = spec.alpha_txt * (x_txt @ V)
                out = (torch.cat([c_img, c_txt], dim=1) @ U_s.T) * scale
        else:
            out = ((xf @ V) @ U_s.T) * (scale * spec.alpha_other)

        # Optionally keep ranks 2..end untouched when spec.rank_mode == "r1"
        if spec.rank_mode == "r1" and residual_scale != 0.0:
            rem = self.delta_out(x, b, p, scale * residual_scale, "drop_r1")
            if rem is not None:
                out = out + rem
        return out


class MossTurboPipe:
    """In-process MOSS-Image runner on a single GPU with dynamic FP32 LoRA and residual hooks."""

    def __init__(
        self,
        unet_rel: str = "moss_image/kromoss_int8_convrot.safetensors",
        lora_rel: Optional[str] = "moss_image/lodestones_kromoss_8step_dmd2_lora.safetensors",
        te_rel: str = "moss_image/qwen3.5_9b_int8_convrot.safetensors",
        vae_rel: str = "flux2-vae.safetensors",
    ):
        comfy_root = env_path("DETANGLE_COMFYUI")
        models_root = env_path("DETANGLE_MODELS_ROOT")
        if str(comfy_root) not in sys.path:
            sys.path.insert(0, str(comfy_root))

        from comfy.cli_args import args
        args.use_pytorch_cross_attention = True

        import comfy.model_management as mm
        import comfy.sample
        import comfy.samplers
        import comfy.sd
        import comfy.utils
        from comfy.ldm.flux.layers import timestep_embedding

        self.mm = mm
        self.comfy_sample = comfy.sample
        self.comfy_samplers = comfy.samplers
        self._timestep_embedding = timestep_embedding
        self.dev = mm.get_torch_device()
        self.models_root = models_root

        t0 = time.time()
        self.base = comfy.sd.load_diffusion_model(str(models_root / "diffusion_models" / unet_rel))
        self.vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(models_root / "vae" / vae_rel)))
        self._te_path = str(models_root / "text_encoders" / te_rel)
        self._clip_type = comfy.sd.CLIPType.MOSS_IMAGE
        self._comfy_sd = comfy.sd
        self.dm = self.base.model.diffusion_model
        self.n_blocks = len(self.dm.layers)
        self.ms = self.base.get_model_object("model_sampling")

        # Keep base model permanently resident on GPU for fast hook execution
        mm.load_models_gpu([self.base])

        self.lora: Optional[FactoredMossLora] = None
        if lora_rel:
            lora_p = Path(lora_rel) if Path(lora_rel).is_absolute() else (models_root / "loras" / lora_rel)
            self.lora = FactoredMossLora(lora_p, self.dev, n_blocks=self.n_blocks)

        self._cond_cache: Dict[str, Tuple[torch.Tensor, Dict]] = {}
        self.init_seconds = time.time() - t0

    def load_lora(self, lora_path: str | Path) -> FactoredMossLora:
        p = Path(lora_path)
        if not p.is_absolute():
            p = self.models_root / "loras" / p
        return FactoredMossLora(p, self.dev, n_blocks=self.n_blocks)

    def set_lora(self, lora: Optional[FactoredMossLora]) -> None:
        self.lora = lora

    @torch.inference_mode()
    def compute_modulation(self, sigma: float, batch_size: int = 1) -> Tuple[torch.Tensor, ...]:
        """Exact MOSSImage `shared_block_modulation(time_embedding(t(sigma)))` -> 6 tensors [B, 1, D].
        Order matches `comfy/ldm/moss_image/model.py`:
          (shift1, scale1, gate1, shift2, scale2, gate2).
        """
        sig = torch.full((batch_size,), sigma, device=self.dev, dtype=torch.float32)
        t_in = self.ms.timestep(sig).to(torch.float32)
        vec = self.dm.time_embedding(self._timestep_embedding(t_in, 256).to(torch.bfloat16))
        mod = self.dm.shared_block_modulation(vec).unflatten(-1, (6, -1)).unsqueeze(2).unbind(1)
        return tuple(m.float() for m in mod)

    def encode_prompts(self, prompts: Sequence[str], unload_after: bool = True) -> Dict[str, torch.Tensor]:
        """Encode a batch of prompts once with Qwen3.5-9B, cache contexts on CPU, and optionally unload TE."""
        missing = [p for p in prompts if p not in self._cond_cache]
        if missing:
            clip = self._comfy_sd.load_clip(ckpt_paths=[self._te_path], clip_type=self._clip_type)
            try:
                for p in missing:
                    c = clip.encode_from_tokens_scheduled(clip.tokenize(p))
                    self._cond_cache[p] = (c[0][0].detach().cpu(), c[0][1])
            finally:
                if unload_after:
                    del clip
                    self.mm.soft_empty_cache()
                    torch.cuda.empty_cache()
        return {p: self._cond_cache[p][0] for p in prompts}

    def sigmas(self, steps: int, scheduler: str = "simple") -> torch.Tensor:
        return self.comfy_samplers.calculate_sigmas(self.ms, scheduler, steps).to(torch.float32)

    def prepare_noise(self, seed: int, width: int = 1024, height: int = 1024) -> torch.Tensor:
        lat = torch.zeros([1, 128, height // 16, width // 16], dtype=torch.float32)
        return self.comfy_sample.prepare_noise(lat, seed)

    def _attach_lora_hooks(
        self,
        policy: Optional[LoraPolicy],
        step_box: dict,
        step_lora_fn: Optional[Callable[[int], Optional[FactoredMossLora]]] = None,
    ):
        if policy is None and step_lora_fn is None:
            return []
        if step_lora_fn is None and self.lora is None:
            return []
        handles = []

        def active_lora() -> Optional[FactoredMossLora]:
            if step_lora_fn is not None:
                return step_lora_fn(step_box["step"])
            return self.lora

        def resolve(b: int, proj: str) -> Tuple[float, str]:
            st = step_box["step"]
            if policy is None:
                return 1.0, "all"
            if policy.custom_fn is not None:
                return policy.custom_fn(st, b, proj)
            if st < policy.gate_steps:
                if b < policy.split_block:
                    return policy.early_scale_front, policy.early_rank_mode_front
                return policy.early_scale_back, policy.early_rank_mode_back
            if policy.late_scale == 0.0:
                return 0.0, "none"
            if policy.late_rank_max is None:
                return policy.late_scale, "all"
            if policy.late_rank_max == 1:
                return policy.late_scale, "r1"
            if policy.late_rank_max == 4:
                return policy.late_scale, "r4"
            raise ValueError(f"Unsupported late_rank_max={policy.late_rank_max}")

        def use_adaln(b: int) -> bool:
            return (
                policy is not None
                and policy.adaln_split is not None
                and step_box["step"] < policy.gate_steps
                and b >= policy.adaln_split.min_block
            )

        for b, blk in enumerate(self.dm.layers):
            blk.proj["ffn_down"].comfy_force_forward = True

            def mk_qkv(idx: int):
                def hook(_m, inp, out):
                    if step_box.get("disable_lora", False):
                        return out
                    lora = active_lora()
                    if lora is None:
                        return out
                    x = inp[0]
                    adaln_on = use_adaln(idx)
                    parts = []
                    any_hit = False
                    for p in ("q", "k", "v"):
                        sc, md = resolve(idx, p)
                        if adaln_on and sc != 0.0 and md != "none":
                            d = lora.delta_out_adaln(
                                x, idx, p, sc, policy.adaln_split,
                                shift=step_box["shift1"],
                                img_tokens=step_box["img_tokens"],
                                residual_scale=policy.adaln_residual_scale,
                            )
                        else:
                            d = lora.delta_out(x, idx, p, sc, md)
                        if d is None:
                            parts.append(torch.zeros((*x.shape[:-1], out.shape[-1] // 3), device=out.device, dtype=torch.float32))
                        else:
                            parts.append(d)
                            any_hit = True
                    if not any_hit:
                        return out
                    return out + torch.cat(parts, dim=-1).to(out.dtype)
                return hook

            def mk_lin(idx: int, name: str):
                def hook(_m, inp, out):
                    if step_box.get("disable_lora", False):
                        return out
                    lora = active_lora()
                    if lora is None:
                        return out
                    sc, md = resolve(idx, name)
                    if use_adaln(idx) and sc != 0.0 and md != "none":
                        sh = step_box["shift2"] if name == "ffn_up_gate" else None
                        d = lora.delta_out_adaln(
                            inp[0], idx, name, sc, policy.adaln_split,
                            shift=sh,
                            img_tokens=step_box["img_tokens"],
                            residual_scale=policy.adaln_residual_scale,
                        )
                    else:
                        d = lora.delta_out(inp[0], idx, name, sc, md)
                    if d is None:
                        return out
                    return out + d.to(out.dtype)
                return hook

            handles.append(blk.proj["qkv"].register_forward_hook(mk_qkv(b)))
            for nm in ("o", "ffn_up_gate", "ffn_down"):
                handles.append(blk.proj[nm].register_forward_hook(mk_lin(b, nm)))
        return handles

    @torch.inference_mode()
    def forward_denoised(
        self,
        x: torch.Tensor,
        sigma: float,
        context: torch.Tensor,
        transformer_options: Optional[dict] = None,
    ) -> torch.Tensor:
        """Single forward pass (supports batch B >= 1) returning x0_hat (ComfyUI CONST convention)."""
        B = x.shape[0]
        sig = torch.full((B,), sigma, device=self.dev, dtype=torch.float32)
        c_in = self.ms.calculate_input(sig, x)
        t_in = self.ms.timestep(sig)
        to = {"sigmas": sig}
        if transformer_options:
            to.update(transformer_options)
        dtype = torch.bfloat16
        ctx = context.to(self.dev, dtype)
        if ctx.shape[0] == 1 and B > 1:
            ctx = ctx.expand(B, -1, -1)
        model_out = self.dm(c_in.to(dtype), t_in.to(torch.float32), ctx, transformer_options=to)
        return self.ms.calculate_denoised(sig, model_out.float(), x.float())

    @torch.inference_mode()
    def sample_euler(
        self,
        prompt: str,
        seed: int,
        steps: int = 8,
        cfg: float = 1.0,
        width: int = 1024,
        height: int = 1024,
        policy: Optional[LoraPolicy] = None,
        block_patches_fn: Optional[Callable[[int, float], Dict[Tuple[str, int], Callable]]] = None,
        neg_prompt: str = "",
        initial_noise: Optional[torch.Tensor] = None,
        custom_sigmas: Optional[Sequence[float]] = None,
        step_lora_fn: Optional[Callable[[int], Optional[FactoredMossLora]]] = None,
    ) -> torch.Tensor:
        """Exact deterministic Euler sampler matching ComfyUI's `euler` + `simple` (or custom sigmas)."""
        need_neg = (cfg != 1.0) or (policy is not None and policy.early_cfg is not None and policy.early_cfg != 1.0)
        if prompt not in self._cond_cache or (need_neg and neg_prompt not in self._cond_cache):
            need = [prompt] + ([neg_prompt] if need_neg and neg_prompt not in self._cond_cache else [])
            self.encode_prompts(need)

        pos_ctx = self._cond_cache[prompt][0]
        neg_ctx = self._cond_cache.get(neg_prompt, (None, None))[0]
        if custom_sigmas is not None:
            sigs = torch.tensor(list(custom_sigmas), dtype=torch.float32)
            steps = len(sigs) - 1
        else:
            sigs = self.sigmas(steps, "simple")
        x = (initial_noise if initial_noise is not None else self.prepare_noise(seed, width, height)).to(self.dev, torch.float32)
        x = x * float(sigs[0])

        img_tokens = x.shape[-2] * x.shape[-1]
        step_box: dict = {"step": 0, "disable_lora": False, "img_tokens": img_tokens, "shift1": None, "shift2": None}
        handles = self._attach_lora_hooks(policy, step_box, step_lora_fn=step_lora_fn)
        try:
            for i in range(steps):
                s_cur = float(sigs[i])
                s_next = float(sigs[i + 1])
                step_box["step"] = i
                if policy is not None and policy.adaln_split is not None and i < policy.gate_steps:
                    mod = self.compute_modulation(s_cur, batch_size=x.shape[0])
                    step_box["shift1"] = mod[0]
                    step_box["shift2"] = mod[3]
                cur_cfg = cfg
                if policy is not None and policy.early_cfg is not None and i < policy.gate_steps:
                    cur_cfg = policy.early_cfg

                to = {}
                if block_patches_fn is not None:
                    bp = block_patches_fn(i, s_cur)
                    if bp:
                        to["patches_replace"] = {"dit": bp}

                if cur_cfg == 1.0:
                    denoised = self.forward_denoised(x, s_cur, pos_ctx, to)
                else:
                    d_pos = self.forward_denoised(x, s_cur, pos_ctx, to)
                    d_neg = self.forward_denoised(x, s_cur, neg_ctx, to)
                    denoised = d_neg + cur_cfg * (d_pos - d_neg)

                d = (x - denoised) / s_cur
                x = x + d * (s_next - s_cur)
        finally:
            for h in handles:
                h.remove()
        return x.detach().cpu()

    @torch.inference_mode()
    def decode(self, latent: torch.Tensor) -> Image.Image:
        lat_out = self.base.model.process_latent_out(latent.to(self.dev, torch.float32))
        img = self.vae.decode(lat_out)
        arr = img.reshape(-1, *img.shape[-3:])[0].detach().float().cpu().numpy()
        return Image.fromarray((arr * 255.0).round().clip(0, 255).astype(np.uint8))
