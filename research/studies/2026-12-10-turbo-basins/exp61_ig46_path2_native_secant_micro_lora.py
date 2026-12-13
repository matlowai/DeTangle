#!/usr/bin/env python3
"""Exp 61 (Path 2): Native Ideogram 4.6 (9.3B Zero-Shift) Sub-2 MB 2-Step & 3-Step Plato's-Key
Secant Micro-LoRA Distillation — Direct from IG 4.6's Own 12-Step Native Teacher (Zero DMD, Zero IG 4.0 Baggage!).

Scientific Breakthrough Tested:
  `ideogram4_sigmas` is EXACT-NESTED inside the 12-step Native Teacher schedule:
    - 12s Teacher: idx [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    - 3s Student:  idx [0, 4, 8, 12] = [0.9999, 0.9286, 0.6519, 0.0]
    - 2s Student:  idx [0, 5, 12]    = [0.9999, 0.8880, 0.0]  (Exp 60's winning upper-manifold node!)

  Because Native 12-step IG 4.6 is ALREADY a deterministic, CFG-free (CFG=1.0), nearly-straight flow,
  exact Teacher trajectory pairs `(x_T, c) -> {x[4], x[5], x[8], x[12]}` are bijective — so matching
  student-rollout secant velocities + clean-x0 spatial-gradient sharpness has ZERO branch-averaging blur
  and ZERO reverse-KL mode collapse!

Trains & Exports 4 Vanilla ComfyUI Drop-In BF16 Plato's-Key Micro-LoRAs (ZERO `adaln`, ZERO attention,
`B00-16` 100% frozen -> half-network backprop in ~24 GiB VRAM!):
  1. `ig46_native_3s_sub1mb_w1w3_r1_bf16.safetensors`  (820 KB!, B22-33 w1+w3 Rank 1, 3-step `1.24s`)
  2. `ig46_native_3s_plato_ffn_r2_bf16.safetensors`    (3.45 MB, B17-33 w1+w2+w3 Rank 2, 3-step `1.24s`)
  3. `ig46_native_2s_plato_ffn_r2_bf16.safetensors`    (3.45 MB, B17-33 w1+w2+w3 Rank 2, unified 2-step `0.77s`)
  4. `ig46_native_2s_split_{s1,s2}_r2_bf16.safetensors` (Step-Specialized Dual Micro-LoRA: S1 Jump `0->5` + S2 Land `5->12`!)

Strict Held-Out Evaluation (ZERO prompt overlap with the 64 training prompts!):
  - Standard benchmark: `beach`, `clockmaker`, `cafe_sign` x 4 seeds (`5001..5004`)
  - Unseen OOD-3 bonus: `bakery_sign` ('BOULANGERIE 1924'), `street_sax`, `snow_fox` x 2 seeds (`9101..9102`)
  - Loads exported `.safetensors` through REAL vanilla `comfy.sd.load_lora_for_models` + `comfy.sample.sample_custom`!

Memory Discipline (Blackforge Standing Orders):
  - `args.gpu_only = True, args.disable_pinned_memory = True` BEFORE importing `comfy.model_management`.
  - Streams all cached conds & Teacher latent trajectories to `$DETANGLE_TURBO_OUT` on disk (zero RAM bloat).
"""
from __future__ import annotations

import ctypes
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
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


# ---- 64 Diverse Training Prompts (STRICTLY ZERO overlap with beach, clockmaker, cafe_sign, or Exp 35 OOD!) ----
TRAIN_PROMPTS: list[str] = [
    # Portraits & Humans (12)
    "A candid 35mm portrait of a weathered Norwegian fisherman in a yellow rain slicker standing by wooden harbor boats in misty morning light, shallow depth of field.",
    "Close-up editorial photograph of a young ceramicist with clay-dusted hands shaping a stoneware vase on a spinning wheel in a sunlit studio, natural window light.",
    "A joyful elderly Japanese ramen chef smiling behind rising steam at a cozy lantern-lit counter in Osaka at night, 50mm film photograph.",
    "Documentary portrait of a female botanist examining tropical orchid petals with a hand lens inside a humid Victorian conservatory, soft dappled sunlight.",
    "A young skateboarder pausing at the top of a concrete bowl at golden dusk, warm orange rim light, grainy 35mm Kodak Portra photograph.",
    "Studio portrait of a classical cellist tuning a gleaming spruce cello in a dim wood-paneled rehearsal hall, dramatic chiaroscuro lighting.",
    "A weathered desert nomad wrapped in an indigo scarf looking across wind-rippled Sahara dunes at twilight, crisp 85mm telephoto photograph.",
    "Candid street photo of an Italian florist arranging fresh sunflowers and lavender outside a stone shopfront in Florence, warm morning shadows.",
    "Portrait of a teenage robotics student soldering a glowing circuit board under a warm desk lamp in a cluttered garage workshop, shallow depth of field.",
    "An athletic mountain climber resting on a granite ledge overlooking misty alpine peaks at sunrise, crisp cold mountain air, 35mm photo.",
    "A street artist spray-painting a vivid cobalt mural on a brick alleyway wall in Berlin during overcast afternoon light, documentary photograph.",
    "Close-up portrait of a beekeeper lifting a golden honeycomb frame in a blooming wildflower meadow at late afternoon sun, natural film grain.",
    # Typography & Signage (12 — critical for crisp 2s/3s lettering generalization!)
    "A vintage neon motel sign glowing turquoise and coral against a twilight desert sky reading 'STARLIGHT MOTEL' above 'VACANCY', 35mm photograph.",
    "A sunlit red brick storefront in London with a hand-painted wooden fascia sign reading 'OLD TOWN RECORDS' in bold cream serif letters, crisp focus.",
    "Close-up of a rustic wooden trailhead sign in a misty redwood forest carved with the words 'SUMMIT TRAIL 4 MILES', dappled sunbeams, 50mm lens.",
    "A classic New York subway tile wall mosaic clearly spelling 'CANAL STREET' in white ceramic tiles bordered by deep green trim, moody fluorescent light.",
    "A cozy Kyoto tea house doorway with a dark navy linen noren curtain printed with crisp white lettering 'MATCHA HOUSE', warm paper lantern glow.",
    "A chalkboard menu easel outside an Amsterdam canal cheese shop reading 'AGED GOUDA' above 'FRESH DAILY', cobblestone street in golden afternoon light.",
    "An old weathered cinema marquee at dusk with black plastic letters on backlit white panels spelling 'MIDNIGHT CINEMA', wet asphalt reflections.",
    "A bright yellow metal street sign mounted on a weathered pole reading 'SLOW CHILDREN PLAYING' with sunlit autumn maple trees behind it.",
    "A gleaming brass plaque bolted to a dark granite museum entrance engraved with 'NATURAL HISTORY 1892', sharp afternoon side lighting.",
    "A painted wooden harbor bait shop sign hanging from iron chains reading 'FRESH BAIT & TACKLE' over calm blue marina water at morning.",
    "A hand-lettered window display of an artisan bookshop in Edinburgh with gold leaf text reading 'ANTIQUE MAPS & PRINTS', rainy glass reflections.",
    "A sunlit whitewashed Greek island tavern wall with hand-painted blue wooden sign reading 'SEASIDE GRILL' beside blooming bougainvillea.",
    # Landscapes & Architecture (12)
    "A dramatic wide landscape of jagged Dolomite mountain spires rising above swirling alpine clouds at rosy sunrise, emerald valley below, 35mm film.",
    "Aerial golden-hour photograph of terraced emerald rice paddies reflecting pink sunset clouds in Bali, palm silhouettes along narrow ridges.",
    "A lone red wooden cabin standing beside a mirror-still Norwegian fjord framed by snow-dusted black basalt cliffs under pale twilight.",
    "Sunlit Gothic stone cloisters with intricate vaulted arches casting sharp geometric shadows across worn limestone flagstones, architectural photography.",
    "A winding autumn highway cutting through flaming orange and crimson New England maple forest bathed in crisp October morning fog.",
    "Twilight architectural photograph of a modern glass and cedar cantilevered house glowing warmly above a rocky pine forest ravine in Oregon.",
    "A misty Scottish stone arched bridge spanning a rushing peat-brown highland stream surrounded by purple heather and wet mossy boulders.",
    "Sun-drenched Moroccan courtyard riad with geometric cobalt zellige tilework, a central marble fountain, and potted orange trees under bright noon sun.",
    "Wide panoramic photograph of turquoise glacial lakes and snow-capped granite peaks in Patagonia under dramatic lenticular clouds.",
    "A rainy Tokyo side street at midnight glowing with wet reflections of amber lanterns, vending machines, and steam rising from alley vents.",
    "Golden hour view of ancient Roman aqueduct arches stretching across rolling golden Tuscan wheat fields lined with tall cypress trees.",
    "A stormy North Atlantic lighthouse perched on black basalt sea cliffs as towering white ocean waves crash against the rocks in moody gray light.",
    # Interiors & Still Life (10)
    "A sunlit Scandinavian kitchen table set with fresh sourdough bread, a stoneware butter dish, wild daisies in a glass jar, and morning coffee.",
    "An atmospheric antique apothecary interior lined with floor-to-ceiling mahogany shelves of labeled amber glass bottles and brass scales.",
    "Overhead flat-lay photograph of a woodworker's bench covered in curled cedar shavings, steel hand planes, chisels, and brass calipers in warm light.",
    "A cozy rain-streaked train compartment interior with worn velvet seats, a brass reading lamp, an open paperback novel, and blurred pine forest outside.",
    "A bright Parisian artist loft with tall north-facing industrial windows, oil paintings leaning against plaster walls, and paint-splattered wooden floors.",
    "Close-up still life of ripe figs, dark purple grapes, a wheel of brie, and a crusty baguette on a weathered slate table by candlelight.",
    "An old dusty vinyl listening room with glowing vacuum tube amplifiers, walnut bookshelf speakers, and warm amber evening sunlight through blinds.",
    "A serene Japanese tatami tea room with sliding shoji paper screens opening onto a raked moss zen garden with red maple leaves.",
    "A cluttered vintage camera repair desk strewn with disassembled brass rangefinder lenses, tiny screwdrivers, and yellow film canisters.",
    "A dramatic grand library hall with soaring oak bookshelves, rolling brass ladders, green glass reading lamps, and dust motes in afternoon sunbeams.",
    # Wildlife, Animals & Macro (10)
    "Wildlife telephoto photograph of a great grey owl perched silently on a frost-covered spruce branch in golden winter morning light, crisp feathers.",
    "Close-up portrait of a wet golden retriever shaking water droplets off its fur on a sunlit river bank, frozen sparkling spray in 1/2000s shutter.",
    "A highland red deer stag with towering antlers standing in golden misty moorland grass at dawn, dramatic rim light on breath vapor.",
    "Macro photograph of a monarch butterfly resting on bright purple lavender blossoms covered in glistening morning dew drops, creamy green bokeh.",
    "Underwater photograph of a green sea turtle gliding effortlessly through sunlit turquoise coral reef water with shimmering surface caustic rays.",
    "A curious ginger cat sitting on a sunlit terracotta windowsill overlooking red tiled roofs of Lisbon, soft warm afternoon shadows.",
    "Telephoto wildlife shot of two playful river otters emerging onto mossy boulders beside a rushing mountain creek in soft overcast forest light.",
    "Macro close-up of a glistening frost-rimmed autumn maple leaf lying on dark wet forest soil, razor-sharp veins and translucent crimson edges.",
    "A vibrant kingfisher perched on a weathered willow twig above still pond water with tiny minnows visible below, crisp 400mm wildlife photo.",
    "Close-up portrait of a dappled grey mare standing beside a split-rail wooden pasture fence in golden early morning mist.",
    # Vehicles, Food & Action (8)
    "A restored forest-green 1968 classic sports car parked along a misty coastal highway overlook at sunrise, wet asphalt reflections, 50mm lens.",
    "A vintage red wooden sailboat heeled gracefully across sparkling indigo Mediterranean waves under billowing white canvas sails, crisp sunlit spray.",
    "Close-up culinary photograph of freshly pulled espresso pouring thick tiger-striped crema into a warmed ceramic demitasse cup in a dark cafe.",
    "A classic black steam locomotive chugging across a snowy pine mountain pass at golden dusk with dramatic backlit white steam plumes.",
    "Dynamic photograph of a wooden surf longboard carving across a glassy turquoise morning wave face with backlit sea mist flying off the rail.",
    "A bustling open-air night market food stall grilling sizzling yakitori skewers over glowing white binchotan charcoal embers, rich aromatic smoke.",
    "A vintage brass and mahogany biplane resting on a dewy grass airfield at dawn with misty hangars and soft pink horizon clouds behind it.",
    "Close-up of a steaming cast-iron skillet of golden caramelized apple tart dusted with cinnamon on a rustic farmhouse linen cloth, warm side light.",
]

EVAL_CORE_PROMPTS = {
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
    "cafe_sign": (
        "A sunlit Parisian corner cafe window at golden hour with an ornate dark green wooden chalkboard sign in the "
        "foreground reading 'OPEN 24H' in crisp chalk lettering above 'FLAT WHITE $4.50', warm pastries on brass trays "
        "visible inside, cobblestone reflections outside, 35mm film photograph."
    ),
}
EVAL_OOD_PROMPTS = {
    "bakery_sign": (
        "A charming European artisan bakery storefront at sunrise with dark teal wooden paneling and gilded lettering "
        "above the glass window reading 'BOULANGERIE 1924', warm golden croissants and crusty baguettes stacked inside "
        "behind faint morning condensation, wet cobblestone street, 35mm film photograph."
    ),
    "street_sax": (
        "A weathered jazz saxophonist playing a worn brass tenor saxophone on a rain-slicked New Orleans street corner "
        "at dusk, warm tungsten streetlamp halos reflecting on dark asphalt, historic brick buildings and wrought-iron "
        "balconies glowing in twilight mist, candid 35mm film photograph."
    ),
    "snow_fox": (
        "A wild red fox with thick winter fur and bright amber eyes pausing on a snow-drifted forest clearing at blue "
        "hour sunrise, frosted pine boughs heavy with fresh snow behind it, delicate pink sky glow, crisp 200mm wildlife "
        "telephoto photograph."
    ),
}
CORE_SEEDS = [5001, 5002, 5003, 5004]
OOD_SEEDS = [9101, 9102]
PROJS_ALL = ["adaln_modulation", "attention.qkv", "attention.o", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3"]


def trim_host_ram() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


class TrainableLoRALinear(nn.Module):
    """Wraps a frozen ComfyUI Linear layer with trainable FP32 Rank-r LoRA delta (B initialized to 0)."""
    def __init__(self, base: nn.Module, rank: int):
        super().__init__()
        self.base = base
        in_f = base.in_features
        out_f = base.out_features
        self.rank = rank
        self.lora_A = nn.Parameter(torch.empty((rank, in_f), dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((out_f, rank), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B).to(base_out.dtype)
        return base_out + delta


def install_trainable_lora(dm: nn.Module, blocks: range, projs: tuple[str, ...], rank: int, device: torch.device):
    """Install TrainableLoRALinear wrappers on `(blocks, projs)` and return `(wrappers_map, restore_fn)`."""
    originals: list[tuple[nn.Module, str, nn.Module]] = []
    wrappers: dict[tuple[int, str], TrainableLoRALinear] = {}

    for b in blocks:
        lyr = dm.layers[b]
        for proj in projs:
            if proj == "adaln_modulation":
                parent, attr = lyr, "adaln_modulation"
            elif proj.startswith("feed_forward."):
                parent, attr = lyr.feed_forward, proj.split(".", 1)[1]
            elif proj.startswith("attention."):
                parent, attr = lyr.attention, proj.split(".", 1)[1]
            else:
                raise ValueError(proj)
            orig = getattr(parent, attr)
            wrap = TrainableLoRALinear(orig, rank=rank).to(device=device)
            setattr(parent, attr, wrap)
            originals.append((parent, attr, orig))
            wrappers[(b, proj)] = wrap

    def restore() -> None:
        for parent, attr, orig in originals:
            setattr(parent, attr, orig)

    return wrappers, restore


def export_wrappers_to_safetensors(
    wrappers: dict[tuple[int, str], TrainableLoRALinear],
    out_path: Path,
    meta: dict[str, str],
) -> int:
    sd: dict[str, torch.Tensor] = {}
    for (b, proj), w in sorted(wrappers.items()):
        ka = f"diffusion_model.layers.{b}.{proj}.lora_A.weight"
        kb = f"diffusion_model.layers.{b}.{proj}.lora_B.weight"
        kal = f"diffusion_model.layers.{b}.{proj}.alpha"
        sd[ka] = w.lora_A.detach().to(torch.bfloat16).cpu().contiguous()
        sd[kb] = w.lora_B.detach().to(torch.bfloat16).cpu().contiguous()
        sd[kal] = torch.tensor(float(w.rank), dtype=torch.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(sd, str(out_path), metadata=meta)
    return out_path.stat().st_size


def charbonnier(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    diff = pred.float() - target.float()
    return torch.sqrt(diff * diff + eps * eps).mean()


def spatial_grad_loss(x0_hat: torch.Tensor, x0_tea: torch.Tensor) -> torch.Tensor:
    dx_h = x0_hat[..., :, 1:] - x0_hat[..., :, :-1]
    dx_t = x0_tea[..., :, 1:] - x0_tea[..., :, :-1]
    dy_h = x0_hat[..., 1:, :] - x0_hat[..., :-1, :]
    dy_t = x0_tea[..., 1:, :] - x0_tea[..., :-1, :]
    return 0.5 * (charbonnier(dx_h, dx_t) + charbonnier(dy_h, dy_t))


def attach_dual_step_loras(base_mp, s1_sd: dict[str, torch.Tensor], s2_sd: dict[str, torch.Tensor], device: torch.device):
    """Apply `s1_sd` on Step 1 and `s2_sd` on Step 2..N for Dual Step-Specialized 2-step inference."""
    import comfy.patcher_extension as pe

    mp = base_mp.clone()
    dm = mp.model.diffusion_model

    def prep(sd: dict[str, torch.Tensor]):
        out: dict[int, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
        for b in range(34):
            for proj in PROJS_ALL:
                ka = f"diffusion_model.layers.{b}.{proj}.lora_A.weight"
                kb = f"diffusion_model.layers.{b}.{proj}.lora_B.weight"
                if ka in sd and kb in sd:
                    kal = f"diffusion_model.layers.{b}.{proj}.alpha"
                    A = sd[ka].to(device=device, dtype=torch.float32)
                    B = sd[kb].to(device=device, dtype=torch.float32)
                    r = max(1, A.shape[0])
                    al = float(sd[kal].item()) if kal in sd else float(r)
                    sc = al / float(r)
                    if abs(sc - 1.0) > 1e-6:
                        B = B * sc
                    out.setdefault(b, {})[proj] = (A, B)
        return out

    m1, m2 = prep(s1_sd), prep(s2_sd)
    state = {"is_s1": True}

    def unet_wrap(executor, x, timesteps, context=None, attention_mask=None, transformer_options={}, **kwargs):
        sig = float(timesteps[0].item()) if torch.is_tensor(timesteps) else float(timesteps)
        s_all = transformer_options.get("sample_sigmas", None)
        if s_all is not None and len(s_all) > 1:
            state["is_s1"] = sig >= float(s_all[1].item()) + 1e-4
        else:
            state["is_s1"] = sig >= 0.95
        return executor(x, timesteps, context, attention_mask, transformer_options, **kwargs)

    mp.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, "exp61_dual_2s", unet_wrap)

    for b in sorted(set(m1.keys()) | set(m2.keys())):
        lyr_ref = dm.layers[b]
        orig_fwd = lyr_ref.forward
        d1, d2 = m1.get(b, {}), m2.get(b, {})

        def make_blk(lyr, mp1, mp2, ofn):
            smap = {
                "adaln_modulation": lyr.adaln_modulation,
                "attention.qkv": lyr.attention.qkv,
                "attention.o": lyr.attention.o,
                "feed_forward.w1": lyr.feed_forward.w1,
                "feed_forward.w2": lyr.feed_forward.w2,
                "feed_forward.w3": lyr.feed_forward.w3,
            }

            def _fwd(x, attn_mask, freqs_cis, adaln_input, transformer_options={}):
                cur = mp1 if state["is_s1"] else mp2
                if not cur:
                    return ofn(x, attn_mask, freqs_cis, adaln_input, transformer_options=transformer_options)
                handles = []
                for pn, (A_g, B_g) in cur.items():
                    def mk(A_t, B_t):
                        def _h(_m, inp, out):
                            return out + F.linear(F.linear(inp[0].float(), A_t), B_t).to(out.dtype)
                        return _h
                    handles.append(smap[pn].register_forward_hook(mk(A_g, B_g)))
                try:
                    return ofn(x, attn_mask, freqs_cis, adaln_input, transformer_options=transformer_options)
                finally:
                    for hd in handles:
                        hd.remove()
            return _fwd

        mp.add_object_patch(f"diffusion_model.layers.{b}.forward", make_blk(lyr_ref, d1, d2, orig_fwd))

    return mp


class LocalClipScorer:
    def __init__(self, model_dir: Path, device: str):
        from transformers import CLIPModel, CLIPProcessor
        self.device = device
        self.proc = CLIPProcessor.from_pretrained(str(model_dir), local_files_only=True)
        self.model = CLIPModel.from_pretrained(str(model_dir), local_files_only=True).to(device).eval()

    @torch.inference_mode()
    def score_batch(self, images: list[Image.Image], prompt: str) -> float:
        inp = self.proc(
            text=[prompt], images=images, return_tensors="pt", padding=True, truncation=True, max_length=77
        ).to(self.device)
        out = self.model(**inp)
        return float(out.logits_per_image.squeeze(-1).mean().item())


def main() -> None:
    t_all = time.time()
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    out_root = turbo_out / "exp61_ig46_path2_secant_lora"
    cond_dir = out_root / "cache" / "conds"
    traj_dir = out_root / "cache" / "trajs"
    lora_dir = out_root / "trained_loras"
    tile_dir = out_root / "tiles"
    for d in (out_root, cond_dir, traj_dir, lora_dir, tile_dir):
        d.mkdir(parents=True, exist_ok=True)

    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True
    args.gpu_only = True
    args.disable_pinned_memory = True

    import comfy.model_management as mm
    import comfy.sample
    import comfy.samplers
    import comfy.sd
    import comfy.utils
    from comfy_extras.nodes_ideogram4 import ideogram4_sigmas

    dev = torch.device("cuda:0")
    sig_12 = ideogram4_sigmas(12, 1024, 1024, 1.25, 2.25, 0.25)
    sig_3 = ideogram4_sigmas(3, 1024, 1024, 1.25, 2.25, 0.25)  # idx [0, 4, 8, 12]
    sig_2_0888 = torch.tensor([float(sig_12[0]), float(sig_12[5]), 0.0], dtype=torch.float32)
    sig_4 = ideogram4_sigmas(4, 1024, 1024, 1.25, 2.25, 0.25)

    # ---- STAGE 1: Encode all 64 Train + 6 Eval prompts with Qwen3-VL-8B and cache to disk ----
    all_prompt_specs: list[tuple[str, str]] = (
        [(f"tr_{i:02d}", p) for i, p in enumerate(TRAIN_PROMPTS)]
        + [(f"ev_{k}", p) for k, p in EVAL_CORE_PROMPTS.items()]
        + [(f"ood_{k}", p) for k, p in EVAL_OOD_PROMPTS.items()]
        + [("neg_empty", "")]
    )
    missing_conds = [spec for spec in all_prompt_specs if not (cond_dir / f"{spec[0]}.pt").is_file()]
    if missing_conds:
        print(f"================ STAGE 1: ENCODING {len(missing_conds)} PROMPTS (Qwen3-VL-8B) ================")
        te_path = str(models_root / "text_encoders" / "ig4" / "qwen3vl_8b_bf16.safetensors")
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.IDEOGRAM4)
        for pid, ptxt in missing_conds:
            c_sched = clip.encode_from_tokens_scheduled(clip.tokenize(ptxt))
            t_c = c_sched[0][0].to(torch.bfloat16).cpu()
            meta_d = c_sched[0][1]
            am = meta_d.get("attention_mask", None)
            am_cpu = am.cpu() if torch.is_tensor(am) else None
            torch.save({"cond": t_c, "attention_mask": am_cpu, "sched": c_sched}, cond_dir / f"{pid}.pt")
        del clip
        mm.unload_all_models()
        mm.soft_empty_cache()
        torch.cuda.empty_cache()
        trim_host_ram()
        print(f"Encoded & cached all {len(all_prompt_specs)} prompts; unloaded TE (VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB).")
    else:
        print(f"[STAGE 1 CACHED] All {len(all_prompt_specs)} encoded prompt conds found in {cond_dir}.")

    # ---- STAGE 2: Load Native IG 4.6 BF16 & Cache 128 Exact 12-Step Teacher Trajectories ----
    base_path = str(models_root / "diffusion_models" / "ig4" / "ideogram_4.6_bf16.safetensors")
    base_mp = comfy.sd.load_diffusion_model(base_path)
    mm.load_models_gpu([base_mp])
    dm = base_mp.model.diffusion_model
    dm.eval()
    for p in dm.parameters():
        p.requires_grad_(False)
    print(f"Loaded Native IG 4.6 BF16 on GPU (VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB).")

    def load_ctx_mask(pid: str):
        d = torch.load(cond_dir / f"{pid}.pt", map_location="cpu", weights_only=False)
        ctx = d["cond"].to(device=dev, dtype=torch.bfloat16)
        am = d["attention_mask"]
        if am is not None and torch.numel(am) != am.sum():
            am = am.to(device=dev)
        else:
            am = None
        return ctx, am

    # Exact parity sanity check: manual 12-step Euler vs comfy.sample.sample_custom!
    zero_lat_in = base_mp.model.process_latent_in(torch.zeros((1, 128, 64, 64), dtype=torch.float32)).to(dev)

    @torch.no_grad()
    def teacher_12s_rollout(ctx: torch.Tensor, am: torch.Tensor | None, seed: int) -> dict[int, torch.Tensor]:
        lat = torch.zeros((1, 128, 64, 64), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, seed, None).to(device=dev, dtype=torch.float32)
        s0 = float(sig_12[0])
        x = s0 * noise + (1.0 - s0) * zero_lat_in
        snaps: dict[int, torch.Tensor] = {0: x.to(torch.bfloat16).cpu()}
        for i in range(12):
            s_cur = float(sig_12[i])
            s_nxt = float(sig_12[i + 1])
            t_in = torch.tensor([s_cur], device=dev, dtype=torch.float32)
            v = dm(x.to(torch.bfloat16), t_in, context=ctx, attention_mask=am).float()
            x = x + (s_nxt - s_cur) * v
            if (i + 1) in (4, 5, 6, 8, 12):
                snaps[i + 1] = x.to(torch.bfloat16).cpu()
        return snaps

    # Parity check against comfy.sample.sample_custom on 1st eval prompt (s5001)
    parity_flag = out_root / "cache" / ".parity_ok"
    if not parity_flag.is_file():
        ctx0, am0 = load_ctx_mask("ev_beach")
        snaps0 = teacher_12s_rollout(ctx0, am0, 5001)
        sched0 = torch.load(cond_dir / "ev_beach.pt", map_location="cpu", weights_only=False)["sched"]
        neg_sched = torch.load(cond_dir / "neg_empty.pt", map_location="cpu", weights_only=False)["sched"]
        lat0 = torch.zeros((1, 128, 64, 64), dtype=torch.float32)
        n0 = comfy.sample.prepare_noise(lat0, 5001, None)
        with torch.inference_mode():
            out_comfy = comfy.sample.sample_custom(
                base_mp, n0, 1.0, comfy.samplers.sampler_object("euler"), sig_12, sched0, neg_sched, lat0, disable_pbar=True, seed=5001
            )
        snaps0_out = base_mp.model.process_latent_out(snaps0[12].float())
        diff = float((snaps0_out - out_comfy.float().cpu()).abs().mean().item())
        print(f"[PARITY CHECK] Manual 12s Euler vs comfy.sample.sample_custom MAE = {diff:.6f}")
        assert diff < 0.02, f"Manual Euler diverged from ComfyUI sample_custom: MAE={diff}"
        parity_flag.write_text(f"MAE={diff:.6f}\n")
        del ctx0, am0, snaps0, snaps0_out, sched0, neg_sched, out_comfy

    # Generate 64 prompts x 2 seeds = 128 exact 12-step Teacher trajectories
    traj_specs: list[tuple[str, int, Path]] = []
    for i in range(len(TRAIN_PROMPTS)):
        pid = f"tr_{i:02d}"
        for si in range(2):
            seed = 70000 + i * 10 + si
            tp = traj_dir / f"{pid}_s{seed}.pt"
            traj_specs.append((pid, seed, tp))

    missing_trajs = [x for x in traj_specs if not x[2].is_file()]
    if missing_trajs:
        print(f"\n================ STAGE 2: CACHING {len(missing_trajs)}/{len(traj_specs)} NATIVE 12s TEACHER TRAJECTORIES ================")
        t_c0 = time.time()
        for k_i, (pid, seed, tp) in enumerate(missing_trajs, 1):
            ctx, am = load_ctx_mask(pid)
            snaps = teacher_12s_rollout(ctx, am, seed)
            torch.save({"pid": pid, "seed": seed, "snaps": snaps}, tp)
            del ctx, am, snaps
            if k_i % 16 == 0 or k_i == len(missing_trajs):
                el = time.time() - t_c0
                eta = el / k_i * (len(missing_trajs) - k_i)
                print(f"  Cached {k_i:3d}/{len(missing_trajs)} trajectories ({el:.1f}s elapsed, ETA {eta:.0f}s)")
        torch.cuda.empty_cache()
        trim_host_ram()
    else:
        print(f"[STAGE 2 CACHED] All {len(traj_specs)} Native 12s Teacher trajectories ready in {traj_dir}.")

    # ---- STAGE 3: Train 4 Native IG 4.6 Plato's-Key Secant Micro-LoRAs ----
    print("\n================ STAGE 3: TRAINING NATIVE IG 4.6 PLATO'S-KEY MICRO-LORAs ================")
    mm.in_training = True

    def train_secant_lora(
        name: str,
        blocks: range,
        projs: tuple[str, ...],
        rank: int,
        step_pairs: list[tuple[int, int]],  # e.g. [(0,4),(4,8),(8,12)] or [(0,5),(5,12)]
        out_file: Path,
        epochs: int = 2,
        lr: float = 3.0e-4,
        grad_accum: int = 4,
        rollout_from_student: bool = True,
        init_prev_step_fn=None,  # optional frozen S1 predictor for S2_Land training!
    ) -> dict[str, Any]:
        if out_file.is_file():
            print(f"  [CACHED] {name} already exists ({out_file.stat().st_size/1e3:.1f} KB)")
            return {"name": name, "path": str(out_file), "size_kb": round(out_file.stat().st_size / 1e3, 1), "cached": True}

        t0 = time.time()
        wrappers, restore = install_trainable_lora(dm, blocks, projs, rank, dev)
        params = [p for w in wrappers.values() for p in (w.lora_A, w.lora_B)]
        n_params = sum(p.numel() for p in params)
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
        total_trajs = len(traj_specs) * epochs
        total_opt_steps = max(1, total_trajs // grad_accum)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_opt_steps, eta_min=lr * 0.08)

        print(f"\n  >>> Training `{name}`: B{blocks.start}-B{blocks.stop-1} {projs} r={rank} ({n_params/1e6:.2f}M params) | {epochs} epochs ({total_trajs} rollouts)...")
        rng = random.Random(20261213 + rank + len(step_pairs))
        losses_log: list[float] = []
        opt.zero_grad(set_to_none=True)
        step_cnt = 0

        for ep in range(epochs):
            order = list(traj_specs)
            rng.shuffle(order)
            ep_losses = []
            for idx_t, (pid, _seed, tp) in enumerate(order, 1):
                td = torch.load(tp, map_location="cpu", weights_only=False)
                snaps = td["snaps"]
                ctx, am = load_ctx_mask(pid)

                # Optional frozen Step-1 jump to generate student x_in for S2_Land
                if init_prev_step_fn is not None:
                    with torch.no_grad():
                        x_cur = init_prev_step_fn(snaps[0].to(dev, torch.float32), ctx, am)
                else:
                    x_cur = snaps[step_pairs[0][0]].to(dev, torch.float32)

                traj_loss_val = 0.0
                for si_k, (ia, ib) in enumerate(step_pairs):
                    sa = float(sig_12[ia])
                    sb = float(sig_12[ib])
                    x_in = x_cur.detach() if rollout_from_student else snaps[ia].to(dev, torch.float32)
                    x_tgt = snaps[ib].to(dev, torch.float32)
                    t_in = torch.tensor([sa], device=dev, dtype=torch.float32)

                    v_pred = dm(x_in.to(torch.bfloat16), t_in, context=ctx, attention_mask=am)
                    v_tgt = (x_tgt - x_in) / (sb - sa)
                    loss_k = charbonnier(v_pred, v_tgt)
                    if ib == 12:
                        # Final step directly predicts clean x0 -> add spatial-gradient sharpness matching!
                        x0_hat = x_in - sa * v_pred.float()
                        loss_k = loss_k + 0.8 * charbonnier(x0_hat, x_tgt) + 0.5 * spatial_grad_loss(x0_hat, x_tgt)

                    (loss_k / (grad_accum * len(step_pairs))).backward()
                    traj_loss_val += float(loss_k.item()) / len(step_pairs)
                    with torch.no_grad():
                        x_cur = x_in + (sb - sa) * v_pred.float()
                    del v_pred, v_tgt, loss_k

                ep_losses.append(traj_loss_val)
                step_cnt += 1
                if step_cnt % grad_accum == 0 or (ep == epochs - 1 and idx_t == len(order)):
                    gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0).item())
                    if step_cnt == grad_accum:
                        assert math.isfinite(gnorm) and gnorm > 0.0, f"Bad initial grad_norm={gnorm}"
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    sched.step()
                del ctx, am, snaps, td, x_cur

                if idx_t % 32 == 0 or idx_t == len(order):
                    print(f"      ep {ep+1}/{epochs} [{idx_t:3d}/{len(order)}] loss={np.mean(ep_losses[-32:]):.4f} lr={sched.get_last_lr()[0]:.2e} ({time.time()-t0:.0f}s)")
            losses_log.append(round(float(np.mean(ep_losses)), 5))

        nbytes = export_wrappers_to_safetensors(
            wrappers, out_file,
            meta={"experiment": "exp61_ig46_path2_secant_lora", "name": name, "rank": str(rank), "steps": str(len(step_pairs))},
        )
        restore()
        del wrappers, params, opt, sched
        torch.cuda.empty_cache()
        trim_host_ram()
        dt = round(time.time() - t0, 1)
        print(f"  [SAVED] {out_file.name}: {nbytes/1e3:.1f} KB in {dt}s | epoch_losses={losses_log}")
        return {"name": name, "path": str(out_file), "size_kb": round(nbytes / 1e3, 1), "train_s": dt, "epoch_losses": losses_log}

    train_meta: dict[str, Any] = {}
    p_3s_820kb = lora_dir / "ig46_native_3s_sub1mb_w1w3_r1_bf16.safetensors"
    p_3s_r2 = lora_dir / "ig46_native_3s_plato_ffn_r2_bf16.safetensors"
    p_2s_uni = lora_dir / "ig46_native_2s_plato_ffn_r2_bf16.safetensors"
    p_2s_s1 = lora_dir / "ig46_native_2s_split_s1_r2_bf16.safetensors"
    p_2s_s2 = lora_dir / "ig46_native_2s_split_s2_r2_bf16.safetensors"

    # 1. 3-Step Sub-1MB 820 KB BF16 (B22-33 w1+w3 Rank 1, ZERO adaln, ZERO attn!)
    train_meta["3s_820kb_r1"] = train_secant_lora(
        "3s_820kb_r1", range(22, 34), ("feed_forward.w1", "feed_forward.w3"), rank=1,
        step_pairs=[(0, 4), (4, 8), (8, 12)], out_file=p_3s_820kb, epochs=2, lr=4.0e-4,
    )
    # 2. 3-Step 3.45 MB BF16 Plato-FFN (B17-33 w1+w2+w3 Rank 2, ZERO adaln, ZERO attn!)
    train_meta["3s_plato_r2"] = train_secant_lora(
        "3s_plato_r2", range(17, 34), ("feed_forward.w1", "feed_forward.w2", "feed_forward.w3"), rank=2,
        step_pairs=[(0, 4), (4, 8), (8, 12)], out_file=p_3s_r2, epochs=2, lr=3.0e-4,
    )
    # 3. 2-Step Unified 3.45 MB BF16 Plato-FFN on [0, 5, 12] ([0.9999, 0.8880, 0.0])
    train_meta["2s_unified_r2"] = train_secant_lora(
        "2s_unified_r2", range(17, 34), ("feed_forward.w1", "feed_forward.w2", "feed_forward.w3"), rank=2,
        step_pairs=[(0, 5), (5, 12)], out_file=p_2s_uni, epochs=3, lr=3.0e-4,
    )
    # 4A. 2-Step Dual Split S1_Jump (0 -> 5 ONLY)
    train_meta["2s_split_s1"] = train_secant_lora(
        "2s_split_s1", range(17, 34), ("feed_forward.w1", "feed_forward.w2", "feed_forward.w3"), rank=2,
        step_pairs=[(0, 5)], out_file=p_2s_s1, epochs=3, lr=3.0e-4, rollout_from_student=False,
    )
    # 4B. 2-Step Dual Split S2_Land (5 -> 12 ONLY, conditioned on frozen S1_Jump's actual student x1!)
    s1_sd_loaded = comfy.utils.load_torch_file(str(p_2s_s1), safe_load=True)
    s1_gpu: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
    for b in range(17, 34):
        for pr in ("feed_forward.w1", "feed_forward.w2", "feed_forward.w3"):
            ka = f"diffusion_model.layers.{b}.{pr}.lora_A.weight"
            kb = f"diffusion_model.layers.{b}.{pr}.lora_B.weight"
            s1_gpu[(b, pr)] = (s1_sd_loaded[ka].to(dev, torch.float32), s1_sd_loaded[kb].to(dev, torch.float32))

    @torch.no_grad()
    def run_frozen_s1(x0: torch.Tensor, ctx: torch.Tensor, am: torch.Tensor | None) -> torch.Tensor:
        # Temporarily bypass S2 wrappers (base only) + inject S1 delta to produce exact S1 student output x1!
        handles = []
        for (b, pr), (A_g, B_g) in s1_gpu.items():
            attr = pr.split(".", 1)[1]
            mod = getattr(dm.layers[b].feed_forward, attr)
            # If wrapped by TrainableLoRALinear during S2 training, hook `.base` and zero S2 temporarily
            if isinstance(mod, TrainableLoRALinear):
                def mk_bypass(A_t, B_t, base_m):
                    def _pre(_m, inp):
                        return inp
                    def _post(_m, inp, _out):
                        h = inp[0]
                        return base_m(h) + F.linear(F.linear(h.float(), A_t), B_t).to(h.dtype)
                    return _post
                handles.append(mod.register_forward_hook(mk_bypass(A_g, B_g, mod.base)))
            else:
                def mk_plain(A_t, B_t):
                    def _post(_m, inp, out):
                        return out + F.linear(F.linear(inp[0].float(), A_t), B_t).to(out.dtype)
                    return _post
                handles.append(mod.register_forward_hook(mk_plain(A_g, B_g)))
        try:
            sa, sb = float(sig_12[0]), float(sig_12[5])
            t_in = torch.tensor([sa], device=dev, dtype=torch.float32)
            v1 = dm(x0.to(torch.bfloat16), t_in, context=ctx, attention_mask=am).float()
            return x0 + (sb - sa) * v1
        finally:
            for hd in handles:
                hd.remove()

    train_meta["2s_split_s2"] = train_secant_lora(
        "2s_split_s2", range(17, 34), ("feed_forward.w1", "feed_forward.w2", "feed_forward.w3"), rank=2,
        step_pairs=[(5, 12)], out_file=p_2s_s2, epochs=3, lr=3.0e-4, rollout_from_student=True,
        init_prev_step_fn=run_frozen_s1,
    )
    del s1_sd_loaded, s1_gpu
    mm.in_training = False
    torch.cuda.empty_cache()
    trim_host_ram()

    # ---- STAGE 4: STRICT HELD-OUT COMFYUI INFERENCE BENCHMARK (Vanilla `load_lora_for_models`!) ----
    print("\n================ STAGE 4: HELD-OUT COMFYUI BENCHMARK (6 UNSEEN PROMPTS!) ================")
    vae_path = str(models_root / "vae" / "flux2-vae.safetensors")
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))
    euler = comfy.samplers.sampler_object("euler")

    neg_sched = torch.load(cond_dir / "neg_empty.pt", map_location="cpu", weights_only=False)["sched"]
    eval_scheds = {
        **{k: torch.load(cond_dir / f"ev_{k}.pt", map_location="cpu", weights_only=False)["sched"] for k in EVAL_CORE_PROMPTS},
        **{k: torch.load(cond_dir / f"ood_{k}.pt", map_location="cpu", weights_only=False)["sched"] for k in EVAL_OOD_PROMPTS},
    }

    @torch.inference_mode()
    def sample_ig46(mp, cond_sched, seed: int, sigmas: torch.Tensor) -> tuple[Image.Image, float]:
        lat = torch.zeros((1, 128, 64, 64), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, seed, None)
        torch.cuda.synchronize()
        t0 = time.time()
        out_lat = comfy.sample.sample_custom(
            mp, noise, 1.0, euler, sigmas, cond_sched, neg_sched, lat, disable_pbar=True, seed=seed
        )
        torch.cuda.synchronize()
        dt = time.time() - t0
        dec = vae.decode(out_lat)[0].detach().float().cpu().numpy()
        return Image.fromarray((dec * 255.0).round().clip(0, 255).astype(np.uint8)), dt

    # Warmup
    _ = sample_ig46(base_mp, eval_scheds["beach"], 9999, sig_3)

    # Load exported safetensors back via vanilla ComfyUI loader!
    w1w3_e58_path = str(models_root / "loras" / "ig4" / "minimal_r1" / "ideogram_4_6_turbo_sub1mb_B22_33_w1w3_r1_820kb_bf16.safetensors")
    r1_all_path = str(models_root / "loras" / "ig4" / "minimal_r1" / "ideogram_4_turbotime_r1_all_bf16.safetensors")

    mp_e58_w1w3, _ = comfy.sd.load_lora_for_models(base_mp, None, comfy.utils.load_torch_file(w1w3_e58_path, safe_load=True), 1.0, 0.0)
    mp_r1_all, _ = comfy.sd.load_lora_for_models(base_mp, None, comfy.utils.load_torch_file(r1_all_path, safe_load=True), 1.0, 0.0)
    mp_3s_820kb, _ = comfy.sd.load_lora_for_models(base_mp, None, comfy.utils.load_torch_file(str(p_3s_820kb), safe_load=True), 1.0, 0.0)
    mp_3s_r2, _ = comfy.sd.load_lora_for_models(base_mp, None, comfy.utils.load_torch_file(str(p_3s_r2), safe_load=True), 1.0, 0.0)
    mp_2s_uni, _ = comfy.sd.load_lora_for_models(base_mp, None, comfy.utils.load_torch_file(str(p_2s_uni), safe_load=True), 1.0, 0.0)
    mp_2s_split = attach_dual_step_loras(
        base_mp,
        comfy.utils.load_torch_file(str(p_2s_s1), safe_load=True),
        comfy.utils.load_torch_file(str(p_2s_s2), safe_load=True),
        dev,
    )

    eval_arms = [
        ("native_12s", "Ref: Native IG 4.6 12s Teacher (0 KB)", 12, 0.0, base_mp, sig_12),
        ("e58_4s_820kb", "Ref: Exp 58 4s 820 KB w1+w3 (IG4 Pruned)", 4, 819.6, mp_e58_w1w3, sig_4),
        ("native_3s", "3s Native Control (0 KB)", 3, 0.0, base_mp, sig_3),
        ("e58_3s_820kb", "3s IG4-Pruned 820 KB w1+w3", 3, 819.6, mp_e58_w1w3, sig_3),
        ("nat_3s_820kb_r1", "★ NEW Native-Trained 3s 820 KB w1+w3 R1!", 3, train_meta["3s_820kb_r1"]["size_kb"], mp_3s_820kb, sig_3),
        ("nat_3s_plato_r2", "★ NEW Native-Trained 3s 3.45 MB Plato-FFN R2!", 3, train_meta["3s_plato_r2"]["size_kb"], mp_3s_r2, sig_3),
        ("native_2s_0888", "2s Native Control [0.888] (0 KB)", 2, 0.0, base_mp, sig_2_0888),
        ("r1_2s_0888", "2s IG4-Pruned 6.69 MB R1 [0.888]", 2, 6687.1, mp_r1_all, sig_2_0888),
        ("nat_2s_uni_r2", "★ NEW Native-Trained 2s 3.45 MB Unified R2 [0.888]!", 2, train_meta["2s_unified_r2"]["size_kb"], mp_2s_uni, sig_2_0888),
        ("nat_2s_split_r2", "★ NEW Native-Trained 2s Dual Split S1+S2 R2 [0.888]!", 2, round(train_meta["2s_split_s1"]["size_kb"] + train_meta["2s_split_s2"]["size_kb"], 1), mp_2s_split, sig_2_0888),
    ]

    times_core: dict[str, list[float]] = {a[0]: [] for a in eval_arms}
    for idx, (ak, _lbl, stp, kb, mp_a, sig_a) in enumerate(eval_arms, 1):
        for pid in EVAL_CORE_PROMPTS:
            for sd in CORE_SEEDS:
                im, dt = sample_ig46(mp_a, eval_scheds[pid], sd, sig_a)
                im.save(tile_dir / f"{ak}__{pid}__s{sd}.jpg", quality=92)
                times_core[ak].append(round(dt, 3))
        for pid in EVAL_OOD_PROMPTS:
            for sd in OOD_SEEDS:
                im, _dt = sample_ig46(mp_a, eval_scheds[pid], sd, sig_a)
                im.save(tile_dir / f"{ak}__{pid}__s{sd}.jpg", quality=92)
        print(f"  [{idx:2d}/{len(eval_arms)}] {ak:18s} | {stp:2d}s | {kb:6.1f} KB | {np.mean(times_core[ak]):4.2f} s/img")

    del base_mp, vae, mp_e58_w1w3, mp_r1_all, mp_3s_820kb, mp_3s_r2, mp_2s_uni, mp_2s_split, eval_scheds, neg_sched
    mm.unload_all_models()
    mm.soft_empty_cache()
    torch.cuda.empty_cache()
    trim_host_ram()

    print("\nComputing Held-Out DINOv2 + CLIP-ViT-L/14 + Sharpness Metrics...")
    dino = DinoScorer(device=str(dev))
    clip_sc = LocalClipScorer(models_root / "text_encoders" / "clip-vit-large-patch14", device=str(dev))

    all_eval_prompts = {**EVAL_CORE_PROMPTS, **EVAL_OOD_PROMPTS}

    def load_eval(ak: str, pid: str) -> list[Image.Image]:
        sds = CORE_SEEDS if pid in EVAL_CORE_PROMPTS else OOD_SEEDS
        return [Image.open(tile_dir / f"{ak}__{pid}__s{sd}.jpg").convert("RGB") for sd in sds]

    ref_tea = {pid: dino.embed(load_eval("native_12s", pid)) for pid in all_eval_prompts}
    metrics: dict[str, Any] = {}
    for ak, lbl, stp, kb, _mp, _sig in eval_arms:
        per_p: dict[str, Any] = {}
        for pid, ptxt in all_eval_prompts.items():
            ims = load_eval(ak, pid)
            emb, patches = dino.embed_cls_and_patches(ims)
            lum_div, _ = structural_and_color_div(ims)
            lap_mean = float(np.mean([sharpness_metrics(im)["lap_rms"] for im in ims]))
            vs_tea = float((1.0 - (emb * ref_tea[pid]).sum(dim=-1)).mean().item() * 100.0)
            per_p[pid] = {
                "dino_div": round(pairwise_dino_diversity(emb)[0], 2),
                "patch_div": round(pairwise_patch_layout_div(patches), 2),
                "lum_div": round(lum_div, 2),
                "lap_rms": round(lap_mean, 2),
                "clip_score": round(clip_sc.score_batch(ims, ptxt), 2),
                "vs_teacher": round(vs_tea, 2),
            }
        core_keys = list(EVAL_CORE_PROMPTS.keys())
        ood_keys = list(EVAL_OOD_PROMPTS.keys())
        metrics[ak] = {
            "label": lbl, "steps": stp, "size_kb": kb,
            "s_per_img": round(float(np.mean(times_core[ak])), 2),
            "clip_core": round(float(np.mean([per_p[p]["clip_score"] for p in core_keys])), 2),
            "clip_all6": round(float(np.mean([per_p[p]["clip_score"] for p in all_eval_prompts])), 2),
            "vs_tea_core": round(float(np.mean([per_p[p]["vs_teacher"] for p in core_keys])), 2),
            "vs_tea_all6": round(float(np.mean([per_p[p]["vs_teacher"] for p in all_eval_prompts])), 2),
            "dino_core": round(float(np.mean([per_p[p]["dino_div"] for p in core_keys])), 2),
            "lap_core": round(float(np.mean([per_p[p]["lap_rms"] for p in core_keys])), 2),
            "clip_ood3": round(float(np.mean([per_p[p]["clip_score"] for p in ood_keys])), 2),
            "vs_tea_ood3": round(float(np.mean([per_p[p]["vs_teacher"] for p in ood_keys])), 2),
            "per_prompt": per_p,
        }
        m = metrics[ak]
        print(
            f"  {ak:18s} | {stp:2d}s | {kb:6.1f} KB | {m['s_per_img']:4.2f}s "
            f"| CLIP6={m['clip_all6']:5.2f} | vsTea6={m['vs_tea_all6']:5.2f} | lap={m['lap_core']:5.2f} | DINO={m['dino_core']:5.2f}"
        )

    # Contact sheets: 3 Core prompts (4 seeds each) + 1 Unseen OOD-3 Showcase (6 columns)
    for pid in EVAL_CORE_PROMPTS:
        make_contact_sheet(
            [load_eval(a[0], pid) for a in eval_arms],
            [f"{a[1]} ({metrics[a[0]]['s_per_img']:.2f}s) | C={metrics[a[0]]['clip_all6']:.1f} T={metrics[a[0]]['vs_tea_all6']:.1f}" for a in eval_arms],
            [f"s{s}" for s in CORE_SEEDS],
            out_root / f"exp61_path2_{pid}.jpg",
            tile_size=288,
            title=f"Exp 61 (Path 2 Native IG 4.6 Secant Micro-LoRAs) — Held-Out {pid} (1024x1024)",
        )

    ood_cols_lbl = [f"{p} s{s}" for p in EVAL_OOD_PROMPTS for s in OOD_SEEDS]
    ood_rows = [[Image.open(tile_dir / f"{a[0]}__{p}__s{s}.jpg").convert("RGB") for p in EVAL_OOD_PROMPTS for s in OOD_SEEDS] for a in eval_arms]
    make_contact_sheet(
        ood_rows,
        [f"{a[1]} ({metrics[a[0]]['s_per_img']:.2f}s) | OOD-C={metrics[a[0]]['clip_ood3']:.1f} T={metrics[a[0]]['vs_tea_ood3']:.1f}" for a in eval_arms],
        ood_cols_lbl,
        out_root / "exp61_path2_unseen_ood3.jpg",
        tile_size=288,
        title="Exp 61 (Path 2 Native IG 4.6 Secant Micro-LoRAs) — Completely Unseen OOD-3 (BOULANGERIE 1924 / Jazz Sax / Snow Fox)",
    )

    # Pareto plot (6-prompt held-out CLIP & vsTeacher vs Latency)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), dpi=160)
    fig.patch.set_facecolor("#0f131b")
    for ax, (yf, ylab) in zip(axes, [
        ("clip_all6", "Held-Out 6-Prompt CLIP-ViT-L/14 (higher = better)"),
        ("vs_tea_all6", "Held-Out 6-Prompt DINO Dist vs 12s Teacher (lower = closer)"),
    ]):
        ax.set_facecolor("#151b26")
        for ak, m in metrics.items():
            is_new = ak.startswith("nat_3s_") or ak.startswith("nat_2s_")
            col = "#4ade80" if ak.startswith("nat_3s_") else ("#c084fc" if ak.startswith("nat_2s_") else ("#fbbf24" if ak in ("native_12s", "e58_4s_820kb") else "#94a3b8"))
            mk = "*" if is_new else ("D" if ak in ("native_12s", "e58_4s_820kb") else "o")
            sz = 190 if is_new else 85
            ax.scatter([m["s_per_img"]], [m[yf]], color=col, marker=mk, s=sz, edgecolors="#0b0f17", zorder=5)
            ax.annotate(f"{ak} ({m['s_per_img']:.2f}s)", (m["s_per_img"], m[yf]), textcoords="offset points", xytext=(6, 4), fontsize=7.5, color="#e2e8f0")
        ax.set_xlabel("Latency (s/img at 1024×1024)", color="#e2e8f0", fontsize=9.5)
        ax.set_ylabel(ylab, color="#e2e8f0", fontsize=9.5)
        ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        ax.grid(True, color="#334155", alpha=0.35, lw=0.6)
        for sp in ax.spines.values():
            sp.set_color("#334155")
    fig.suptitle(
        "Exp 61 (Path 2) — Native IG 4.6 Plato's-Key 2s & 3s Secant Micro-LoRAs (820 KB – 3.45 MB, Zero AdaLN / Zero DMD!)",
        color="#f8fafc", fontsize=11.5, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_root / "exp61_path2_pareto.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    (out_root / "exp61_metrics.json").write_text(json.dumps({
        "experiment": "exp61_ig46_path2_secant_lora",
        "elapsed_s": round(time.time() - t_all, 1),
        "training": train_meta,
        "arms": metrics,
    }, indent=2))
    print(f"\n[DONE] Exp 61 finished in {time.time()-t_all:.1f}s -> {out_root}")


if __name__ == "__main__":
    main()
