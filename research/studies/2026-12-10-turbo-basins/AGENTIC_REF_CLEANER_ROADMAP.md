# Layered-Reference Video Stabilization & Agentic `ref2va` + Frame-Cleaner Roadmap

**Date Logged:** 2026-12-13  
**Status:** **PAUSED / PARKED FOR LATER** *(Operator Decision, Dylan, 2026-12-13 — Scope: Ideogram 4.6 per-frame video cleaner path)*  
**Why Parked (`Exp 85 / 85B / 86 / 86B` Empirical Verdict):**
- **What worked great immediately:** Ideogram 4.6 BF16 is already an outstanding **5–7s Asset Maker** for `MiniMax-H3 ref2va` (studio 4-view character turnaround sheets + pixel-aligned empty background plates on the first try across both Kunoichi & Swordswoman), and our `3-Stage Ref Curriculum` + `B14–27` Router X-Ray proved single-frame surgical cleanup works zero-shot (`f32` floating boot erased cleanly!).
- **Why per-frame video cleaning is paused:** In real playback motion (`f28→f36`), independent per-frame image denoising still introduces frame-to-frame micro-wobble/re-imagination (`BG_jitter ≈ 22`, limb & hair flicker across frames, plus back-view Janus flips like Swordswoman `f41`). Fixing true sub-pixel temporal stability inside an image model requires substantial multi-frame LoRA/video-adapter training — not a quick inference hack. Hold this path until we're ready to commit a proper training arc; keep **native video-DiT fixes (`MiniMax-H3` `MiniJerkGuide v2`, Binary `0/1` 4f-Burst Infill, `H3AntiBrickVAEDecode`, and `ref2va`)** as the active motion-quality lane.

---

## 1. Core Theme: Stabilizing Jitter & Temporal Jank via Layered References

Instead of asking a video cleaner to infer identity, scenery, motion, and error boundaries from a single degraded stream, feed **explicitly separated, ordered reference layers** into Ideogram 4.6 (`[text, ref_1..ref_5, target]`):

| Slot | Reference Layer | Role in Stabilization & Repair |
|---|---|---|
| `image 1` | **Character Sheet Reference** | Canonical multi-view character design (face, hair, outfit, accessories, limb/weapon proportions) — pins identity through extreme 360° flips, occlusions, and fast action without autoregressive telephone-game drift. |
| `image 2` | **Clean Background Plate** | Static environment geometry, lighting, signs, and camera framing without the moving subject — kills background shimmer/boiling and gives static pixels a crisp ground truth. |
| `image 3` | **Good Prior Frame (`clean_{t-1}`)** | High-quality preceding frame — enforces smooth frame-to-frame rendering consistency and anchors the start of the motion step. |
| `image 4` | **Next Degraded Frame (`janky_{t+1}`)** | Raw/degraded lookahead frame — exposes the motion trajectory *after* frame `t`, making single-frame detached limbs / ghosting mathematically inconsistent with `t-1 → t → t+1`. |
| `image 5` *(LAST — Dominant MRoPE Slot)* | **Current Frame To Be Fixed (`janky_t`)** | Placed **last** (closest in Ideogram 4.6 MRoPE sequence position to the target image tokens, leveraging the `Exp 85` last-ref dominance discovery) so pose/timing lock directly onto `janky_t` while layers 1–4 supply clean identity, clean background, and temporal continuity. |

### Key Prompting Principle (Operator Preference, 2026-12-13)
- **Avoid per-frame VLM analysis** in the runtime cleaning loop.
- Use **generic, scene-agnostic slot-role terminology** in Ideogram 4.6's native `instruction_caption` JSON schema (`character_reference:character_modify`, `background_reference`, `layout_reference`, `style_reference`, `color_palette`), optionally paired with a single clip-level description encoded once per shot (0 per-frame VLM cost).
- Train a specialized Ideogram 4.6 LoRA (`ref_latent_proj` + DiT blocks) so the 5 layered slots become hard-wired functional roles under purely generic prompting — and stack with `4-step` ComfyUI-keyed TurboTime (`~2.7–3.2s/frame` at `1280×704`).

---

## 2. North-Star Pipeline (Future Discussion Once Cleaner Works)

```mermaid
flowchart LR
    RAG["Scene & Character RAG Database"] <--> Maker["Reference Maker / Retriever Agent"]
    Maker -->|"Character Sheet + Clean BG Plate"| H3["MiniMax-H3 ref2va Generation"]
    H3 -->|"Raw Video (janky frames)"| Cleaner["Ideogram 4.6 Layered-Ref Cleaner\n[char_sheet, bg_plate, clean_{t-1}, janky_{t+1}, janky_t]"]
    Maker -->|"Layered Scene Assets"| Cleaner
    Cleaner --> Judge["Vision-Judge Agent ('Judgement Eyes')"]
    Judge -->|"Pass"| Out["Clean Stabilized Shot"]
    Judge -->|"Wrong Ref / Shot Cut Detected"| Split["Scene Split -> Fetch/Make Fresh Refs"]
    Split --> Maker
    Judge -->|"Frame Defect Flagged"| Cleaner
```

### Planned Agentic Components (To Design Together Later)
1. **Reference Maker & Scene RAG Agent:**
   - Queries a local RAG database of existing characters, outfits, props, and clean background plates for the requested shot.
   - When an asset does not exist (or a character enters a new angle/lighting/location), generates clean character sheets and clean empty background plates and indexes them back into the RAG DB.
2. **Agentic Pilot of `MiniMax-H3 ref2va`:**
   - Feeds those exact retrieved/generated character & background references into `MiniMax-H3 ref2va` so the initial video generation is already aligned to the exact same visual ground truth used by the downstream cleaner.
3. **Two-Tier Frame Repair Engine (Operator Addition, 2026-12-13):**
   - **Tier 1 (Fast Bulk Cleaner — Generic Prompt, 0 Per-Frame VLM):** Cleans high-motion / temporally compressed bursts using `[char_sheet, bg_plate, clean_{t-1}, janky_{t+1}, janky_t]` + inference surgery / trained LoRA at `~2.7–4s/frame`.
   - **Tier 2 (Agentic "Surgical Repair" Mode — Per-Frame Vision-Written Prompts on Flagged Hero/Cursed Frames):** Vision-Judge inspects `[clean_{t-1}, janky_t, janky_{t+1}]` *only* on the 2–5 frames per clip with severe structural defects (detached limbs, Janus flips, melted faces) and writes a bespoke, defect-specific `instruction_caption` JSON naming the exact fix for that frame. Spendier per frame, zero training needed, works on arbitrary unforeseen glitches — **and every Judge-approved Tier-2 repair becomes a verified gold training quintuple** to distill back into the cheap Tier-1 LoRA!
4. **Vision-Judge Agent ("Judgement Eyes"):**
   - Reviews frame-by-frame outputs (or burst contact sheets) to verify that the *right* character sheet and background plate are active on every frame.
   - Detects shot/camera/scene changes automatically, splits the sequence at cut boundaries, and triggers fresh reference retrieval/generation from the RAG DB before cleaning the new shot.
   - Routes clean frames straight through, routes mild smear to Tier 1, and escalates stubborn structural curses to Tier 2 Surgical Repair with a targeted per-frame edit prompt.

---

## 3. Immediate Validation Ladder
1. **`Exp 85` (Done, 2026-12-13):** Proved Ideogram 4.6 BF16 (`1280×704`, official ComfyUI edit settings) has strong **last-ref MRoPE dominance** zero-shot, erased Kunoichi `f32`'s floating boot zero-shot in `Arm 4` (`7.69s`, 0 VLM, `DINO=0.9108`, beating the 12s MagicPrompt VLM!), and runs multi-ref HD edits at `2.72s/frame` with `801 KB` R1 Turbo.
2. **`Exp 85B` (Next):** Generate clean Rooftop Kunoichi **Character Sheet** + **Clean Background Plate**, inspect both assets, and benchmark the **5-Reference Layered Stack** (`[char_sheet, bg_plate, clean_{t-1}, janky_{t+1}, janky_t]`, `janky_t` LAST!) vs 3-Ref `janky_t`-last on `f32` + 3-step closed-loop autoregressive rollout (`f28 → f30 → f32 → f34`) at `12s` Native and `4s` TurboTime R4!
3. **Phase 2 (After `Exp 85B`):** Build the Ideogram 4.6 Layered-Ref Frame-Cleaner dataset + pre-training audit (`ORB4D_LESSONS.md`) + BF16 LoRA trainer on GPU 1.
