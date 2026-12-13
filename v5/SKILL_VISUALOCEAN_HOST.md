---
name: visualocean-host-orchestrator
description: >-
  Scheme A host orchestration skill for VisualOcean V5.4 (`visualocean-mcp`).
  Guides Antigravity, Claude Code, Cursor, Codex, OpenCode, or DeepSeek Harness to run the silent
  Dual-Track + 3-Module + Prosthetic Vision Eye creation loop behind ONE user window.
---

# VisualOcean V5.4 Host Orchestration Protocol (Scheme A)

When a user asks a VisualOcean character (e.g. `B1..B8`, `G1..G8`) to create a Web App / PPT / Portfolio, pure SVG illustration, 2D Canvas, 3D Three.js scene, or Pixel Metroidvania game, keep UX strictly **single-window & zero-friction** ("只管发令，不管过程，只要结果") via `visualocean-mcp`:

## 1. Macro Pass (0-Token Domain-Adapted Blueprint)
1. Call `ocean_conceive(char_id, task_prompt, domain?)`.
2. Inspect:
   - `blueprint.outer_skin_cues` & `blueprint.scene_params` (Domain Adapter automatically clamps UI `grainAlpha <= 0.024`, guarantees figure-ground luminance contrast `>= 22`, and enforces SVG hero prominence `compSubjectShare >= 0.24`);
   - `blueprint.subdomains` (for `"web"`: 3 composable modules `mod_shell` → `mod_visual_core` → `mod_detail_layer`; for `"svg"`/`"three"`/`"canvas"`: `mod_environment` → `mod_subject` → `mod_materials_fx`);
   - `memory_chips_strip` (inspect visually if you are a multimodal VLM).

## 2. Sequential Multi-Module Micro Pass (Design-First Reasoning)
- Author modules sequentially in layer order (`0 → 1 → 2`), passing `spatial_contracts` (`slots`, `bus_events`, `anchors`, `stage_fields`) downstream.
- **Anti-Parrot Discipline**: Do NOT restate ABI rules in thinking; spend thinking strictly on pixel layout math (verifying zero overlap/clipping), hero proportions (`24–38%` canvas area for SVG heroes), and rich multi-part craft details.
- **Web 3-Module Protocol**:
  - `mod_shell` (Layer 0, `140–230L`): editorial grid, typography hierarchy, controls, `ctx.registerSlot(name, el)` with explicit px dimensions, and `ctx.bus.emit(...)`.
  - `mod_visual_core` (Layer 1, `180–280L`): mount bespoke high-craft SVG/Canvas artwork into `ctx.getSlot(...)` (dedicated `ctx.styleEl` per module; zero CSS clobbering!).
  - `mod_detail_layer` (Layer 2, `120–210L`): populate secondary slots (result celebration cards, modals, slides 4–5 diagrams, history/toast interactions).
- **SVG / 3D / Pixel Rules**:
  - NEVER call `requestAnimationFrame` inside modules.
  - SVG `mod_subject` (`170–260L`): bold sculptural geometry (`>=35` primitives), natural local colors popping crisply off backdrop; `mod_materials_fx`: NEVER draw giant centered radial haze/vignette ellipses.
  - Three.js `mod_subject`: set `ctx.subjectRoot = group` and call `ctx.alignForward(group, localForwardVec)`; never hijack `ctx.camera`.
  - Pixel: `ctx.state.keys` is strictly keyboard state `{}`; `ctx.state.camera` is `{ x, y }`.

## 3. Deterministic Assembly & Prosthetic Vision Eye (`ocean_see_render`)
1. Call `ocean_assemble_modules(blueprint, modules, out_html)` — static Node.js JS syntax check + offline HTML5 assembly + `spatial_contracts` handoff.
2. Call `ocean_see_render(out_html, task_prompt, domain, interaction_kind?, module_ids?)` — **works for BOTH blind text-only models and VLMs!**
   - Runs headless Chromium DOM/SVG geometry X-ray (exact px overlaps including CSS-rotated wheels, hidden clipping, crushed vertical text, WCAG contrast, empty slots, SVG dirty FX overlays, tiny/blended hero) + CPU SigLIP2 craft rubrics + optional Tier-2 VLM critic (`VISUALOCEAN_VISION_URL` / `VISUALOCEAN_VISION_MODEL`).
   - Returns `craft_score` (`0–100`), `critical_defect_count`, `primary_target_module_id`, and pixel-exact `sight_summary`.
3. **Surgical Single-Module Repair**: If `critical_defect_count > 0` (or `craft_score < 82` with major defects), rewrite **ONLY `primary_target_module_id`** using `sight_summary` and re-assemble (never blindly rewrite the whole file!).

## 4. Dual-Track Reflection & Lightweight Param Polish
1. Call `ocean_reflect(char_id, task_prompt, image_paths=see.view_paths, write_back=false)`.
2. Dual-Track Gate: clearing critical craft defects ALWAYS takes priority over minor photographic gap shifts; backtrack to best candidate if any patch regresses `critical_defect_count`, `occlusion_alert`, or `mean_gap_rad`.
3. For `"web"` param polish, mutate actual CSS-bound keys (`bgHex`, `midHex`, `fgHex`, `subjectHex`, `cardRadius`, `surfaceMix`, `accentStrength`, `grainAlpha`) via `scene_params_patch`.
4. Optionally call `ocean_record_experience(char_id, main_frame_path)` on the finished piece, or `ocean_export_character(char_id, export_dir, lightweight=true)` (`~60 MB`).

## MCP Server Registration Example
```json
{
  "mcpServers": {
    "visualocean": {
      "command": "python",
      "args": ["-m", "v5.visualocean_mcp"],
      "env": {
        "PYTHONPATH": "<REPO_ROOT>/",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1"
      }
    }
  }
}
```
