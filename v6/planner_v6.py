"""VisualOcean V6.1 — Domain-General 5-Layer Orthogonal Planner & Shared 3D Layout Contract.

100% Task-Agnostic (NEVER hardcoded to any specific scene like convenience store or JK):
  Layer 0 — `SceneLayoutContract`: upfront non-overlapping 3D spatial reservations (`reservations`),
            ground plane elevation convention, and clear camera viewing envelope.
  Layer 1 — `world_stage`: macro ground/terrain/backdrop/perimeter strictly outside reserved footprints.
  Layer 2 — `static_structures`: primary non-articulated structures, interiors, and setpiece props.
  Layer 3 — `articulated_actors`: optional animated/jointed living entities or moving agents built
            via relative joint-chain hierarchies (parent -> child offsets, NEVER raw absolute Y guesses).
  Layer 4 — `interaction_camera`: pure logic (~80-140 lines, ZERO mesh geometry) for viewpoints,
            orbit/zoom, interactive state toggles (weather/time/season/modes), and clean UI.
  Layer 5 — `atmosphere_fx`: dynamic lighting, sky dome, weather particles, reflections, fog, and
            live reactivity to both `SCENE_PARAMS` and interactive environment states.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
import re
from typing import Any

import numpy as np

from v5.multiscale_planner import MacroBlueprint, SubdomainPlan

# Universal V6.1 Orthogonal Roles (works for ANY 3D interactive / static / showcase / architectural task)
V6_ORTHOGONAL_ROLES: tuple[str, ...] = (
    "world_stage",
    "static_structures",
    "articulated_actors",
    "interaction_camera",
    "atmosphere_fx",
)

V6_ROLE_LINE_BUDGETS: dict[str, str] = {
    "world_stage": "120-180",
    "static_structures": "150-220",
    "articulated_actors": "120-180",
    "interaction_camera": "80-140",
    "atmosphere_fx": "80-140",
}


@dataclass
class SpatialReservation:
    """One non-overlapping 3D footprint reservation owned exclusively by one orthogonal module."""

    slot_id: str
    owner_module: str
    center_xz: list[float]
    size_xyz: list[float]
    ground_y: float = 0.0
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_prompt_noun_phrases(task_prompt: str, max_phrases: int = 10) -> list[str]:
    """Task-agnostic lightweight physical noun-phrase extractor for SigLIP2 Prompt-Noun Alignment.

    Extracts concrete visual/physical phrases cleanly from English or mixed prompts without
    any domain-specific dictionary.
    """
    # Normalize punctuation into clause separators
    cleaned = re.sub(r"[\n\r;()\[\]{}]+", ",", task_prompt)
    # Split on commas, Chinese punctuation, and connecting prepositions/conjunctions
    raw_chunks = re.split(r"[,，、。；]|\b(?:with|and|featuring|including|showing|having|along|around|inside|outside|through|into|from|on|in|at|by|for|to|of)\b", cleaned, flags=re.I)
    stop_prefixes = (
        "a ", "an ", "the ", "this ", "that ", "these ", "those ", "some ", "several ", "multiple ",
        "interactive ", "3d ", "three.js ", "fixed ", "switchable ", "controllable ", "detailed ",
        "create ", "build ", "render ", "make ", "draw ", "design ", "showcase ", "display ",
    )
    abstract_skip = {
        "view", "views", "viewpoint", "viewpoints", "camera", "angle", "angles", "weather",
        "time", "time of day", "season", "seasons", "mode", "modes", "toggle", "controls",
        "ui", "hud", "panel", "button", "buttons", "scene", "box", "display box", "diorama",
        "atmosphere", "lighting", "palette", "animation", "movement", "control",
    }

    phrases: list[str] = []
    seen: set[str] = set()
    for ch in raw_chunks:
        s = re.sub(r"\s+", " ", ch).strip(" .:-'\"!?")
        low = s.lower()
        changed = True
        while changed:
            changed = False
            for pref in stop_prefixes:
                if low.startswith(pref):
                    s = s[len(pref):].strip()
                    low = s.lower()
                    changed = True
        if len(s) < 3 or len(s.split()) > 5:
            continue
        if low in abstract_skip or low in seen:
            continue
        # Must contain at least 2 ASCII letters or CJK chars
        if not re.search(r"[a-zA-Z]{2,}|[\u4e00-\u9fff]{2,}", s):
            continue
        seen.add(low)
        phrases.append(s)
        if len(phrases) >= max_phrases:
            break
    return phrases


def build_universal_layout_contract(
    bp_v6: dict[str, Any],
    *,
    has_actors: bool = True,
    stage_radius: float = 12.0,
) -> dict[str, Any]:
    """Build a domain-general upfront 3D Spatial Layout Contract from V6's sealed 3D blueprint.

    Prevents inter-module duplicate buildings and camera-blocking collisions by assigning
    exclusive 3D footprint ownership BEFORE any module writes a line of code.
    """
    sub = bp_v6.get("subject_absolute_3d") or {}
    sz = sub.get("size_3d_world") or [1.6, 1.2, 1.6]
    # Scale V6 camera-height proportions into a comfortable showcase world box (hero ~6-8m wide)
    scale_mul = float(np.clip(6.5 / max(float(sz[0]), 0.8), 2.5, 5.5))
    hero_w = round(float(np.clip(float(sz[0]) * scale_mul, 5.5, 8.5)), 2)
    hero_h = round(float(np.clip(float(sz[1]) * scale_mul * 0.85, 3.2, 5.0)), 2)
    hero_d = round(float(np.clip(float(sz[2]) * scale_mul, 4.8, 7.5)), 2)

    reservations: list[SpatialReservation] = [
        SpatialReservation(
            slot_id="primary_structure_lot",
            owner_module="mod_static_structures",
            center_xz=[-1.2, -1.2],
            size_xyz=[hero_w, hero_h, hero_d],
            ground_y=0.0,
            notes="Exclusive footprint for primary structure & interior. `mod_world_stage` MUST leave this lot completely clear (flat foundation pad only, ZERO walls/roofs here!).",
        ),
        SpatialReservation(
            slot_id="foreground_viewing_corridor",
            owner_module="mod_interaction_camera",
            center_xz=[4.5, 4.8],
            size_xyz=[7.0, 5.0, 7.0],
            ground_y=0.0,
            notes="Clear sightline & viewing zone facing the `+X/+Z` front of the primary structure. NO poles, trees, or opaque walls allowed inside this corridor!",
        ),
    ]
    if has_actors:
        reservations.append(
            SpatialReservation(
                slot_id="actor_circulation_zone",
                owner_module="mod_articulated_actors",
                center_xz=[2.2, 3.2],
                size_xyz=[8.0, 2.2, 8.0],
                ground_y=0.0,
                notes="Pedestrian/actor paths along the raised sidewalk & through the front entrance into the interior. Actors query `ctx.stage.getGroundY(x, z)` every frame.",
            )
        )

    return {
        "stage_bounds_xz": [-stage_radius, stage_radius, -stage_radius, stage_radius],
        "ground_convention": "road/base at y=0.0; raised walkway/curb at y=0.14 if present; ALL modules MUST query `ctx.stage.getGroundY(x, z)` so actors & props never float or sink.",
        "front_facing_axis": "+Z and +X faces are the open showcase front facing the default 3/4 camera at `(+11, +7.5, +12)`.",
        "reservations": [r.to_dict() for r in reservations],
    }


def _hdr_lighting_params(atm: dict[str, Any]) -> dict[str, Any]:
    """Compute scene lighting parameters from scene_atmosphere, unlocking true HDR contrast when active."""
    mean_l = float(atm.get("mean_luminance", 40.0))
    hdr = atm.get("hdr_profile") or {}
    if hdr.get("active"):
        l5 = hdr.get("luma_p02_p10_p50_p90_p99") or [4.0, 12.0, mean_l, 78.0, 92.0]
        return {
            "exposure": float(hdr.get("tone_mapping_exposure", 1.08)),
            "ambientIntensity": float(hdr.get("recommended_ambient", 0.10)),
            "sunIntensity": float(hdr.get("recommended_key_sun", 0.30)),
            "pointLightIntensity": float(hdr.get("recommended_point_light", 0.0)),
            "keyFillRatio": float(hdr.get("key_fill_ratio", 7.5)),
            "shadowContrast": str(hdr.get("shadow_contrast", "deep_hdr")),
            "hdrActive": True,
            "hdrMode": str(hdr.get("mode", "auto")),
            "hdrReason": str(hdr.get("trigger_reason", "auto_hdr")),
            "lumaP02P99": [round(float(l5[0]), 1), round(float(l5[-1]), 1)],
            "dynamicSpan": round(float(hdr.get("dynamic_span", l5[-1] - l5[0])), 1),
        }
    exp = round(float(np.clip(0.76 + (mean_l - 35.0) / 70.0, 0.72, 1.15)), 2)
    amb = round(float(np.clip(0.24 + (mean_l - 30.0) / 140.0, 0.20, 0.52)), 2)
    sun = round(float(np.clip(0.58 + (mean_l - 35.0) / 100.0, 0.48, 1.08)), 2)
    l5 = atm.get("luma_p02_p10_p50_p90_p99") or [12.0, 20.0, mean_l, 76.0, 86.0]
    return {
        "exposure": exp,
        "ambientIntensity": amb,
        "sunIntensity": sun,
        "pointLightIntensity": 0.0,
        "keyFillRatio": round(sun / max(amb, 0.10), 1),
        "shadowContrast": "balanced_sdr",
        "hdrActive": False,
        "hdrMode": str(hdr.get("mode", "auto")),
        "hdrReason": str(hdr.get("trigger_reason", "auto_sdr_balanced")),
        "lumaP02P99": [round(float(l5[0]), 1), round(float(l5[-1]), 1)],
        "dynamicSpan": round(float(l5[-1] - l5[0]), 1),
    }


def _format_hdr_cue_line(atm: dict[str, Any]) -> str:
    hdr = atm.get("hdr_profile") or {}
    if not hdr.get("active"):
        return ""
    l5 = hdr.get("luma_p02_p10_p50_p90_p99") or [4.0, 12.0, 40.0, 76.0, 92.0]
    pt = float(hdr.get("recommended_point_light", 0.0))
    pt_txt = f" | local_emissive_point_light~{pt}" if pt > 0 else ""
    return (
        f"- High Dynamic Range Optics (HDR Active · mode={hdr.get('mode','auto')}, reason={hdr.get('trigger_reason')}): "
        f"luma p02..p99={l5[0]}..{l5[-1]} (span={hdr.get('dynamic_span')}) | key:fill~{hdr.get('key_fill_ratio')}:1 | "
        f"ambient~{hdr.get('recommended_ambient')} | key_sun_or_moon~{hdr.get('recommended_key_sun')}{pt_txt} | "
        f"ACESFilmic exposure~{hdr.get('tone_mapping_exposure')}. "
        f"Keep deep shadow floors genuinely dark while letting bright local lights / specular highlights carve dramatic depth."
    )


def format_v61_blueprint_cues(bp_v6: dict[str, Any], layout_contract: dict[str, Any]) -> str:
    """Format V6.1 zero-image prompt-aligned 3D blueprint + upfront spatial reservations."""
    cam = bp_v6["camera_3d"]
    atm = bp_v6["scene_atmosphere"]
    ents = bp_v6["entity_inventory"]

    lines = [
        "=== VisualOcean V6.1 Sealed 3D Structural & PBR Blueprint (Zero Reference Images) ===",
        f"- Camera & Framing Prior: fov_x={cam['fov_x_deg']}deg | horizon_y={cam['horizon_y_norm']} | pitch={cam['pitch_deg']}deg",
        f"- Character Lived Atmosphere & PBR Baseline: mean_luma={atm['mean_luminance']}/100 | luma(p10/p50/p90)={atm['luma_p10_p50_p90']} | chroma={atm['mean_chroma']} | warm_cool={atm['warm_cool_index']:+.3f} | roughness_mean={atm['roughness_mean']} | metallic_mean={atm['metallic_mean']} | emissive_share={atm['emissive_share']:.1%} | palette={atm['chromatic_palette']}",
    ]
    hdr_line = _format_hdr_cue_line(atm)
    if hdr_line:
        lines.append(hdr_line)
    lines.extend([
        "- Shared 3D Layout Contract (STRICT OWNERSHIP — ZERO DUPLICATE BUILDINGS OR SIGHTLINE BLOCKERS):",
        f"  * stage_bounds_xz={layout_contract['stage_bounds_xz']} | {layout_contract['front_facing_axis']}",
        f"  * ground_convention: {layout_contract['ground_convention']}",
    ])
    for r in layout_contract["reservations"]:
        lines.append(
            f"  * RESERVATION `{r['slot_id']}` (owner=`{r['owner_module']}`): center_xz={r['center_xz']}, size_xyz={r['size_xyz']} — {r['notes']}"
        )

    lines.append("- Prompt-Aligned & Character-Memory 3D Entity Specs (PBR + Multimodal Spatial Peaks):")
    for i, e in enumerate(ents[:10], 1):
        anchor_tag = f"prompt='{e['prompt_anchor']}' -> " if e.get("prompt_anchor") else f"[{e.get('match_source','memory')}] "
        p0 = (e.get("spatial_peaks") or [{}])[0]
        rel_str = f"rel_peak={p0.get('rel_xyz')}" if p0.get("rel_xyz") else f"pos3d={e['pos_3d_world']}"
        lines.append(
            f"  [{i}] {anchor_tag}{e['label']} ({e['tier']}, fir={e['fir_share']:.2f}): "
            f"{rel_str} | size3d={e['size_3d']} | palette={e['chromatic_palette']} | luma_p50={e['luma_p10_p50_p90'][1]} | "
            f"PBR(albedo={e['albedo_rgb']}, rough={e['roughness']}, metal={e['metallic']}, emissive={e['emissive']}, trans={e['translucent']})"
        )
    return "\n".join(lines)


def build_v61_orthogonal_blueprint(
    task_prompt: str,
    bp_v6: dict[str, Any],
    *,
    has_actors: bool = True,
    has_interaction: bool = True,
) -> tuple[MacroBlueprint, dict[str, Any]]:
    """Build a domain-general 5-layer orthogonal MacroBlueprint + shared 3D Layout Contract."""
    cam = bp_v6["camera_3d"]
    atm = bp_v6["scene_atmosphere"]
    pal = list(atm.get("chromatic_palette") or ["#161b26", "#2c3342", "#52463a", "#e8c488"])
    while len(pal) < 4:
        pal.append("#384252")

    mean_l = float(atm.get("mean_luminance", 40.0))
    wc = float(atm.get("warm_cool_index", 0.0))
    fov = float(np.clip(cam.get("fov_x_deg", 46.0), 36.0, 58.0))
    hor_y = float(np.clip(cam.get("horizon_y_norm", 0.44), 0.28, 0.62))
    light_p = _hdr_lighting_params(atm)

    layout_contract = build_universal_layout_contract(bp_v6, has_actors=has_actors, stage_radius=12.0)

    scene_params = {
        "bgHex": pal[0],
        "midHex": pal[1],
        "fgHex": pal[2],
        "subjectHex": pal[3],
        **light_p,
        "fogDensity": 0.015 if (light_p["hdrActive"] and light_p["shadowContrast"] == "deep_hdr") else (0.014 if mean_l < 42 else 0.010),
        "warmCool": round(float(np.clip(wc, -1.0, 1.0)), 3),
        "cameraFov": round(fov, 1),
        "cameraDistMul": 1.0,
        "cameraYawOffset": 0.0,
        "cameraPitchOffset": 0.0,
        "compHorizonY": round(hor_y, 3),
        "roughnessMean": round(float(atm.get("roughness_mean", 0.50)), 3),
        "emissiveShare": round(float(atm.get("emissive_share", 0.17)), 3),
    }

    subs: list[SubdomainPlan] = [
        SubdomainPlan(
            id="mod_world_stage", role="world_stage", domain="three", units="world",
            bounds=[-12, 0, 24, 10, 24], pivot=[0, 0, 0], mount="scene", layer=0,
            focus_layers=["background", "foreground"], target_lines_hint=V6_ROLE_LINE_BUDGETS["world_stage"],
        ),
        SubdomainPlan(
            id="mod_static_structures", role="static_structures", domain="three", units="world",
            bounds=[-5, 0, 9, 5, 8], pivot=[-1.2, 0, -1.2], mount="scene", layer=1,
            focus_layers=["subject", "midground"], target_lines_hint=V6_ROLE_LINE_BUDGETS["static_structures"],
        ),
    ]
    if has_actors:
        subs.append(
            SubdomainPlan(
                id="mod_articulated_actors", role="articulated_actors", domain="three", units="world",
                bounds=[-6, 0, 14, 2.5, 14], pivot=[0, 0, 0], mount="scene", layer=2,
                focus_layers=["subject", "foreground"], target_lines_hint=V6_ROLE_LINE_BUDGETS["articulated_actors"],
            )
        )
    if has_interaction:
        subs.append(
            SubdomainPlan(
                id="mod_interaction_camera", role="interaction_camera", domain="three", units="world",
                bounds=[-12, 0, 24, 10, 24], pivot=[0, 0, 0], mount="scene", layer=3,
                focus_layers=["subject"], target_lines_hint=V6_ROLE_LINE_BUDGETS["interaction_camera"],
            )
        )
    subs.append(
        SubdomainPlan(
            id="mod_atmosphere_fx", role="atmosphere_fx", domain="three", units="world",
            bounds=[-12, 0, 24, 12, 24], pivot=[0, 0, 0], mount="scene", layer=4,
            focus_layers=["background", "midground", "foreground"], target_lines_hint=V6_ROLE_LINE_BUDGETS["atmosphere_fx"],
        )
    )

    bp = MacroBlueprint(
        task_prompt=task_prompt,
        domain="three",
        width=960,
        height=600,
        outer_skin_cues=format_v61_blueprint_cues(bp_v6, layout_contract),
        layered_target={},
        scene_params=scene_params,
        subdomains=subs,
        visual_memory_chips=[],
        experience_text_hints=[],
    )
    return bp, layout_contract


# ---------------------------------------------------------------------------
# V6.2 Root-Cause Architecture: Dynamic Interface Schema + Elastic Layers
# (ZERO hardcoded business labels, ZERO fixed [-1.2,-1.2] composition boxes,
#  100% modality-general across 3D / 2D Canvas / SVG / Pixel / Web)
# ---------------------------------------------------------------------------
def build_dynamic_interface_schema(
    task_prompt: str,
    *,
    modality: str = "three",
    explicit_state_schema: dict[str, list[str]] | None = None,
    explicit_anchors: list[str] | None = None,
) -> dict[str, Any]:
    """Dynamically derive a task-specific typed interface contract from ANY prompt.

    Zero business labels are hardcoded in the engine:
      - Automatically detects explicit toggle groups written in prompts like
        `Label (OptA / OptB / OptC)` or `Label (OptA, OptB, OptC)`.
      - Allows callers or an upfront planner LLM to pass `explicit_state_schema` / `explicit_anchors`.
      - Returns a compact typed JSON contract shared verbatim across all layers so no module
        ever guesses state key names or anchor types.
    """
    state_schema: dict[str, list[str]] = {}
    if explicit_state_schema:
        for k, vals in explicit_state_schema.items():
            clean_k = re.sub(r"[^a-zA-Z0-9_]", "", str(k).strip())
            if clean_k and vals:
                state_schema[clean_k] = [str(v).strip() for v in vals if str(v).strip()]
    else:
        # Generic pattern: `<Phrase> (<opt1> / <opt2> / ...)` or `(<opt1>, <opt2>, ...)`
        for m in re.finditer(r"([A-Za-z][A-Za-z0-9 _-]{1,28})\s*\(([^()]{3,90})\)", task_prompt):
            raw_lbl = m.group(1).strip()
            raw_opts = m.group(2).strip()
            # Keep only genuine choice lists separated by `/` or `,` (at least 2 short options)
            sep = "/" if "/" in raw_opts else ("," if "," in raw_opts else None)
            if not sep:
                continue
            opts = [re.sub(r"\s+", " ", o).strip(" .") for o in raw_opts.split(sep)]
            opts = [o for o in opts if 1 <= len(o) <= 22 and len(o.split()) <= 3]
            if len(opts) < 2 or len(opts) > 8:
                continue
            # Convert trailing 1-3 words of raw_lbl into clean camelCase key
            words = [w for w in re.split(r"[\s_-]+", raw_lbl) if w.lower() not in ("a", "an", "the", "of", "and", "to", "toggle", "switch", "switchable", "observation")]
            if not words:
                continue
            tail = words[-2:] if len(words) >= 2 else words
            key = tail[0].lower() + "".join(w.capitalize() for w in tail[1:])
            key = re.sub(r"[^a-zA-Z0-9]", "", key)
            if key and key not in state_schema:
                state_schema[key] = [o.lower().replace(" ", "_") for o in opts]

    initial_state = {k: vals[0] for k, vals in state_schema.items() if vals}
    anchor_type = "THREE.Vector3" if modality == "three" else "{ x: number, y: number }"
    anchors = list(explicit_anchors) if explicit_anchors else ["hero_center"]

    return {
        "modality": modality,
        "abi": "single_closure",
        "abi_signature": "function(ctx) { /* build & claim regions */ return function update(dt) { /* animate */ }; }",
        "state_schema": state_schema,
        "initial_state": initial_state,
        "anchor_type": anchor_type,
        "declared_anchors": anchors,
        "host_primitives": {
            "clock": "{ elapsedSec: number, dt: number }",
            "state": "{ get(k), set(patch), all(), subscribe(fn) }",
            "anchors": f"{{ set(name, vecLike) -> {anchor_type}, get(name) -> {anchor_type}|null, list() }}",
            "registry": (
                "{ claim(id, objOrBounds, kind), getBounds(id), isClear(x, z, radius, opts), list() }"
                if modality == "three"
                else "{ claim(id, rect, kind), getBounds(id), isClear(rect), list() }"
            ),
        },
    }


def select_elastic_roles(task_prompt: str, *, modality: str = "three", max_layers: int = 5) -> list[str]:
    """Select an elastic subset of 2..5 orthogonal roles based on actual task complexity.

    Avoids forcing unnecessary layers on simple static scenes while preserving full
    hero-first orthogonality for rich interactive worlds.
    """
    low = task_prompt.lower()
    has_actors = any(
        k in low
        for k in (
            "customer", "people", "person", "character", "girl", "boy", "walker", "npc",
            "enemy", "player", "animal", "fish", "bird", "car", "vehicle", "robot", "crowd",
            "顾客", "人物", "角色", "行人", "动物", "敌人", "玩家",
        )
    )
    has_interaction = any(
        k in low
        for k in (
            "interactive", "switch", "toggle", "viewpoint", "camera", "orbit", "control",
            "panel", "ui", "button", "game", "clickable", "slider",
            "交互", "切换", "视角", "面板", "按钮", "游戏", "展示盒子",
        )
    )
    has_atmosphere = any(
        k in low
        for k in (
            "rain", "snow", "fog", "weather", "night", "dusk", "dawn", "season", "light",
            "glow", "shadow", "particle", "atmosphere", "mist", "fire", "water",
            "雨", "雪", "雾", "天气", "季节", "光影", "氛围", "粒子",
        )
    )

    # Hero-first ordering: primary subject claims its natural V6 composition first,
    # then stage/environment adapts around ctx.registry without hardcoded coordinates!
    roles: list[str] = ["static_structures", "world_stage"]
    if has_actors:
        roles.append("articulated_actors")
    if has_interaction:
        roles.append("interaction_camera")
    if has_atmosphere or modality == "three":
        if "atmosphere_fx" not in roles:
            roles.append("atmosphere_fx")
    return roles[: max(2, min(5, int(max_layers)))]


def format_v62_blueprint_cues(
    bp_v6: dict[str, Any],
    interface_schema: dict[str, Any],
    soft_guidance_text: str = "",
) -> str:
    """Format V6.2 zero-image blueprint with dynamic interface schema & gentle non-coercive framing."""
    cam = bp_v6["camera_3d"]
    atm = bp_v6["scene_atmosphere"]
    sub = bp_v6.get("subject_absolute_3d") or {}
    ents = bp_v6.get("entity_inventory") or []

    lines = [
        "=== VisualOcean V6.2 Sealed Memory & Dynamic Interface Contract (Zero Reference Images) ===",
        f"- Modality & ABI: modality=`{interface_schema['modality']}` | ABI=`{interface_schema['abi_signature']}`",
        f"- Host Universal Primitives: {json.dumps(interface_schema['host_primitives'], ensure_ascii=False)}",
        f"- Task Dynamic State Schema (exact keys & values): {json.dumps(interface_schema['state_schema'], ensure_ascii=False)}",
        f"- Initial State: {json.dumps(interface_schema['initial_state'], ensure_ascii=False)}",
        f"- Declared Anchors ({interface_schema['anchor_type']}): {interface_schema['declared_anchors']}",
        "- Free Composition via Dynamic Occupancy Registry (NO hardcoded coordinate boxes):",
        f"  * Character Framing Prior: fov_x={cam['fov_x_deg']}deg | horizon_y={cam['horizon_y_norm']} | pitch={cam['pitch_deg']}deg | subject_hint_pos={sub.get('pos_3d_world')} | subject_hint_size={sub.get('size_3d_world')}",
        "  * Primary layer (`static_structures`) places the hero freely where the scene feels strongest, then calls `ctx.registry.claim('hero', heroGroup, 'structure')` and registers key anchors via `ctx.anchors.set(name, vec)`.",
        "  * Surrounding layers query `ctx.registry.isClear(...)` and `ctx.anchors.get(...)` so props and actors naturally adapt around the hero without overlap or camera occlusion.",
    ]
    if soft_guidance_text:
        lines.append(f"- {soft_guidance_text}")
    else:
        lines.append(
            f"- Character Lived Atmosphere Inspiration: mean_luma={atm['mean_luminance']}/100 | "
            f"warm_cool={atm['warm_cool_index']:+.3f} | roughness_mean={atm['roughness_mean']} | "
            f"emissive_share={atm['emissive_share']:.1%} | palette={atm['chromatic_palette']}"
        )
    hdr_line = _format_hdr_cue_line(atm)
    if hdr_line:
        lines.append(hdr_line)

    lines.append("- Prompt-Aligned & Character-Memory Entities (plus on-demand `vo_v6_recall_entity` / `vo_v6_spatial_prior` available mid-thought):")
    for i, e in enumerate(ents[:10], 1):
        anchor_tag = f"prompt='{e['prompt_anchor']}' -> " if e.get("prompt_anchor") else f"[{e.get('match_source', 'memory')}] "
        p0 = (e.get("spatial_peaks") or [{}])[0]
        rel_str = f"rel_peak={p0.get('rel_xyz')}" if p0.get("rel_xyz") else f"pos3d={e.get('pos_3d_world')}"
        lines.append(
            f"  [{i}] {anchor_tag}{e['label']} ({e['tier']}, fir={e['fir_share']:.2f}): "
            f"{rel_str} | size3d={e['size_3d']} | palette={e['chromatic_palette']} | "
            f"PBR(albedo={e['albedo_rgb']}, rough={e['roughness']}, metal={e['metallic']}, emissive={e['emissive']})"
        )
    return "\n".join(lines)


def build_v62_elastic_blueprint(
    task_prompt: str,
    bp_v6: dict[str, Any],
    *,
    modality: str = "three",
    interface_schema: dict[str, Any] | None = None,
    soft_guidance_text: str = "",
    max_layers: int = 5,
) -> tuple[MacroBlueprint, dict[str, Any]]:
    """Build a V6.2 modality-general, hero-first elastic MacroBlueprint + Dynamic Interface Schema."""
    schema = interface_schema or build_dynamic_interface_schema(task_prompt, modality=modality)
    roles = select_elastic_roles(task_prompt, modality=modality, max_layers=max_layers)

    cam = bp_v6["camera_3d"]
    atm = bp_v6["scene_atmosphere"]
    pal = list(atm.get("chromatic_palette") or ["#161b26", "#2c3342", "#52463a", "#e8c488"])
    while len(pal) < 4:
        pal.append("#384252")

    mean_l = float(atm.get("mean_luminance", 40.0))
    wc = float(atm.get("warm_cool_index", 0.0))
    fov = float(np.clip(cam.get("fov_x_deg", 46.0), 36.0, 58.0))
    hor_y = float(np.clip(cam.get("horizon_y_norm", 0.44), 0.28, 0.62))
    light_p = _hdr_lighting_params(atm)

    scene_params = {
        "bgHex": pal[0],
        "midHex": pal[1],
        "fgHex": pal[2],
        "subjectHex": pal[3],
        **light_p,
        "fogDensity": 0.015 if (light_p["hdrActive"] and light_p["shadowContrast"] == "deep_hdr") else (0.014 if mean_l < 42 else 0.010),
        "warmCool": round(float(np.clip(wc, -1.0, 1.0)), 3),
        "cameraFov": round(fov, 1),
        "compHorizonY": round(hor_y, 3),
        "roughnessMean": round(float(atm.get("roughness_mean", 0.50)), 3),
        "emissiveShare": round(float(atm.get("emissive_share", 0.17)), 3),
    }

    units = "world" if modality == "three" else "pixel"
    subs: list[SubdomainPlan] = []
    for idx, role in enumerate(roles):
        subs.append(
            SubdomainPlan(
                id=f"mod_{role}",
                role=role,
                domain=modality,
                units=units,
                bounds=[-12, 0, 24, 12, 24] if modality == "three" else [0, 0, 960, 600, 0],
                pivot=[0, 0, 0],
                mount="scene" if modality == "three" else "canvas",
                layer=idx,
                focus_layers=["subject"] if role in ("static_structures", "articulated_actors") else ["background", "foreground"],
                target_lines_hint=V6_ROLE_LINE_BUDGETS.get(role, "100-160"),
            )
        )

    bp = MacroBlueprint(
        task_prompt=task_prompt,
        domain=modality,
        width=960,
        height=600,
        outer_skin_cues=format_v62_blueprint_cues(bp_v6, schema, soft_guidance_text=soft_guidance_text),
        layered_target={},
        scene_params=scene_params,
        subdomains=subs,
        visual_memory_chips=[],
        experience_text_hints=[],
    )
    return bp, schema
