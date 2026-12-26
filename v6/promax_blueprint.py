"""VisualOcean V6.4 ProMAX — 100% Memory-Driven Structural Blueprint, Emergent Game-Memory HUD Recall,
Domain-Agnostic 4-Stage Creator Cadence & Pure-CPU Visual Complexity Audit.

First-principles invariants:
  - ZERO hardcoded aesthetic themes, style words, or genre-specific HUD/gameplay templates.
  - Structural sub-part hierarchies are derived strictly from the character bundle's real
    SAM2 vertical 6-slice anatomy, internal sub-blobs, `rel_kind=1` (`parent_attachment`)
    spatial pairs, and `P6_texture` detail density.
  - UI/HUD priors are EMERGENT from recall: emitted ONLY when the character's own memory
    resonates with game-screen media AND the requested output is an interactive game,
    and synthesized by recalling game-interface visual cues from the character's 7-eye + P9
    2D layout memory (never hardcoded FPS ammo/wave/health templates).
  - Visual complexity audit adapts to the character's own recalled detail richness (never
    penalizes genuinely minimalist memory targets) and works alongside the Regression Brake.
  - Recommended default interference strength for ProMAX: 100%.
"""

from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from .security import MAX_CODE_SCAN_FILE_BYTES, open_image_rgb_safe
from .source_scan import source_evidence

PROMAX_DEFAULT_STRENGTH: int = 100

# ---------------------------------------------------------------------------
# Pillar 1: Empirical Hierarchical Structural Blueprint (SAM2 + rel_kind=1)
# ---------------------------------------------------------------------------
_TIER_NAMES = {
    "top": "crown_upper_silhouette",
    "upper_mid": "upper_structural_band",
    "center": "primary_core_mass",
    "lower_mid": "lower_support_band",
    "bottom": "base_plinth_footing",
    "base": "ground_contact_plinth",
}

_MESH_CONSTRUCTOR_RE = re.compile(
    r"\b(?:MeshInstance3D|MultiMeshInstance3D|BoxMesh|CylinderMesh|SphereMesh|CapsuleMesh|PrismMesh|TorusMesh|PlaneMesh|ArrayMesh|SurfaceTool|CSGBox3D|CSGCylinder3D|CSGSphere3D|CSGPolygon3D|THREE\.Mesh|THREE\.InstancedMesh|BoxGeometry|CylinderGeometry|SphereGeometry|ConeGeometry|PlaneGeometry|ExtrudeGeometry|LatheGeometry|BufferGeometry)\b"
)
_LIGHT_CONSTRUCTOR_RE = re.compile(
    r"\b(?:DirectionalLight3D|OmniLight3D|SpotLight3D|THREE\.DirectionalLight|THREE\.PointLight|THREE\.SpotLight|THREE\.HemisphereLight|THREE\.AmbientLight)\b"
)
_UI_CONSTRUCTOR_RE = re.compile(
    r"\b(?:Control|PanelContainer|Panel|ProgressBar|TextureProgressBar|MarginContainer|VBoxContainer|HBoxContainer|GridContainer|ColorRect|CanvasLayer|StyleBoxFlat|Label|Button)\b"
)
_MAT_CONSTRUCTOR_RE = re.compile(
    r"\b(?:StandardMaterial3D|ShaderMaterial|ORMStandardMaterial3D|FastNoiseLite|NoiseTexture2D|THREE\.MeshStandardMaterial|THREE\.MeshPhysicalMaterial|THREE\.ShaderMaterial|CanvasTexture)\b"
)


def parse_detail_density(raw_dd: Any, default: float = 0.55) -> float:
    """Parse categorical (`clean_broad_planes`/`low`/`medium`/`high`) or numeric detail_density."""
    if isinstance(raw_dd, str):
        return {
            "clean_broad_planes": 0.22,
            "low": 0.25,
            "medium": 0.55,
            "high": 0.85,
        }.get(raw_dd.strip().lower(), default)
    if raw_dd is not None:
        try:
            return float(np.clip(float(raw_dd), 0.05, 1.0))
        except (TypeError, ValueError):
            return default
    return default


def entropy_eye_demand(tex: dict[str, Any] | None) -> dict[str, Any]:
    """Compute continuous structural complexity demand strictly from the Entropy Eye (`P6_texture`)."""
    t = tex or {}
    # Handle either single dict or list from `recall_entropy_density`
    if isinstance(t, list):
        t = t[0] if t and isinstance(t[0], dict) else {}
    raw_dd = t.get("detail_density")
    dd_num = parse_detail_density(raw_dd, default=0.55)
    es = t.get("edge_sharpness")
    gr = t.get("fine_grain_rms")
    if es is not None or gr is not None:
        es_f = float(max(0.0, float(es if es is not None else 0.06)))
        gr_f = float(max(0.0, float(gr if gr is not None else 0.025)))
        demand = float(np.clip((es_f / 0.12) * 0.65 + (gr_f / 0.045) * 0.35, 0.08, 1.0))
    else:
        es_f = round(0.03 + 0.09 * dd_num, 4)
        gr_f = round(0.012 + 0.035 * dd_num, 4)
        demand = dd_num
    return {
        "entropy_demand": round(demand, 3),
        "edge_sharpness": round(es_f, 4),
        "fine_grain_rms": round(gr_f, 4),
        "detail_density": str(raw_dd or ("high" if demand >= 0.7 else ("medium" if demand >= 0.38 else "clean_broad_planes"))),
    }


def _find_attached_children_v64(idx: Any, sem_path: list[int], *, max_children: int = 4) -> list[dict[str, Any]]:
    """Query real empirical `rel_kind=1` (`parent_attachment`) children from `V64SevenEyeIndex.spatial_pairs`."""
    sp = getattr(idx, "spatial_pairs", None)
    if not isinstance(sp, dict) or not sp:
        return []
    path_set = {int(n) for n in sem_path}
    hits: list[tuple[float, int, dict[str, Any]]] = []
    for (sub_nid, obj_nid, rk), peaks in sp.items():
        if rk != 1 or not peaks:
            continue
        if int(sub_nid) in path_set and int(obj_nid) not in path_set:
            child_nid = int(obj_nid)
            p0 = peaks[0]
            w = float(p0.get("weight", 1.0))
            hits.append((w, child_nid, p0))
    hits.sort(key=lambda x: -x[0])
    out: list[dict[str, Any]] = []
    seen: set[int] = set()
    for w, child_nid, p0 in hits:
        if child_nid in seen:
            continue
        seen.add(child_nid)
        disp = "sub_part"
        if hasattr(idx, "honest_label_info") and child_nid in getattr(idx, "nodes", {}).get("semantic_eye", {}):
            disp, _, _ = idx.honest_label_info(child_nid)
        scale_xyz = p0.get("scale_xyz")
        size_ratio = p0.get("size_ratio") if p0.get("size_ratio") is not None else scale_xyz
        out.append({
            "child_node_id": child_nid,
            "label": disp,
            "rel_delta_xyz": p0.get("delta_xyz"),
            "scale_xyz": scale_xyz,
            "size_ratio": size_ratio,
            "weight": round(w, 2),
        })
        if len(out) >= max_children:
            break
    return out


def build_structural_blueprint_for_entity(
    *,
    cue: str,
    display_label: str | None = None,
    physical_role: str = "independent_object",
    comp_geometry: dict[str, Any] | None = None,
    texture_entropy: dict[str, Any] | None = None,
    pbr_material: dict[str, Any] | None = None,
    attached_children: list[dict[str, Any]] | None = None,
    strength: int = PROMAX_DEFAULT_STRENGTH,
) -> dict[str, Any]:
    """Build a zero-hardcoded-style hierarchical structural decomposition from real SAM2 + P6 + spatial memory."""
    comp = comp_geometry or {}
    tex = texture_entropy or {}
    pbr = pbr_material or {}
    children = list(attached_children or [])

    aspect_wh = float(comp.get("aspect_wh") or 1.0)
    ent_sig = entropy_eye_demand(tex)
    detail_density = float(ent_sig["entropy_demand"])
    rough = float(pbr.get("roughness") if pbr.get("roughness") is not None else 0.55)
    metal = float(pbr.get("metallic_calibrated", pbr.get("metallic_raw", 0.18)) or 0.18)

    # 1. Convert empirical SAM2 vertical 6-slices into concrete structural tiers
    tiers: list[dict[str, Any]] = []
    for sl in (comp.get("vertical_6slices") or []):
        fill = float(sl.get("fill_ratio", 0.0))
        width = float(sl.get("width_ratio", 0.0))
        if fill < 0.08 and width < 0.08:
            continue
        z = str(sl.get("zone") or "center")
        tiers.append({
            "tier_role": _TIER_NAMES.get(z, f"tier_{z}"),
            "zone": z,
            "width_ratio": round(width, 3),
            "fill_ratio": round(fill, 3),
            "rel_luma": round(float(sl.get("rel_luma_profile", 0.5)), 3),
        })
    if not tiers:
        if physical_role in ("ground_shell", "sky_shell"):
            tiers = [
                {"tier_role": "primary_surface_plane", "zone": "base", "width_ratio": 1.0, "fill_ratio": 0.9, "rel_luma": 0.45},
                {"tier_role": "secondary_relief_segments", "zone": "center", "width_ratio": 0.85, "fill_ratio": 0.45, "rel_luma": 0.55},
            ]
        else:
            tiers = [
                {"tier_role": "base_plinth_footing", "zone": "bottom", "width_ratio": round(min(1.0, 0.72 + 0.12 * min(aspect_wh, 2.0)), 3), "fill_ratio": 0.85, "rel_luma": 0.38},
                {"tier_role": "primary_core_mass", "zone": "center", "width_ratio": 0.68, "fill_ratio": 0.78, "rel_luma": 0.52},
                {"tier_role": "crown_upper_silhouette", "zone": "top", "width_ratio": 0.52, "fill_ratio": 0.45, "rel_luma": 0.64},
            ]

    # 2. Convert empirical SAM2 internal sub-blobs into attached surface detail panels/recesses
    surface_subparts: list[dict[str, Any]] = []
    for bi, bl in enumerate((comp.get("sub_blobs") or [])[:4]):
        contrast = float(bl.get("rel_luma_contrast", 0.0))
        surface_subparts.append({
            "part_id": f"surface_feature_{bi + 1}",
            "uv_center": bl.get("uv_center", [0.5, 0.5]),
            "uv_span": bl.get("uv_span", [0.2, 0.2]),
            "luma_contrast": round(contrast, 2),
            "relief_hint": "recessed_or_darker_panel" if contrast < -0.05 else ("raised_or_lit_trim" if contrast > 0.05 else "chamfered_trim"),
            "area_ratio": bl.get("area_ratio", 0.12),
        })
    if not surface_subparts and physical_role == "independent_object":
        surface_subparts = [
            {"part_id": "structural_ribs_or_bevels", "uv_center": [0.5, 0.5], "uv_span": [0.8, 0.18], "luma_contrast": -0.12, "relief_hint": "recessed_or_darker_panel", "area_ratio": 0.15},
            {"part_id": "secondary_silhouette_fixture", "uv_center": [0.5, 0.18], "uv_span": [0.35, 0.22], "luma_contrast": 0.14, "relief_hint": "raised_or_lit_trim", "area_ratio": 0.10},
        ]

    # 3. Entropy-Eye-driven target sub-mesh count (clean_broad_planes stays minimal; high entropy scales up!)
    s_factor = 0.65 + 0.55 * (max(0, min(100, int(strength))) / 100.0)
    base_parts = len(tiers) + len(surface_subparts) + len(children)
    if detail_density < 0.28:
        target_submesh_count = int(max(2, min(6, round(base_parts * 0.7 * s_factor))))
    else:
        raw_submeshes = (len(tiers) * 2 + len(surface_subparts) * 2 + len(children) * 2) * (0.55 + 1.05 * detail_density) * s_factor
        min_sub = 4 if physical_role in ("ground_shell", "sky_shell") else 6
        target_submesh_count = int(max(min_sub, min(36, round(raw_submeshes))))

    # 4. Material contrast pairing (base vs structural trim) derived from empirical PBR
    trim_rough = round(float(np.clip(rough - 0.16 if rough > 0.45 else rough + 0.16, 0.12, 0.92)), 2)
    trim_metal = round(float(np.clip(metal + 0.22 if metal < 0.5 else metal - 0.18, 0.02, 0.95)), 2)

    return {
        "cue": cue,
        "display_label": display_label or cue,
        "physical_role": physical_role,
        "has_sam2_anatomy": bool(comp.get("has_sam2_anatomy")),
        "aspect_wh": round(aspect_wh, 2),
        "entropy_eye": ent_sig,
        "detail_density": round(detail_density, 3),
        "target_submesh_count": target_submesh_count,
        "structural_tiers": tiers,
        "surface_subparts": surface_subparts,
        "attached_children": children,
        "material_contrast_pair": {
            "primary": {"roughness": round(rough, 2), "metallic": round(metal, 2)},
            "structural_trim": {"roughness": trim_rough, "metallic": trim_metal},
        },
        "procedural_assembly_rule": (
            f"Assemble `{cue}` from ~{target_submesh_count} distinct procedural sub-meshes/instances "
            f"across {len(tiers)} structural tiers + {len(surface_subparts)} surface relief details "
            "using contrasting primary vs trim roughness/metallic materials (avoid single monolithic primitive)."
        ),
    }


def blueprint_for_medium(blueprint: dict[str, Any], modality: str) -> dict[str, Any]:
    """Keep the retrieved anatomy; a projected form need not be built from meshes."""
    if modality == "three":
        return blueprint
    result = dict(blueprint)
    result.pop("target_submesh_count", None)
    result["procedural_assembly_rule"] = (
        "Use the recalled silhouette, tiers and relative contrast as 2D shape and layering cues, "
        "simplifying detail when the Entropy Eye demand is low."
    )
    return result


def decompose_archetype_from_v64(
    v64_engine: Any,
    phrase: str,
    *,
    strength: int = PROMAX_DEFAULT_STRENGTH,
) -> dict[str, Any]:
    """Decompose an arbitrary phrase using V6.4 1.68M-node seven-eye SigLIP2 soft-neighbor aggregation."""
    # VisualOceanV64CreatorEngine stores the 7-eye index on `.seven_eye` (accept `.index` for mocks/legacy)
    _se = getattr(v64_engine, "seven_eye", None)
    idx = _se if getattr(_se, "available", False) is True else getattr(v64_engine, "index", None)
    if idx is None or getattr(idx, "available", False) is not True:
        return build_structural_blueprint_for_entity(cue=phrase, strength=strength)
    vec = v64_engine.encode_text(phrase)
    hits = idx.query_semantic_beam(vec, top_k_roots=12)
    if not hits:
        return build_structural_blueprint_for_entity(cue=phrase, strength=strength)

    # Top-K SigLIP2 visual soft-neighbor aggregation so OOV phrases never collapse into one generic fallback!
    top_hits = hits[:3]
    weights = [max(0.05, float(h.get("leaf_score", 0.1))) ** 2 for h in top_hits]
    w_sum = sum(weights) + 1e-8

    # Prefer the highest-scoring neighbor that has genuine SAM2 vertical_6slices / sub_blobs anatomy
    best_comp: dict[str, Any] = {}
    for h in top_hits:
        cand_comp = idx.recall_comp_geometry(h["path"])
        if not best_comp:
            best_comp = cand_comp
        if cand_comp.get("has_sam2_anatomy") and (cand_comp.get("vertical_6slices") or cand_comp.get("sub_blobs")):
            best_comp = cand_comp
            break

    # Similarity-weighted Entropy Eye (`edge_sharpness`, `fine_grain_rms`) & PBR material across Top-K neighbors
    es_acc = gr_acc = r_acc = m_acc = em_acc = 0.0
    children_all: list[dict[str, Any]] = []
    seen_child_ids: set[int] = set()
    for h, w in zip(top_hits, weights):
        wn = w / w_sum
        ent_list = idx.recall_entropy_density(h["path"], top_k=1) if hasattr(idx, "recall_entropy_density") else []
        t0 = ent_list[0] if ent_list else {}
        es_acc += float(t0.get("edge_sharpness", 0.06)) * wn
        gr_acc += float(t0.get("fine_grain_rms", 0.025)) * wn
        p0 = idx.recall_material_pbr(h["path"])
        r_acc += float(p0.get("roughness", 0.55)) * wn
        m_acc += float(p0.get("metallic_calibrated", p0.get("metallic_raw", 0.18))) * wn
        em_acc += float(p0.get("emissive", 0.01)) * wn
        for ch in _find_attached_children_v64(idx, h["path"], max_children=3):
            cid_n = int(ch.get("child_node_id", -1))
            if cid_n not in seen_child_ids:
                seen_child_ids.add(cid_n)
                children_all.append(ch)
                if len(children_all) >= 5:
                    break

    agg_density = "high" if es_acc >= 0.09 else ("medium" if es_acc >= 0.055 else "clean_broad_planes")
    agg_tex = {
        "edge_sharpness": round(es_acc, 4),
        "fine_grain_rms": round(gr_acc, 4),
        "detail_density": agg_density,
    }
    agg_pbr = {
        "roughness": round(r_acc, 3),
        "metallic_calibrated": round(m_acc, 3),
        "emissive": round(em_acc, 3),
    }

    top = top_hits[0]
    bp = build_structural_blueprint_for_entity(
        cue=phrase,
        display_label=top.get("display_label"),
        physical_role=(top.get("physical_space") or {}).get("physical_role", "independent_object"),
        comp_geometry=best_comp,
        texture_entropy=agg_tex,
        pbr_material=agg_pbr,
        attached_children=children_all[:4],
        strength=strength,
    )
    bp["matched_leaf_id"] = int(top["leaf_id"])
    bp["matched_leaf_score"] = round(float(top["leaf_score"]), 4)
    bp["soft_neighbor_leaves"] = [
        {"leaf_id": int(h["leaf_id"]), "label": h.get("display_label"), "score": round(float(h.get("leaf_score", 0.0)), 4)}
        for h in top_hits
    ]
    return bp


# ---------------------------------------------------------------------------
# Pillar 2: Emergent Recall-Side UI/HUD Thinking (from Character's Own Game Memory!)
# ---------------------------------------------------------------------------
# Contrast *deliverables*, not subject names or styles. These are embedding queries,
# never string matches, entity filters, or text to inject into a user's project.
_PLAYABLE_OUTPUT = (
    "game interface with on-screen controls and menus",
    "playable interactive game, user controls the action",
    "interactive game with an on-screen interface",
    "交互式游戏画面，操作角色和游戏菜单",
)
_NON_OVERLAY_OUTPUT = (
    "still photo or illustration of an object or scene",
    "photograph of gaming equipment",
    "photo of a video game screen",
    "photograph of a video game interface",
    "screenshot of a website or dashboard",
    "application interface with menus and controls",
    "application interface and menus",
    "a non-game application interface",
    "a website about a game",
    "a video game scene with no hud",
    "摄影作品，游戏设备照片",
    "拍摄游戏屏幕的照片",
    "软件或网页界面截图",
)


def _probe_game_delivery(engine: Any, prompt: str) -> dict[str, Any] | None:
    """Compare the requested medium to competing uses of the same subject."""
    def unit(text: str) -> np.ndarray:
        vec = np.asarray(engine.encode_text(text), dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if vec.ndim != 1 or not math.isfinite(norm) or norm < 1e-5:
            raise ValueError("Missing semantic evidence")
        return vec / norm

    try:
        # The creator engine caches the fixed query vectors across calls.
        q = unit(prompt.strip().casefold()[:280])
        game = max(float(q @ unit(text)) for text in _PLAYABLE_OUTPUT)
        other = max(float(q @ unit(text)) for text in _NON_OVERLAY_OUTPUT)
    except Exception:
        return None  # Missing or unusable evidence must not add a synthetic overlay.
    return {
        "interactive_ui_sim": round(game, 3),
        "non_overlay_sim": round(other, 3),
        "margin": round(game - other, 3),
        "objective_interactive": game >= 0.50 and game - other >= 0.05,
    }


def recall_emergent_hud_from_memory(
    *,
    v64_engine: Any | None,
    spontaneous_medium: dict[str, Any] | None,
    plane_2d: dict[str, Any] | None,
    design_tokens: dict[str, Any] | None,
    interactive_scope: bool = False,
    raw_prompt: str | None = None,
) -> dict[str, Any]:
    """Let the character's own memory + objective semantic scope decide whether UI/HUD belongs here.

    Zero keyword blacklists/whitelists:
    - Neutral uniform priors (`is_neutral=True` / 0.25 each) and diffuse softmax weights are never game evidence.
    - When a real semantic encoder (`v64_engine.encode_text`) and `raw_prompt` are available, also checks
      objective interactive/UI semantic resonance vs unobstructed pure visual scenes so a gaming-heavy character
      never forces HUD chrome onto pure architectural/still-life photography or paintings.
    - When `hud_emergent=True`, performs a genuine recall query into the character's 7-eye + P9 2D
      layout memory (`stuff_strips`, `sky_band_y`, `ground_band_y`, `horizon_y`, plus recalled UI
      overlay surface material/proportion cues) with ZERO hardcoded FPS ammo/wave/health templates.
    """
    sp = spontaneous_medium or {}
    weights = sp.get("emergent_weights") or {}
    game_w = float(weights.get("game_virtual", 0.0) or 0.0)
    dom = str(sp.get("dominant_spontaneous_medium") or "")
    is_neutral = bool(sp.get("is_neutral")) or dom in ("", "neutral_unified")
    other_max = max((float(v or 0.0) for k, v in weights.items() if k != "game_virtual"), default=0.0)
    # Neutral uniform priors (0.25 each) and diffuse non-dominant softmax weights are NEVER game evidence.
    if weights:
        memory_sees_game = (not is_neutral) and (dom == "game_virtual") and (game_w >= 0.40) and ((game_w - other_max) >= 0.10)
    else:
        memory_sees_game = (not is_neutral) and (dom == "game_virtual")

    # A game-related subject is not a request for a playable game. A trusted
    # interactive scope can supply missing intent, never overrule contrary evidence.
    semantic_interactive_probe = None
    if memory_sees_game and raw_prompt and raw_prompt.strip() and v64_engine is not None:
        semantic_interactive_probe = _probe_game_delivery(v64_engine, raw_prompt)
    objective_interactive = (
        semantic_interactive_probe["objective_interactive"] if semantic_interactive_probe else interactive_scope
    )
    if not (memory_sees_game and objective_interactive):
        out_no_hud: dict[str, Any] = {
            "hud_emergent": False,
            "spontaneous_game_weight": round(game_w, 3),
            "dominant_medium": dom or "unknown",
            "reason": "No combined objective interactive UI need and game-screen memory resonance; keep the viewport pure with zero overlay chrome.",
        }
        if semantic_interactive_probe is not None:
            out_no_hud["semantic_interactive_probe"] = semantic_interactive_probe
        return out_no_hud

    p2 = plane_2d or {}
    tok = design_tokens or {}
    horizon_y = float(np.clip(float(p2.get("horizon_y") if p2.get("horizon_y") is not None else 0.48), 0.22, 0.74))
    sky_band = p2.get("sky_band_y") or [0.0, round(horizon_y, 3)]
    gnd_band = p2.get("ground_band_y") or [round(min(0.85, horizon_y + 0.08), 3), 1.0]
    sky_y1 = float(sky_band[1]) if isinstance(sky_band, list) and len(sky_band) >= 2 else horizon_y
    gnd_y0 = float(gnd_band[0]) if isinstance(gnd_band, list) and len(gnd_band) >= 2 else min(0.82, horizon_y + 0.12)

    # Recall UI/HUD visual surface cues directly from the character's own 7-eye game-screen memory
    recalled_overlay_cues: dict[str, Any] = {
        "source": "p9_and_tokens_fallback",
        "overlay_area_share": 0.14,
        "overlay_roughness": 0.42,
        "overlay_emissive": 0.06,
        "overlay_translucent": 0.22,
        "panel_sub_hierarchy": [],
    }
    _se_h = getattr(v64_engine, "seven_eye", None) if v64_engine is not None else None
    idx = _se_h if getattr(_se_h, "available", False) is True else (getattr(v64_engine, "index", None) if v64_engine is not None else None)
    if idx is not None and getattr(idx, "available", False) is True and hasattr(v64_engine, "encode_text"):
        try:
            q_hud = v64_engine.encode_text("game screen HUD interface overlay bar panel")
            hits = idx.query_semantic_beam(q_hud, top_k_roots=6)
            if hits:
                top_h = hits[0]
                hpath = top_h["path"]
                h_comp = idx.recall_comp_geometry(hpath)
                h_pbr = idx.recall_material_pbr(hpath)
                recalled_overlay_cues = {
                    "source": "seven_eye_game_memory",
                    "matched_leaf_id": int(top_h["leaf_id"]),
                    "matched_label": top_h.get("display_label"),
                    "overlay_area_share": round(float(np.clip(h_comp.get("canvas_area_share", 0.14), 0.06, 0.24)), 3),
                    "overlay_aspect_wh": h_comp.get("aspect_wh", 2.4),
                    "overlay_roughness": h_pbr.get("roughness", 0.42),
                    "overlay_emissive": h_pbr.get("emissive", 0.06),
                    "overlay_translucent": h_pbr.get("translucent", 0.22),
                    "panel_sub_hierarchy": (h_comp.get("sub_blobs") or [])[:3],
                }
        except Exception:
            pass

    # Derive peripheral safe-zones purely from empirical horizon/sky/ground occupancy bands
    top_band_h = round(float(np.clip(sky_y1 * 0.22, 0.07, 0.12)), 3)
    bot_band_y0 = round(float(np.clip(max(0.78, gnd_y0 + (1.0 - gnd_y0) * 0.48), 0.78, 0.84)), 3)
    focal_corridor = [0.22, round(max(top_band_h + 0.03, horizon_y - 0.26), 3), 0.78, round(min(bot_band_y0 - 0.03, horizon_y + 0.28), 3)]

    transl = float(recalled_overlay_cues.get("overlay_translucent", 0.22) or 0.22)
    panel_alpha = round(float(np.clip(0.88 - 0.35 * transl, 0.68, 0.88)), 2)

    # Pure compositional UI zones (ZERO genre/FPS hardcoded labels — the artist maps task telemetry into these zones)
    peripheral_zones: list[dict[str, Any]] = [
        {
            "zone_id": "top_context_strip",
            "anchor": "top_center",
            "norm_rect_xyxy": [0.28, 0.02, 0.72, round(0.02 + top_band_h, 3)],
            "visual_role": "Compact upper-band status strip sitting inside the recalled upper negative-space margin; host progression/objective/environment telemetry.",
            "surface_tokens": {"bg": tok.get("bg_surface"), "border": tok.get("border_muted"), "text": tok.get("text_primary"), "alpha": panel_alpha},
        },
        {
            "zone_id": "lower_left_state_cluster",
            "anchor": "bottom_left",
            "norm_rect_xyxy": [0.02, bot_band_y0, 0.28, 0.96],
            "visual_role": "Grounded lower-left grouped panel with structured bars + numeric hierarchy (avoid unstyled bare text); host primary & secondary interactive state.",
            "surface_tokens": {"bg": tok.get("bg_surface"), "border": tok.get("border_muted"), "ok": tok.get("signal_ok"), "warn": tok.get("signal_warn"), "danger": tok.get("signal_danger"), "alpha": panel_alpha},
        },
        {
            "zone_id": "lower_right_action_cluster",
            "anchor": "bottom_right",
            "norm_rect_xyxy": [0.70, bot_band_y0, 0.98, 0.96],
            "visual_role": "Balanced lower-right grouped panel with active-item badge + segmented gauge + secondary slot readout; host active tools/abilities/resources.",
            "surface_tokens": {"bg": tok.get("bg_surface"), "border": tok.get("border_muted"), "accent": tok.get("accent_primary"), "text": tok.get("text_primary"), "alpha": panel_alpha},
        },
        {
            "zone_id": "bottom_micro_legend",
            "anchor": "bottom_center",
            "norm_rect_xyxy": [0.30, 0.935, 0.70, 0.985],
            "visual_role": "Low-prominence single-line control hint bar along the bottom edge.",
            "surface_tokens": {"text": tok.get("text_muted"), "alpha": round(max(0.55, panel_alpha - 0.15), 2)},
        },
    ]

    return {
        "hud_emergent": True,
        "trigger_reason": "spontaneous_game_memory_and_game_delivery",
        "semantic_interactive_probe": semantic_interactive_probe,
        "spontaneous_game_weight": round(game_w, 3),
        "dominant_medium": dom or "game_virtual",
        "derived_from_horizon_y": round(horizon_y, 3),
        "protected_focal_corridor_xyxy": focal_corridor,
        "recalled_overlay_cues": recalled_overlay_cues,
        "panel_polarity": tok.get("polarity", "dark"),
        "recommended_panel_alpha": panel_alpha,
        "menu_spatial_framing": (
            "Frame menus over a live rendered scene backdrop using a grounded translucent card aligned to "
            "`protected_focal_corridor_xyxy` / peripheral margin rather than a flat opaque black box."
        ),
        "peripheral_zones": peripheral_zones,
    }


# ---------------------------------------------------------------------------
# Pillar 3: Domain-Agnostic 4-Stage Creator Cadence (ZERO Genre Hardcoding!)
# ---------------------------------------------------------------------------
PROMAX_CREATOR_STAGES: tuple[dict[str, Any], ...] = (
    {
        "stage": 1,
        "id": "macro_space_and_lighting",
        "title": "Stage 1: Macro Spatial Shell, Horizon Framing & Lighting Rig",
        "focus": "Establish 3D/2D spatial shell, elevation/horizon framing, primary key + complementary fill lighting, atmospheric depth, and shared theme tokens.",
    },
    {
        "stage": 2,
        "id": "midground_structures_and_silhouettes",
        "title": "Stage 2: Decomposed Midground Structures & Secondary Silhouettes",
        "focus": "Assemble midground architectural masses and props using multi-tier structural blueprints (`structural_tiers` + `surface_subparts` + primary/trim material contrast; avoid monolithic single boxes).",
    },
    {
        "stage": 3,
        "id": "hero_details_and_material_craft",
        "title": "Stage 3: Hero Subject Multi-Part Craft, Tactile Materials & Feedback",
        "focus": "Build articulated multi-part hero foreground subjects/equipment and secondary agents with clear silhouette contrast, tactile PBR variation, and soft-falloff dynamic/audio feedback.",
    },
    {
        "stage": 4,
        "id": "emergent_ui_and_closed_loop_audit",
        "title": "Stage 4: Emergent UI/Menu Integration & Closed-Loop Visual Audit",
        "focus": "If `emergent_hud_recall.hud_emergent` is true, compose structured peripheral UI clusters & live-scene menu from recalled overlay cues; then capture rendered frame(s) and run `vo_v6_reflect`.",
    },
)


def build_promax_construction_plan(
    *,
    entity_blueprints: list[dict[str, Any]],
    high_detail_share: float = 0.45,
    hud_emergent: bool = False,
    strength: int = PROMAX_DEFAULT_STRENGTH,
    modality: str = "three",
) -> dict[str, Any]:
    """Only 3D deliverables have source mesh, material and texture targets."""
    s_norm = max(0.45, min(1.25, 0.55 + 0.65 * (max(0, min(100, int(strength))) / 100.0)))
    n_ent = max(1, len(entity_blueprints))
    ent_demands = [float((b.get("entropy_eye") or {}).get("entropy_demand", b.get("detail_density", 0.55))) for b in entity_blueprints]
    mean_ent_demand = float(np.mean(ent_demands)) if ent_demands else float(high_detail_share)
    sum_sub = sum(int(b.get("target_submesh_count", 8)) for b in entity_blueprints)
    avg_sub = max(2, int(round(sum_sub / n_ent)))

    governance = {
        "mean_entropy_demand": round(mean_ent_demand, 3),
        "high_detail_share": round(float(high_detail_share), 3),
        "hud_zones_emergent": 4 if hud_emergent else 0,
    }
    if modality != "three":
        return {
            "mode": "promax", "recommended_strength": PROMAX_DEFAULT_STRENGTH,
            "modality": modality, "source_geometry_applicable": False,
            "entropy_eye_governance": governance,
            "stage_gate": {
                "total_stages": 4,
                "stages": [
                    {**stage, "focus": focus} for stage, focus in zip(PROMAX_CREATOR_STAGES, (
                        "Establish the composition, value range and shared tokens.",
                        "Project the recalled silhouettes and their relative scale onto the plane.",
                        "Match the focal detail and contrast to the retrieved forms and Entropy Eye demand.",
                        "Integrate only requested interface elements, then verify the rendered frame and palette.",
                    ))
                ],
                "protocol": "Use the four stages as drawing guidance; verify the result with vo_v6_reflect.",
            },
        }

    # Pure Entropy-Eye-governed mesh floor: minimalist low-entropy scenes stay clean; high-entropy scenes demand rich sub-parts!
    if mean_ent_demand < 0.30:
        entropy_min_meshes = max(1, round(sum_sub * 1.2))
        stage_scale = 0.45
    else:
        entropy_min_meshes = int(max(120, round((sum_sub * (2.2 + 2.4 * mean_ent_demand) + high_detail_share * 120.0) * s_norm)))
        stage_scale = 1.0

    min_stage_primitives = {
        1: max(3, int(round((7 + mean_ent_demand * 6) * s_norm * stage_scale))),
        2: max(3, int(round((8 + mean_ent_demand * 8) * s_norm * stage_scale))),
        3: max(3, int(round((8 + mean_ent_demand * 8) * s_norm * stage_scale))),
        4: 6 if hud_emergent else 3,
    }
    return {
        "mode": "promax",
        "recommended_strength": PROMAX_DEFAULT_STRENGTH,
        "modality": modality, "source_geometry_applicable": True,
        "entropy_eye_governance": {
            **governance,
            "entropy_derived_min_3d_meshes": entropy_min_meshes,
            "target_submeshes_per_major_entity": avg_sub,
            "target_material_variants": 1 if mean_ent_demand < 0.30 else max(4, min(12, n_ent + 1)),
            "target_lighting_layers": max(1, int(round(1 + mean_ent_demand * 6))),
        },
        "stage_gate": {
            "total_stages": len(PROMAX_CREATOR_STAGES),
            "current_stage": 1,
            "completed_stages": [],
            "min_stage_primitives": min_stage_primitives,
            "stages": list(PROMAX_CREATOR_STAGES),
            "protocol": (
                "Progress through Stages 1 -> 2 -> 3 -> 4 in creator order. After completing each stage, call "
                "`vo_v6_layer_step_recall(completed_role=stage_id, next_role=next_stage_id, completed_layer_output=code_or_summary)` "
                "to verify structural depth against the Entropy Eye demand before moving on."
            ),
        },
    }


def audit_stage_output(
    stage_idx: int,
    completed_layer_output: str,
    min_required: int,
) -> dict[str, Any]:
    """Inspect visible code/summary submitted to `vo_v6_layer_step_recall` for ProMAX stage cadence."""
    # Layer output is a snippet or summary, not a file with a known language.
    text = source_evidence(str(completed_layer_output or ""), ".js")
    text = re.sub(r"(?m)#.*$", "", text)
    mesh_hits = len(_MESH_CONSTRUCTOR_RE.findall(text))
    light_hits = len(_LIGHT_CONSTRUCTOR_RE.findall(text))
    ui_hits = len(_UI_CONSTRUCTOR_RE.findall(text))
    mat_hits = len(_MAT_CONSTRUCTOR_RE.findall(text))
    line_count = len([ln for ln in text.splitlines() if ln.strip()])

    if stage_idx == 4:
        score = ui_hits + (2 if mat_hits > 0 else 0) + min(4, line_count // 12)
        metric_name = "ui_and_integration_elements"
    elif stage_idx == 1:
        score = mesh_hits + light_hits * 2 + mat_hits + min(4, line_count // 18)
        metric_name = "macro_shell_and_lighting_primitives"
    else:
        score = mesh_hits + mat_hits + light_hits + min(4, line_count // 18)
        metric_name = "structural_mesh_and_material_primitives"

    passed = score >= max(3, int(min_required))
    return {
        "stage_evaluated": stage_idx,
        "metric": metric_name,
        "detected_score": int(score),
        "min_required": int(max(3, min_required)),
        "counts": {
            "mesh_constructors": mesh_hits,
            "light_constructors": light_hits,
            "material_constructors": mat_hits,
            "ui_constructors": ui_hits,
            "nonempty_lines": line_count,
        },
        "passed": passed,
        "guidance": (
            f"Stage {stage_idx} met structural richness ({score} >= {max(3, min_required)}); proceed to Stage {min(4, stage_idx + 1)}."
            if passed
            else f"Stage {stage_idx} is still structurally sparse ({score} < {max(3, min_required)} {metric_name}). "
            "Decompose single primitives into multi-tier sub-meshes, relief trim, and contrasting materials before advancing."
        ),
    }


_CALL = r"(?=\s*(?:\.new\s*)?\()"
_MESH_CALL_RE = re.compile(_MESH_CONSTRUCTOR_RE.pattern + _CALL)
_MAT_CALL_RE = re.compile(_MAT_CONSTRUCTOR_RE.pattern + _CALL)
_TEX_GENERATOR_RE = re.compile(
    r"\b(?:FastNoiseLite|NoiseTexture2D|ImageTexture|CanvasTexture|Image\.create|create_from_image|DataTexture|ShaderMaterial)\b" + _CALL
    + r"|\b(?:normal_texture|roughness_texture|bump_texture|detail_albedo|bumpMap|roughnessMap|normalMap)\s*(?:=(?!=)|:)"
)
_MESH_FACTORY_CALL_RE = re.compile(
    r"(?:\b(?:MeshLib|MeshKit|GeoKit|GeoBuilder|PropBuilder|ModelKit|PrimKit|Kit|Builder)\.(?!(?:mat|make_mat|get_mat|material|make_material)\b)\w+|\b(?:add_box|add_cyl|add_cylinder|add_prism|add_sphere|add_capsule|add_part|add_mesh|add_panel|add_trim|add_wall|add_pillar|make_box|make_mesh|create_mesh|spawn_prop|build_prop|BoxMesh\.new|CylinderMesh\.new|SphereMesh\.new|CapsuleMesh\.new|PrismMesh\.new|MeshInstance3D\.new|THREE\.Mesh))\s*\("
)
_MAT_FACTORY_CALL_RE = re.compile(
    r"(?:\b(?:MeshLib|MeshKit|MatKit|Theme|Palette)\.(?:mat|make_mat|get_mat|material|make_material)|\b(?:mat|make_mat|get_mat|create_mat|make_material|create_material|StandardMaterial3D\.new|ShaderMaterial\.new|THREE\.MeshStandardMaterial))\s*\("
)
_LOOP_RANGE_RE = re.compile(r"\bfor\s+\w+\s+in\s+(?:range\s*\(\s*(\d+)|(\d+)\s*:)")
_MULTIMESH_COUNT_RE = re.compile(r"\binstance_count\s*=\s*(\d+)")


def audit_project_code_density(code_paths: list[Path]) -> dict[str, Any]:
    """Estimate from code, not comments, strings, markup or data. Not a runtime proof."""
    meshes = lights = mats = uis = total_lines = scanned = 0
    mesh_factory_calls = mat_factory_calls = tex_generators = loop_bonus = multimesh_instances = 0
    for fp in code_paths:
        with fp.open("rb") as stream:
            data = stream.read(MAX_CODE_SCAN_FILE_BYTES + 1)
        if len(data) > MAX_CODE_SCAN_FILE_BYTES:
            raise ValueError("Source file exceeds scan limit")
        txt = source_evidence(data.decode("utf-8-sig", errors="replace"), fp.suffix)
        if not txt.strip():
            continue
        scanned += 1
        lines = txt.splitlines()
        total_lines += len(lines)
        meshes += len(_MESH_CALL_RE.findall(txt))
        lights += len(_LIGHT_CONSTRUCTOR_RE.findall(txt))
        mats += len(_MAT_CALL_RE.findall(txt))
        uis += len(_UI_CONSTRUCTOR_RE.findall(txt))
        mesh_factory_calls += len(_MESH_FACTORY_CALL_RE.findall(txt))
        mat_factory_calls += len(_MAT_FACTORY_CALL_RE.findall(txt))
        tex_generators += len(_TEX_GENERATOR_RE.findall(txt))
        for mm in _MULTIMESH_COUNT_RE.finditer(txt):
            multimesh_instances += min(500, int(mm.group(1)[:4]))
        # Estimate loop-multiplied mesh construction (e.g. `for i in range(12):` followed by mesh/factory calls)
        for li, ln in enumerate(lines):
            lm = _LOOP_RANGE_RE.search(ln)
            if lm:
                n_iter = min(60, int((lm.group(1) or lm.group(2))[:3]))
                if n_iter >= 2:
                    indent = len(ln) - len(ln.lstrip())
                    body_lines = []
                    for line in lines[li + 1 : li + 14]:
                        if line.strip() and len(line) - len(line.lstrip()) <= indent:
                            break
                        body_lines.append(line)
                    body = "\n".join(body_lines)
                    body_calls = max(len(_MESH_FACTORY_CALL_RE.findall(body)), len(_MESH_CALL_RE.findall(body)))
                    loop_bonus += min(180, (n_iter - 1) * min(4, body_calls))
    est_meshes = max(meshes, mesh_factory_calls) + loop_bonus + multimesh_instances
    eff_mats = max(mats, mat_factory_calls)
    return {
        "files_scanned": scanned,
        "total_lines": total_lines,
        "mesh_constructors": meshes,
        "mesh_factory_calls": mesh_factory_calls,
        "estimated_mesh_instances": est_meshes,
        "light_constructors": lights,
        "material_constructors": mats,
        "material_factory_calls": mat_factory_calls,
        "effective_material_setups": eff_mats,
        "procedural_texture_setups": tex_generators,
        "ui_constructors": uis,
    }


def _build_zone_mask(
    h: int,
    w: int,
    zones: list[dict[str, Any]] | None,
    *,
    pad_px: int = 0,
) -> np.ndarray:
    """Build a boolean (h, w) mask where True denotes pixels inside any normalized peripheral zone."""
    mask = np.zeros((h, w), dtype=bool)
    if not zones:
        return mask
    for z in zones:
        rect = z.get("norm_rect_xyxy") if isinstance(z, dict) else None
        if not isinstance(rect, list) or len(rect) != 4:
            continue
        x0 = max(0, min(w, int(math.floor(float(rect[0]) * w)) - pad_px))
        y0 = max(0, min(h, int(math.floor(float(rect[1]) * h)) - pad_px))
        x1 = max(x0, min(w, int(math.ceil(float(rect[2]) * w)) + pad_px))
        y1 = max(y0, min(h, int(math.ceil(float(rect[3]) * h)) + pad_px))
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = True
    return mask


def _crop_relative_zones(
    zones: list[dict[str, Any]] | None,
    crop_box_xyxy: list[float],
) -> list[dict[str, Any]]:
    """Transform full-frame normalized HUD zones into a local crop's normalized coordinate space."""
    if not zones:
        return []
    cx0, cy0, cx1, cy1 = [float(v) for v in crop_box_xyxy]
    cw = max(1e-6, cx1 - cx0)
    ch = max(1e-6, cy1 - cy0)
    rel: list[dict[str, Any]] = []
    for z in zones:
        rect = z.get("norm_rect_xyxy") if isinstance(z, dict) else None
        if not isinstance(rect, list) or len(rect) != 4:
            continue
        ix0 = max(cx0, float(rect[0]))
        iy0 = max(cy0, float(rect[1]))
        ix1 = min(cx1, float(rect[2]))
        iy1 = min(cy1, float(rect[3]))
        if ix1 > ix0 and iy1 > iy0:
            rel.append({
                "zone_id": z.get("zone_id"),
                "norm_rect_xyxy": [
                    (ix0 - cx0) / cw,
                    (iy0 - cy0) / ch,
                    (ix1 - cx0) / cw,
                    (iy1 - cy0) / ch,
                ],
            })
    return rel


def mask_hud_peripheral_zones(
    image_path: Path | str,
    peripheral_zones: list[dict[str, Any]] | None,
) -> Image.Image:
    """Neutralize 2D HUD peripheral overlay boxes strictly from non-HUD scene borders so HUD edits have zero 3D effect."""
    im = open_image_rgb_safe(image_path)
    if not peripheral_zones:
        return im
    src = np.asarray(im, dtype=np.uint8)
    arr = src.copy()
    h, w = src.shape[:2]
    hud_mask = _build_zone_mask(h, w, peripheral_zones, pad_px=0)
    scene_valid = ~hud_mask
    global_fallback = (
        np.median(src[scene_valid], axis=0).astype(np.uint8)
        if np.any(scene_valid)
        else np.array([128, 128, 128], dtype=np.uint8)
    )
    pad = max(6, int(round(min(w, h) * 0.015)))
    for z in peripheral_zones:
        rect = z.get("norm_rect_xyxy")
        if not isinstance(rect, list) or len(rect) != 4:
            continue
        x0 = max(0, min(w - 1, int(math.floor(float(rect[0]) * w))))
        y0 = max(0, min(h - 1, int(math.floor(float(rect[1]) * h))))
        x1 = max(x0 + 1, min(w, int(math.ceil(float(rect[2]) * w))))
        y1 = max(y0 + 1, min(h, int(math.ceil(float(rect[3]) * h))))
        # Sample ONLY non-HUD pixels from the unmodified source image so neighboring HUD zones never bleed into each other
        samples: list[np.ndarray] = []
        strips = (
            (y1, min(h, y1 + pad), x0, x1),
            (max(0, y0 - pad), y0, x0, x1),
            (y0, y1, x1, min(w, x1 + pad)),
            (y0, y1, max(0, x0 - pad), x0),
        )
        for sy0, sy1, sx0, sx1 in strips:
            if sy1 > sy0 and sx1 > sx0:
                valid_strip = scene_valid[sy0:sy1, sx0:sx1]
                if np.any(valid_strip):
                    samples.append(src[sy0:sy1, sx0:sx1][valid_strip])
        if samples:
            border_px = np.concatenate(samples, axis=0)
            fill_rgb = np.median(border_px, axis=0).astype(np.uint8)
        else:
            fill_rgb = global_fallback
        arr[y0:y1, x0:x1] = fill_rgb
    return Image.fromarray(arr)


# ---------------------------------------------------------------------------
# Pillar 4: Pure CPU Visual Complexity / Edge-Density & Flat-Patch Audit
# ---------------------------------------------------------------------------
def audit_visual_complexity(
    image_path: Path | str,
    *,
    expected_detail_share: float = 0.45,
    exclude_zones: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute pure-CPU Sobel edge density and 16x16 flat-patch ratio across 3x3 viewport regions.

    Adapts to the character's own recalled `expected_detail_share` (never penalizes minimalist scenes
    when `expected_detail_share < 0.25`) while flagging untextured low-poly white-box laziness in
    medium/high-detail scenes (~25 ms pure CPU). When `exclude_zones` is provided, peripheral HUD
    overlay pixels/tiles are excluded from both edge density and flat-patch ratios.
    """
    im = open_image_rgb_safe(image_path)
    w0, h0 = im.size
    target_w = 384
    target_h = max(144, int(round(h0 * (target_w / max(1, w0)))))
    im_s = im.resize((target_w, target_h), Image.Resampling.BILINEAR)
    arr = np.asarray(im_s, dtype=np.float32)

    luma = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    rg = arr[:, :, 0] - arr[:, :, 1]
    by = 0.5 * (arr[:, :, 0] + arr[:, :, 1]) - arr[:, :, 2]

    gx = (
        -luma[:-2, :-2] + luma[:-2, 2:]
        - 2.0 * luma[1:-1, :-2] + 2.0 * luma[1:-1, 2:]
        - luma[2:, :-2] + luma[2:, 2:]
    ) / 8.0
    gy = (
        -luma[:-2, :-2] - 2.0 * luma[:-2, 1:-1] - luma[:-2, 2:]
        + luma[2:, :-2] + 2.0 * luma[2:, 1:-1] + luma[2:, 2:]
    ) / 8.0
    grad = np.hypot(gx, gy)
    edge_mask = grad >= 7.5
    ex_full = _build_zone_mask(target_h, target_w, exclude_zones, pad_px=2) if exclude_zones else None
    ex_grad = ex_full[1:-1, 1:-1] if ex_full is not None else None
    valid_grad = (~ex_grad) if ex_grad is not None else np.ones_like(edge_mask, dtype=bool)
    overall_edge_density = float(np.mean(edge_mask[valid_grad])) if np.any(valid_grad) else float(np.mean(edge_mask))

    tile = 16
    ny = target_h // tile
    nx = target_w // tile
    flat_grid = np.zeros((ny, nx), dtype=bool)
    tile_valid = np.ones((ny, nx), dtype=bool)
    for ty in range(ny):
        y0, y1 = ty * tile, (ty + 1) * tile
        for tx in range(nx):
            x0, x1 = tx * tile, (tx + 1) * tile
            if ex_full is not None and float(np.mean(ex_full[y0:y1, x0:x1])) >= 0.15:
                tile_valid[ty, tx] = False
                continue
            l_std = float(np.std(luma[y0:y1, x0:x1]))
            c_std = 0.5 * (float(np.std(rg[y0:y1, x0:x1])) + float(np.std(by[y0:y1, x0:x1])))
            if l_std < 3.4 and c_std < 2.8:
                flat_grid[ty, tx] = True
    overall_flat_ratio = float(np.mean(flat_grid[tile_valid])) if np.any(tile_valid) else float(np.mean(flat_grid))

    gy_h = grad.shape[0]
    m_y0, m_y1 = int(gy_h * 0.28), int(gy_h * 0.80)
    mid_vg = valid_grad[m_y0:m_y1, :]
    mid_edge_density = float(np.mean(edge_mask[m_y0:m_y1, :][mid_vg])) if np.any(mid_vg) else float(np.mean(edge_mask[m_y0:m_y1, :]))

    ty0, ty1 = max(0, int(ny * 0.28)), max(1, int(ny * 0.80))
    mid_tv = tile_valid[ty0:ty1, :]
    mid_flat_ratio = float(np.mean(flat_grid[ty0:ty1, :][mid_tv])) if np.any(mid_tv) else float(np.mean(flat_grid[ty0:ty1, :]))

    zone_names = [
        ("top_left", 0.0, 0.30, 0.0, 0.33),
        ("top_center", 0.0, 0.30, 0.33, 0.67),
        ("top_right", 0.0, 0.30, 0.67, 1.0),
        ("mid_left", 0.30, 0.78, 0.0, 0.33),
        ("mid_center", 0.30, 0.78, 0.33, 0.67),
        ("mid_right", 0.30, 0.78, 0.67, 1.0),
        ("fg_left", 0.78, 1.0, 0.0, 0.33),
        ("fg_center", 0.78, 1.0, 0.33, 0.67),
        ("fg_right", 0.78, 1.0, 0.67, 1.0),
    ]
    barren_zones: list[dict[str, Any]] = []
    for zname, yf0, yf1, xf0, xf1 in zone_names:
        zy0, zy1 = max(0, int(ny * yf0)), max(1, int(ny * yf1))
        zx0, zx1 = max(0, int(nx * xf0)), max(1, int(nx * xf1))
        ey0, ey1 = max(0, int(gy_h * yf0)), max(1, int(gy_h * yf1))
        ex0, ex1 = max(0, int(grad.shape[1] * xf0)), max(1, int(grad.shape[1] * xf1))
        ztv = tile_valid[zy0:zy1, zx0:zx1]
        zvg = valid_grad[ey0:ey1, ex0:ex1]
        if (zy1 <= zy0 or zx1 <= zx0) or (not np.any(ztv) and not np.any(zvg)):
            continue
        zf = float(np.mean(flat_grid[zy0:zy1, zx0:zx1][ztv])) if np.any(ztv) else 0.0
        ze = float(np.mean(edge_mask[ey0:ey1, ex0:ex1][zvg])) if np.any(zvg) else 0.0
        if not zname.startswith("top_") and (zf > 0.45 or ze < 0.13):
            barren_zones.append({"zone": zname, "flat_ratio": round(zf, 3), "edge_density": round(ze, 4)})
    barren_zones.sort(key=lambda z: (-z["flat_ratio"], z["edge_density"]))

    # Respect genuinely minimalist memory expectations (< 0.25 detail share)
    if float(expected_detail_share) < 0.25:
        edge_min_thr = 0.03
        flat_max_thr = 0.88
    else:
        det = float(np.clip(expected_detail_share, 0.25, 0.85))
        edge_min_thr = round(0.11 + 0.10 * det, 4)
        flat_max_thr = round(0.46 - 0.14 * det, 3)

    valid_luma = luma[~ex_full] if (ex_full is not None and np.any(~ex_full)) else luma
    luma_span = float(np.percentile(valid_luma, 95) - np.percentile(valid_luma, 5)) / 2.55
    is_sparse = (mid_edge_density < edge_min_thr) or (mid_flat_ratio > flat_max_thr)
    zone_list = [z["zone"] for z in barren_zones[:3]]
    advice = (
        f"Visual complexity deficit in midground/foreground (mid_edge_density={mid_edge_density:.4f} < {edge_min_thr} "
        f"or mid_flat_ratio={mid_flat_ratio:.3f} > {flat_max_thr}; flattest zones: {zone_list or ['mid_scene']}). "
        "Break up large untextured flat blocks by adding multi-tier structural trim, recessed panels, procedural noise/grid surface variation, "
        "and silhouette depth cues in those zones while preserving your current palette."
        if is_sparse
        else f"Visual complexity matches memory richness (mid_edge_density={mid_edge_density:.4f}, mid_flat_ratio={mid_flat_ratio:.3f}, tonal_span={luma_span:.1f})."
    )

    return {
        "overall_edge_density": round(overall_edge_density, 4),
        "midground_edge_density": round(mid_edge_density, 4),
        "edge_density_threshold": edge_min_thr,
        "overall_flat_patch_ratio": round(overall_flat_ratio, 3),
        "midground_flat_patch_ratio": round(mid_flat_ratio, 3),
        "flat_patch_threshold": flat_max_thr,
        "tonal_span_p95_p05": round(luma_span, 1),
        "barren_zones": barren_zones[:4],
        "is_visually_sparse": bool(is_sparse),
        "advice": advice,
    }


# ---------------------------------------------------------------------------
# ProMAAAAAAX Pillar 5 & 6:
#   - Multi-Scale Spatial Frequency Spectrum (Low / Mid / High 3-Band Energy)
#   - Foveated Multi-Scale Recall (Visual Saliency Local Crops + Micro Audit)
# ---------------------------------------------------------------------------
def derive_entropy_reference_spectrum(
    entity_blueprints: list[dict[str, Any]] | None = None,
    *,
    high_detail_share: float = 0.45,
) -> dict[str, Any]:
    """Derive 3-band spatial frequency reference targets purely from the character's Entropy Eye."""
    bps = list(entity_blueprints or [])
    es_vals = [float((b.get("entropy_eye") or {}).get("edge_sharpness", 0.06)) for b in bps]
    gr_vals = [float((b.get("entropy_eye") or {}).get("fine_grain_rms", 0.025)) for b in bps]
    dem_vals = [float((b.get("entropy_eye") or {}).get("entropy_demand", 0.55)) for b in bps]

    mean_es = float(np.mean(es_vals)) if es_vals else (0.04 + 0.07 * float(high_detail_share))
    mean_gr = float(np.mean(gr_vals)) if gr_vals else (0.015 + 0.03 * float(high_detail_share))
    mean_dem = float(np.mean(dem_vals)) if dem_vals else float(high_detail_share)

    # Purely memory-scaled 3-band targets (minimalist low-entropy memories stay soft & clean!)
    if mean_dem < 0.28:
        dem_c = float(np.clip(mean_dem, 0.0, 0.28))
        min_mid_cov = round(0.05 + 0.30 * dem_c, 3)   # 0.0 -> 0.05 (true minimalism), 0.25 -> 0.125
        min_hi_cov = round(0.03 + 0.18 * dem_c, 3)    # 0.0 -> 0.03 (clean matte/porcelain), 0.25 -> 0.075
        target_shares = {"low_macro": 0.72, "mid_structure": 0.20, "high_micro_texture": 0.08}
    else:
        es_n = float(np.clip(mean_es / 0.12, 0.25, 1.0))
        gr_n = float(np.clip(mean_gr / 0.045, 0.25, 1.0))
        min_mid_cov = round(float(np.clip(0.28 + 0.20 * es_n, 0.30, 0.50)), 3)   # ~0.42-0.48 catches plastic ~0.34, passes rich 0.56-0.71
        min_hi_cov = round(float(np.clip(0.18 + 0.15 * gr_n, 0.22, 0.34)), 3)    # ~0.28-0.32 catches plastic ~0.19, passes rich 0.35-0.56
        hi_s = round(0.14 + 0.08 * gr_n, 2)
        mid_s = round(0.26 + 0.08 * es_n, 2)
        low_s = round(max(0.35, 1.0 - hi_s - mid_s), 2)
        target_shares = {"low_macro": low_s, "mid_structure": mid_s, "high_micro_texture": hi_s}

    return {
        "source": "character_entropy_eye_p6",
        "mean_edge_sharpness": round(mean_es, 4),
        "mean_fine_grain_rms": round(mean_gr, 4),
        "mean_entropy_demand": round(mean_dem, 3),
        "target_band_shares": target_shares,
        "min_mid_structure_coverage": min_mid_cov,
        "min_high_micro_texture_coverage": min_hi_cov,
        "guidance": (
            "Match all 3 spatial frequency bands from the character's Entropy Eye: "
            f"macro silhouette massing (~{int(target_shares['low_macro']*100)}%), "
            f"mid-frequency structural components/bevels/trim (~{int(target_shares['mid_structure']*100)}%, coverage >= {min_mid_cov:.0%}), "
            f"and high-frequency micro-surface grain/procedural noise/normal/roughness textures (~{int(target_shares['high_micro_texture']*100)}%, coverage >= {min_hi_cov:.0%}). "
            "Do NOT rely on untextured flat-color plastic primitives or repetitive identical cubes."
        ),
    }


def compute_multiscale_frequency_spectrum(
    im_rgb: Image.Image,
    *,
    crop_margins: bool = True,
    exclude_zones: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute 3-band Difference-of-Gaussians spatial frequency RMS spectrum (Low / Mid / High) on CPU (~10 ms)."""
    w0, h0 = im_rgb.size
    tw = 512 if w0 >= 360 else max(192, w0)
    th = max(128, int(round(h0 * (tw / max(1, w0)))))
    im = im_rgb.resize((tw, th), Image.Resampling.BILINEAR)
    arr0 = np.asarray(im, dtype=np.float32)
    l0 = 0.2126 * arr0[:, :, 0] + 0.7152 * arr0[:, :, 1] + 0.0722 * arr0[:, :, 2]
    im_l = Image.fromarray(np.clip(l0, 0, 255).astype(np.uint8))

    l_s1 = np.asarray(im_l.filter(ImageFilter.GaussianBlur(radius=1.4)), dtype=np.float32)
    l_s2 = np.asarray(im_l.filter(ImageFilter.GaussianBlur(radius=5.0)), dtype=np.float32)
    l_s3 = np.asarray(im_l.filter(ImageFilter.GaussianBlur(radius=18.0)), dtype=np.float32)

    if crop_margins and th >= 160:
        y0, y1 = int(th * 0.16), int(th * 0.82)
    else:
        y0, y1 = 0, th

    hi_raw = l0[y0:y1] - l_s1[y0:y1]     # micro surface grain / procedural texture (<1.4px)
    mid_raw = l_s1[y0:y1] - l_s2[y0:y1]  # mid-scale structural components, trim, recesses (1.4..5px)
    low_raw = l_s2[y0:y1] - l_s3[y0:y1]  # macro massing & silhouettes (5..18px)

    if exclude_zones:
        ex_full = _build_zone_mask(th, tw, exclude_zones, pad_px=4)
        valid = ~ex_full[y0:y1]
        if int(np.sum(valid)) >= 64:
            hi_v = hi_raw[valid]
            mid_v = mid_raw[valid]
            low_v = low_raw[valid]
        else:
            hi_v, mid_v, low_v = hi_raw.reshape(-1), mid_raw.reshape(-1), low_raw.reshape(-1)
    else:
        hi_v, mid_v, low_v = hi_raw.reshape(-1), mid_raw.reshape(-1), low_raw.reshape(-1)

    # True Root-Mean-Square (RMS) energy per frequency band
    e_low = float(np.sqrt(np.mean(low_v * low_v)))
    e_mid = float(np.sqrt(np.mean(mid_v * mid_v)))
    e_hi = float(np.sqrt(np.mean(hi_v * hi_v)))
    tot = e_low + e_mid + e_hi + 1e-6

    return {
        "low_macro_rms": round(e_low, 2),
        "mid_structure_rms": round(e_mid, 2),
        "high_micro_texture_rms": round(e_hi, 2),
        "band_shares": {
            "low_macro": round(e_low / tot, 3),
            "mid_structure": round(e_mid / tot, 3),
            "high_micro_texture": round(e_hi / tot, 3),
        },
        "low_macro_coverage": round(float(np.mean(np.abs(low_v) >= 4.0)), 3),
        "mid_structure_coverage": round(float(np.mean(np.abs(mid_v) >= 3.5)), 3),
        "high_micro_texture_coverage": round(float(np.mean(np.abs(hi_v) >= 2.2)), 3),
    }


def extract_foveated_crops(
    image_path: Path | str,
    *,
    horizon_y: float = 0.48,
    exclude_zones: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Extract 3 visual-saliency Fovea crops strictly clamped below the sky horizon and away from HUD overlays."""
    im = open_image_rgb_safe(image_path)
    w, h = im.size
    # Clip the search image *before* proxy resampling. Neither the proxy nor
    # the final crop can borrow sky pixels to meet a nominal minimum height.
    y_min_px = math.ceil(float(np.clip(horizon_y, 0.0, 1.0)) * h)
    if y_min_px >= h:
        return []  # no below-horizon evidence
    sky_cut = y_min_px / h
    avail_h = 1.0 - sky_cut
    ground = im.crop((0, y_min_px, w, h))
    pw, ph = 128, max(1, min(256, round(ground.height * 128 / w)))
    arr = np.asarray(ground.resize((pw, ph), Image.Resampling.BILINEAR), dtype=np.float32)
    luma = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    gx = np.abs(np.diff(luma, axis=1, prepend=luma[:, :1]))
    gy = np.abs(np.diff(luma, axis=0, prepend=luma[:1, :]))
    sal = gx + gy
    if exclude_zones:
        zones = _crop_relative_zones(exclude_zones, [0.0, sky_cut, 1.0, 1.0])
        ex_proxy = _build_zone_mask(ph, pw, zones, pad_px=2)
        sal = np.where(ex_proxy, 0.0, sal)

    def _make_crop(name: str, cx_n: float, cy_n: float, cw_n: float, ch_n: float) -> dict[str, Any]:
        cw_px = max(min(96, w), int(round(w * cw_n)))
        ch_px = min(ground.height, max(96, round(h * ch_n)))
        x0 = max(0, min(w - cw_px, int(round(w * cx_n - cw_px * 0.5))))
        y0 = max(y_min_px, min(h - ch_px, int(round(h * cy_n - ch_px * 0.5))))
        x1, y1 = min(w, x0 + cw_px), min(h, y0 + ch_px)
        sub = im.crop((x0, y0, x1, y1))
        return {
            "fovea_id": name,
            "norm_box_xyxy": [x0 / w, y0 / h, x1 / w, y1 / h],
            "image": sub,
        }

    # 1. Center focal fovea clamped strictly below sky_cut
    c_center_y = sky_cut + avail_h * 0.48
    c_center = _make_crop("center_focal_fovea", 0.50, c_center_y, 0.40, min(0.40, avail_h))

    # 2. Peak saliency midground subject fovea — strictly below sky_cut!
    my1 = max(1, int(round(ph * 0.94)))
    mx0, mx1 = int(pw * 0.14), max(int(pw * 0.14) + 8, int(pw * 0.86))
    sub_sal = sal[:my1, mx0:mx1]
    k = 7
    if sub_sal.shape[0] > k and sub_sal.shape[1] > k:
        cs = np.cumsum(np.cumsum(sub_sal, axis=0), axis=1)
        win = cs[k:, k:] - cs[:-k, k:] - cs[k:, :-k] + cs[:-k, :-k]
        bi = int(np.argmax(win))
        by, bx = divmod(bi, win.shape[1])
        sx_n = (mx0 + bx + k * 0.5) / pw
        sy_n = sky_cut + avail_h * float(np.clip((by + k * 0.5) / ph, 0.35, 0.80))
    else:
        sx_n, sy_n = 0.34, sky_cut + avail_h * 0.50
    c_mid = _make_crop("midground_subject_fovea", sx_n, sy_n, 0.34, min(0.34, avail_h))

    # 3. Complementary opposite-side structural/foreground fovea (also strictly below sky_cut!)
    opp_x = 0.72 if sx_n < 0.50 else 0.28
    c_edge = _make_crop("silhouette_transition_fovea", opp_x, sky_cut + avail_h * 0.52, 0.34, min(0.34, avail_h))

    return [c_center, c_mid, c_edge]


def audit_foveated_multiscale(
    image_path: Path | str,
    *,
    ref_spectrum: dict[str, Any] | None = None,
    horizon_y: float = 0.48,
    fovea_7eye_fn: Any | None = None,
    exclude_zones: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run ProMAAAAAAX Global + Foveated Multi-Scale 3-Band Frequency (Low/Mid/High + balance) & Local 7-Eye Audit."""
    ref = ref_spectrum or derive_entropy_reference_spectrum()
    min_mid_cov = float(ref.get("min_mid_structure_coverage", 0.42))
    min_hi_cov = float(ref.get("min_high_micro_texture_coverage", 0.28))
    tgt_shares = ref.get("target_band_shares") or {"low_macro": 0.50, "mid_structure": 0.30, "high_micro_texture": 0.20}
    tgt_low = float(tgt_shares.get("low_macro", 0.50))
    tgt_hi = float(tgt_shares.get("high_micro_texture", 0.20))
    mean_ent_dem = float(ref.get("mean_entropy_demand", 0.50))
    min_low_share = round(max(0.16, tgt_low * 0.40), 3)
    max_hi_share = round(min(0.54, tgt_hi + 0.30), 3)
    # Local fovea crops zoom into ~35% of the frame, so a close-up facade naturally carries
    # somewhat higher local micro-texture share and less full-frame macro silhouette share than the full frame.
    fovea_min_low_share = round(max(0.10, min_low_share * 0.65), 3)
    fovea_max_hi_share = round(min(0.62, max_hi_share + 0.10), 3)
    min_low_cov = 0.06 if mean_ent_dem < 0.28 else 0.14

    im_full = open_image_rgb_safe(image_path)
    global_spec = compute_multiscale_frequency_spectrum(im_full, crop_margins=True, exclude_zones=exclude_zones)

    crops = extract_foveated_crops(image_path, horizon_y=horizon_y, exclude_zones=exclude_zones)
    fovea_reports: list[dict[str, Any]] = []
    worst_fovea: dict[str, Any] | None = None

    for c in crops:
        rel_zones = _crop_relative_zones(exclude_zones, c["norm_box_xyxy"]) if exclude_zones else None
        fspec = compute_multiscale_frequency_spectrum(c["image"], crop_margins=False, exclude_zones=rel_zones)
        hi_def = max(0.0, min_hi_cov - float(fspec["high_micro_texture_coverage"]))
        mid_def = max(0.0, min_mid_cov - float(fspec["mid_structure_coverage"]))
        f_shares = fspec.get("band_shares") or {}
        f_low_s = float(f_shares.get("low_macro", 0.0))
        f_hi_s = float(f_shares.get("high_micro_texture", 0.0))
        f_hi_rms = float(fspec.get("high_micro_texture_rms", 0.0))
        # Guard against flagging quiet minimalist matte zones with negligible RMS sensor grain as "noisy"
        f_imbalanced = (f_hi_rms >= 6.0) and ((f_low_s < fovea_min_low_share) or (f_hi_s > fovea_max_hi_share))
        rec: dict[str, Any] = {
            "fovea_id": c["fovea_id"],
            "norm_box_xyxy": c["norm_box_xyxy"],
            "spectrum": fspec,
            "high_texture_deficit": round(hi_def, 3),
            "mid_structure_deficit": round(mid_def, 3),
            "band_imbalanced": bool(f_imbalanced),
            "needs_micro_detail": bool(hi_def > 0.03 or mid_def > 0.04 or f_imbalanced),
        }
        fovea_reports.append(rec)
        if worst_fovea is None or (hi_def + mid_def + (0.2 if f_imbalanced else 0.0)) > (
            worst_fovea["high_texture_deficit"] + worst_fovea["mid_structure_deficit"] + (0.2 if worst_fovea.get("band_imbalanced") else 0.0)
        ):
            worst_fovea = rec

    # Optional genuine local 7-eye neural micro-reflection on the center focal fovea crop
    local_7eye: dict[str, Any] | None = None
    local_7eye_error: str | None = None
    if fovea_7eye_fn is not None and crops:
        try:
            local_7eye = fovea_7eye_fn(crops[0]["image"], crops[0]["fovea_id"])
        except Exception as exc:
            local_7eye = None
            local_7eye_error = f"{type(exc).__name__}: {exc}"

    g_hi_cov = float(global_spec["high_micro_texture_coverage"])
    g_mid_cov = float(global_spec["mid_structure_coverage"])
    g_low_cov = float(global_spec.get("low_macro_coverage", 0.0))
    g_low_rms = float(global_spec.get("low_macro_rms", 0.0))
    g_shares = global_spec.get("band_shares") or {}
    g_low_share = float(g_shares.get("low_macro", 0.0))
    g_hi_share = float(g_shares.get("high_micro_texture", 0.0))

    g_hi_rms = float(global_spec.get("high_micro_texture_rms", 0.0))
    hi_failed = g_hi_cov < min_hi_cov
    mid_failed = g_mid_cov < min_mid_cov
    low_macro_failed = (g_low_cov < min_low_cov) and (g_low_rms < 2.2)
    band_imbalance_failed = (g_low_share < min_low_share) or ((g_hi_share > max_hi_share) and (g_hi_rms >= 5.0))
    fovea_failed = any(fr["needs_micro_detail"] for fr in fovea_reports)
    local_7eye_failed = bool(
        isinstance(local_7eye, dict)
        and (
            float((local_7eye.get("eye_gaps") or {}).get("entropy", 0.0)) > 0.65
            or float((local_7eye.get("eye_gaps") or {}).get("material", 0.0)) > 0.58
        )
    )

    issues: list[dict[str, Any]] = []
    if hi_failed:
        issues.append({
            "dimension": "micro_texture_frequency",
            "code": "high_freq_micro_texture_deficit",
            "value": g_hi_cov,
            "threshold": min_hi_cov,
            "advice": (
                f"High-frequency micro-surface texture coverage is critically low ({g_hi_cov:.1%} < {min_hi_cov:.0%}; "
                f"high-band share={g_hi_share:.1%}). Surfaces read like untextured flat plastic. "
                "Add procedural grain/noise/weathering albedo + roughness/normal variation (e.g. FastNoiseLite/NoiseTexture2D or CanvasTexture bump/roughness) "
                "onto primary foreground, midground, and background surfaces — do NOT just clone untextured solid blocks."
            ),
        })
    if mid_failed:
        issues.append({
            "dimension": "mid_structure_frequency",
            "code": "mid_freq_structure_deficit",
            "value": g_mid_cov,
            "threshold": min_mid_cov,
            "advice": (
                f"Mid-frequency structural detail coverage is sparse ({g_mid_cov:.1%} < {min_mid_cov:.0%}). "
                "Add medium-scale structural framing, ribs, chamfered trim, seams, and recessed panels across midground architecture and props."
            ),
        })
    if low_macro_failed:
        issues.append({
            "dimension": "low_macro_frequency",
            "code": "low_freq_macro_massing_deficit",
            "value": g_low_cov,
            "threshold": min_low_cov,
            "advice": (
                f"Low-frequency macro silhouette/massing contrast is weak (coverage={g_low_cov:.1%} < {min_low_cov:.0%}, "
                f"low_macro_rms={g_low_rms:.2f}). Establish clear large-scale lighting/shadow planes and primary silhouettes."
            ),
        })
    if band_imbalance_failed:
        issues.append({
            "dimension": "spatial_frequency_balance",
            "code": "spatial_frequency_band_imbalance",
            "value": round(g_hi_share, 3),
            "threshold": f"low>={min_low_share:.0%}, high<={max_hi_share:.0%}",
            "advice": (
                f"3-band spatial frequency proportions diverge from character memory "
                f"(actual low={g_low_share:.1%}/mid={float(g_shares.get('mid_structure', 0.0)):.1%}/high={g_hi_share:.1%} "
                f"vs reference low~{tgt_low:.0%}/mid~{float(tgt_shares.get('mid_structure', 0.30)):.0%}/high~{tgt_hi:.0%}). "
                "Ensure coherent large-scale macro massing and mid-scale structural forms anchor the frame rather than unstructured high-frequency noise."
            ),
        })
    if not crops:
        issues.append({
            "dimension": "foveated_local_detail", "code": "no_visible_fovea",
            "value": 0, "threshold": 3,
            "advice": "No pixels below the recalled horizon; local detail could not be verified.",
        })
    if (fovea_failed or local_7eye_failed) and worst_fovea is not None:
        wspec = worst_fovea["spectrum"]
        l7_note = ""
        if isinstance(local_7eye, dict):
            eg = local_7eye.get("eye_gaps") or {}
            l7_note = f" (local 7-eye center fovea: entropy={eg.get('entropy')}, material={eg.get('material')}, mean={local_7eye.get('mean_gap_rad')})"
        issues.append({
            "dimension": "foveated_local_detail",
            "code": "foveated_local_detail_gap",
            "value": wspec["high_micro_texture_coverage"],
            "threshold": min_hi_cov,
            "advice": (
                f"Foveated close-up inspection flagged `{worst_fovea['fovea_id']}` (box={worst_fovea['norm_box_xyxy']}): "
                f"local hi-texture={wspec['high_micro_texture_coverage']:.1%}, mid-structure={wspec['mid_structure_coverage']:.1%}, "
                f"low-share={float((wspec.get('band_shares') or {}).get('low_macro', 0.0)):.1%}{l7_note}. "
                "Focus balanced macro/mid/micro craft directly into that focal region while preserving your verified palette."
            ),
        })

    return {
        "reference_spectrum": ref,
        "global_spectrum": global_spec,
        "band_balance_thresholds": {
            "min_low_macro_share": min_low_share,
            "max_high_micro_share": max_hi_share,
            "min_low_macro_coverage": min_low_cov,
        },
        "fovea_crops": fovea_reports,
        "local_center_7eye": local_7eye,
        "local_center_7eye_error": local_7eye_error,
        "issues": issues,
        "passed": len(issues) == 0,
    }
