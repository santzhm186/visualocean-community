r"""Phase-4 Five-Ocean Architecture (4 Visual Oceans + 1 Damped Shared Semantic Ocean)
and Equal-Bandwidth Objective Direction Packet Builder (`color` + `comp` + `material` + `subject`).

Visual Oceans (all strictly independent four-layer MultiEyeAdaptiveOcean instances):
  1. `subject`  (1920d): Object / Theme Morphology Eye (DINOv2)
  2. `comp`     (96d)  : Pure-Geometry Composition & Layout Eye (color-blind, grain-blind)
  3. `color`    (128d) : CIELAB Color & Light Eye
  4. `material` (128d) : Spatially-Invariant Surface Material & Microstructure Eye
Shared Semantic Ocean:
  5. `semantic` (768d) : Damped Dual-Source Semantic Ocean (visual co-occurrence + text reading)
                         covering concrete objects, objective physical materials/finishes, and
                         objective spatial elements (STRICTLY ZERO subjective aesthetic terms!).

Reuses Phase-2's audited `MultiEyeDualOcean` kernel directly (zero kernel hacks — `MultiEyeDualOcean`
already supports arbitrary `eye_dims: dict[str, int]`!).
"""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

sys.dont_write_bytecode = True
PHASE4_DIR = Path(__file__).resolve().parent
ROOT_DIR = PHASE4_DIR.parent
PHASE2_DIR = ROOT_DIR / "phase2"
for p in (PHASE4_DIR, PHASE2_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from visual_eyes_v4 import EYE_NAMES_V4
from multi_eye_ocean import MultiEyeDualOcean, MultiEyeParams, sample_multi_eye_params
from step4_scheme_a_probe import angle_rad

CORP_DIR = PHASE4_DIR / "corpora"
INDEX_JSON = CORP_DIR / "step3_v4_index.json"
VIS_VECS_NPZ = CORP_DIR / "step3_v4_visual_vecs.npz"
SEM_VECS_NPZ = CORP_DIR / "step3_v4_semantic_vecs.npz"
VIS_STATS_V4_JSON = CORP_DIR / "step3_v4_physical_stats.json"


FROZEN_EYE_MEANS_NPZ = CORP_DIR / "frozen_eye_means_p2.npz"


def load_v4_index(*, apply_frozen_centering: bool = True) -> tuple[dict, dict[str, np.ndarray], np.ndarray, dict]:
    meta = json.loads(INDEX_JSON.read_text(encoding="utf-8"))
    vv_npz = np.load(VIS_VECS_NPZ)
    vis_vecs = {e: vv_npz[e].astype(np.float64) for e in EYE_NAMES_V4}
    if apply_frozen_centering and FROZEN_EYE_MEANS_NPZ.exists():
        mz = np.load(FROZEN_EYE_MEANS_NPZ)
        for e in EYE_NAMES_V4:
            if e in mz:
                X = vis_vecs[e] - mz[e].astype(np.float64)[None, :]
                vis_vecs[e] = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    sem_vecs = np.load(SEM_VECS_NPZ)["sem"].astype(np.float64)
    stats_map = json.loads(VIS_STATS_V4_JSON.read_text(encoding="utf-8"))
    return meta, vis_vecs, sem_vecs, stats_map


def build_v4_splits(meta: dict, holdout_per_bucket: int = 8) -> tuple[list[int], list[int], list[int]]:
    """Stratified train/holdout split across all Phase-4 visual buckets for Scheme-A reversal tests."""
    by_b: dict[str, list[int]] = {}
    for item in meta["visual_items"]:
        by_b.setdefault(item["domain_bucket"], []).append(int(item["index"]))

    train_fwd: list[int] = []
    holdout: list[int] = []
    for b in sorted(by_b.keys()):
        idxs = by_b[b]
        n_hold = min(holdout_per_bucket, max(2, len(idxs) // 10))
        holdout.extend(idxs[-n_hold:])
        train_fwd.extend(idxs[:-n_hold])
    train_rev = list(reversed(train_fwd))
    return train_fwd, train_rev, holdout


def populate_five_ocean(
    vis_order: list[int],
    meta: dict,
    vis_vecs: dict[str, np.ndarray],
    sem_vecs: np.ndarray,
    params: MultiEyeParams | None = None,
    *,
    include_text: bool = True,
    text_order: list[int] | None = None,
) -> MultiEyeDualOcean:
    """Populate a 5-ocean instance (4 visual oceans + 1 damped shared semantic ocean)."""
    eye_dims = {e: int(vis_vecs[e].shape[1]) for e in EYE_NAMES_V4}
    d_s = int(sem_vecs.shape[1])
    ocean = MultiEyeDualOcean(eye_dims, d_s, params=params)
    vocab_en = meta["vocab_en"]
    vitems = meta["visual_items"]
    titems = meta["text_items"]

    # Interleave visual observations and text reading episodes symmetrically
    t_idxs = list(range(len(titems))) if text_order is None else list(text_order)
    if not include_text:
        t_idxs = []

    n_v = len(vis_order)
    n_t = len(t_idxs)
    t_cursor = 0
    for step_i, vi in enumerate(vis_order):
        it = vitems[vi]
        e_vec = {e: vis_vecs[e][vi] for e in EYE_NAMES_V4}
        t_ids = it.get("tag_indices", [])
        s_vecs = [sem_vecs[ti] for ti in t_ids]
        s_lbls = [vocab_en[ti] for ti in t_ids]
        ocean.observe_multimodal(
            e_vec,
            s_vecs,
            obs_id=it["asset_id"],
            sem_labels=s_lbls,
            vis_label=it["title"],
        )
        # Interleave proportional text reading episodes
        if n_t > 0:
            target_t = int(round((step_i + 1) * n_t / max(1, n_v)))
            while t_cursor < target_t and t_cursor < n_t:
                ti_doc = titems[t_idxs[t_cursor]]
                dt_ids = ti_doc.get("tag_indices", [])
                if dt_ids:
                    ocean.observe_text_episode(
                        [sem_vecs[k] for k in dt_ids],
                        doc_id=ti_doc["doc_id"],
                        sem_labels=[vocab_en[k] for k in dt_ids],
                    )
                t_cursor += 1
    return ocean


def build_v4_equal_bandwidth_packet(
    ocean: MultiEyeDualOcean,
    traj: dict,
    stats_map: dict,
    asset_meta_by_id: dict,
    stage_label: str,
    fatigue_note: str | None = None,
) -> dict:
    """Build EQUAL-BANDWIDTH objective physical direction packet across ALL 4 eyes:
      - `color`   : exact hex swatches, vertical thirds RGB, RMS contrast, warm/cool, chroma (weighted from landed color + dom eye)
      - `comp`    : exact focal (cx,cy), spread, negative-space ratio & calmest quadrant, horizon y, vertical axis x,
                    L/R & T/B symmetry, diagonal tilt, and 3x3 visual-density + Notan lightness grids (weighted from landed comp island!)
      - `material`: exact fine-grain RMS & share, mid-pattern share, smooth surface fraction, edge sharpness,
                    directional anisotropy + dominant stroke angle, specular glint & crevice pore ratios (weighted from landed material island!)
      - `subject` : top activated concrete objects, physical materials, and landed source anchors
    STRICTLY ZERO subjective aesthetic adjectives or art-style dictionaries.
    """
    dom_mean = traj["eye_dominance_mean"]
    dom_eye = traj["dominant_eye"] or max(EYE_NAMES_V4, key=lambda e: dom_mean.get(e, 0.0))

    def base_aid(obs_id: str) -> str:
        return re.sub(r"_s\d+$", "", obs_id)

    landed_by_eye: dict[str, dict] = {}
    for e in EYE_NAMES_V4:
        lid = traj["landed_by_eye"][e]["lineage_id"]
        if lid is not None and lid in ocean.eyes[e].layers[3]:
            raw_ids = ocean.eyes[e].layers[3][lid].obs_ids
            # Preserve recency / representative unique members
            unique_aids = list(dict.fromkeys(base_aid(oid) for oid in raw_ids if base_aid(oid) in stats_map))
            landed_by_eye[e] = {"lineage_id": lid, "n_members": len(unique_aids), "asset_ids": unique_aids[:10]}
        else:
            landed_by_eye[e] = {"lineage_id": None, "n_members": 0, "asset_ids": []}

    def aids_for_channel(ch: str) -> list[str]:
        # Primarily draw physical stats from THAT channel's own landed island (so `comp` measures the
        # landed composition island, `color` measures the landed color island, `material` measures the
        # landed material island!), falling back to dominant eye only if open-sea.
        own = landed_by_eye[ch]["asset_ids"]
        if own:
            return own[:6]
        for e in sorted(EYE_NAMES_V4, key=lambda x: -dom_mean.get(x, 0.0)):
            if landed_by_eye[e]["asset_ids"]:
                return landed_by_eye[e]["asset_ids"][:6]
        return []

    def vec_hex(vec: np.ndarray, denom: float) -> str:
        if denom <= 0:
            return "#808080"
        m = np.clip(vec / denom, 0, 255)
        return "#{:02x}{:02x}{:02x}".format(int(round(m[0])), int(round(m[1])), int(round(m[2])))

    # ---- 1. Color channel aggregation (from `color` landed island + subtle dom-eye blend) ----
    pal_scores: Counter = Counter()
    top_rgb, mid_rgb, bot_rgb = np.zeros(3), np.zeros(3), np.zeros(3)
    rms_sum, wc_sum, ch_sum, w_col = 0.0, 0.0, 0.0, 0.0
    col_sources = [(aids_for_channel("color"), 1.0)]
    if dom_eye != "color" and landed_by_eye[dom_eye]["asset_ids"]:
        col_sources.append((landed_by_eye[dom_eye]["asset_ids"][:4], 0.45))
    for aids, w in col_sources:
        for aid in aids:
            st = stats_map[aid]
            for rank, hx in enumerate(st["palette"][:5]):
                pal_scores[hx] += w * (5 - rank)
            top_rgb += w * np.asarray(st["rgb_means"]["top"], dtype=np.float64)
            mid_rgb += w * np.asarray(st["rgb_means"]["mid"], dtype=np.float64)
            bot_rgb += w * np.asarray(st["rgb_means"]["bottom"], dtype=np.float64)
            rms_sum += w * float(st["rms_contrast"])
            wc_sum += w * float(st["warm_cool_index"])
            ch_sum += w * float(st.get("mean_chroma", 18.0))
            w_col += w
    measured_palette = [hx for hx, _ in pal_scores.most_common(6)] or ["#5a6a70", "#c8b9a0", "#3a3f3a", "#e4dcd0", "#24282c"]

    # ---- 2. Composition channel aggregation (directly from `comp` landed island!) ----
    comp_aids = aids_for_channel("comp")
    if comp_aids:
        cs = [stats_map[aid]["comp"] for aid in comp_aids]
        fx = float(np.mean([c["focal_xy"][0] for c in cs]))
        fy = float(np.mean([c["focal_xy"][1] for c in cs]))
        sx = float(np.mean([c["spread_xy"][0] for c in cs]))
        sy = float(np.mean([c["spread_xy"][1] for c in cs]))
        neg_r = float(np.mean([c["negative_space_ratio"] for c in cs]))
        calm_q = Counter(c["calmest_quadrant"] for c in cs).most_common(1)[0][0]
        hor_y = float(np.mean([c["horizon_y"] for c in cs]))
        hor_s = float(np.mean([c["horizon_strength"] for c in cs]))
        vx = float(np.mean([c["vertical_axis_x"] for c in cs]))
        vs_ = float(np.mean([c["vertical_axis_strength"] for c in cs]))
        lr_s = float(np.mean([c["lr_symmetry"] for c in cs]))
        tb_s = float(np.mean([c["tb_symmetry"] for c in cs]))
        dtilt = float(np.mean([c["diagonal_tilt"] for c in cs]))
        d33 = np.mean([np.asarray(c["density_3x3"], dtype=np.float64) for c in cs], axis=0)
        n33 = np.mean([np.asarray(c["notan_3x3_L"], dtype=np.float64) for c in cs], axis=0)
        comp_pkt = {
            "focal_xy": [round(fx, 3), round(fy, 3)],
            "spread_xy": [round(sx, 3), round(sy, 3)],
            "negative_space_ratio": round(neg_r, 3),
            "calmest_quadrant": calm_q,
            "horizon_y": round(hor_y, 3),
            "horizon_strength": round(hor_s, 2),
            "vertical_axis_x": round(vx, 3),
            "vertical_axis_strength": round(vs_, 2),
            "lr_symmetry": round(lr_s, 3),
            "tb_symmetry": round(tb_s, 3),
            "diagonal_tilt": round(dtilt, 3),
            "density_3x3": [[round(float(v), 2) for v in row] for row in d33],
            "notan_3x3_L": [[round(float(v), 1) for v in row] for row in n33],
        }
    else:
        comp_pkt = {
            "focal_xy": [0.5, 0.5], "spread_xy": [0.28, 0.28], "negative_space_ratio": 0.3,
            "calmest_quadrant": "top-left", "horizon_y": 0.5, "horizon_strength": 1.2,
            "vertical_axis_x": 0.5, "vertical_axis_strength": 1.2, "lr_symmetry": 0.0,
            "tb_symmetry": 0.0, "diagonal_tilt": 0.0,
            "density_3x3": [[1.0]*3]*3, "notan_3x3_L": [[50.0]*3]*3,
        }

    # ---- 3. Material & Microstructure channel aggregation (directly from `material` landed island!) ----
    mat_aids = aids_for_channel("material")
    if mat_aids:
        ms = [stats_map[aid]["material"] for aid in mat_aids]
        # Circular mean for 180-degree axial texture orientation
        ang_rad = [math.radians(2.0 * m["dominant_angle_deg"]) for m in ms]
        mean_ang = (0.5 * math.degrees(math.atan2(float(np.mean(np.sin(ang_rad))), float(np.mean(np.cos(ang_rad)))))) % 180.0
        mat_pkt = {
            "fine_grain_share": round(float(np.mean([m["fine_grain_share"] for m in ms])), 3),
            "fine_grain_rms": round(float(np.mean([m["fine_grain_rms"] for m in ms])), 4),
            "mid_pattern_share": round(float(np.mean([m["mid_pattern_share"] for m in ms])), 3),
            "mid_pattern_rms": round(float(np.mean([m["mid_pattern_rms"] for m in ms])), 4),
            "macro_plane_share": round(float(np.mean([m["macro_plane_share"] for m in ms])), 3),
            "smooth_surface_ratio": round(float(np.mean([m["smooth_surface_ratio"] for m in ms])), 3),
            "edge_sharpness": round(float(np.mean([m["edge_sharpness"] for m in ms])), 3),
            "anisotropy": round(float(np.mean([m["anisotropy"] for m in ms])), 3),
            "dominant_angle_deg": round(mean_ang, 1),
            "specular_glint_ratio": round(float(np.mean([m["specular_glint_ratio"] for m in ms])), 4),
            "crevice_pore_ratio": round(float(np.mean([m["crevice_pore_ratio"] for m in ms])), 4),
            "sobel_hv_ratio": round(float(np.mean([stats_map[aid]["sobel_hv_ratio"] for aid in mat_aids])), 3),
        }
        mat_techniques = [
            asset_meta_by_id[aid].get("technique", "")
            for aid in mat_aids[:4]
            if aid in asset_meta_by_id and asset_meta_by_id[aid].get("technique")
        ]
    else:
        mat_pkt = {
            "fine_grain_share": 0.2, "fine_grain_rms": 0.02, "mid_pattern_share": 0.3,
            "mid_pattern_rms": 0.03, "macro_plane_share": 0.5, "smooth_surface_ratio": 0.4,
            "edge_sharpness": 0.5, "anisotropy": 0.2, "dominant_angle_deg": 0.0,
            "specular_glint_ratio": 0.005, "crevice_pore_ratio": 0.01, "sobel_hv_ratio": 1.0,
        }
        mat_techniques = []

    # ---- 4. Semantic concepts & landed sources ----
    sem_weights, sem_vis_w, sem_txt_w = Counter(), Counter(), Counter()
    for row in traj["step_explanations"]:
        for act in row["activated_semantics"]:
            lbls = act["labels"] or [f"s{act['lineage_id']}"]
            w = act["activation"] / max(1, len(lbls))
            vf = act["source_fractions"]["visual_cooccurrence"]
            tf = act["source_fractions"]["text_reading"]
            for lb in lbls:
                sem_weights[lb] += w
                sem_vis_w[lb] += w * vf
                sem_txt_w[lb] += w * tf
    tot_sw = sum(sem_weights.values()) or 1.0
    top_semantics = []
    for lb, w in sem_weights.most_common(12):
        vw, tw = sem_vis_w[lb], sem_txt_w[lb]
        denom = (vw + tw) or 1.0
        top_semantics.append({
            "concept": lb,
            "weight": round(w / tot_sw, 4),
            "visual_share": round(vw / denom, 3),
            "text_share": round(tw / denom, 3),
        })

    sample_sources = {}
    for e in EYE_NAMES_V4:
        sample_sources[e] = [
            {
                "asset_id": aid,
                "domain": asset_meta_by_id[aid]["domain_bucket"],
                "title": asset_meta_by_id[aid]["title"][:60],
                "technique": asset_meta_by_id[aid].get("technique", "")[:70],
            }
            for aid in landed_by_eye[e]["asset_ids"][:2]
            if aid in asset_meta_by_id
        ]

    return {
        "stage": stage_label,
        "endogenous_eye_dominance": {e: round(float(dom_mean.get(e, 0.0)), 4) for e in EYE_NAMES_V4},
        "dominant_eye": dom_eye,
        "landed_islands_by_eye": landed_by_eye,
        "color": {
            "measured_palette_hex": measured_palette,
            "thirds_rgb_hex": {
                "top": vec_hex(top_rgb, w_col),
                "mid": vec_hex(mid_rgb, w_col),
                "bottom": vec_hex(bot_rgb, w_col),
            },
            "rms_contrast_L": round(rms_sum / w_col if w_col > 0 else 20.0, 2),
            "warm_cool_axis": round(wc_sum / w_col if w_col > 0 else 0.0, 3),
            "mean_chroma": round(ch_sum / w_col if w_col > 0 else 18.0, 2),
        },
        "comp": comp_pkt,
        "material": {**mat_pkt, "landed_physical_media": mat_techniques[:4]},
        "semantic_source_summary": {k: round(float(v), 4) for k, v in traj["semantic_source_summary"].items()},
        "top_activated_concepts": top_semantics,
        "sample_landed_sources_by_eye": sample_sources,
        "max_semantic_state_sum": round(float(traj["max_semantic_state_sum"]), 6),
        "fatigue_note": fatigue_note,
    }


def format_v4_packet(pkt: dict) -> str:
    """Format the EQUAL-BANDWIDTH 4-eye objective physical packet for downstream visual synthesis.
    Strictly objective physics & concrete material/object measurements — ZERO art-style labels.
    """
    dom = pkt["endogenous_eye_dominance"]
    col = pkt["color"]
    cmp = pkt["comp"]
    mat = pkt["material"]

    d33_str = " / ".join("[" + ", ".join(f"{v:.2f}" for v in row) + "]" for row in cmp["density_3x3"])
    n33_str = " / ".join("[" + ", ".join(f"{v:.0f}" for v in row) + "]" for row in cmp["notan_3x3_L"])
    concepts_str = ", ".join(f"{c['concept']}(w={c['weight']:.3f})" for c in pkt["top_activated_concepts"][:10])
    media_str = "; ".join(m for m in mat.get("landed_physical_media", []) if m) or "(none)"

    lines = [
        "=== OBJECTIVE 4-EYE PHYSICAL MEMORY PACKET (INTERNAL SIGNAL ONLY — DO NOT RENDER THIS TEXT) ===",
        f"Endogenous Eye Dominance (subject / comp / color / material): "
        f"{dom['subject']:.2f} / {dom['comp']:.2f} / {dom['color']:.2f} / {dom['material']:.2f} (leading: {pkt['dominant_eye']})",
        "",
        "[1. COLOR & LIGHT PHYSICS — execute directly in palette, sky/wall gradients, contrast, and saturation]",
        f"  Palette Hex: {', '.join(col['measured_palette_hex'][:6])}",
        f"  Vertical Thirds Base Tones (top/mid/bottom): {col['thirds_rgb_hex']['top']} / {col['thirds_rgb_hex']['mid']} / {col['thirds_rgb_hex']['bottom']}",
        f"  RMS_L_contrast={col['rms_contrast_L']}, warm_cool_axis={col['warm_cool_axis']:+.2f}, mean_chroma={col['mean_chroma']:.1f}",
        "",
        "[2. COMPOSITION & SPATIAL GEOMETRY PHYSICS — execute directly in subject placement, horizon, symmetry, and negative space]",
        f"  Primary Focal Mass Center (0..1 x,y): x={cmp['focal_xy'][0]:.2f}, y={cmp['focal_xy'][1]:.2f} | Spatial Spread: sx={cmp['spread_xy'][0]:.2f}, sy={cmp['spread_xy'][1]:.2f}",
        f"  Negative Space (calm empty area): {cmp['negative_space_ratio']:.0%} (calmest quadrant: {cmp['calmest_quadrant']})",
        f"  Major Horizontal Partition (horizon/table y): y={cmp['horizon_y']:.2f} (strength={cmp['horizon_strength']:.2f}) | Major Vertical Partition x={cmp['vertical_axis_x']:.2f} (strength={cmp['vertical_axis_strength']:.2f})",
        f"  Symmetry (L/R={cmp['lr_symmetry']:+.2f}, T/B={cmp['tb_symmetry']:+.2f}) | Diagonal Axis Tilt={cmp['diagonal_tilt']:+.2f}",
        f"  3x3 Spatial Visual-Density Grid (top / mid / bot rows; >1.3 dense focal, <0.6 empty calm): {d33_str}",
        f"  3x3 Coarse Lightness Notan Map (L* 0..100, top / mid / bot rows): {n33_str}",
        "",
        "[3. SURFACE MATERIAL & MICROSTRUCTURE PHYSICS — execute directly via procedural grain, hatching/weave, edge crispness, and highlights]",
        f"  Scale Energy Split (fine_grain / mid_pattern / macro_plane): {mat['fine_grain_share']:.0%} / {mat['mid_pattern_share']:.0%} / {mat['macro_plane_share']:.0%} (fine_grain_rms={mat['fine_grain_rms']:.4f}, mid_pattern_rms={mat['mid_pattern_rms']:.4f})",
        f"  Smooth Flat-Surface Area Fraction: {mat['smooth_surface_ratio']:.0%} | Edge Sharpness: {mat['edge_sharpness']:.2f}",
        f"  Directional Texture Anisotropy: {mat['anisotropy']:.2f} along dominant angle {mat['dominant_angle_deg']:.0f} deg (0=horizontal, 90=vertical, 45/135=diagonal)",
        f"  Reflectance Micro-Physics: specular_glint={mat['specular_glint_ratio']:.4f}, dark_crevice_pores={mat['crevice_pore_ratio']:.4f}",
        f"  Physical Media & Surface Anchors from Landed Material Island: {media_str}",
        "",
        "[4. ACTIVATED CONCRETE OBJECTS & PHYSICAL MATERIALS]",
        f"  Concepts (vis={pkt['semantic_source_summary']['visual_cooccurrence']:.0%}/txt={pkt['semantic_source_summary']['text_reading']:.0%}): {concepts_str}",
    ]
    if pkt.get("fatigue_note"):
        lines.append(f"  Fatigue Shift: {pkt['fatigue_note']}")
    lines.append(
        "Translate ALL THREE physical channels (1. exact colors/tones, 2. exact focal xy / horizon y / negative-space quadrant / 3x3 density & Notan blocking, "
        "3. exact procedural surface grain / directional stroke angle / smooth vs textured ratio / specular glints) directly into your Canvas geometry and shaders."
    )
    return "\n".join(lines)
