"""VisualOcean V6.4 — Objective Scope-Perspective Critique Engine (Pro Mode).

Design Contract:
  - Teaches *artist process & craft checks*, NEVER imposes human aesthetic tastes.
  - Strictly respects `02_scope.scope_lens.checks` gating so check selection is data-driven.
  - Strictly decouples conflict detection (`all_clear`) from fixability (`fixable`): a real
    conflict with zero available memory alternatives is STILL reported as `all_clear=False`
    with `fixable=False` and an explicit `unfixable_reason`.
  - Evaluates foreground-vs-background color separation using the EXACT same analytical
    lighting-conditioned apparent CIELAB transform (`apply_lighting_to_albedo_lab`) used by
    Step `06b_color`.
  - Evaluates 3D spatial crowding using both object `size_3d` bounding volumes AND center
    clearance, checking whether unused spatial peaks actually exist before requesting revision.
"""

from __future__ import annotations

import math
from typing import Any

from .buffer_pool import ThinkingBufferPool
from .v64_ocean_loader import apply_lighting_to_albedo_lab, delta_e_lab, hex_to_lab

ALL_CRAFT_CHECKS: tuple[str, ...] = (
    "spatial_3d_crowding",
    "background_detail_clutter",
    "unrequested_low_key_visibility",
    "fg_bg_color_merge",
)


def _aabb_overlap_3d(pos_a: list[float], size_a: list[float], pos_b: list[float], size_b: list[float]) -> bool:
    """True when two axis-aligned 3D bounding volumes intersect."""
    for axis in range(3):
        half_a = max(0.10, min(2.0, float(size_a[axis]) * 0.5))
        half_b = max(0.10, min(2.0, float(size_b[axis]) * 0.5))
        if abs(float(pos_a[axis]) - float(pos_b[axis])) >= (half_a + half_b):
            return False
    return True


def resolve_background_lit_labs(
    obj_colors: list[dict[str, Any]],
    lighting_mode: dict[str, Any] | None,
) -> list[tuple[str, list[float], list[float]]]:
    """Shared background reference resolver returning `(name, albedo_lab, apparent_lit_lab)` tuples."""
    bg: list[tuple[str, list[float], list[float]]] = []
    for co in obj_colors:
        if co.get("physical_role") in ("ground_shell", "sky_shell"):
            sw = co.get("selected_swatch") or {}
            alab = sw.get("lab")
            if isinstance(alab, list) and len(alab) >= 3:
                llab = co.get("apparent_lit_lab") or apply_lighting_to_albedo_lab(alab, lighting_mode)
                bg.append((str(co.get("cue", "shell")), alab, llab))
    if not bg and lighting_mode:
        g_pal = lighting_mode.get("ground_palette") or lighting_mode.get("scene_palette") or []
        if g_pal:
            g_lab = hex_to_lab(g_pal[0]).tolist()
            # P7 ground_palette is already observed under the lighting mode
            bg.append(("p7_scene_ground", g_lab, g_lab))
    return bg


class ScopeCritiqueEngine:
    """Runs objective craft & scope-applicability checks on a committed buffer pool."""

    def __init__(
        self,
        *,
        min_3d_center_clearance: float = 0.35,
        min_fg_bg_delta_e: float = 14.0,
        min_fg_bg_luma_gap: float = 10.0,
        min_interactive_luma: float = 22.0,
    ) -> None:
        self.min_3d_center_clearance = float(min_3d_center_clearance)
        self.min_fg_bg_delta_e = float(min_fg_bg_delta_e)
        self.min_fg_bg_luma_gap = float(min_fg_bg_luma_gap)
        self.min_interactive_luma = float(min_interactive_luma)

    def evaluate(self, pool: ThinkingBufferPool) -> dict[str, Any]:
        s2 = pool.read_latest("02_scope") or {}
        s4 = pool.read_latest("04_objects") or {}
        s5 = pool.read_latest("05_forms_details") or {}
        s6a = pool.read_latest("06a_lighting") or {}
        s6b = pool.read_latest("06b_color") or {}

        scope_lens = s2.get("scope_lens") or {}
        spont = s2.get("spontaneous_medium") or {}
        dom_med = str(spont.get("dominant_spontaneous_medium") or "neutral_unified")
        phys_cues = s2.get("physical_lighting_cues") or {}

        # Strictly honor `scope_lens.checks` when provided (fallback to all checks only if absent)
        if "checks" in scope_lens and isinstance(scope_lens["checks"], list):
            active_checks = [c for c in scope_lens["checks"] if c in ALL_CRAFT_CHECKS]
        else:
            active_checks = list(ALL_CRAFT_CHECKS)
        active_set = set(active_checks)

        issues: list[dict[str, Any]] = []

        # ------------------------------------------------------------------
        # Check 1 (04_objects): 3D spatial crowding / bounding-volume overlap
        # ------------------------------------------------------------------
        if "spatial_3d_crowding" in active_set:
            indep = [
                e for e in (s4.get("entities") or [])
                if e.get("physical_role") == "independent_object" and isinstance(e.get("pos_3d"), list)
            ]
            flagged_pairs: set[tuple[str, str]] = set()
            for i in range(len(indep)):
                for j in range(i + 1, len(indep)):
                    ea, eb = indep[i], indep[j]
                    pa, pb = ea["pos_3d"], eb["pos_3d"]
                    sa = ea.get("size_3d") or [0.4, 0.4, 0.4]
                    sb = eb.get("size_3d") or [0.4, 0.4, 0.4]
                    dist = math.sqrt(
                        (float(pa[0]) - float(pb[0])) ** 2
                        + (float(pa[1]) - float(pb[1])) ** 2
                        + (float(pa[2]) - float(pb[2])) ** 2
                    )
                    geom_overlap = _aabb_overlap_3d(pa, sa, pb, sb)
                    if dist < self.min_3d_center_clearance or (geom_overlap and dist < 0.60):
                        pair_key = (ea["cue"], eb["cue"])
                        if pair_key in flagged_pairs:
                            continue
                        flagged_pairs.add(pair_key)

                        avail_b = int(eb.get("available_spatial_peaks", 0))
                        cur_idx_b = int(eb.get("spatial_peak_index", 0))
                        avail_a = int(ea.get("available_spatial_peaks", 0))
                        cur_idx_a = int(ea.get("spatial_peak_index", 0))

                        move_cue = None
                        if cur_idx_b + 1 < avail_b:
                            move_cue = eb["cue"]
                        elif cur_idx_a + 1 < avail_a:
                            move_cue = ea["cue"]

                        fixable = move_cue is not None
                        kind_str = "aabb_overlap" if geom_overlap else "center_proximity"
                        issues.append({
                            "code": "spatial_3d_crowding",
                            "target_step": "04_objects",
                            "severity": "medium",
                            "collision_type": kind_str,
                            "subject_cues": [ea["cue"], eb["cue"]],
                            "recommended_move_cue": move_cue,
                            "fixable": fixable,
                            "unfixable_reason": None if fixable else "no_unused_spatial_peaks_in_memory",
                            "detail": (
                                f"Objects {ea['cue']!r} and {eb['cue']!r} conflict in 3D ({kind_str}, "
                                f"center_dist={dist:.2f}m)."
                            ),
                            "action": "switch_to_alt_spatial_peak" if fixable else "report_unresolved",
                        })

        # ------------------------------------------------------------------
        # Check 2 (05_forms_details): Background shell texture overpowering foreground
        # ------------------------------------------------------------------
        if "background_detail_clutter" in active_set:
            forms = s5.get("entity_forms") or []
            fg_sharpness = [
                float((f.get("texture_entropy") or {}).get("edge_sharpness", 0.06))
                for f in forms
                if f.get("physical_role") == "independent_object"
            ]
            fg_ref = float(sum(fg_sharpness) / len(fg_sharpness)) if fg_sharpness else 0.08
            for f in forms:
                if f.get("physical_role") in ("ground_shell", "sky_shell"):
                    ent = f.get("texture_entropy") or {}
                    alt_ents = f.get("entropy_alternatives") or []
                    cur_es = float(ent.get("edge_sharpness", 0.0))
                    if ent.get("detail_density") == "high" and cur_es >= fg_ref:
                        calmer_idx = None
                        if len(alt_ents) > 1:
                            best_i = min(range(len(alt_ents)), key=lambda i: float(alt_ents[i].get("edge_sharpness", 1.0)))
                            if float(alt_ents[best_i].get("edge_sharpness", 1.0)) < cur_es - 0.01:
                                calmer_idx = best_i
                        fixable = calmer_idx is not None
                        issues.append({
                            "code": "background_detail_clutter",
                            "target_step": "05_forms_details",
                            "severity": "low",
                            "cue": f["cue"],
                            "fixable": fixable,
                            "recommended_alt_index": calmer_idx,
                            "unfixable_reason": None if fixable else "no_calmer_entropy_branch_in_memory",
                            "detail": (
                                f"Background shell {f['cue']!r} has high edge sharpness ({cur_es:.3f}) "
                                f"competing with foreground silhouettes (avg={fg_ref:.3f})."
                            ),
                            "action": "select_calmer_memory_entropy_branch" if fixable else "report_unresolved",
                        })

        # ------------------------------------------------------------------
        # Check 3 & 4 (06b_color + 06a_lighting): Pure physics-based lighting-conditioned
        # readability & contrast-collapse back-propagation (ZERO keyword rules!).
        # ------------------------------------------------------------------
        sel_light = s6a.get("selected_lighting_mode") or {}
        alt_lights = s6a.get("alternative_lighting_modes") or []
        obj_colors = s6b.get("object_colors") or []
        bg_refs = resolve_background_lit_labs(obj_colors, sel_light)

        color_issues: list[dict[str, Any]] = []
        unfixable_merge_count = 0
        if "fg_bg_color_merge" in active_set:
            for co in obj_colors:
                if co.get("physical_role") != "independent_object":
                    continue
                sw = co.get("selected_swatch") or {}
                alab = sw.get("lab")
                if not (isinstance(alab, list) and len(alab) >= 3 and bg_refs):
                    continue
                lit_lab = co.get("apparent_lit_lab") or apply_lighting_to_albedo_lab(alab, sel_light)
                min_lit_de = min(delta_e_lab(lit_lab, bl_lit) for _, _, bl_lit in bg_refs)
                min_lit_dl = min(abs(float(lit_lab[0]) - float(bl_lit[0])) for _, _, bl_lit in bg_refs)
                min_alb_de = min(delta_e_lab(alab, bl_alb) for _, bl_alb, _ in bg_refs)

                if min_lit_de < self.min_fg_bg_delta_e and min_lit_dl < self.min_fg_bg_luma_gap:
                    alts = co.get("alternative_swatches") or []
                    best_alt_hex = None
                    best_alt_idx = None
                    best_alt_de = min_lit_de
                    for idx, a_sw in enumerate(alts):
                        a_lab = a_sw.get("lab")
                        if isinstance(a_lab, list) and len(a_lab) >= 3:
                            a_lit = apply_lighting_to_albedo_lab(a_lab, sel_light)
                            de_a = min(delta_e_lab(a_lit, bl_lit) for _, _, bl_lit in bg_refs)
                            if de_a > best_alt_de + 3.0:
                                best_alt_de = de_a
                                best_alt_idx = idx
                                best_alt_hex = a_sw.get("hex")
                    fixable = best_alt_idx is not None
                    if not fixable:
                        unfixable_merge_count += 1
                    color_issues.append({
                        "code": "fg_bg_color_merge",
                        "target_step": "06b_color",
                        "severity": "medium",
                        "cue": co["cue"],
                        "fixable": fixable,
                        "recommended_alt_index": best_alt_idx,
                        "recommended_hex": best_alt_hex,
                        "unfixable_reason": None if fixable else "no_better_separated_branch_in_character_color_ocean",
                        "metrics": {
                            "apparent_lit_delta_e": round(min_lit_de, 1),
                            "apparent_lit_delta_l": round(min_lit_dl, 1),
                            "albedo_delta_e": round(min_alb_de, 1),
                        },
                        "detail": (
                            f"Foreground object {co['cue']!r} merges into background under selected lighting "
                            f"(lit ΔE={min_lit_de:.1f}, lit ΔL={min_lit_dl:.1f}, albedo ΔE={min_alb_de:.1f})"
                            + (f"; character color ocean holds alternative {best_alt_hex} (lit ΔE={best_alt_de:.1f})." if fixable else "; no better branch in character color ocean.")
                        ),
                        "action": "reselect_from_character_color_branches" if fixable else "report_unresolved",
                    })

        if "unrequested_low_key_visibility" in active_set:
            cur_luma = float(sel_light.get("mean_luma", 40.0))

            def _count_merges_under_light(l_mode: dict[str, Any]) -> tuple[int, float]:
                b_refs = resolve_background_lit_labs(
                    [
                        {
                            **c,
                            "apparent_lit_lab": apply_lighting_to_albedo_lab((c.get("selected_swatch") or {}).get("lab", [50, 0, 0]), l_mode),
                        }
                        for c in obj_colors
                    ],
                    l_mode,
                )
                if not b_refs:
                    return 0, 99.0
                m_cnt = 0
                min_de_all = 999.0
                for c in obj_colors:
                    if c.get("physical_role") != "independent_object":
                        continue
                    alab = (c.get("selected_swatch") or {}).get("lab")
                    if not (isinstance(alab, list) and len(alab) >= 3):
                        continue
                    ll = apply_lighting_to_albedo_lab(alab, l_mode)
                    de = min(delta_e_lab(ll, bl_l) for _, _, bl_l in b_refs)
                    dl = min(abs(float(ll[0]) - float(bl_l[0])) for _, _, bl_l in b_refs)
                    min_de_all = min(min_de_all, de)
                    if de < self.min_fg_bg_delta_e and dl < self.min_fg_bg_luma_gap:
                        m_cnt += 1
                return m_cnt, min_de_all

            # Purely physical trigger (ZERO keyword blacklists/overrides):
            # 1) Selected lighting falls below interactive visibility floor (`mean_luma < min_interactive_luma`), OR
            # 2) Selected lighting compresses >=2 foreground objects into unfixable background merges.
            low_luma_triggered = cur_luma < self.min_interactive_luma
            contrast_collapse_triggered = (unfixable_merge_count >= 2) and (len(alt_lights) > 0)

            if low_luma_triggered or contrast_collapse_triggered:
                cur_merges, cur_min_de = _count_merges_under_light(sel_light)
                candidates: list[tuple[tuple[int, float, float], int, dict[str, Any]]] = []
                for idx, m in enumerate(alt_lights):
                    m_luma = float(m.get("mean_luma", 0.0))
                    m_weight = float(m.get("weight", 0.0))
                    if m_weight < 50.0:
                        continue
                    if low_luma_triggered and m_luma < 28.0:
                        continue
                    alt_merges, alt_min_de = _count_merges_under_light(m)
                    if contrast_collapse_triggered and not low_luma_triggered:
                        if not (alt_merges < cur_merges or alt_min_de >= cur_min_de + 4.0):
                            continue
                    # Prefer fewest merges, highest min ΔE separation, highest memory weight
                    candidates.append(((-alt_merges, alt_min_de, m_weight), idx, m))
                candidates.sort(key=lambda r: r[0], reverse=True)
                fixable = len(candidates) > 0
                best_idx = candidates[0][1] if fixable else None
                best_mode = candidates[0][2] if fixable else None
                reason_tag = "low_key_visibility" if low_luma_triggered else "lighting_contrast_collapse"
                issues.append({
                    "code": "unrequested_low_key_visibility",
                    "target_step": "06a_lighting",
                    "severity": "high",
                    "fixable": fixable,
                    "recommended_alt_index": best_idx,
                    "unfixable_reason": None if fixable else "no_clearer_p7_peak_in_memory",
                    "detail": (
                        f"Selected P7 lighting mode (mean_luma={cur_luma:.1f}) causes {reason_tag} "
                        f"for scope ({dom_med}; unfixable_merges={unfixable_merge_count})"
                        + (f"; character memory holds clearer peak (mean_luma={best_mode.get('mean_luma')}, weight={best_mode.get('weight')})." if fixable and best_mode else "; no clearer high-weight peak in memory.")
                    ),
                    "action": "switch_to_clearer_p7_memory_peak" if fixable else "report_unresolved",
                })

        issues.extend(color_issues)

        # Only steps with at least one FIXABLE issue become revision targets
        step_rank = {
            "03_composition": 0,
            "04_objects": 1,
            "05_forms_details": 2,
            "06a_lighting": 3,
            "06b_color": 4,
        }
        fixable_targets = sorted(
            {iss["target_step"] for iss in issues if iss.get("fixable")},
            key=lambda s: step_rank.get(s, 99),
        )
        return {
            "all_clear": len(issues) == 0,
            "has_fixable_issues": len(fixable_targets) > 0,
            "scope_medium": dom_med,
            "checks_applied": active_checks,
            "target_steps": fixable_targets,
            "issues": issues,
        }
