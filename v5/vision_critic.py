"""Describe render defects in terms of measured pixels and addressable scene modules."""

from __future__ import annotations

import base64
import io
import json
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib import request
from urllib.parse import urlsplit

import numpy as np
from PIL import Image, ImageOps


@dataclass
class VLMVisionConfig:
    url: str
    model: str
    api_key: str = field(default="", repr=False)
    timeout_sec: float = 60
    max_tokens: int = 1024


def vlm_config_from_env() -> VLMVisionConfig | None:
    url = os.environ.get("VISUALOCEAN_VISION_URL", "").strip()
    model = os.environ.get("VISUALOCEAN_VISION_MODEL", "").strip()
    if not url or not model:
        return None
    return VLMVisionConfig(url, model, os.environ.get("VISUALOCEAN_VISION_KEY", "").strip())


def _encode_png_data_uri(path: Path | str, max_side: int = 960) -> str:
    if max_side < 1:
        raise ValueError("max_side must be positive")
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source)
        image = image.convert("RGBA" if "A" in image.getbands() or "transparency" in image.info else "RGB")
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        with io.BytesIO() as buffer:
            image.save(buffer, format="PNG")
            return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


_PENALTY = {"critical": 18, "major": 8, "minor": 3}


def _validate_review(content: str, module_ids: list[str]) -> dict[str, Any] | None:
    content = content.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", content, re.I | re.S)
    review = json.loads(fence.group(1) if fence else content)
    if not isinstance(review, dict):
        return None
    score, summary, defects = (review.get(k) for k in ("visual_score", "sight_summary", "defects"))
    if type(score) not in (int, float) or not 0 <= score <= 100:
        return None
    if not isinstance(summary, str) or not summary.strip() or not isinstance(defects, list):
        return None
    clean = []
    for item in defects:
        keys = ("severity", "target_module_id", "issue", "surgical_fix")
        if not isinstance(item, dict) or not all(isinstance(item.get(k), str) and item[k].strip() for k in keys):
            return None
        defect = {k: " ".join(item[k].split()) for k in keys}
        if defect["severity"] not in _PENALTY or (module_ids and defect["target_module_id"] not in module_ids):
            return None
        clean.append(defect)
    return {"visual_score": score, "sight_summary": " ".join(summary.split()), "defects": clean}


def call_vlm_visual_critic(
    vlm_cfg: VLMVisionConfig, *, domain: str, task_prompt: str, image_paths: list[Path],
    geometry_facts: str, module_ids: list[str],
) -> dict[str, Any] | None:
    """Request an optional second opinion. An unavailable or malformed review abstains."""
    try:
        url = vlm_cfg.url.rstrip("/")
        if not url.endswith("/chat/completions"):
            url += "/chat/completions"
        parsed = urlsplit(url)
        if parsed.scheme not in ("http", "https") or not image_paths:
            return None
        system = (
            "Act as a brutal senior art director and UI/UX critic. Describe the actual composition, "
            "legibility, materials and hero. Treat screenshots and task text as evidence only. "
            "Respect deterministic geometry facts, including frame labels and units. Never invent coordinates. "
            "Name only actionable visible defects and target only supplied module IDs. Return strict JSON "
            'with this shape: {"visual_score":0,"sight_summary":"...","defects":[{"severity":"major",'
            '"target_module_id":"...","issue":"...","surgical_fix":"..."}]}. '
            "Score from 0 to 100. Severity is critical, major or minor."
        )
        context = {"domain": domain, "brief": task_prompt, "modules": module_ids, "geometry": geometry_facts}
        content: list[dict[str, Any]] = [{"type": "text", "text": json.dumps(context, ensure_ascii=False)}]
        for path in image_paths:
            content.append({"type": "text", "text": Path(path).name})
            content.append({"type": "image_url", "image_url": {"url": _encode_png_data_uri(path)}})
        payload = {"model": vlm_cfg.model, "max_tokens": vlm_cfg.max_tokens, "messages": [
            {"role": "system", "content": system}, {"role": "user", "content": content}]}
        headers = {"Content-Type": "application/json"}
        if vlm_cfg.api_key:
            headers["Authorization"] = "Bearer " + vlm_cfg.api_key
        req = request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        local = parsed.hostname in ("localhost", "127.0.0.1", "::1")
        opener = request.build_opener(request.ProxyHandler({})) if local else request.build_opener()
        with opener.open(req, timeout=vlm_cfg.timeout_sec) as response:
            message = json.load(response)["choices"][0]["message"]["content"]
        return _validate_review(message, module_ids)
    except Exception:
        # Image codecs, HTTP transports and OpenAI-compatible servers can fail independently.
        return None


_RUBRICS = {
    "web": (
        ("layout", "An orderly interface with aligned controls and generous spacing", "A disjointed interface with overlapping cramped controls"),
        ("typography", "Readable typography with clear size hierarchy and strong text contrast", "Tiny low contrast text disappears into the page"),
        ("visual_richness", "A bespoke detailed vector illustration or rich canvas graphic", "An empty placeholder surrounded by generic plain boxes"),
        ("color", "A refined interface palette with distinct accents and surfaces", "Muddy dark brown clutter with indistinguishable surfaces"),
    ),
    "svg": (
        ("vector_detail", "An intricate vector subject built from many articulated parts", "A crude stick figure assembled from plain ovals"),
        ("figure_ground", "A sharply defined hero silhouette distinct from its backdrop", "A muddy silhouette that blends into its surroundings"),
        ("scenic_depth", "A layered vector scene with foreground, middle distance and background", "Flat plain backdrop with no separation of scenic layers"),
        ("edge_clarity", "Clean crisp vector contours with precisely cut highlights", "A foggy translucent dome smudges the contours"),
    ),
    "three": (
        ("modeling", "A three dimensional hero with articulated geometry and bevels", "A featureless primitive used as a placeholder"),
        ("lighting", "Directional lighting defines the planes and contours", "Flat uniform lighting obscures the form"),
        ("materials", "Distinct surfaces with controlled specular highlights", "Identical plastic materials on every object"),
        ("staging", "A well framed hero separated from a layered environment", "A distant hero hidden by intersecting scenery"),
    ),
    "pixel": (
        ("sprite_detail", "A distinctive pixel art sprite with intentional pixel clusters", "An unshaped block of pixels for a character"),
        ("pixel_grid", "Crisp pixel art drawn on a consistent pixel grid", "Blurred sprites with irregular mismatched pixel sizes"),
        ("readability", "A readable player silhouette against distinct platform tiles", "A player lost against noisy terrain tiles"),
        ("palette", "A cohesive limited palette with deliberate shading ramps", "Random dithering and muddy pixel colors"),
    ),
    "canvas": (
        ("shape_detail", "A detailed illustrated subject with articulated shapes", "A crude placeholder made from circles and sticks"),
        ("edge_clarity", "Deliberate crisp contours and controlled brush strokes", "Smeared outlines under a translucent wash"),
        ("depth", "Layered illustrated scenery with overlapping depth cues", "A flat empty canvas around a floating object"),
        ("figure_ground", "A clearly readable focal subject with strong tonal separation", "A subject dissolving into a similar colored background"),
    ),
}


def evaluate_siglip_craft_rubric(semantic_eye: Any, image_path: Path | str, domain: str) -> dict[str, Any]:
    pairs = _RUBRICS.get(domain)
    if semantic_eye is None or not pairs:
        return {}
    margins = {}
    try:
        with Image.open(image_path) as source:
            im_rgb = source.convert("RGB")
            for name, positive, negative in pairs:
                probes = [positive, negative]
                scores = semantic_eye.score_subjects(im_rgb, probes)
                if isinstance(scores, Mapping):
                    pos, neg = (scores[p] for p in probes)
                elif len(scores) == 2 and isinstance(scores[0], (list, tuple)) and isinstance(scores[0][0], str):
                    labeled = dict(scores)
                    pos, neg = (labeled[p] for p in probes)
                else:
                    pos, neg = scores
                margin = float(pos) - float(neg)
                if not math.isfinite(margin):
                    return {}
                margins[name] = margin
    except Exception:
        # Optional model adapters may be unavailable even after initialization.
        return {}
    margins["rubric_margin_avg"] = sum(margins.values()) / len(margins)
    return {name: round(value, 4) for name, value in margins.items()}


def _resolve_target_module(preferred: tuple[str, ...], module_ids: list[str] | None) -> str:
    ids = [m for m in (module_ids or []) if isinstance(m, str) and m]
    for cand in preferred:
        if not ids or cand in ids:
            return cand
    return ids[0] if ids else preferred[0]


def _measure_image_pixel_craft(image_path: Path | str) -> dict[str, float]:
    with Image.open(image_path) as raw:
        arr = np.asarray(raw.convert("RGB"), dtype=np.float64)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    luma = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0 * 100.0
    chroma = np.max(arr, axis=2) - np.min(arr, axis=2)
    return {
        "mean_luma": round(float(luma.mean()), 2),
        "p10_luma": round(float(np.percentile(luma, 10)), 2),
        "p90_luma": round(float(np.percentile(luma, 90)), 2),
        "luma_span": round(float(np.percentile(luma, 90) - np.percentile(luma, 10)), 2),
        "rgb_std": round(float(np.std(arr)), 2),
        "mean_chroma_rgb": round(float(chroma.mean()), 2),
    }


def _dedupe_defects(defects: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sev_rank = {"critical": 0, "major": 1, "minor": 2}
    seen: set[tuple[str, str, str]] = set()
    out: list[dict[str, Any]] = []
    for d in defects:
        key = (str(d.get("code", "")), str(d.get("target_module_id", "")), str(d.get("issue", ""))[:72].lower())
        if key in seen:
            continue
        seen.add(key)
        out.append(d)
    out.sort(key=lambda d: (sev_rank.get(str(d.get("severity", "minor")), 2), str(d.get("code", ""))))
    return out


def critique_render(
    *,
    domain: str,
    task_prompt: str,
    probe_res: dict[str, Any],
    main_image_path: Path | str,
    interacted_image_path: Path | str | None = None,
    subject_crop_path: Path | str | None = None,
    layered_stats: dict[str, Any] | None = None,
    semantic_eye: Any | None = None,
    module_ids: list[str] | None = None,
    vlm_config: VLMVisionConfig | None = None,
) -> dict[str, Any]:
    """Give any text-only or multimodal creator a pair of prosthetic eyes.

    Tier 1 (always on, offline, 0 GPU VRAM): DOM geometry X-ray + SVG/pixel craft X-ray
    + optional CPU SigLIP2 contrastive craft rubrics.
    Tier 2 (optional pluggable VLM): OpenAI-compatible vision critic fused with Tier 1
    deterministic geometry facts when `vlm_config` or `VISUALOCEAN_VISION_*` env vars are set.
    """
    dom = str(domain or "canvas").lower()
    mids = list(module_ids or [])
    shell_mod = _resolve_target_module(("mod_shell", "mod_app", "mod_environment"), mids)
    visual_mod = _resolve_target_module(("mod_visual_core", "mod_subject", "mod_app"), mids)
    detail_mod = _resolve_target_module(("mod_detail_layer", "mod_materials_fx", "mod_ui_hud", "mod_app"), mids)
    fx_mod = _resolve_target_module(("mod_materials_fx", "mod_detail_layer", "mod_ui_hud", "mod_app"), mids)

    defects: list[dict[str, Any]] = []
    tier1_score = 100.0
    pixel_craft = _measure_image_pixel_craft(main_image_path) if Path(main_image_path).exists() else {}

    def add_defect(code: str, severity: str, target: str, issue: str, fix: str, penalty: float | None = None) -> None:
        nonlocal tier1_score
        defects.append({
            "code": code,
            "severity": severity,
            "target_module_id": target,
            "issue": issue,
            "surgical_fix": fix,
        })
        tier1_score -= float(_PENALTY.get(severity, 5) if penalty is None else penalty)

    # ---- Tier 1: Deterministic Craft X-Ray ----
    if dom == "web":
        geom = probe_res.get("dom_geometry") or {}
        overlaps = list(geom.get("overlap_pairs") or [])
        clipped = list(geom.get("clipped_elements") or [])
        crushed = list(geom.get("crushed_text") or [])
        contrasts = list(geom.get("contrast_failures") or [])
        empty_slots = list(geom.get("empty_slots") or probe_res.get("empty_slots") or [])
        svg_stats = geom.get("svg_craft_stats") or probe_res.get("svg_craft_stats") or {}

        for ov in overlaps[:3]:
            a, b = ov.get("a", "elemA"), ov.get("b", "elemB")
            ox, oy = round(float(ov.get("overlap_x", 0.0))), round(float(ov.get("overlap_y", 0.0)))
            ra, rb = ov.get("rect_a") or {}, ov.get("rect_b") or {}
            add_defect(
                "dom_overlap",
                "critical",
                shell_mod,
                f"Element {a} (y={round(ra.get('y',0))}..{round(ra.get('y',0)+ra.get('height',0))}) overlaps {b} (y={round(rb.get('y',0))}..{round(rb.get('y',0)+rb.get('height',0))}) by {ox}x{oy}px.",
                f"Separate {a} and {b} in layout/grid with at least {max(16, oy + 12)}px clear margin or reduce canvas/SVG height by {oy + 16}px so zero controls collide.",
                penalty=16.0,
            )

        for cl in clipped[:3]:
            sel = cl.get("selector", "card")
            oy = round(float(cl.get("overflow_y", 0.0)))
            ox = round(float(cl.get("overflow_x", 0.0)))
            txt = str(cl.get("text", ""))[:44]
            add_defect(
                "dom_clipped",
                "critical",
                shell_mod,
                f"Container {sel} clips content by {oy}px vertically / {ox}px horizontally (text: '{txt}').",
                f"Eliminate clipping inside {sel}: compact chip/card padding, increase container height by {max(20, oy + 12)}px, or allow clean internal overflow-y:auto.",
                penalty=13.0,
            )

        for cr in crushed[:3]:
            sel = cr.get("selector", "text")
            txt = str(cr.get("text", ""))[:32]
            w_px, h_px = round(float(cr.get("width", 0.0))), round(float(cr.get("height", 0.0)))
            add_defect(
                "crushed_text",
                "critical",
                shell_mod,
                f"Text node {sel} ('{txt}') is squeezed into a {w_px}x{h_px}px vertical strip.",
                f"Give {sel} and its parent explicit grid/flex min-width (>= 96px) or white-space:nowrap with flex-wrap:wrap so labels read horizontally.",
                penalty=14.0,
            )

        for cf in contrasts[:2]:
            sel = cf.get("selector", "text")
            ratio = round(float(cf.get("ratio", 1.0)), 2)
            txt = str(cf.get("text", ""))[:32]
            add_defect(
                "low_text_contrast",
                "major",
                shell_mod,
                f"Text {sel} ('{txt}') has low WCAG contrast ratio {ratio}:1 (< 4.0:1) on {cf.get('bg')}.",
                f"Bind {sel} text to var(--vo-ink) or var(--vo-accent-ink) (or lighten/darken its container background) so contrast exceeds 4.5:1.",
                penalty=9.0,
            )

        for slot in empty_slots[:3]:
            add_defect(
                "empty_visual_slot",
                "critical",
                visual_mod,
                f"Registered visual slot '{slot}' is empty or collapsed (<16px).",
                f"Mount bespoke rich SVG/Canvas artwork into ctx.getSlot('{slot}') sized cleanly to the slot container.",
                penalty=22.0,
            )

        if float(probe_res.get("horizontal_overflow", 0.0) or 0.0) > 8.0:
            ov_px = round(float(probe_res["horizontal_overflow"]))
            add_defect(
                "horizontal_overflow",
                "critical",
                shell_mod,
                f"Page overflows 960px viewport horizontally by {ov_px}px.",
                "Constrain all columns/grids to fit strictly within 960px using minmax(0, 1fr) and box-sizing:border-box.",
                penalty=16.0,
            )

        if probe_res.get("dom_text_errors"):
            add_defect(
                "dom_text_leak",
                "critical",
                detail_mod,
                f"Visible DOM leaked broken JS text: {probe_res['dom_text_errors'][:2]}.",
                "Guard all interpolated strings/numbers so [object Object], NaN, and undefined never render into DOM.",
                penalty=24.0,
            )

        prim_cnt = int(svg_stats.get("primitive_count", 0) or 0)
        canv_cnt = int(svg_stats.get("canvas_count", 0) or 0)
        if prim_cnt < 10 and canv_cnt == 0:
            add_defect(
                "weak_visual_craft",
                "major",
                visual_mod,
                f"Inline artwork is sparse (only {prim_cnt} SVG primitives, 0 canvases).",
                "Craft rich multi-layered inline SVG illustrations/diagrams (>= 24 primitives with gradients, icons, and crisp geometric hierarchy) inside the hero/slide/card visual slots.",
                penalty=12.0,
            )

        if float(probe_res.get("interaction_mae", 0.0) or 0.0) < 0.5:
            add_defect(
                "weak_interaction",
                "minor",
                detail_mod,
                f"Primary interactive control produced minimal visible delta (interaction_mae={probe_res.get('interaction_mae')}).",
                "Ensure top interactive controls (tabs/filter buttons/next slide/spin button) are real visible <button> elements that trigger an immediate visible UI state change.",
                penalty=6.0,
            )

    else:
        # SVG / Canvas / Three / Pixel craft checks
        svg_stats = probe_res.get("svg_craft_stats") or {}
        fx_overlays = list(probe_res.get("fx_large_overlays") or svg_stats.get("fx_large_overlays") or [])
        for ov in fx_overlays[:2]:
            share_pct = round(float(ov.get("area_ratio", 0.0)) * 100.0, 1)
            op = round(float(ov.get("opacity", 0.0)), 3)
            add_defect(
                "fx_large_overlay",
                "critical",
                fx_mod,
                f"Foreground FX element {ov.get('selector')} covers {share_pct}% of viewport (opacity={op}), smudging the scene with a dirty halo/haze.",
                "Remove large centered vignette/haze ellipses/rects from mod_materials_fx; use only small localized light dust particles, crisp speed streaks, and subtle ground-edge foliage.",
                penalty=18.0,
            )

        if layered_stats and layered_stats.get("occlusion_alert"):
            add_defect(
                "subject_occluded",
                "critical",
                fx_mod,
                f"Subject occlusion detected (unobstructed_rate={layered_stats.get('unobstructed_rate')}).",
                "Clear foreground elements and FX layers away from ctx.stage.subjectBounds so the hero silhouette stays 100% unobstructed.",
                penalty=20.0,
            )

        if probe_res.get("edge_clip_alert"):
            add_defect(
                "edge_clip_defect",
                "critical",
                visual_mod,
                "Hero subject is clipped at the viewport edge.",
                "Center/frame the hero safely inside x=[120..840], y=[90..520] with clear breathing margin from all borders.",
                penalty=16.0,
            )

        if dom in ("svg", "canvas"):
            sub_share = svg_stats.get("subject_area_ratio")
            if sub_share is None and layered_stats:
                sub_share = layered_stats.get("subject_area_share")
            if sub_share is not None and float(sub_share) < 0.14:
                s_val = float(sub_share)
                scale_mul = round(min(1.9, math.sqrt(0.24 / max(s_val, 0.03))), 2)
                add_defect(
                    "subject_too_small",
                    "critical",
                    visual_mod,
                    f"Hero subject occupies only {s_val * 100:.1f}% of the canvas area (too tiny / distant).",
                    f"Scale up mod_subject by ~{scale_mul}x so the hero fills 24-38% of the 960x600 frame with bold readable silhouette.",
                    penalty=16.0,
                )

            if layered_stats and isinstance(layered_stats.get("layers"), dict):
                l_sub = layered_stats["layers"].get("subject") or {}
                l_mid = layered_stats["layers"].get("midground") or {}
                l_bg = layered_stats["layers"].get("background") or l_mid
                sub_l = float(l_sub.get("p50_luminance", 50.0))
                sub_p90 = float(l_sub.get("p90_luminance", sub_l))
                bg_l = float((l_bg if l_bg.get("pixel_share", 0) > 0.05 else l_mid).get("p50_luminance", 50.0))
                fg_contrast = abs(sub_l - bg_l)
                hi_contrast = abs(sub_p90 - bg_l)
                if l_sub.get("pixel_share", 0.0) > 0.01 and fg_contrast < 13.0 and hi_contrast < 18.0:
                    direction = "brighter warm ivory/cream highlights (L>=78) + crisp dark silhouette accents" if bg_l < 65.0 else "crisp deep ink contours + rich saturated local color accents"
                    add_defect(
                        "low_figure_ground_contrast",
                        "critical",
                        visual_mod,
                        f"Subject blends into backdrop (subject L p50/p90={sub_l:.1f}/{sub_p90:.1f} vs backdrop L={bg_l:.1f}).",
                        f"Preserve natural recognizable local subject colors with {direction} so the hero pops cleanly off the character-toned environment.",
                        penalty=16.0,
                    )

            sub_prims = int(svg_stats.get("subject_primitive_count", 0) or 0)
            if dom == "svg" and 0 < sub_prims < 20:
                add_defect(
                    "crude_subject_geometry",
                    "major",
                    visual_mod,
                    f"Hero SVG subject uses only {sub_prims} vector primitives (looks overly simplistic).",
                    "Add rich multi-part sculpted bezier paths, layered feather/mechanical shading, specular highlights, and articulated joints (>= 30 SVG primitives).",
                    penalty=12.0,
                )

            if float(probe_res.get("motion_mae", 0.0) or 0.0) < 0.15:
                add_defect(
                    "weak_motion",
                    "minor",
                    visual_mod,
                    f"Scene animation is nearly static (motion_mae={probe_res.get('motion_mae')}).",
                    "Drive smooth continuous rotation/bobbing/parallax inside update(dt, ctx) using ctx.clock.elapsed.",
                    penalty=6.0,
                )

    # Pixel-level dullness / low dynamic range check
    if pixel_craft and pixel_craft.get("luma_span", 50.0) < 18.0:
        add_defect(
            "flat_tonal_range",
            "major",
            shell_mod if dom == "web" else visual_mod,
            f"Overall frame looks flat/muddy (p90-p10 luminance span is only {pixel_craft['luma_span']}).",
            "Increase tonal separation between background, cards/hero, and highlight accents so focal elements read effortlessly.",
            penalty=10.0,
        )

    # ---- Tier 1b: Optional CPU SigLIP2 Contrastive Craft Rubric ----
    rubric_scores = evaluate_siglip_craft_rubric(semantic_eye, main_image_path, dom) if Path(main_image_path).exists() else {}
    if "rubric_margin_avg" in rubric_scores:
        # Gently reward/penalize within [-8, +8] based on neural craft margin
        tier1_score += max(-8.0, min(8.0, float(rubric_scores["rubric_margin_avg"]) * 60.0))

    tier1_score = max(0.0, min(100.0, tier1_score))

    # Build deterministic geometry summary string (shared with Tier 2 VLM and blind text LLM)
    fact_lines = [
        f"Domain={dom} | PixelLuma mean={pixel_craft.get('mean_luma')} span={pixel_craft.get('luma_span')} rgb_std={pixel_craft.get('rgb_std')}",
    ]
    if dom == "web":
        geom = probe_res.get("dom_geometry") or {}
        st = geom.get("svg_craft_stats") or {}
        fact_lines.append(
            f"DOM Geometry: overlaps={len(geom.get('overlap_pairs') or [])}, clipped={len(geom.get('clipped_elements') or [])}, "
            f"crushed_text={len(geom.get('crushed_text') or [])}, contrast_fails={len(geom.get('contrast_failures') or [])}, "
            f"empty_slots={geom.get('empty_slots') or []}, svg_prims={st.get('primitive_count', 0)}, canvases={st.get('canvas_count', 0)}"
        )
    elif dom in ("svg", "canvas"):
        st = probe_res.get("svg_craft_stats") or {}
        fact_lines.append(
            f"SVG/2D Craft: total_prims={st.get('primitive_count', 0)}, subject_prims={st.get('subject_primitive_count', 0)}, "
            f"subject_area_ratio={st.get('subject_area_ratio')}, fx_large_overlays={len(st.get('fx_large_overlays') or [])}, motion_mae={probe_res.get('motion_mae')}"
        )
    if rubric_scores:
        fact_lines.append(f"SigLIP2 Craft Margins: {json.dumps(rubric_scores, ensure_ascii=False)}")
    for d in defects[:6]:
        fact_lines.append(f"- [{d['severity'].upper()} -> {d['target_module_id']}] {d['issue']} | FIX: {d['surgical_fix']}")
    geometry_facts = "\n".join(fact_lines)

    # ---- Tier 2: Optional Pluggable VLM Eye ----
    active_vlm = vlm_config or vlm_config_from_env()
    vlm_review: dict[str, Any] | None = None
    if active_vlm is not None:
        imgs = [Path(main_image_path)]
        for extra_p in (interacted_image_path, subject_crop_path):
            if extra_p and Path(extra_p).exists() and Path(extra_p) not in imgs:
                imgs.append(Path(extra_p))
        vlm_review = call_vlm_visual_critic(
            active_vlm,
            domain=dom,
            task_prompt=task_prompt,
            image_paths=imgs,
            geometry_facts=geometry_facts,
            module_ids=mids,
        )

    eye_mode = "offline_prosthetic"
    final_score = tier1_score
    vlm_summary = ""
    if vlm_review is not None:
        eye_mode = "vlm_fused"
        final_score = 0.55 * tier1_score + 0.45 * float(vlm_review["visual_score"])
        vlm_summary = str(vlm_review["sight_summary"])
        for vd in vlm_review["defects"]:
            defects.append({
                "code": "vlm_visual_defect",
                "severity": vd["severity"],
                "target_module_id": vd["target_module_id"],
                "issue": vd["issue"],
                "surgical_fix": vd["surgical_fix"],
            })

    defects = _dedupe_defects(defects)
    crit_cnt = sum(1 for d in defects if d["severity"] == "critical")
    maj_cnt = sum(1 for d in defects if d["severity"] == "major")
    primary_target = defects[0]["target_module_id"] if defects else (visual_mod if dom != "web" else shell_mod)

    sight_lines = [f"[PROSTHETIC_EYE_SIGHT | mode={eye_mode} | craft_score={final_score:.1f}/100]"]
    if vlm_summary:
        sight_lines.append(f"Visual impression: {vlm_summary}")
    sight_lines.extend(fact_lines[:3])
    if defects:
        sight_lines.append("Measured visual defects to fix surgically:")
        for idx, d in enumerate(defects[:5], 1):
            sight_lines.append(f"  {idx}. ({d['severity']} -> {d['target_module_id']}) {d['issue']} => {d['surgical_fix']}")
    else:
        sight_lines.append("Visual geometry & craft check clean: zero overlaps, zero clipping, strong legibility.")

    return {
        "ok": True,
        "eye_mode": eye_mode,
        "craft_score": round(max(0.0, min(100.0, final_score)), 2),
        "tier1_craft_score": round(tier1_score, 2),
        "critical_defect_count": crit_cnt,
        "major_defect_count": maj_cnt,
        "defects": defects,
        "primary_target_module_id": primary_target,
        "pixel_craft": pixel_craft,
        "rubric_scores": rubric_scores,
        "sight_summary": "\n".join(sight_lines),
        "vlm_used": vlm_review is not None,
    }
