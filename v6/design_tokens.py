"""VisualOcean V6.4 — Framework-agnostic OKLCH semantic design tokens, scope revisions, and universal code-color drift scanner.

Design principles (zero framework adapters):
1. Specification layer: Deterministically derives readable, contrast-safe semantic UI/HUD & world tokens
   in OKLCH perceptual space from a character's recalled macro + entity palettes, preserving the character's
   hue family, warm-cool balance, and muted/vivid chroma envelope so agents never need to fall back to
   generic neon cyan/orange defaults just to make text, reticles, or status bars readable.
2. Scoped revision anchors: Computes opaque, brand-free 8-hex `rev` digests per `scope` (never exposing
   internal character bundle IDs or brand names in user project files).
3. Universal verification layer: Scans arbitrary source/shader/markup files (`#hex`, `0xhex`, `rgb/rgba`,
   `hsl/hsla`, engine `Color(r,g,b)`, shader color `vec3/vec4`) in OKLab space (< 10 ms) to detect
   off-palette neon drift and cross-scope bleed without imposing unnatural syntax bans on shaders or alpha colors.
"""

from __future__ import annotations

import colorsys
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any
import unicodedata

from v6.source_scan import source_evidence
from v6.security import (
    MAX_CODE_SCAN_FILE_BYTES,
    sanitize_hex_color,
    sanitize_palette,
    validate_read_code_paths,
    validate_write_tokens_path,
)

_SCOPE_CLEAN_RE = re.compile(r"[^\w.\-]+")
# All LMS inputs below are clamped to nonnegative values. Python 3.10 has no math.cbrt.
_cbrt = getattr(math, "cbrt", lambda x: x ** (1.0 / 3.0))


def normalize_scope(scope: str | None) -> str:
    """Normalize an optional module/sub-project scope identifier."""
    raw = unicodedata.normalize("NFKC", str(scope or "")).strip().lower()
    if not raw:
        return "default"
    cleaned = _SCOPE_CLEAN_RE.sub("-", raw).strip("-.")
    if cleaned == raw and len(cleaned) <= 32:
        return cleaned
    # Keep lossy normalization and truncation from merging independent modules.
    suffix = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    return f"{cleaned[:19] or 'scope'}-{suffix}"


def compute_scope_rev(
    *,
    character: str,
    strength: int,
    hdr_mode: str,
    scope: str,
    palette: list[str],
) -> str:
    """Compute an opaque, brand-free 8-char revision handle for a scope's visual recall state."""
    norm_scope = normalize_scope(scope)
    pal_key = ",".join(sanitize_palette(palette, max_items=8))
    raw = f"v6231|{character}|{int(strength)}|{hdr_mode}|{norm_scope}|{pal_key}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]


# ---------------------------------------------------------------------------
# Exact sRGB <-> OKLab / OKLCH & WCAG 2.1 Contrast Math (Pure Python)
# ---------------------------------------------------------------------------
def hex_to_rgb01(hx: str) -> tuple[float, float, float]:
    s = hx.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    return (int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0)


def rgb01_to_hex(r: float, g: float, b: float) -> str:
    ri = max(0, min(255, int(round(r * 255.0))))
    gi = max(0, min(255, int(round(g * 255.0))))
    bi = max(0, min(255, int(round(b * 255.0))))
    return f"#{ri:02x}{gi:02x}{bi:02x}"


def _srgb_to_linear(c: float) -> float:
    c = max(0.0, min(1.0, c))
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _linear_to_srgb(c: float) -> float:
    c = max(0.0, min(1.0, c))
    return 12.92 * c if c <= 0.0031308 else 1.055 * (c ** (1.0 / 2.4)) - 0.055


def wcag_luminance(rgb: tuple[float, float, float]) -> float:
    lr = _srgb_to_linear(rgb[0])
    lg = _srgb_to_linear(rgb[1])
    lb = _srgb_to_linear(rgb[2])
    return 0.2126 * lr + 0.7152 * lg + 0.0722 * lb


def contrast_ratio(rgb1: tuple[float, float, float], rgb2: tuple[float, float, float]) -> float:
    y1 = wcag_luminance(rgb1)
    y2 = wcag_luminance(rgb2)
    hi, lo = (y1, y2) if y1 >= y2 else (y2, y1)
    return (hi + 0.05) / (lo + 0.05)


def rgb01_to_oklab(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    lr = _srgb_to_linear(rgb[0])
    lg = _srgb_to_linear(rgb[1])
    lb = _srgb_to_linear(rgb[2])
    l = 0.4122214708 * lr + 0.5363325363 * lg + 0.0514459929 * lb
    m = 0.2119034982 * lr + 0.6806995451 * lg + 0.1073969566 * lb
    s = 0.0883024619 * lr + 0.2817188376 * lg + 0.6299787005 * lb
    l_ = _cbrt(max(0.0, l))
    m_ = _cbrt(max(0.0, m))
    s_ = _cbrt(max(0.0, s))
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return (L, a, b)


def rgb01_to_oklch(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    L, a, b = rgb01_to_oklab(rgb)
    C = math.hypot(a, b)
    h = math.atan2(b, a) % (2.0 * math.pi)
    return (L, C, h)


def oklab_distance(rgb1: tuple[float, float, float], rgb2: tuple[float, float, float]) -> float:
    L1, a1, b1 = rgb01_to_oklab(rgb1)
    L2, a2, b2 = rgb01_to_oklab(rgb2)
    return math.sqrt((L1 - L2) ** 2 + (a1 - a2) ** 2 + (b1 - b2) ** 2)


def _oklab_to_linear_raw(L: float, a: float, b: float) -> tuple[float, float, float]:
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b
    l = l_ * l_ * l_
    m = m_ * m_ * m_
    s = s_ * s_ * s_
    lr = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    lg = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    lb = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    return (lr, lg, lb)


def oklch_to_rgb01_gamut_safe(L: float, C: float, h_rad: float) -> tuple[float, float, float]:
    """Convert OKLCH to sRGB [0,1] by binary-searching chroma inside sRGB gamut (preserves exact hue & lightness)."""
    L_clamped = max(0.0, min(1.0, L))
    if L_clamped <= 0.001:
        return (0.0, 0.0, 0.0)
    if L_clamped >= 0.999:
        return (1.0, 1.0, 1.0)
    cos_h = math.cos(h_rad)
    sin_h = math.sin(h_rad)

    def _in_gamut(c_val: float) -> tuple[bool, tuple[float, float, float]]:
        lr, lg, lb = _oklab_to_linear_raw(L_clamped, c_val * cos_h, c_val * sin_h)
        eps = 1e-4
        ok = (-eps <= lr <= 1.0 + eps) and (-eps <= lg <= 1.0 + eps) and (-eps <= lb <= 1.0 + eps)
        return ok, (lr, lg, lb)

    ok_full, lin = _in_gamut(max(0.0, C))
    if not ok_full:
        lo, hi = 0.0, max(0.0, C)
        for _ in range(14):
            mid = 0.5 * (lo + hi)
            if _in_gamut(mid)[0]:
                lo = mid
            else:
                hi = mid
        _, lin = _in_gamut(lo)
    return (_linear_to_srgb(lin[0]), _linear_to_srgb(lin[1]), _linear_to_srgb(lin[2]))


def _circular_angle_diff(h1: float, h2: float) -> float:
    d = abs(h1 - h2) % (2.0 * math.pi)
    return min(d, 2.0 * math.pi - d)


def _blend_hue(h_base: float, h_bias: float, weight: float) -> float:
    x = (1.0 - weight) * math.cos(h_base) + weight * math.cos(h_bias)
    y = (1.0 - weight) * math.sin(h_base) + weight * math.sin(h_bias)
    if abs(x) < 1e-9 and abs(y) < 1e-9:
        return h_base
    return math.atan2(y, x) % (2.0 * math.pi)


def solve_oklch_for_contrast(
    *,
    against_rgb: tuple[float, float, float],
    h_rad: float,
    chroma: float,
    min_contrast: float,
    prefer_lighter: bool,
    start_L: float | None = None,
) -> tuple[float, float, float]:
    """Find the closest gamut-safe OKLCH color along lightness L that satisfies WCAG `min_contrast`."""
    if prefer_lighter:
        lo_L = max(0.30, start_L if start_L is not None else 0.50)
        hi_L = 0.985
        best = oklch_to_rgb01_gamut_safe(hi_L, chroma, h_rad)
        if contrast_ratio( oklch_to_rgb01_gamut_safe(lo_L, chroma, h_rad), against_rgb ) >= min_contrast:
            return oklch_to_rgb01_gamut_safe(lo_L, chroma, h_rad)
        for _ in range(18):
            mid = 0.5 * (lo_L + hi_L)
            cand = oklch_to_rgb01_gamut_safe(mid, chroma, h_rad)
            if contrast_ratio(cand, against_rgb) >= min_contrast:
                best = cand
                hi_L = mid
            else:
                lo_L = mid
        return best
    else:
        lo_L = 0.04
        hi_L = min(0.70, start_L if start_L is not None else 0.52)
        best = oklch_to_rgb01_gamut_safe(lo_L, chroma, h_rad)
        if contrast_ratio(oklch_to_rgb01_gamut_safe(hi_L, chroma, h_rad), against_rgb) >= min_contrast:
            return oklch_to_rgb01_gamut_safe(hi_L, chroma, h_rad)
        for _ in range(18):
            mid = 0.5 * (lo_L + hi_L)
            cand = oklch_to_rgb01_gamut_safe(mid, chroma, h_rad)
            if contrast_ratio(cand, against_rgb) >= min_contrast:
                best = cand
                lo_L = mid
            else:
                hi_L = mid
        return best


# ---------------------------------------------------------------------------
# Specification Layer: Deterministic Semantic Token Derivation
# ---------------------------------------------------------------------------
def derive_semantic_tokens(
    palette_hexes: list[str],
    *,
    entity_palettes: list[list[str]] | None = None,
    mean_luma: float | None = None,
    warm_cool: float = 0.0,
) -> dict[str, Any]:
    """Derive a complete, WCAG-readable, framework-agnostic token set from a character's recalled palette.

    Preserves exact recalled hexes wherever they already satisfy role contrast, and synthesizes missing
    high-contrast UI/HUD foreground & functional signal colors along OKLCH lightness while locking the
    character's hue family, warm-cool temperature, and non-neon chroma ceiling.
    """
    macro = sanitize_palette(palette_hexes, max_items=6)
    ent_flat: list[str] = []
    for sub in (entity_palettes or []):
        for hx in sanitize_palette(sub, max_items=5):
            if hx not in macro and hx not in ent_flat:
                ent_flat.append(hx)

    all_recalled = list(dict.fromkeys(macro + ent_flat))
    if not all_recalled:
        all_recalled = ["#1c2026", "#2c323c", "#586272"]
        macro = list(all_recalled)
    elif not macro:
        macro = all_recalled[:5]

    macro_items = [(hx, hex_to_rgb01(hx), rgb01_to_oklch(hex_to_rgb01(hx))) for hx in macro]
    all_items = [(hx, hex_to_rgb01(hx), rgb01_to_oklch(hex_to_rgb01(hx))) for hx in all_recalled]
    macro_by_y = sorted(macro_items, key=lambda it: wcag_luminance(it[1]))

    # Determine dark vs light polarity consistently across 0..1 and 0..100 luminance conventions
    max_L = max(it[2][0] for it in macro_items)
    if mean_luma is None:
        luma_norm = sum(it[2][0] for it in macro_items) / len(macro_items)
    else:
        mv = float(mean_luma)
        luma_norm = (mv / 100.0) if mv > 1.5 else mv
    polarity = "light" if (luma_norm >= 0.58 and max_L >= 0.62) else "dark"

    # Character hue & chroma signature: anchor primary mood to macro atmosphere first, entities for counterpoint.
    # Pure achromatic/grayscale characters (zero recalled chroma + neutral warm_cool) stay strictly achromatic
    # and resolve readability purely through WCAG luminance contrast instead of injecting preset hues.
    macro_chromatic = [it for it in macro_items if it[2][1] >= 0.018]
    chromatic_pool = [it for it in all_items if it[2][1] >= 0.018]
    is_achromatic = (len(chromatic_pool) == 0 and abs(float(warm_cool)) <= 0.02)
    default_warm_h = math.radians(72.0)   # warm brass / amber-ochre in OKLCH (only when warm_cool > 0.02)
    default_cool_h = math.radians(242.0)  # muted slate-steel in OKLCH (only when warm_cool < -0.02)
    if is_achromatic:
        h_primary = 0.0
        h_secondary = 0.0
        observed_max_c = 0.0
        accent_c = 0.0
        secondary_c = 0.0
        signal_c = 0.0
    else:
        if macro_chromatic:
            primary_anchor = max(macro_chromatic, key=lambda it: it[2][1])
            h_primary = primary_anchor[2][2]
            observed_max_c = max(it[2][1] for it in chromatic_pool)
        elif chromatic_pool:
            primary_anchor = max(chromatic_pool, key=lambda it: it[2][1])
            h_primary = primary_anchor[2][2]
            observed_max_c = max(it[2][1] for it in chromatic_pool)
        else:
            h_primary = default_warm_h if warm_cool >= 0.0 else default_cool_h
            observed_max_c = 0.05

        # Secondary counterpoint hue: pick a recalled cluster >= 32 deg apart if available, else harmonic counterpoint
        sec_candidates = [
            it for it in chromatic_pool
            if _circular_angle_diff(it[2][2], h_primary) >= math.radians(32.0)
        ]
        if sec_candidates:
            h_secondary = max(sec_candidates, key=lambda it: it[2][1])[2][2]
        else:
            counter = default_cool_h if _circular_angle_diff(h_primary, default_cool_h) >= math.radians(40.0) else default_warm_h
            h_secondary = _blend_hue(counter, h_primary, 0.18)

        # Cap chroma to the character's lived saturation envelope (prevents generic radioactive neon)
        accent_c = max(0.068, min(0.135, max(observed_max_c * 1.15, 0.082)))
        secondary_c = max(0.055, min(0.118, accent_c * 0.86))
        signal_c = max(0.075, min(0.132, accent_c * 0.96))

    if polarity == "dark":
        # 1. Canvas & surface backgrounds (preserve exact recalled dark hexes whenever suitable)
        darkest_hx, darkest_rgb, darkest_lch = macro_by_y[0]
        if darkest_lch[0] <= 0.34:
            bg_canvas_hx, bg_canvas_rgb = darkest_hx, darkest_rgb
        else:
            bg_canvas_rgb = oklch_to_rgb01_gamut_safe(0.20, min(darkest_lch[1], 0.045), darkest_lch[2])
            bg_canvas_hx = rgb01_to_hex(*bg_canvas_rgb)

        bg_canvas_L = rgb01_to_oklch(bg_canvas_rgb)[0]
        surf_cand = next(
            (
                it for it in macro_by_y[1:]
                if 0.035 <= (it[2][0] - bg_canvas_L) <= 0.22 and it[2][0] <= 0.44
            ),
            None,
        )
        if surf_cand is not None:
            bg_surface_hx, bg_surface_rgb = surf_cand[0], surf_cand[1]
        else:
            surf_L = min(0.36, bg_canvas_L + 0.075)
            surf_c = 0.0 if is_achromatic else min(0.05, darkest_lch[1] + 0.01)
            bg_surface_rgb = oklch_to_rgb01_gamut_safe(surf_L, surf_c, h_primary)
            bg_surface_hx = rgb01_to_hex(*bg_surface_rgb)

        # 2. Muted border
        border_cand = next(
            (
                it for it in all_items
                if 1.55 <= contrast_ratio(it[1], bg_surface_rgb) <= 3.4 and it[2][1] <= 0.09
            ),
            None,
        )
        if border_cand is not None:
            border_hx = border_cand[0]
        else:
            b_rgb = solve_oklch_for_contrast(
                against_rgb=bg_surface_rgb,
                h_rad=h_primary,
                chroma=0.0 if is_achromatic else min(0.045, accent_c * 0.45),
                min_contrast=1.85,
                prefer_lighter=True,
                start_L=rgb01_to_oklch(bg_surface_rgb)[0] + 0.12,
            )
            border_hx = rgb01_to_hex(*b_rgb)

        # 3. Readable primary & muted typography
        txt_h = h_primary if warm_cool >= -0.05 else h_secondary
        txt_cand = next(
            (
                it for it in all_items
                if contrast_ratio(it[1], bg_surface_rgb) >= 7.5
                and contrast_ratio(it[1], bg_canvas_rgb) >= 8.5
                and it[2][1] <= 0.065
            ),
            None,
        )
        if txt_cand is not None:
            text_primary_hx = txt_cand[0]
        else:
            tp_rgb = solve_oklch_for_contrast(
                against_rgb=bg_surface_rgb,
                h_rad=txt_h,
                chroma=0.0 if is_achromatic else (0.020 if abs(warm_cool) > 0.03 else 0.012),
                min_contrast=8.5,
                prefer_lighter=True,
                start_L=0.90,
            )
            text_primary_hx = rgb01_to_hex(*tp_rgb)

        tm_cand = next(
            (
                it for it in all_items
                if 4.55 <= contrast_ratio(it[1], bg_surface_rgb) <= 7.2 and it[2][1] <= 0.07
            ),
            None,
        )
        if tm_cand is not None:
            text_muted_hx = tm_cand[0]
        else:
            tm_rgb = solve_oklch_for_contrast(
                against_rgb=bg_surface_rgb,
                h_rad=txt_h,
                chroma=0.0 if is_achromatic else 0.028,
                min_contrast=4.75,
                prefer_lighter=True,
                start_L=0.72,
            )
            text_muted_hx = rgb01_to_hex(*tm_rgb)

        # 4. High-contrast accents (prefer exact recalled hex if it already clears 4.5:1 against bg_surface)
        acc1_cand = None if is_achromatic else next(
            (
                it for it in all_items
                if contrast_ratio(it[1], bg_surface_rgb) >= 4.55
                and it[2][1] >= 0.045
                and _circular_angle_diff(it[2][2], h_primary) <= math.radians(38.0)
            ),
            None,
        )
        if acc1_cand is not None:
            accent_primary_hx = acc1_cand[0]
        else:
            ap_rgb = solve_oklch_for_contrast(
                against_rgb=bg_surface_rgb,
                h_rad=h_primary,
                chroma=accent_c,
                min_contrast=7.0 if is_achromatic else 4.9,
                prefer_lighter=True,
                start_L=0.84 if is_achromatic else 0.74,
            )
            accent_primary_hx = rgb01_to_hex(*ap_rgb)

        acc2_cand = None if is_achromatic else next(
            (
                it for it in all_items
                if it[0] != accent_primary_hx
                and contrast_ratio(it[1], bg_surface_rgb) >= 4.5
                and _circular_angle_diff(it[2][2], h_secondary) <= math.radians(40.0)
            ),
            None,
        )
        if acc2_cand is not None:
            accent_secondary_hx = acc2_cand[0]
        else:
            as_rgb = solve_oklch_for_contrast(
                against_rgb=bg_surface_rgb,
                h_rad=h_secondary,
                chroma=secondary_c,
                min_contrast=5.2 if is_achromatic else 4.65,
                prefer_lighter=True,
                start_L=0.76 if is_achromatic else 0.71,
            )
            accent_secondary_hx = rgb01_to_hex(*as_rgb)

        prefer_light_fg = True
    else:
        # Light-polarity scene
        lightest_hx, lightest_rgb, lightest_lch = macro_by_y[-1]
        if lightest_lch[0] >= 0.84:
            bg_canvas_hx, bg_canvas_rgb = lightest_hx, lightest_rgb
        else:
            bg_canvas_rgb = oklch_to_rgb01_gamut_safe(0.94, 0.0 if is_achromatic else min(lightest_lch[1], 0.025), lightest_lch[2])
            bg_canvas_hx = rgb01_to_hex(*bg_canvas_rgb)

        bg_canvas_L = rgb01_to_oklch(bg_canvas_rgb)[0]
        surf_cand = next(
            (
                it for it in reversed(macro_by_y[:-1])
                if 0.03 <= (bg_canvas_L - it[2][0]) <= 0.16 and it[2][0] >= 0.72
            ),
            None,
        )
        if surf_cand is not None:
            bg_surface_hx, bg_surface_rgb = surf_cand[0], surf_cand[1]
        else:
            bg_surface_rgb = oklch_to_rgb01_gamut_safe(max(0.84, bg_canvas_L - 0.055), 0.0 if is_achromatic else 0.022, h_primary)
            bg_surface_hx = rgb01_to_hex(*bg_surface_rgb)

        b_rgb = solve_oklch_for_contrast(
            against_rgb=bg_surface_rgb,
            h_rad=h_primary,
            chroma=0.0 if is_achromatic else 0.03,
            min_contrast=1.75,
            prefer_lighter=False,
            start_L=rgb01_to_oklch(bg_surface_rgb)[0] - 0.14,
        )
        border_hx = rgb01_to_hex(*b_rgb)

        tp_rgb = solve_oklch_for_contrast(
            against_rgb=bg_surface_rgb,
            h_rad=h_primary,
            chroma=0.0 if is_achromatic else 0.022,
            min_contrast=9.0,
            prefer_lighter=False,
            start_L=0.22,
        )
        text_primary_hx = rgb01_to_hex(*tp_rgb)

        tm_rgb = solve_oklch_for_contrast(
            against_rgb=bg_surface_rgb,
            h_rad=h_primary,
            chroma=0.0 if is_achromatic else 0.028,
            min_contrast=4.75,
            prefer_lighter=False,
            start_L=0.44,
        )
        text_muted_hx = rgb01_to_hex(*tm_rgb)

        ap_rgb = solve_oklch_for_contrast(
            against_rgb=bg_surface_rgb,
            h_rad=h_primary,
            chroma=accent_c,
            min_contrast=7.0 if is_achromatic else 4.65,
            prefer_lighter=False,
            start_L=0.28 if is_achromatic else 0.45,
        )
        accent_primary_hx = rgb01_to_hex(*ap_rgb)

        as_rgb = solve_oklch_for_contrast(
            against_rgb=bg_surface_rgb,
            h_rad=h_secondary,
            chroma=secondary_c,
            min_contrast=5.2 if is_achromatic else 4.55,
            prefer_lighter=False,
            start_L=0.38 if is_achromatic else 0.45,
        )
        accent_secondary_hx = rgb01_to_hex(*as_rgb)
        prefer_light_fg = False

    # 5. Functional HUD / status semantic tokens harmonized to character warmth & chroma envelope.
    # For achromatic characters, resolve all semantic tokens purely via distinct WCAG luminance levels (zero injected hue).
    if is_achromatic:
        sig_ok_rgb = solve_oklch_for_contrast(
            against_rgb=bg_surface_rgb,
            h_rad=0.0,
            chroma=0.0,
            min_contrast=6.0,
            prefer_lighter=prefer_light_fg,
            start_L=0.79 if prefer_light_fg else 0.34,
        )
        sig_warn_rgb = solve_oklch_for_contrast(
            against_rgb=bg_surface_rgb,
            h_rad=0.0,
            chroma=0.0,
            min_contrast=7.6,
            prefer_lighter=prefer_light_fg,
            start_L=0.86 if prefer_light_fg else 0.25,
        )
        sig_danger_rgb = solve_oklch_for_contrast(
            against_rgb=bg_surface_rgb,
            h_rad=0.0,
            chroma=0.0,
            min_contrast=5.0,
            prefer_lighter=prefer_light_fg,
            start_L=0.73 if prefer_light_fg else 0.41,
        )
    else:
        # OKLCH canonical semantic hues gently pulled (14-18%) toward the character's primary hue
        h_ok = _blend_hue(math.radians(148.0), h_primary, 0.14)      # sage / mineral green
        h_warn = _blend_hue(math.radians(74.0), h_primary, 0.18)     # brass / ochre amber
        h_danger = _blend_hue(math.radians(28.0), h_primary, 0.14)   # terracotta / oxide red

        sig_ok_rgb = solve_oklch_for_contrast(
            against_rgb=bg_surface_rgb,
            h_rad=h_ok,
            chroma=signal_c * 0.88,
            min_contrast=4.75,
            prefer_lighter=prefer_light_fg,
        )
        sig_warn_rgb = solve_oklch_for_contrast(
            against_rgb=bg_surface_rgb,
            h_rad=h_warn,
            chroma=signal_c,
            min_contrast=4.85,
            prefer_lighter=prefer_light_fg,
        )
        sig_danger_rgb = solve_oklch_for_contrast(
            against_rgb=bg_surface_rgb,
            h_rad=h_danger,
            chroma=min(0.142, signal_c * 1.06),
            min_contrast=4.75,
            prefer_lighter=prefer_light_fg,
        )

    return {
        "polarity": polarity,
        "bg_canvas": bg_canvas_hx,
        "bg_surface": bg_surface_hx,
        "border_muted": border_hx,
        "text_primary": text_primary_hx,
        "text_muted": text_muted_hx,
        "accent_primary": accent_primary_hx,
        "accent_secondary": accent_secondary_hx,
        "signal_ok": rgb01_to_hex(*sig_ok_rgb),
        "signal_warn": rgb01_to_hex(*sig_warn_rgb),
        "signal_danger": rgb01_to_hex(*sig_danger_rgb),
    }


def write_w3c_design_tokens_file(
    raw_out_path: str | Path,
    *,
    scope: str,
    rev: str,
    design_tokens: dict[str, Any],
    recalled_palette: list[str],
    hdr: dict[str, Any] | None = None,
    roughness: float | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Optionally emit a brand-free W3C Design Tokens JSON file, honoring non-clobber user ownership."""
    safe_path = validate_write_tokens_path(raw_out_path)
    norm_scope = normalize_scope(scope)

    color_group: dict[str, Any] = {}
    for role_key, val in design_tokens.items():
        if role_key == "polarity":
            continue
        if sanitize_hex_color(val):
            color_group[role_key] = {"$type": "color", "$value": val}
    for idx, hx in enumerate(sanitize_palette(recalled_palette, max_items=5), start=1):
        color_group[f"recalled_{idx}"] = {"$type": "color", "$value": hx}

    doc: dict[str, Any] = {
        "$schema": "https://tr.designtokens.org/format/",
        "$description": "Project visual tokens (editable; owned by project).",
        "$extensions": {
            "theme_meta": {
                "scope": norm_scope,
                "rev": rev,
                "polarity": design_tokens.get("polarity", "dark"),
            }
        },
        "color": color_group,
    }
    if hdr:
        doc["lighting"] = {
            "exposure": {"$type": "number", "$value": hdr.get("exposure", 1.0)},
            "ambient_intensity": {"$type": "number", "$value": hdr.get("ambient", 0.25)},
            "key_fill_ratio": {"$type": "number", "$value": hdr.get("key_fill_ratio", 2.5)},
        }
    if roughness is not None:
        doc["material"] = {
            "base_roughness": {"$type": "number", "$value": round(float(roughness), 3)},
        }

    payload = json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    written = {"written": True, "status": "written", "path": str(safe_path), "rev": rev}
    safe_path.parent.mkdir(parents=True, exist_ok=True)
    if overwrite is not True:
        # Exclusive creation also preserves files created by another writer after validation.
        try:
            with safe_path.open("x", encoding="utf-8") as stream:
                stream.write(payload)
            return written
        except FileExistsError:
            pass

    # A revision identifies scope settings, but entity colors, lighting, or user edits can differ.
    existing_rev = None
    if safe_path.is_symlink():
        raise ValueError("Refusing to write design tokens through a symlink")
    if safe_path.is_file():
        try:
            # Ordinary token files are a few KiB. Avoid loading arbitrary large project files.
            with safe_path.open("rb") as stream:
                raw = stream.read(1024 * 1024 + 1)
            existing = json.loads(raw) if len(raw) <= 1024 * 1024 else None
            if existing == doc:
                return {"written": False, "status": "already_up_to_date", "path": str(safe_path), "rev": rev}
            if isinstance(existing, dict):
                extensions = existing.get("$extensions")
                meta = extensions.get("theme_meta") if isinstance(extensions, dict) else None
                if isinstance(meta, dict) and isinstance(meta.get("rev"), str):
                    existing_rev = meta["rev"]
        except (OSError, ValueError, RecursionError):
            pass
    if overwrite is not True:
        return {
            "written": False,
            "status": "existing_file_preserved",
            "path": str(safe_path),
            "existing_rev": existing_rev,
            "new_rev": rev,
            "notice": (
                "Existing tokens file was preserved without modification (project files belong to the user). "
                "Ask the user before overwriting with overwrite_tokens=true."
            ),
        }

    # Close the sibling file before replacement for Windows compatibility.
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=safe_path.parent, delete=False
        ) as stream:
            temp_path = Path(stream.name)
            stream.write(payload)
        os.replace(temp_path, safe_path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    return written


# ---------------------------------------------------------------------------
# Universal Language-Agnostic Code Color Lexer & OKLab Drift Auditor
# ---------------------------------------------------------------------------
_HEX_RE = re.compile(r"(?<![0-9a-zA-Z_])#([0-9a-f]{8}|[0-9a-f]{6}|[0-9a-f]{3,4})\b", re.IGNORECASE)
_0XHEX_RE = re.compile(r"\b0x([0-9a-fA-F]{6})\b")
_CSS_NUMBER = r"(?:\d+(?:\.\d+)?|\.\d+)"
_RGB_FN_RE = re.compile(
    rf"\brgba?\(\s*({_CSS_NUMBER}%?)\s*[, ]\s*({_CSS_NUMBER}%?)\s*[, ]\s*({_CSS_NUMBER}%?)"
    rf"(?:\s*[,/]\s*({_CSS_NUMBER}%?))?\s*\)",
    re.IGNORECASE,
)
_HSL_FN_RE = re.compile(
    rf"\bhsla?\(\s*([+-]?{_CSS_NUMBER})(?:deg)?\s*[, ]\s*({_CSS_NUMBER})%\s*[, ]\s*({_CSS_NUMBER})%"
    rf"(?:\s*[,/]\s*({_CSS_NUMBER}%?))?\s*\)",
    re.IGNORECASE,
)
_ENGINE_COLOR_RE = re.compile(
    r"\bColor\(\s*([01]?(?:\.\d+)|0|1)\s*,\s*([01]?(?:\.\d+)|0|1)\s*,\s*([01]?(?:\.\d+)|0|1)\b"
)
_ENGINE_HEX_COLOR_RE = re.compile(
    r"""\bColor(?:\.html)?\(\s*["']#?([0-9a-fA-F]{6}|[0-9a-fA-F]{8})["']"""
)
_SHADER_VEC_RE = re.compile(
    r"\b(?:vec3|vec4|float3|float4|half3|half4)\(\s*([01]?(?:\.\d+)|0|1)\s*,\s*([01]?(?:\.\d+)|0|1)\s*,\s*([01]?(?:\.\d+)|0|1)\b"
)
_SHADER_COLOR_HINT_RE = re.compile(
    r"(?:source_color|color|col\b|albedo|tint|emiss|glow|nebula|sky|fog|light|sun|ambient|bg|fg|border|accent|fill|stroke|rgb|pal|planet|cloud|flame|beam)",
    re.IGNORECASE,
)


def _parse_255_or_pct(tok: str) -> float | None:
    s = tok.strip()
    if s.endswith("%"):
        v = float(s[:-1]) / 100.0
    else:
        v = float(s) / 255.0
    return v if 0.0 <= v <= 1.0 else None


def extract_color_literals_from_text(text: str) -> list[dict[str, Any]]:
    """Extract normalized RGB color literals from arbitrary source/shader/stylesheet text."""
    found: list[dict[str, Any]] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        # Skip pure comment lines quickly if obvious, while keeping inline declarations
        stripped = line.strip()
        if not stripped or stripped.startswith(("//", "# ")):
            continue
        if stripped.startswith("/*") and stripped.find("*/") == len(stripped) - 2:
            continue
        if stripped.startswith("<!--") and stripped.find("-->") == len(stripped) - 3:
            continue

        for m in _HEX_RE.finditer(line):
            raw_h = m.group(1)
            width = 3 if len(raw_h) <= 4 else 6
            if len(raw_h) > width and int(raw_h[width:], 16) == 0:
                continue
            rgb = hex_to_rgb01(raw_h[:width])
            found.append({"line": line_no, "raw": m.group(0), "hex": rgb01_to_hex(*rgb), "rgb": rgb})

        for m in _0XHEX_RE.finditer(line):
            rgb = hex_to_rgb01(m.group(1))
            found.append({"line": line_no, "raw": m.group(0), "hex": rgb01_to_hex(*rgb), "rgb": rgb})

        for m in _RGB_FN_RE.finditer(line):
            if m[4] and float(m[4].rstrip("%")) == 0:
                continue
            r = _parse_255_or_pct(m.group(1))
            g = _parse_255_or_pct(m.group(2))
            b = _parse_255_or_pct(m.group(3))
            if r is not None and g is not None and b is not None:
                rgb = (r, g, b)
                found.append({"line": line_no, "raw": m.group(0), "hex": rgb01_to_hex(*rgb), "rgb": rgb})

        for m in _HSL_FN_RE.finditer(line):
            if m[4] and float(m[4].rstrip("%")) == 0:
                continue
            h_deg = (float(m.group(1)) % 360.0) / 360.0
            if not math.isfinite(h_deg):
                continue
            s_pct = max(0.0, min(1.0, float(m.group(2)) / 100.0))
            l_pct = max(0.0, min(1.0, float(m.group(3)) / 100.0))
            r, g, b = colorsys.hls_to_rgb(h_deg, l_pct, s_pct)
            rgb = (r, g, b)
            found.append({"line": line_no, "raw": m.group(0), "hex": rgb01_to_hex(*rgb), "rgb": rgb})

        for m in _ENGINE_COLOR_RE.finditer(line):
            vals = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
            if all(0.0 <= v <= 1.0 for v in vals):
                found.append({"line": line_no, "raw": m.group(0) + ")", "hex": rgb01_to_hex(*vals), "rgb": vals})

        for m in _ENGINE_HEX_COLOR_RE.finditer(line):
            # Avoid double-counting when the literal already contains `#` (captured by _HEX_RE)
            if "#" in m.group(0):
                continue
            raw_h = m.group(1)
            if len(raw_h) == 8 and int(raw_h[6:], 16) == 0:
                continue
            rgb = hex_to_rgb01(raw_h[:6])
            found.append({"line": line_no, "raw": m.group(0) + ")", "hex": rgb01_to_hex(*rgb), "rgb": rgb})

        if _SHADER_COLOR_HINT_RE.search(line):
            for m in _SHADER_VEC_RE.finditer(line):
                vals = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
                if all(0.0 <= v <= 1.0 for v in vals):
                    found.append({"line": line_no, "raw": m.group(0) + ")", "hex": rgb01_to_hex(*vals), "rgb": vals})

    return found


def scan_code_color_consistency(
    code_paths: list[str | Path],
    *,
    design_tokens: dict[str, Any],
    recalled_palette: list[str],
    entity_palettes: list[list[str]] | None = None,
    scope: str = "default",
    other_scopes: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Scan project source/shader files in OKLab space for token coverage, neon drift, and cross-scope bleed."""
    skipped_count = 0
    skipped_examples: list[dict[str, str]] = []
    truncated = False

    def _skip(path: Path, reason: str) -> None:
        nonlocal skipped_count, truncated
        skipped_count += 1
        truncated |= reason == "file_limit"
        if len(skipped_examples) < 12:
            skipped_examples.append({"file": path.name, "reason": reason})

    files = validate_read_code_paths(list(code_paths), on_skip=_skip)
    norm_scope = normalize_scope(scope)

    # Build named reference palette (semantic tokens first, then raw recalled hexes)
    named_targets: list[tuple[str, str, tuple[float, float, float]]] = []
    token_hex_map: dict[str, str] = {}
    for role, val in design_tokens.items():
        if role == "polarity":
            continue
        hx = sanitize_hex_color(val)
        if hx:
            named_targets.append((role, hx, hex_to_rgb01(hx)))
            token_hex_map[role] = hx

    for idx, hx in enumerate(sanitize_palette(recalled_palette, max_items=6), start=1):
        if hx not in {t[1] for t in named_targets}:
            named_targets.append((f"recalled_{idx}", hx, hex_to_rgb01(hx)))

    for sub in (entity_palettes or []):
        for hx in sanitize_palette(sub, max_items=4):
            if hx not in {t[1] for t in named_targets}:
                named_targets.append(("entity_recalled", hx, hex_to_rgb01(hx)))

    char_max_chroma = max((rgb01_to_oklch(t[2])[1] for t in named_targets), default=0.0)

    other_scope_rgbs: dict[str, list[tuple[str, tuple[float, float, float]]]] = {}
    for o_scope, o_hexes in (other_scopes or {}).items():
        if normalize_scope(o_scope) == norm_scope:
            continue
        other_scope_rgbs[normalize_scope(o_scope)] = [
            (hx, hex_to_rgb01(hx)) for hx in sanitize_palette(o_hexes, max_items=16)
        ]

    base_roots = [Path(p).expanduser().resolve() for p in code_paths]

    def _display_path(fp: Path) -> str:
        for br in base_roots:
            if br.is_dir():
                try:
                    return fp.relative_to(br).as_posix()
                except ValueError:
                    pass
        return fp.name

    aligned_count = 0
    tonal_variant_count = 0
    achromatic_utility_count = 0
    off_palette_items: list[dict[str, Any]] = []
    cross_scope_bleeds: list[dict[str, Any]] = []
    files_with_colors: list[str] = []
    matched_token_roles: set[str] = set()

    files_scanned = 0
    for fp in files:
        if not named_targets:
            break
        try:
            with fp.open("rb") as stream:
                data = stream.read(MAX_CODE_SCAN_FILE_BYTES + 1)
        except OSError:
            _skip(fp, "unreadable")
            continue
        if len(data) > MAX_CODE_SCAN_FILE_BYTES:
            _skip(fp, "too_large")
            continue
        content = data.decode("utf-8", errors="ignore")
        files_scanned += 1
        lits = extract_color_literals_from_text(source_evidence(content, fp.suffix, colors=True))
        if not lits:
            continue
        rel_name = _display_path(fp)
        files_with_colors.append(rel_name)

        for lit in lits:
            rgb = lit["rgb"]
            L, C, _ = rgb01_to_oklch(rgb)

            # Closest reference token
            best_role, best_hx, best_rgb = min(
                named_targets, key=lambda t: oklab_distance(rgb, t[2])
            )
            dist = oklab_distance(rgb, best_rgb)

            # Pure black/white modulation multipliers & shadow masks
            if C < 0.012 and (L <= 0.03 or L >= 0.985) and dist > 0.075:
                achromatic_utility_count += 1
                continue

            if dist <= 0.075:
                aligned_count += 1
                if best_role in token_hex_map:
                    matched_token_roles.add(best_role)
            elif dist <= 0.135 and C <= max(0.145, char_max_chroma + 0.03):
                tonal_variant_count += 1
            else:
                bleed_from = None
                for o_sc, o_list in other_scope_rgbs.items():
                    if any(oklab_distance(rgb, o_rgb) <= 0.065 for _, o_rgb in o_list):
                        bleed_from = o_sc
                        break
                # Recommend a contrast-appropriate semantic token (UI foreground vs surface)
                suggest_candidates = [t for t in named_targets if t[0] in token_hex_map] or named_targets
                if L >= 0.55:
                    fg_pool = [
                        t for t in suggest_candidates
                        if t[0] in ("accent_primary", "accent_secondary", "text_primary", "text_muted", "signal_ok", "signal_warn", "signal_danger")
                    ] or suggest_candidates
                    sug_role, sug_hx, _ = min(fg_pool, key=lambda t: oklab_distance(rgb, t[2]))
                else:
                    sug_role, sug_hx, _ = best_role, best_hx, best_rgb

                rec: dict[str, Any] = {
                    "file": rel_name,
                    "line": lit["line"],
                    "found": lit["raw"],
                    "found_hex": lit["hex"],
                    "oklab_gap": round(dist, 3),
                    "high_neon_chroma": bool(C > max(0.165, char_max_chroma + 0.045)),
                    "suggested_token": f"{sug_role} ({sug_hx})",
                }
                if bleed_from:
                    rec["cross_scope_bleed_from"] = bleed_from
                    cross_scope_bleeds.append(rec)
                off_palette_items.append(rec)

    chromatic_eval_total = aligned_count + tonal_variant_count + len(off_palette_items)
    alignment_ratio = (
        round((aligned_count + tonal_variant_count) / chromatic_eval_total, 3)
        if chromatic_eval_total > 0
        else None
    )

    suggestions: list[str] = []
    if skipped_count:
        suggestions.append(
            f"Skipped {skipped_count} path(s). See skipped_examples for details."
            + (" The file limit stopped traversal, so more paths may remain." if truncated else "")
        )
    if alignment_ratio is None:
        suggestions.append(
            "No reference colors available." if not named_targets else
            "No evaluable color literals found. Alignment was not assessed."
        )
    if off_palette_items:
        neon_cnt = sum(1 for x in off_palette_items if x["high_neon_chroma"])
        top_examples = ", ".join(
            f"{x['file']}:{x['line']} {x['found_hex']} -> {x['suggested_token']}"
            for x in off_palette_items[:4]
        )
        suggestions.append(
            f"Found {len(off_palette_items)} off-palette color literal(s)"
            + (f" ({neon_cnt} high-saturation neon)" if neon_cnt else "")
            + f" in scope '{norm_scope}' (e.g. {top_examples}). "
            "If the user did not request those colors, consider referencing shared design_tokens constants."
        )
    if len(files_with_colors) >= 4 and len(off_palette_items) >= 3:
        suggestions.append(
            f"Raw color literals appear across {len(files_with_colors)} files; consolidating colors into a single "
            "shared theme/constants module keeps multi-file UI/HUD and world visuals coherent."
        )
    if cross_scope_bleeds:
        bleed_scopes = sorted({x["cross_scope_bleed_from"] for x in cross_scope_bleeds})
        suggestions.append(
            f"Detected {len(cross_scope_bleeds)} color(s) matching sibling scope(s) {bleed_scopes}; "
            "verify module styling boundaries so scopes do not unintentionally bleed."
        )

    return {
        "scope": norm_scope,
        **({"ok": False, "total_literals": 0} if not named_targets else {}),
        "files_scanned": files_scanned,
        "status": "not_evaluated" if alignment_ratio is None else ("partial" if skipped_count else "complete"),
        "skipped_count": skipped_count,
        "skipped_examples": skipped_examples,
        "truncated": truncated,
        "files_with_color_literals": len(files_with_colors),
        "chromatic_literals_evaluated": chromatic_eval_total,
        "aligned_count": aligned_count,
        "tonal_variant_count": tonal_variant_count,
        "achromatic_utility_count": achromatic_utility_count,
        "off_palette_count": len(off_palette_items),
        "alignment_ratio": alignment_ratio,
        "matched_token_roles": sorted(matched_token_roles),
        "off_palette_examples": off_palette_items[:12],
        "cross_scope_bleed_count": len(cross_scope_bleeds),
        "coherent": None if alignment_ratio is None else alignment_ratio >= 0.80,
        "suggestions": suggestions,
    }
