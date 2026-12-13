"""VisualOcean V5.0 (Alpha 1.1) — Item 1: Four-Layer Objective Physical Outer Skin.

Strictly extends Alpha 1.0 `V4AestheticBlackBox` with ZERO edits to the 5 frozen Phase-1/2 files
and ZERO edits to `phase4/` or `v4_train/`:
  1. Reuses `SubjectEye` (DINOv2 ViT-S/14 CLS-to-patch cosine saliency, stripping 518x518 letterbox
     padding before upsampling) + `SpaceEye` (Depth-Anything-V2 relative depth map, polarity 1=near, 0=far)
     to partition any image into 4 disjoint objective layers:
       - `subject`    : high-confidence DINOv2 salient subject mask (empty on pure landscapes)
       - `foreground` : residual near plane (`~S & d >= Q67`)
       - `midground`  : residual middle plane (`~S & Q33 <= d < Q67`)
       - `background` : residual far plane (`~S & d < Q33`)
  2. Strict Hue vs Luminance decoupling:
       - `chromatic_palette`: ranks quantized RGB bins by pixel area with a bounded chroma boost.
       - `luminance`: reported independently per layer via `mean / p10 / p50 / p90 / dark_share / bright_share`.
  3. Subject figure-ground contrast & occlusion alarm (`unobstructed_rate`, suppressed on `no_subject`).
  4. Zero style adjectives, zero internal A/B helix telemetry leaked across the outer-skin boundary.
"""

from __future__ import annotations

from collections import Counter, OrderedDict, deque
import json
import math
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np
from PIL import Image, ImageOps
import torch

from .contracts import (
    DEFAULT_SQLITE_DB,
    DEFAULT_V4_STATS_CACHE,
    DEFAULT_V5_LAYERED_STATS_CACHE,
    LAYER_NAMES,
    LayerPhysicalStats,
    LayeredOuterSkinPacket,
    bootstrap_alpha10_paths,
)

from .dream_ocean import extract_v5_memory_bank

bootstrap_alpha10_paths()

from aesthetic_dna_blackbox import _proj_tangent
from track_a_vector_field import normalize
from track_b_memory_transformer import memory_bank_to_tensors
from v4_blackbox import V4AestheticBlackBox, compute_luminance_stats
from v4_ocean_engine import strip_obs_suffix
from visual_eyes_v4 import extract_physical_stats_v4

# Fast exact sRGB -> CIELAB lookup tables (matches phase2/visual_eyes.py D65 neutral gray)
_SRGB_LUT = np.arange(256, dtype=np.float64) / 255.0
_LINEAR_LUT = np.where(_SRGB_LUT <= 0.04045, _SRGB_LUT / 12.92, ((_SRGB_LUT + 0.055) / 1.055) ** 2.4)
_RGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)
_RGB_TO_REL_XYZ = _RGB_TO_XYZ / _RGB_TO_XYZ.sum(axis=1, keepdims=True)


def _rgb_u8_to_lab(rgb_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert HxWx3 uint8 sRGB array to CIELAB (L*, a*, b*)."""
    rel_xyz = _LINEAR_LUT[rgb_u8] @ _RGB_TO_REL_XYZ.T
    delta = 6.0 / 29.0
    f = np.where(rel_xyz > delta**3, np.cbrt(np.maximum(rel_xyz, 0.0)), rel_xyz / (3.0 * delta**2) + 4.0 / 29.0)
    x, y, z = f[..., 0], f[..., 1], f[..., 2]
    return 116.0 * y - 16.0, 500.0 * (x - y), 200.0 * (y - z)


def _sobel_mag(field: np.ndarray) -> np.ndarray:
    p = np.pad(field.astype(np.float64), 1, mode="edge")
    gx = (
        -p[:-2, :-2] + p[:-2, 2:]
        - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:]
        - p[2:, :-2] + p[2:, 2:]
    ) * 0.25
    gy = (
        -p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:]
        + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
    ) * 0.25
    return np.hypot(gx, gy)


def _box3x3(arr: np.ndarray) -> np.ndarray:
    p = np.pad(arr.astype(np.float64), 1, mode="edge")
    return (
        p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:]
        + p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:]
        + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
    ) / 9.0


def _morph_close_3x3(mask: np.ndarray) -> np.ndarray:
    """Pure-NumPy 3x3 binary morphological close (dilate -> erode), zero scipy dependency."""
    m = mask.astype(np.uint8)
    # Dilate
    p = np.pad(m, 1, mode="edge")
    dil = (
        p[:-2, :-2] | p[:-2, 1:-1] | p[:-2, 2:]
        | p[1:-1, :-2] | p[1:-1, 1:-1] | p[1:-1, 2:]
        | p[2:, :-2] | p[2:, 1:-1] | p[2:, 2:]
    )
    # Erode
    q = np.pad(dil, 1, mode="edge")
    ero = (
        q[:-2, :-2] & q[:-2, 1:-1] & q[:-2, 2:]
        & q[1:-1, :-2] & q[1:-1, 1:-1] & q[1:-1, 2:]
        & q[2:, :-2] & q[2:, 1:-1] & q[2:, 2:]
    )
    return ero.astype(bool)


def _largest_valid_component(mask: np.ndarray, min_pixels: int) -> np.ndarray:
    """Pure-Python/NumPy 4-connected BFS returning the largest component >= min_pixels."""
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=bool)
    best_coords: list[tuple[int, int]] = []
    ys, xs = np.nonzero(mask)
    if ys.size < min_pixels:
        return np.zeros((h, w), dtype=bool)

    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if visited[sy, sx]:
            continue
        q: deque[tuple[int, int]] = deque([(sy, sx)])
        visited[sy, sx] = True
        comp: list[tuple[int, int]] = []
        while q:
            cy, cx = q.popleft()
            comp.append((cy, cx))
            if cy > 0 and mask[cy - 1, cx] and not visited[cy - 1, cx]:
                visited[cy - 1, cx] = True
                q.append((cy - 1, cx))
            if cy + 1 < h and mask[cy + 1, cx] and not visited[cy + 1, cx]:
                visited[cy + 1, cx] = True
                q.append((cy + 1, cx))
            if cx > 0 and mask[cy, cx - 1] and not visited[cy, cx - 1]:
                visited[cy, cx - 1] = True
                q.append((cy, cx - 1))
            if cx + 1 < w and mask[cy, cx + 1] and not visited[cy, cx + 1]:
                visited[cy, cx + 1] = True
                q.append((cy, cx + 1))
        if len(comp) >= min_pixels and len(comp) > len(best_coords):
            best_coords = comp

    out = np.zeros((h, w), dtype=bool)
    if best_coords:
        by, bx = zip(*best_coords)
        out[np.asarray(by), np.asarray(bx)] = True
    return out


def _unpad_saliency_grid(grid: np.ndarray, orig_w: int, orig_h: int, target_size: int = 518) -> np.ndarray:
    """Strip exact ImageOps.pad(..., (518, 518)) letterbox bands from a square DINOv2 patch grid."""
    side = grid.shape[0]
    if orig_w <= 0 or orig_h <= 0:
        return grid
    scale = min(target_size / float(orig_w), target_size / float(orig_h))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    pad_x = (target_size - new_w) * 0.5
    pad_y = (target_size - new_h) * 0.5

    x0 = max(0, int(math.floor(pad_x / target_size * side)))
    x1 = min(side, int(math.ceil((pad_x + new_w) / target_size * side)))
    y0 = max(0, int(math.floor(pad_y / target_size * side)))
    y1 = min(side, int(math.ceil((pad_y + new_h) / target_size * side)))
    if x1 <= x0 or y1 <= y0:
        return grid
    return grid[y0:y1, x0:x1]


def _fallback_saliency(im: Image.Image, size: tuple[int, int] = (160, 100)) -> np.ndarray:
    """Deterministic pure-NumPy center-weighted structural + chroma saliency fallback."""
    w, h = size
    rgb_u8 = np.asarray(im.convert("RGB").resize((w, h), Image.Resampling.BILINEAR), dtype=np.uint8)
    l_star, a_star, b_star = _rgb_u8_to_lab(rgb_u8)
    chroma = np.hypot(a_star, b_star)
    grad = _sobel_mag(l_star / 100.0)
    # Local distinctiveness against border/global median
    l_med = float(np.median(l_star))
    a_med = float(np.median(a_star))
    b_med = float(np.median(b_star))
    lab_dist = np.sqrt((l_star - l_med) ** 2 + (a_star - a_med) ** 2 + (b_star - b_med) ** 2)
    lab_norm = lab_dist / (float(np.percentile(lab_dist, 95)) + 1e-6)
    grad_norm = grad / (float(np.percentile(grad, 95)) + 1e-6)
    chroma_dev = np.maximum(0.0, chroma - float(np.median(chroma)))
    chroma_norm = chroma_dev / (float(np.percentile(chroma_dev, 95)) + 1e-6) if float(chroma_dev.max()) > 1.0 else np.zeros_like(chroma)

    # Mild Gaussian center prior (dampens border shadow edges) + interior-dominant weighting
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, h), np.linspace(-1.0, 1.0, w), indexing="ij")
    center_w = np.exp(-0.5 * ((xx / 0.65) ** 2 + (yy / 0.65) ** 2))
    raw = (0.50 * lab_norm + 0.35 * chroma_norm + 0.15 * grad_norm) * (0.20 + 0.80 * center_w)
    raw = _box3x3(_box3x3(raw))
    hi = float(np.percentile(raw, 99))
    lo = float(np.percentile(raw, 5))
    if float(lab_dist.max()) < 2.0 or (hi - lo) < 0.08:
        return np.zeros((h, w), dtype=np.float32)
    return np.clip((raw - lo) / max(hi - lo, 1e-6), 0.0, 1.0).astype(np.float32)


def extract_subject_saliency_dinov2(
    im: Image.Image,
    subject_eye: Any | None = None,
    size: tuple[int, int] = (160, 100),
) -> dict[str, Any]:
    """Extract DINOv2 CLS-to-patch cosine subject mask with letterbox unpadding & landscape guard.

    Returns dict with keys:
      `has_subject`, `confidence`, `area_share`, `mask`, `saliency_map`, `bbox_norm`.
    """
    w, h = size
    im_rgb = ImageOps.exif_transpose(im).convert("RGB")
    orig_w, orig_h = im_rgb.size
    sal_map: np.ndarray | None = None

    if subject_eye is not None:
        inner = getattr(subject_eye, "_inner", subject_eye)
        load_fn = getattr(inner, "_load", None)
        if callable(load_fn):
            eye = load_fn()
            torch = eye.torch
            padded = ImageOps.pad(im_rgb, (518, 518), color=(124, 116, 104))
            pixels = torch.from_numpy(np.array(padded)).permute(2, 0, 1).contiguous().float().div_(255.0)
            mean = pixels.new_tensor([0.485, 0.456, 0.406])[:, None, None]
            std = pixels.new_tensor([0.229, 0.224, 0.225])[:, None, None]
            with torch.inference_mode():
                tokens = eye.model.forward_features(((pixels - mean) / std)[None].to(eye.device))
                cls_tok = tokens[0, 0].float()
                patch_toks = tokens[0, 1:].float()
                side = int(math.isqrt(patch_toks.shape[0]))
                if side * side == patch_toks.shape[0] and side >= 3:
                    cls_n = cls_tok / (cls_tok.norm() + 1e-8)
                    patch_n = patch_toks / (patch_toks.norm(dim=-1, keepdim=True) + 1e-8)
                    # Positive cosine alignment between global CLS and local patches
                    raw_cos = torch.clamp(patch_n @ cls_n, min=0.0).cpu().numpy().reshape(side, side)
                    unpadded = _unpad_saliency_grid(raw_cos, orig_w, orig_h, target_size=518)
                    lo, hi = float(unpadded.min()), float(unpadded.max())
                    if hi - lo > 1e-4:
                        norm_g = np.clip((unpadded - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
                    else:
                        norm_g = np.zeros_like(unpadded, dtype=np.float32)
                    pil_sal = Image.fromarray(np.clip(norm_g * 255.0, 0, 255).astype(np.uint8), mode="L")
                    sal_map = np.asarray(pil_sal.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0

    if sal_map is None:
        sal_map = _fallback_saliency(im_rgb, size=size)

    max_sal = float(sal_map.max()) if sal_map.size else 0.0
    if max_sal < 0.65:
        return {
            "has_subject": False,
            "confidence": round(max_sal, 4),
            "area_share": 0.0,
            "mask": np.zeros((h, w), dtype=bool),
            "saliency_map": sal_map,
            "bbox_norm": None,
        }

    thresh = max(0.65, float(np.percentile(sal_map, 85)))
    s0 = sal_map >= thresh
    s_closed = _morph_close_3x3(s0)
    min_px = max(4, int(round(0.0025 * h * w)))
    comp = _largest_valid_component(s_closed, min_pixels=min_px)
    area_share = float(comp.mean())

    # Landscape / diffuse-scene guard: reject tiny noise (<0.25%) or full-frame diffuse (>60%)
    if area_share < 0.0025 or area_share > 0.60:
        return {
            "has_subject": False,
            "confidence": round(max_sal, 4),
            "area_share": 0.0,
            "mask": np.zeros((h, w), dtype=bool),
            "saliency_map": sal_map,
            "bbox_norm": None,
        }

    ys, xs = np.nonzero(comp)
    bbox = (
        round(float(xs.min()) / w, 4),
        round(float(ys.min()) / h, 4),
        round(float(xs.max() + 1) / w, 4),
        round(float(ys.max() + 1) / h, 4),
    )
    conf = float(sal_map[comp].mean())
    return {
        "has_subject": True,
        "confidence": round(conf, 4),
        "area_share": round(area_share, 4),
        "mask": comp,
        "saliency_map": sal_map,
        "bbox_norm": bbox,
    }


def _compute_layer_stats(
    rgb_u8: np.ndarray,
    y_luma: np.ndarray,
    a_star: np.ndarray,
    b_star: np.ndarray,
    chroma: np.ndarray,
    grad_mag: np.ndarray,
    highpass: np.ndarray,
    mask: np.ndarray,
) -> dict[str, Any]:
    """Compute strictly decoupled chromatic hue palette + luminance + texture stats inside `mask`."""
    n_px = int(mask.sum())
    share = float(mask.mean())
    if n_px < 4:
        return LayerPhysicalStats(pixel_share=round(share, 4)).to_dict()

    y_m = y_luma[mask]
    a_m = a_star[mask]
    b_m = b_star[mask]
    c_m = chroma[mask]
    rgb_m = rgb_u8[mask]

    mean_l = float(y_m.mean())
    p10, p50, p90 = [float(v) for v in np.percentile(y_m, [10, 50, 90])]
    dark_s = float((y_m <= 18.0).mean())
    bright_s = float((y_m >= 55.0).mean())
    wc = float(np.mean((b_m + 0.5 * a_m) / 45.0))
    mean_c = float(c_m.mean())
    edge_s = float(grad_mag[mask].mean())
    grain = float(np.std(highpass[mask]))

    chrom_sel = (c_m >= 7.0) & (y_m >= 10.0) & (y_m <= 94.0)
    if np.count_nonzero(chrom_sel) < 4:
        chrom_sel = (c_m >= 5.0) & (y_m >= 10.0) & (y_m <= 94.0)
    palette: list[str] = []
    if np.count_nonzero(chrom_sel) >= 4:
        sel_rgb = rgb_m[chrom_sel]
        weights = 0.45 + 0.55 * np.minimum(c_m[chrom_sel] / 24.0, 1.0)
        q = np.clip((sel_rgb // 24) * 24 + 12, 0, 255)
        packed = (q[:, 0].astype(np.int32) << 16) | (q[:, 1].astype(np.int32) << 8) | q[:, 2].astype(np.int32)
        uniq, inv = np.unique(packed, return_inverse=True)
        w_bins = np.bincount(inv, weights=weights)
        order = np.argsort(-w_bins)[:4]
        for idx in order:
            code = int(uniq[idx])
            r, g, b = (code >> 16) & 255, (code >> 8) & 255, code & 255
            palette.append(f"#{r:02x}{g:02x}{b:02x}")

    return LayerPhysicalStats(
        pixel_share=round(share, 4),
        chromatic_palette=palette,
        warm_cool_index=round(wc, 3),
        mean_chroma=round(mean_c, 2),
        mean_luminance=round(mean_l, 1),
        p10_luminance=round(p10, 1),
        p50_luminance=round(p50, 1),
        p90_luminance=round(p90, 1),
        dark_share=round(dark_s, 3),
        bright_share=round(bright_s, 3),
        edge_sharpness=round(edge_s, 4),
        fine_grain_rms=round(grain, 4),
    ).to_dict()


def compute_layered_physical_stats(
    im: Image.Image,
    depth_map: np.ndarray,
    subject_info: dict[str, Any],
    *,
    size: tuple[int, int] = (160, 100),
) -> dict[str, Any]:
    """Partition an image into 4 disjoint physical layers (Subject / FG / Mid / BG).

    Verified `SpaceEye` depth polarity: `1.0 = near, 0.0 = far`.
    """
    w, h = size
    rgb_u8 = np.asarray(ImageOps.exif_transpose(im).convert("RGB").resize((w, h), Image.Resampling.BILINEAR), dtype=np.uint8)
    rgb_f = rgb_u8.astype(np.float64) / 255.0
    y_luma = (0.2126 * rgb_f[..., 0] + 0.7152 * rgb_f[..., 1] + 0.0722 * rgb_f[..., 2]) * 100.0
    _, a_star, b_star = _rgb_u8_to_lab(rgb_u8)
    chroma = np.hypot(a_star, b_star)
    y_unit = y_luma / 100.0
    grad_mag = _sobel_mag(y_unit)
    highpass = y_unit - _box3x3(y_unit)

    # Align depth_map to (h, w)
    d = np.clip(np.asarray(depth_map, dtype=np.float32), 0.0, 1.0)
    if d.shape != (h, w):
        d_pil = Image.fromarray(np.clip(d * 255.0, 0, 255).astype(np.uint8), mode="L")
        d = np.asarray(d_pil.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0

    # Align subject mask to (h, w)
    has_sub = bool(subject_info.get("has_subject", False))
    s_mask = np.asarray(subject_info.get("mask"), dtype=bool)
    if s_mask.shape != (h, w):
        s_pil = Image.fromarray((s_mask.astype(np.uint8) * 255), mode="L")
        s_mask = np.asarray(s_pil.resize((w, h), Image.Resampling.NEAREST)) > 127
    if not has_sub or int(s_mask.sum()) < 4:
        has_sub = False
        s_mask = np.zeros((h, w), dtype=bool)

    residual = ~s_mask
    if int(residual.sum()) >= 16:
        q33, q67 = [float(v) for v in np.percentile(d[residual], [33.33, 66.67])]
    else:
        q33, q67 = 0.333, 0.667

    # Verified polarity: 1.0 = near, 0.0 = far
    fg_mask = residual & (d >= q67)
    mid_mask = residual & (d >= q33) & (d < q67)
    bg_mask = residual & (d < q33)

    layer_masks = {
        "subject": s_mask,
        "foreground": fg_mask,
        "midground": mid_mask,
        "background": bg_mask,
    }
    layers_out = {
        name: _compute_layer_stats(rgb_u8, y_luma, a_star, b_star, chroma, grad_mag, highpass, m)
        for name, m in layer_masks.items()
    }

    # Figure-ground luminance contrast & foreground occlusion probe
    fg_bg_contrast = 0.0
    unobstructed = 1.0
    occ_alert = False
    bbox_norm = subject_info.get("bbox_norm") if has_sub else None

    if has_sub and bbox_norm is not None:
        sub_l = float(y_luma[s_mask].mean())
        non_sub_l = float(y_luma[residual].mean()) if int(residual.sum()) > 0 else sub_l
        fg_bg_contrast = abs(sub_l - non_sub_l)

        x0, y0, x1, y1 = bbox_norm
        # Inspect inner 70% core of subject bounding box for nearer foreground intrusion
        mx = (x1 - x0) * 0.15
        my = (y1 - y0) * 0.15
        ix0 = max(0, min(w - 1, int(round((x0 + mx) * w))))
        ix1 = max(ix0 + 1, min(w, int(round((x1 - mx) * w))))
        iy0 = max(0, min(h - 1, int(round((y0 + my) * h))))
        iy1 = max(iy0 + 1, min(h, int(round((y1 - my) * h))))

        d_sub_med, d_sub_p75 = map(float, np.percentile(d[s_mask], [50, 75]))
        sub_bbox_area = max(1e-6, (x1 - x0) * (y1 - y0))
        fill_ratio = float(s_mask.mean()) / sub_bbox_area
        if fill_ratio < 0.55:
            d_sub_thr = max(d_sub_med + 0.16, d_sub_p75 + 0.12)
        else:
            d_sub_thr = max(d_sub_med + 0.14, d_sub_p75 + 0.08)
        core_d = d[iy0:iy1, ix0:ix1]
        core_s = s_mask[iy0:iy1, ix0:ix1]
        occluded_px = (~core_s) & (core_d >= q67) & (core_d > d_sub_thr)
        unobstructed = float(1.0 - occluded_px.mean())
        occ_alert = bool(unobstructed < 0.78)

    return LayeredOuterSkinPacket(
        has_subject=has_sub,
        subject_confidence=round(float(subject_info.get("confidence", 0.0)), 4),
        subject_area_share=round(float(s_mask.mean()), 4),
        subject_bbox_norm=tuple(bbox_norm) if bbox_norm is not None else None,
        figure_ground_luma_contrast=round(fg_bg_contrast, 2),
        unobstructed_rate=round(unobstructed, 4),
        occlusion_alert=occ_alert,
        layers=layers_out,
    ).to_dict()


def extract_live_canvas_v5_phys(
    im: Image.Image,
    *,
    space_eye: Any,
    entropy_eye: Any,
    subject_eye: Any | None = None,
) -> dict[str, Any]:
    """Compute complete live-canvas V4 + V5 4-layer objective physical measurement for `reflect()`."""
    phys = extract_physical_stats_v4(im)
    phys["luminance"] = compute_luminance_stats(im)
    d_map = space_eye.predict_depth_map(im)
    sp_out = space_eye.encode_image(im, apply_centering=True)
    phys["space"] = sp_out["stats"]
    _, ent_st = entropy_eye.encode_image_with_stats(im, apply_centering=True)
    phys["entropy"] = ent_st
    sub_info = extract_subject_saliency_dinov2(im, subject_eye=subject_eye)
    phys["layered"] = compute_layered_physical_stats(im, d_map, sub_info)
    return phys


class V5LazyLayeredStatsMap:
    """Atomic LRU lazy stats cache adding V5 4-layer stats on top of V4 physical stats."""

    def __init__(
        self,
        *,
        db_path: Path | str = DEFAULT_SQLITE_DB,
        v4_cache_json: Path | str = DEFAULT_V4_STATS_CACHE,
        v5_cache_json: Path | str = DEFAULT_V5_LAYERED_STATS_CACHE,
        space_eye: Any | None = None,
        entropy_eye: Any | None = None,
        subject_eye: Any | None = None,
        max_lru_entries: int = 2048,
        allow_sqlite_warm: bool = True,
    ) -> None:
        self.db_path = Path(db_path)
        self.v4_cache_json = Path(v4_cache_json)
        self.v5_cache_json = Path(v5_cache_json)
        self.space_eye = space_eye
        self.entropy_eye = entropy_eye
        self.subject_eye = subject_eye
        self.max_lru_entries = int(max_lru_entries)
        self.allow_sqlite_warm = bool(allow_sqlite_warm)

        self._path_lookup: dict[str, str] = {}
        if self.allow_sqlite_warm and self.db_path.exists():
            try:
                con = sqlite3.connect(self.db_path, timeout=30)
                for aid, lpath in con.execute("SELECT asset_id, local_path FROM assets WHERE local_path IS NOT NULL"):
                    if lpath:
                        self._path_lookup[str(aid)] = str(lpath)
                con.close()
            except Exception:
                pass

        self._stats: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._ent_stats: dict[str, dict[str, Any]] = {}
        self._layered: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._stale_palettes: set[str] = set()
        self._dirty_v5 = False

        if self.v4_cache_json.exists():
            try:
                blob = json.loads(self.v4_cache_json.read_text(encoding="utf-8"))
                for k, v in (blob.get("stats") or {}).items():
                    self._stats[k] = v
                self._ent_stats = dict(blob.get("ent_stats") or {})
            except Exception:
                pass

        if self.v5_cache_json.exists():
            try:
                v5b = json.loads(self.v5_cache_json.read_text(encoding="utf-8"))
                cached = v5b.get("layered") or {}
                self._stale_palettes.update(v5b.get("legacy_palette_aids", cached))
                for k, v in cached.items():
                    self._layered[k] = v
                    if k in self._stats:
                        self._stats[k]["layered"] = v
            except Exception:
                pass

    def _touch_lru(self, d: OrderedDict, key: str, val: dict[str, Any]) -> None:
        d[key] = val
        d.move_to_end(key)
        while len(d) > self.max_lru_entries:
            d.popitem(last=False)

    def ensure(self, raw_aid: str, *, require_layered: bool = True) -> bool:
        aid = strip_obs_suffix(raw_aid)
        if aid in self._stats and aid in self._ent_stats:
            if aid in self._layered and "layered" not in self._stats[aid]:
                self._stats[aid]["layered"] = self._layered[aid]
            if (not require_layered) or ("layered" in self._stats[aid] and aid not in self._stale_palettes):
                return True

        if not self.allow_sqlite_warm or self.space_eye is None:
            return aid in self._stats and aid in self._ent_stats

        lpath = self._path_lookup.get(aid)
        if not lpath:
            return aid in self._stats and aid in self._ent_stats
        p = Path(lpath)
        if not p.exists():
            return aid in self._stats and aid in self._ent_stats

        try:
            with Image.open(p) as im_raw:
                im = im_raw.convert("RGB")
                if aid not in self._stats or aid not in self._ent_stats:
                    phys = extract_physical_stats_v4(im)
                    phys["luminance"] = compute_luminance_stats(im)
                    sp_out = self.space_eye.encode_image(im, apply_centering=True)
                    phys["space"] = sp_out["stats"]
                    if self.entropy_eye is not None:
                        _, ent_st = self.entropy_eye.encode_image_with_stats(im, apply_centering=True)
                        self._ent_stats[aid] = ent_st
                    self._touch_lru(self._stats, aid, phys)
                elif "luminance" not in self._stats[aid]:
                    self._stats[aid]["luminance"] = compute_luminance_stats(im)

                if require_layered and ("layered" not in self._stats[aid] or aid in self._stale_palettes):
                    d_map = self.space_eye.predict_depth_map(im)
                    sub_info = extract_subject_saliency_dinov2(im, subject_eye=self.subject_eye)
                    lay = compute_layered_physical_stats(im, d_map, sub_info)
                    self._touch_lru(self._layered, aid, lay)
                    self._stats[aid]["layered"] = lay
                    self._stale_palettes.discard(aid)
                    self._dirty_v5 = True
            return True
        except Exception:
            return aid in self._stats and aid in self._ent_stats

    def save_cache(self) -> None:
        if not self._dirty_v5:
            return
        import os

        self.v5_cache_json.parent.mkdir(parents=True, exist_ok=True)
        merged: dict[str, Any] = {}
        stale: set[str] = set()
        if self.v5_cache_json.exists():
            try:
                disk = json.loads(self.v5_cache_json.read_text(encoding="utf-8"))
                merged.update(disk.get("layered") or {})
                stale.update(disk.get("legacy_palette_aids", merged))
            except Exception:
                pass
        refreshed = {aid: packet for aid, packet in self._layered.items() if aid not in self._stale_palettes}
        merged.update(refreshed)
        stale.difference_update(refreshed)
        tmp = self.v5_cache_json.with_name(f"{self.v5_cache_json.stem}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"layered": merged, "legacy_palette_aids": sorted(stale)}, ensure_ascii=False), encoding="utf-8")
        try:
            tmp.replace(self.v5_cache_json)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except Exception:
                    pass
        self._dirty_v5 = False

    def stats_proxy(self) -> "_V5StatsProxy":
        return _V5StatsProxy(self, is_entropy=False)

    def entropy_proxy(self) -> "_V5StatsProxy":
        return _V5StatsProxy(self, is_entropy=True)


class _V5StatsProxy:
    def __init__(self, parent: V5LazyLayeredStatsMap, *, is_entropy: bool = False) -> None:
        self._p = parent
        self._ent = is_entropy

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        return self._p.ensure(key, require_layered=False)

    def ensure_layered(self, key: str) -> bool:
        return self._p.ensure(key, require_layered=True)

    def __getitem__(self, key: str) -> dict[str, Any]:
        aid = strip_obs_suffix(key)
        self._p.ensure(key, require_layered=False)
        return self._p._ent_stats[aid] if self._ent else self._p._stats[aid]

    def get(self, key: str, default: Any = None) -> Any:
        if key in self:
            return self[key]
        return default


def _aggregate_layered_targets(
    layered_pairs: list[tuple[dict[str, Any], float]],
) -> dict[str, Any]:
    """Weighted-average 4-layer physical targets across retrieved memory exemplars."""
    if not layered_pairs:
        return {}
    tot_w = sum(w for _, w in layered_pairs) or 1.0
    norm_pairs = [(d, w / tot_w) for d, w in layered_pairs]

    sub_pairs = [(d, w) for d, w in norm_pairs if d.get("has_subject")]
    has_sub_prob = sum(w for _, w in sub_pairs)
    fg_bg_contrast = (
        sum(w * float(d.get("figure_ground_luma_contrast", 0.0)) for d, w in sub_pairs) / max(has_sub_prob, 1e-6)
        if sub_pairs
        else 0.0
    )
    sub_area = (
        sum(w * float(d.get("subject_area_share", 0.0)) for d, w in sub_pairs) / max(has_sub_prob, 1e-6)
        if sub_pairs
        else 0.0
    )

    agg_layers: dict[str, dict[str, Any]] = {}
    for lname in LAYER_NAMES:
        active_p = [(d["layers"][lname], w) for d, w in norm_pairs if lname in d.get("layers", {}) and d["layers"][lname].get("pixel_share", 0.0) > 0.002]
        if not active_p:
            agg_layers[lname] = LayerPhysicalStats().to_dict()
            continue
        lw = sum(w for _, w in active_p) or 1.0
        ap = [(ld, w / lw) for ld, w in active_p]

        pal_counter: Counter = Counter()
        for ld, w in ap:
            for rank, hx in enumerate(ld.get("chromatic_palette") or []):
                pal_counter[hx] += w * (4 - rank)
        pal = [hx for hx, _ in pal_counter.most_common(4)]

        agg_layers[lname] = LayerPhysicalStats(
            pixel_share=round(sum(w * float(ld["pixel_share"]) for ld, w in ap), 3),
            chromatic_palette=pal,
            warm_cool_index=round(sum(w * float(ld["warm_cool_index"]) for ld, w in ap), 2),
            mean_chroma=round(sum(w * float(ld["mean_chroma"]) for ld, w in ap), 1),
            mean_luminance=round(sum(w * float(ld["mean_luminance"]) for ld, w in ap), 1),
            p10_luminance=round(sum(w * float(ld["p10_luminance"]) for ld, w in ap), 1),
            p50_luminance=round(sum(w * float(ld["p50_luminance"]) for ld, w in ap), 1),
            p90_luminance=round(sum(w * float(ld["p90_luminance"]) for ld, w in ap), 1),
            dark_share=round(sum(w * float(ld["dark_share"]) for ld, w in ap), 3),
            bright_share=round(sum(w * float(ld["bright_share"]) for ld, w in ap), 3),
            edge_sharpness=round(sum(w * float(ld["edge_sharpness"]) for ld, w in ap), 3),
            fine_grain_rms=round(sum(w * float(ld["fine_grain_rms"]) for ld, w in ap), 4),
        ).to_dict()

    return {
        "has_subject_prob": round(has_sub_prob, 3),
        "figure_ground_luma_contrast": round(fg_bg_contrast, 1),
        "subject_area_share": round(sub_area, 3),
        "layers": agg_layers,
    }


class V5AestheticBlackBox(V4AestheticBlackBox):
    """VisualOcean V5.0 drop-in black box with 4-layer objective outer-skin decoding."""

    @property
    def _visual_act_eyes(self) -> tuple[str, ...]:
        return tuple(e for e in self._act_eyes if e != "semantic_eye") or self._act_eyes

    def _refresh_sealed_memory(self) -> None:
        self._banks.clear()
        self._decoder_banks.clear()
        for eye in self._eye_names:
            oc = self._ocean.eyes[eye]
            p = oc.params
            dream_lineages = getattr(oc, "_dream_lineages", set())
            lids, centers, acts, obs_lists = [], [], [], []
            seen: set[int] = set()
            for L in (0, 1, 2):
                gate = p.activity_thresholds[L] + (p.deep_l0_activity_boost if L == 0 else 0.0)
                kappa = p.deep_kappa if L == 0 else p.fatigue_kappa[L]
                for lid, isl in oc.layers[L].items():
                    if lid in seen or not isl.points:
                        continue
                    act = max(0.0, float(isl.heat) - kappa * float(isl.fatigue))
                    warm_dream = lid in dream_lineages and float(isl.heat) >= 0.45
                    enough_mass = isl.contact_count >= p.mass_thresholds[L] or (L == 0 and float(isl.heat) >= 1.0)
                    if not warm_dream and (act < gate or not enough_mass):
                        continue
                    seen.add(lid)
                    lids.append(int(lid))
                    centers.append(np.asarray(isl.center, dtype=np.float64))
                    acts.append(act)
                    obs_lists.append(list(isl.obs_ids))

            C = np.ascontiguousarray(np.stack(centers), dtype=np.float64) if centers else np.empty((0, oc.d), dtype=np.float64)
            v2s: dict[int, list[tuple[int, float]]] = {}
            s2v: dict[int, list[tuple[int, float]]] = {}
            for (vid, sid), w in self._ocean.cross_edges.get(eye, {}).items():
                if w > 1e-5:
                    v2s.setdefault(int(vid), []).append((int(sid), float(w)))
                    s2v.setdefault(int(sid), []).append((int(vid), float(w)))

            self._banks[eye] = {
                "lids": np.asarray(lids, dtype=np.int64),
                "lid_to_idx": {int(v): i for i, v in enumerate(lids)},
                "centers": C,
                "acts": np.asarray(acts, dtype=np.float64),
                "obs_lists": obs_lists,
                "raw_floor": float(oc.raw_floor),
                "v2s": v2s,
                "s2v": s2v,
            }

            # Decoder bank (L0-L3 centers strictly for translating final outer-skin vector into physical stats)
            d_centers, d_obs = [], []
            d_seen: set[int] = set()
            for L in (0, 1, 2, 3):
                for lid, isl in oc.layers[L].items():
                    if lid in d_seen or not isl.points:
                        continue
                    d_seen.add(lid)
                    d_centers.append(np.asarray(isl.center, dtype=np.float64))
                    d_obs.append([strip_obs_suffix(a) for a in isl.obs_ids[-8:] if not a.startswith("dream::")])
            Cd = np.ascontiguousarray(np.stack(d_centers), dtype=np.float64) if d_centers else np.empty((0, oc.d), dtype=np.float64)
            self._decoder_banks[eye] = (Cd, d_obs)

        num_ch = int(getattr(getattr(self._model, "frame_proj", None), "in_features", 6))
        mem_bank = extract_v5_memory_bank(
            self._ocean, frame_lookup=self._frame_lookup, include_l3_ballast=True, num_frame_channels=num_ch
        )
        self._mem_tensors = memory_bank_to_tensors(mem_bank, self._device)

    @torch.inference_mode()
    def _seed_from_task(self, task_vec: np.ndarray) -> dict[str, np.ndarray]:
        """Symmetrically ignite t=0 state directly from the task command (ZERO A/B choice or ordering).

        Both Strand A (cross-bridge memory resonance) and Strand B (cross-eye neural prior)
        are struck simultaneously by `task_vec`; whichever strand resonates stronger physically
        dominates the initial vector sum.
        """
        t_u = normalize(np.asarray(task_vec, dtype=np.float64))
        x_init: dict[str, np.ndarray] = {"semantic_eye": t_u}

        # Subject seed via Strand A semantic bridge (or unit fallback if unbridged)
        sem_ctx = self._semantic_context({"semantic_eye": t_u})
        b_sub = self._banks["subject"]
        if sem_ctx and b_sub["centers"].shape[0] > 0:
            w_s = np.zeros(b_sub["centers"].shape[0], dtype=np.float64)
            l2i = b_sub["lid_to_idx"]
            for sid, sw in sem_ctx.items():
                for vid, bw in b_sub["s2v"].get(sid, ()):
                    j = l2i.get(vid)
                    if j is not None:
                        w_s[j] += sw * bw
            if float(w_s.sum()) > 1e-12:
                x_init["subject"] = normalize(w_s @ b_sub["centers"])
            else:
                x_init["subject"] = normalize(b_sub["acts"] @ b_sub["centers"])
        else:
            x_init["subject"] = normalize(np.ones(self._ocean.eyes["subject"].d, dtype=np.float64))

        # Strand B simultaneous raw resonance (condition on the semantic command and its subject seed)
        vecs_t = {
            e: torch.tensor(
                x_init[e] if e in x_init else np.zeros(self._ocean.eyes[e].d, dtype=np.float64),
                dtype=torch.float32,
                device=self._device,
            ).unsqueeze(0)
            for e in self._eye_names
        }
        visual_eyes = self._visual_act_eyes
        masks_t = {e: torch.tensor([e in visual_eyes], dtype=torch.bool, device=self._device) for e in self._act_eyes}
        preds_b0 = self._model(vecs_t, masks_t, self._mem_tensors, return_attn=False)["preds"]

        # Exact symmetric vector addition of Strand A's bridge resonance & Strand B's neural resonance
        for e in visual_eyes:
            b = self._banks[e]
            C = b["centers"]
            # Strand A impulse: dimensionless strength in [0, 1] * unit direction
            imp_a = np.zeros(self._ocean.eyes[e].d, dtype=np.float64)
            if sem_ctx and C.shape[0] > 0:
                w_e = np.zeros(C.shape[0], dtype=np.float64)
                l2i = b["lid_to_idx"]
                for sid, sw in sem_ctx.items():
                    for vid, bw in b["s2v"].get(sid, ()):
                        j = l2i.get(vid)
                        if j is not None:
                            w_e[j] += sw * bw * max(float(b["acts"][j]), 1e-4)
                w_sum = float(w_e.sum())
                if w_sum > 1e-12:
                    p_a = w_e / w_sum
                    h_a = float(-np.sum(p_a * np.log(p_a + 1e-12)))
                    sharp_a = max(0.05, 1.0 - h_a / max(math.log(len(p_a)), 1e-6))
                    imp_a = sharp_a * normalize(p_a @ C)

            # Strand B impulse: dimensionless sharpness (1 - H/logK) in [0, 1] * dominant mode direction
            p_b = preds_b0[e]
            pi = torch.softmax(p_b["pi_logits"][0], dim=-1).cpu().numpy().astype(np.float64)
            mus = p_b["mu"][0].cpu().numpy().astype(np.float64)
            h_b = float(-np.sum(pi * np.log(pi + 1e-12)))
            sharp_b = max(0.05, 1.0 - h_b / math.log(len(pi)))
            k_dom = int(np.argmax(pi))
            imp_b = sharp_b * normalize(mus[k_dom])

            x_init[e] = normalize(imp_a + imp_b)

        return x_init

    def _run_sealed_helix(
        self, x0: dict[str, np.ndarray], *, task_anchor: np.ndarray | None = None
    ) -> dict[str, np.ndarray]:
        """Integrate both spherical fields together with a semantic restoring force at both RK2 stages."""
        x_a = {e: normalize(np.asarray(v, dtype=np.float64)) for e, v in x0.items()}
        x_b = dict(x_a)
        sem = "semantic_eye"
        if task_anchor is None and sem in self._act_eyes:
            task_anchor = x_a.get(sem)
        if task_anchor is not None:
            task_anchor = normalize(np.asarray(task_anchor, dtype=np.float64))

        def step_at(a, b, dt):
            fa = self._strand_a_force(a, self._semantic_context(a))
            fb = self._strand_b_force(b)
            next_a, next_b = dict(x_a), dict(x_b)
            for e in self._act_eyes:
                va = fa[e] + self._coupling_c * _proj_tangent(a[e], b[e])
                vb = fb[e] + self._coupling_c * _proj_tangent(b[e], a[e])
                if e == sem and task_anchor is not None:
                    va += 2.4 * _proj_tangent(a[e], task_anchor)
                    vb += 2.4 * _proj_tangent(b[e], task_anchor)
                next_a[e] = normalize(x_a[e] + dt * va)
                next_b[e] = normalize(x_b[e] + dt * vb)
            return next_a, next_b

        for _ in range(self._helix_steps):
            mid_a, mid_b = step_at(x_a, x_b, 0.5 * self._dt)
            x_a, x_b = step_at(mid_a, mid_b, self._dt)
        return {e: normalize(x_a[e] + x_b[e]) for e in self._eye_names}

    def _top_aids_for_eye(self, x_star: dict[str, np.ndarray], ch: str, top_k: int = 4) -> list[tuple[str, float]]:
        C_e, obs_e = self._decoder_banks[ch]
        if C_e.shape[0] == 0:
            return []
        sims = C_e @ x_star[ch]
        top_j = np.argsort(-sims)[:top_k]
        w = np.exp((sims[top_j] - float(sims[top_j].max())) / 0.08)
        w /= float(w.sum()) + 1e-12
        pairs: list[tuple[str, float]] = []
        for u, j in enumerate(top_j):
            aids = [a for a in obs_e[int(j)] if a in self._stats_map]
            if not aids:
                continue
            we = float(w[u]) / len(aids)
            for a in aids:
                pairs.append((a, we))
        tot = sum(wt for _, wt in pairs) or 1.0
        return [(a, wt / tot) for a, wt in pairs]

    def _compute_layered_target(self, x_star: dict[str, np.ndarray]) -> tuple[dict[str, Any], list[str]]:
        weighted: dict[str, float] = {}
        color_pairs = []
        for ch, ch_w in (("color", 0.80), ("space", 0.20)):
            if ch not in self._decoder_banks or ch not in x_star:
                continue
            pairs = self._top_aids_for_eye(x_star, ch, top_k=4)
            if ch == "color":
                color_pairs = pairs
            for aid, wt in pairs:
                weighted[aid] = weighted.get(aid, 0.0) + ch_w * wt
        ranked = sorted(weighted.items(), key=lambda kv: -kv[1])
        top_ref_aids = [a for a, _ in ranked[:8]]

        layered_pairs: list[tuple[dict[str, Any], float]] = []
        for aid, wt in ranked[:12]:
            if hasattr(self._stats_map, "ensure_layered"):
                self._stats_map.ensure_layered(aid)
            st = self._stats_map[aid] if aid in self._stats_map else None
            if st and isinstance(st.get("layered"), dict):
                layered_pairs.append((st["layered"], wt))
        target = _aggregate_layered_targets(layered_pairs)
        active = [ld for ld in target.get("layers", {}).values() if ld["pixel_share"] > 0]
        color_sum = color_weight = 0.0
        for aid, wt in color_pairs:
            luminance = self._stats_map[aid].get("luminance") or {}
            if "p50_luminance" in luminance:
                color_sum += wt * luminance["p50_luminance"]
                color_weight += wt
        if active and color_weight > 0:
            total_share = sum(ld["pixel_share"] for ld in active)
            layer_p50 = sum(ld["pixel_share"] * ld["p50_luminance"] for ld in active) / total_share
            diff = color_sum / color_weight - layer_p50
            if abs(diff) > 10.0:
                for ld in active:
                    for key in ("mean_luminance", "p10_luminance", "p50_luminance", "p90_luminance"):
                        ld[key] = round(max(5.0, min(95.0, ld[key] + 0.65 * diff)), 1)
        return target, top_ref_aids

    def _format_layered_block(
        self,
        layered_target: dict[str, Any],
        current_layered: dict[str, Any] | None = None,
    ) -> list[str]:
        if not layered_target:
            return []
        layers = layered_target.get("layers") or {}
        lines: list[str] = []

        def _fmt_layer(label: str, key: str, extra: str = "") -> str:
            ld = layers.get(key) or {}
            pal = ld.get("chromatic_palette") or []
            pal_str = str(pal) if pal else "achromatic"
            return (
                f"- {label}: share={ld.get('pixel_share', 0.0):.0%} | hue_palette={pal_str} | "
                f"luma(p10/p50/p90)={ld.get('p10_luminance', 0):.0f}/{ld.get('p50_luminance', 0):.0f}/{ld.get('p90_luminance', 0):.0f} | "
                f"warm_cool={ld.get('warm_cool_index', 0.0):+.2f} | chroma={ld.get('mean_chroma', 0.0):.1f} | "
                f"edge={ld.get('edge_sharpness', 0.0):.3f} | grain={ld.get('fine_grain_rms', 0.0):.4f}{extra}"
            )

        sub_extra = (
            f" | fg_bg_luma_contrast={layered_target.get('figure_ground_luma_contrast', 0.0):.1f}"
            f" | unobstructed_target>=85%"
        )
        lines.append(_fmt_layer("Subject layer", "subject", sub_extra))
        lines.append(_fmt_layer("Foreground (near) layer", "foreground", " | keep_subject_center_clear=true"))
        lines.append(_fmt_layer("Midground & context layer", "midground"))
        lines.append(_fmt_layer("Background (far) layer", "background"))

        if current_layered:
            cl = current_layered.get("layers") or {}
            c_sub = cl.get("subject") or {}
            c_fg = cl.get("foreground") or {}
            c_mid = cl.get("midground") or {}
            c_bg = cl.get("background") or {}
            lines.append(
                f"- Current canvas layered measurement: "
                f"subject(has={current_layered.get('has_subject')}, share={c_sub.get('pixel_share', 0):.0%}, "
                f"luma_p50={c_sub.get('p50_luminance', 0):.0f}, contrast={current_layered.get('figure_ground_luma_contrast', 0):.1f}, "
                f"unobstructed={current_layered.get('unobstructed_rate', 1.0):.0%}) | "
                f"fg(share={c_fg.get('pixel_share', 0):.0%}, luma_p50={c_fg.get('p50_luminance', 0):.0f}) | "
                f"mid(luma_p50={c_mid.get('p50_luminance', 0):.0f}, chroma={c_mid.get('mean_chroma', 0):.1f}) | "
                f"bg(luma_p50={c_bg.get('p50_luminance', 0):.0f}, chroma={c_bg.get('mean_chroma', 0):.1f})"
            )
            if current_layered.get("occlusion_alert"):
                lines.append(
                    f"- Occlusion alert: FOREGROUND_INTRUSION_OVER_SUBJECT "
                    f"(unobstructed_rate={current_layered.get('unobstructed_rate', 0.0):.0%} < 78%)"
                )
        return lines

    def _decode_outer_skin(self, x_star: dict[str, np.ndarray], current_phys: dict | None = None) -> str:
        layered_target, _ = self._compute_layered_target(x_star)
        return self._outer_skin_with_target(x_star, current_phys, layered_target)

    def _outer_skin_with_target(
        self, x_star: dict[str, np.ndarray], current_phys: dict | None, layered_target: dict[str, Any]
    ) -> str:
        base = super()._decode_outer_skin(x_star, current_phys=current_phys)
        cur_layered = current_phys.get("layered") if isinstance(current_phys, dict) else None
        extra_lines = self._format_layered_block(layered_target, cur_layered)
        if not extra_lines:
            return base
        return base + "\n" + "\n".join(extra_lines)

    def conceive_structured(self, task_vec: np.ndarray) -> dict[str, Any]:
        """Structured Macro Pass outer-skin blueprint (strictly zero internal helix telemetry)."""
        public, _ = self._conceive_structured_internal(task_vec)
        return public

    def _conceive_structured_internal(self, task_vec: np.ndarray) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        x0 = self._seed_from_task(task_vec)
        x_star = self._run_sealed_helix(x0, task_anchor=normalize(np.asarray(task_vec, dtype=np.float64)))
        layered_target, top_ref_aids = self._compute_layered_target(x_star)
        cues = self._outer_skin_with_target(x_star, None, layered_target)
        return {
            "outer_skin_cues": cues,
            "layered_target": layered_target,
            "top_ref_aids": top_ref_aids,
        }, x_star

    def reflect_layered(
        self,
        canvas_vecs_7: dict[str, np.ndarray],
        current_phys: dict[str, Any],
        task_vec: np.ndarray,
        *,
        write_back: bool = True,
    ) -> dict[str, Any]:
        """Post-render layered black-box reflection returning structured outer-skin deltas."""
        t_u = normalize(np.asarray(task_vec, dtype=np.float64))
        x_in = {e: normalize(np.asarray(canvas_vecs_7[e], dtype=np.float64)) for e in self._eye_names}
        x_in["semantic_eye"] = normalize(x_in["semantic_eye"] + t_u)
        task_anchor = normalize(0.65 * t_u + 0.35 * x_in["semantic_eye"])
        x_star = self._run_sealed_helix(x_in, task_anchor=task_anchor)

        eye_gaps = {
            e: round(math.acos(float(np.clip(np.dot(x_in[e], x_star[e]), -1.0, 1.0))), 4)
            for e in self._act_eyes
        }
        mean_gap = sum(eye_gaps[e] for e in self._visual_act_eyes) / len(self._visual_act_eyes)
        cur_layered = current_phys.get("layered") if isinstance(current_phys, dict) else None
        occ_alert = bool(cur_layered and cur_layered.get("occlusion_alert", False))
        # Do not declare settled if foreground actively occludes subject core
        settled = (mean_gap < 0.52) and (not occ_alert)

        if write_back:
            self._ocean.advance()
            for e in self._eye_names:
                self._ocean.eyes[e].observe(x_in[e], step=self._ocean.step)
            self._refresh_sealed_memory()

        layered_target, _ = self._compute_layered_target(x_star)
        layered_delta: dict[str, Any] = {}
        if layered_target and cur_layered:
            t_layers = layered_target.get("layers") or {}
            c_layers = cur_layered.get("layers") or {}
            for lname in LAYER_NAMES:
                tl = t_layers.get(lname) or {}
                cl = c_layers.get(lname) or {}
                layered_delta[lname] = {
                    "luma_p50_delta": round(float(cl.get("p50_luminance", 0.0)) - float(tl.get("p50_luminance", 0.0)), 1),
                    "chroma_delta": round(float(cl.get("mean_chroma", 0.0)) - float(tl.get("mean_chroma", 0.0)), 1),
                    "share_delta": round(float(cl.get("pixel_share", 0.0)) - float(tl.get("pixel_share", 0.0)), 3),
                }

        return {
            "settled": settled,
            "mean_gap_rad": round(mean_gap, 4),
            "eye_gaps": eye_gaps,
            "semantic_gap_rad": eye_gaps.get("semantic_eye"),
            "outer_skin_cues": self._outer_skin_with_target(x_star, current_phys, layered_target),
            "occlusion_alert": occ_alert,
            "layered_target": layered_target,
            "layered_delta": layered_delta,
        }
