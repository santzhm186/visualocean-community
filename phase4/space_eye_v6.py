r"""VisualOcean V2.0 — 6th Eye: `space_eye` (Image-Plane & Binocular Spatial Depth Eye).

Design Philosophy (Pure Retinal Visual Perception — ZERO 3D Engine Handle Mapping):
- Humans perceive 3D space, foreground framing, figure-ground separation, and receding
  atmospheric depth purely from 2D retinal projections (monocular depth cues) and optional
  horizontal binocular disparity (left/right eye parallax), NEVER from engine floats like
  `camera.fov` or `material.roughness`.
- Therefore `space_eye` operates strictly on rendered images (2D paintings, 2D Canvas, or
  3D WebGL screenshots) — and optionally a simulated human-IPD stereo pair `(img_left, img_right)` —
  encoding every image into a 64d unit-sphere spatial-depth vector + human-readable depth stats:
    * Near / Mid / Far depth plane shares (`near_share`, `mid_share`, `far_share`)
    * Spatial depth dynamic range (`depth_iqr = p90 - p10`)
    * Figure-ground depth separation (`fg_bg_separation`, depth-edge discontinuity energy)
    * Vertical perspective gradient (`vertical_depth_grad`) & L-R near-framing asymmetry
    * Coarse 3x3 spatial depth layout (`depth_3x3`) & nearest framing quadrant
    * Optional binocular stereo parallax span (`stereo_disparity_iqr`)

Backend:
- Primary: frozen CPU `depth-anything/Depth-Anything-V2-Small-hf` (same DINOv2 ViT-Small family
  already used by `subject`, zero fine-tuning, ~95 MB).
- Offline Fallback: deterministic multi-cue monocular image-plane estimator (vertical ground-plane
  prior + atmospheric haze/chroma attenuation + multi-scale clarity/occlusion gradient), ensuring
  the module remains importable and deterministic even before weights are cached.

Constitution compliance:
- Frozen encoder, zero fine-tuning, zero manual aesthetic dictionaries, zero Phase-1/Phase-2 edits.
- Supports zero-leakage spherical DC centering via `load_frozen_means` / `save_frozen_means`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

SPACE_DIM = 64
DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"


def _l2_normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-12 else np.zeros_like(v, dtype=np.float32)


def _sobel_mag(field: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    return gx, gy, np.hypot(gx, gy)


def _fallback_monocular_depth(im: Image.Image, size: tuple[int, int] = (160, 100)) -> np.ndarray:
    """Zero-dependency retinal monocular depth cue field in [0, 1] (1=near, 0=far).

    Combines classic human monocular depth cues strictly on the 2D image plane:
      1. Ground-plane elevation gradient (lower visual field tends closer than upper sky)
      2. Atmospheric perspective (distant planes lose local contrast & saturation toward sky haze)
      3. Local sharpness / occlusion detail energy (foreground elements carry higher local contrast)
    """
    rgb = np.asarray(im.convert("RGB").resize(size, Image.Resampling.BILINEAR), dtype=np.float64) / 255.0
    h, w, _ = rgb.shape
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    sat = (rgb.max(axis=2) - rgb.min(axis=2)) / np.maximum(rgb.max(axis=2), 1e-4)

    # Local detail energy via box-smoothed Sobel magnitude
    _, _, grad = _sobel_mag(lum)
    # 7x7 separable blur approximation via cumulative sum
    r = 4
    gp = np.pad(grad, r, mode="edge")
    cs = gp.cumsum(axis=0).cumsum(axis=1)
    win = (cs[2 * r :, 2 * r :] - cs[: -2 * r, 2 * r :] - cs[2 * r :, : -2 * r] + cs[: -2 * r, : -2 * r]) / (
        (2 * r) ** 2
    )
    detail = win / (float(np.percentile(win, 95)) + 1e-6)
    detail = np.clip(detail, 0.0, 1.0)

    # Vertical ground-plane prior (0 at top -> 1 at bottom)
    y_prior = np.linspace(0.0, 1.0, h, dtype=np.float64)[:, None] * np.ones((1, w), dtype=np.float64)

    # Atmospheric haze distance cue (similarity to top-band sky luminance/low-sat)
    sky_l = float(np.median(lum[: max(4, h // 6), :]))
    haze_dist = np.clip(np.abs(lum - sky_l) * 1.6 + sat * 0.45, 0.0, 1.0)

    raw = 0.45 * y_prior + 0.30 * detail + 0.25 * haze_dist
    lo, hi = float(np.percentile(raw, 2)), float(np.percentile(raw, 98))
    return np.clip((raw - lo) / max(hi - lo, 1e-6), 0.0, 1.0).astype(np.float32)


def compute_binocular_disparity(
    img_left: Image.Image,
    img_right: Image.Image,
    *,
    size: tuple[int, int] = (160, 100),
    max_disp: int = 12,
) -> np.ndarray:
    """Estimate normalized horizontal stereo disparity in [0, 1] (1=near / large parallax, 0=far)
    from a simulated human-eye binocular pair `(img_left, img_right)` via SAD block matching."""
    l_gray = np.asarray(img_left.convert("L").resize(size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    r_gray = np.asarray(img_right.convert("L").resize(size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    h, w = l_gray.shape
    rad = 2
    best_cost = np.full((h, w), 1e9, dtype=np.float32)
    best_d = np.zeros((h, w), dtype=np.float32)

    for d in range(max_disp + 1):
        if d == 0:
            diff = np.abs(l_gray - r_gray)
        else:
            diff = np.full((h, w), 0.5, dtype=np.float32)
            diff[:, d:] = np.abs(l_gray[:, d:] - r_gray[:, :-d])
        dp = np.pad(diff, rad, mode="edge")
        cs = dp.cumsum(axis=0).cumsum(axis=1)
        cost = (cs[2 * rad :, 2 * rad :] - cs[: -2 * rad, 2 * rad :] - cs[2 * rad :, : -2 * rad] + cs[: -2 * rad, : -2 * rad])
        better = cost < best_cost
        best_cost = np.where(better, cost, best_cost)
        best_d = np.where(better, float(d), best_d)

    return np.clip(best_d / max(1.0, float(max_disp)), 0.0, 1.0).astype(np.float32)


def extract_space_stats_and_vec(
    depth_map: np.ndarray,
    *,
    stereo_disp: np.ndarray | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """Convert normalized depth field `D(x,y) in [0,1]` (1=near, 0=far) into:
      1. Purely visual human-readable spatial statistics (`stats`)
      2. Fixed 64d spatial-depth descriptor vector (pre-centering, L2-normalized)
    """
    d = np.clip(np.asarray(depth_map, dtype=np.float64), 0.0, 1.0)
    h, w = d.shape

    # 1. Depth quantile profile & 3-tier plane shares (Near >= 0.66, Mid [0.33, 0.66), Far < 0.33)
    near_share = float(np.mean(d >= 0.66))
    mid_share = float(np.mean((d >= 0.33) & (d < 0.66)))
    far_share = float(np.mean(d < 0.33))
    p10, p25, p50, p75, p90 = [float(np.percentile(d, q)) for q in (10, 25, 50, 75, 90)]
    depth_iqr = max(0.0, p90 - p10)
    depth_std = float(np.std(d))

    # 12-bin depth histogram
    hist12, _ = np.histogram(d, bins=12, range=(0.0, 1.0), density=False)
    hist12 = hist12.astype(np.float64) / max(1.0, float(d.size))

    # 2. Depth edges & occlusion / figure-ground separation
    gx, gy, gmag = _sobel_mag(d)
    fg_bg_sep = float(np.percentile(gmag, 92))
    depth_edge_density = float(np.mean(gmag > 0.06))
    vert_grad = float(np.mean(gy))  # positive = bottom nearer than top (classic perspective)
    horiz_grad = float(np.mean(gx))

    # 3. 3x3 spatial depth grid (means + stds -> 18 dims) & 4-quadrant nearest framing
    d33_mean = np.zeros((3, 3), dtype=np.float64)
    d33_std = np.zeros((3, 3), dtype=np.float64)
    ys = np.linspace(0, h, 4, dtype=int)
    xs = np.linspace(0, w, 4, dtype=int)
    for r_i in range(3):
        for c_i in range(3):
            patch = d[ys[r_i] : ys[r_i + 1], xs[c_i] : xs[c_i + 1]]
            d33_mean[r_i, c_i] = float(np.mean(patch)) if patch.size else 0.5
            d33_std[r_i, c_i] = float(np.std(patch)) if patch.size else 0.0

    # 4-quadrant near-mass map
    my, mx = h // 2, w // 2
    quads = {
        "top-left": float(np.mean(d[:my, :mx])),
        "top-right": float(np.mean(d[:my, mx:])),
        "bottom-left": float(np.mean(d[my:, :mx])),
        "bottom-right": float(np.mean(d[my:, mx:])),
    }
    nearest_quad = max(quads, key=quads.get)
    deepest_quad = min(quads, key=quads.get)

    # Left vs right near-foreground framing asymmetry & center-vs-border depth (corridor vs framing)
    lr_asym = float(np.mean(d[:, mx:]) - np.mean(d[:, :mx]))
    center_depth = float(d33_mean[1, 1])
    border_depth = float((np.sum(d33_mean) - center_depth) / 8.0)
    framing_depth_contrast = border_depth - center_depth  # >0 = near foreground frame opening into deeper center

    # 4x4 coarse depth map (16 dims) for rich spatial topology
    d44 = np.zeros((4, 4), dtype=np.float64)
    ys4 = np.linspace(0, h, 5, dtype=int)
    xs4 = np.linspace(0, w, 5, dtype=int)
    for r_i in range(4):
        for c_i in range(4):
            patch = d[ys4[r_i] : ys4[r_i + 1], xs4[c_i] : xs4[c_i + 1]]
            d44[r_i, c_i] = float(np.mean(patch)) if patch.size else 0.5

    # Horizontal & vertical depth profiles (5 + 5 = 10 dims)
    row_prof = np.array([float(np.mean(d[ys_i:ys_j, :])) for ys_i, ys_j in zip(np.linspace(0, h, 6, dtype=int)[:-1], np.linspace(0, h, 6, dtype=int)[1:])])
    col_prof = np.array([float(np.mean(d[:, xs_i:xs_j])) for xs_i, xs_j in zip(np.linspace(0, w, 6, dtype=int)[:-1], np.linspace(0, w, 6, dtype=int)[1:])])

    stereo_iqr = 0.0
    if stereo_disp is not None:
        sd = np.clip(np.asarray(stereo_disp, dtype=np.float64), 0.0, 1.0)
        stereo_iqr = float(np.percentile(sd, 90) - np.percentile(sd, 10))

    # Assemble exact 64-dim vector:
    # 12 (hist12) + 9 (d33_mean) + 9 (d33_std) + 16 (d44) + 5 (row_prof) + 5 (col_prof) + 8 (scalars) = 64
    scalars = np.array(
        [
            near_share,
            mid_share,
            far_share,
            depth_iqr,
            fg_bg_sep,
            depth_edge_density,
            vert_grad * 4.0,
            framing_depth_contrast,
        ],
        dtype=np.float64,
    )
    vec64 = np.concatenate([hist12, d33_mean.ravel(), d33_std.ravel(), d44.ravel(), row_prof, col_prof, scalars])
    assert vec64.shape == (SPACE_DIM,), f"Expected {SPACE_DIM}d space vector, got {vec64.shape}"

    stats = {
        "near_share": round(near_share, 3),
        "mid_share": round(mid_share, 3),
        "far_share": round(far_share, 3),
        "depth_iqr": round(depth_iqr, 3),
        "depth_std": round(depth_std, 3),
        "fg_bg_separation": round(fg_bg_sep, 4),
        "depth_edge_density": round(depth_edge_density, 3),
        "vertical_depth_grad": round(vert_grad, 4),
        "lr_depth_asymmetry": round(lr_asym, 3),
        "framing_depth_contrast": round(framing_depth_contrast, 3),
        "nearest_quadrant": nearest_quad,
        "deepest_quadrant": deepest_quad,
        "depth_3x3": [[round(float(v), 2) for v in row] for row in d33_mean],
        "stereo_disparity_iqr": round(stereo_iqr, 3),
    }
    return stats, _l2_normalize(vec64)


class SpaceEye:
    """Frozen 6th Eye (`space_eye`): pure retinal monocular + optional human-binocular spatial depth sensor."""

    def __init__(
        self,
        model_id: str = DEPTH_MODEL_ID,
        device: str = "cpu",
        lazy: bool = True,
        allow_fallback: bool = True,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.allow_fallback = allow_fallback
        self._processor = None
        self._model = None
        self._backend = "unloaded"
        self.mean_vec: np.ndarray | None = None
        if not lazy:
            self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        if self._backend != "unloaded":
            return
        try:
            import os
            import torch
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation

            offline = any(
                os.environ.get(key, "").strip().lower() in {"1", "true", "yes", "on"}
                for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
            )
            revision = os.environ.get("VISUALOCEAN_HF_REVISION_DEPTH", "").strip() or None
            kwargs = {"local_files_only": offline, "trust_remote_code": False}
            if revision is not None:
                kwargs["revision"] = revision

            self._processor = AutoImageProcessor.from_pretrained(self.model_id, **kwargs)
            self._model = AutoModelForDepthEstimation.from_pretrained(self.model_id, **kwargs).to(self.device)
            self._model.eval()
            self._torch = torch
            self._backend = "depth_anything_v2"
        except Exception:
            if not self.allow_fallback:
                raise
            self._backend = "retinal_monocular_fallback"

    @property
    def backend(self) -> str:
        self._ensure_loaded()
        return self._backend

    def load_frozen_means(self, npz_path: Path | str) -> None:
        p = Path(npz_path)
        if p.exists():
            z = np.load(p)
            if "space_mean" in z:
                self.mean_vec = np.asarray(z["space_mean"], dtype=np.float32)

    def save_frozen_means(self, npz_path: Path | str, mean_vec: np.ndarray) -> None:
        self.mean_vec = np.asarray(mean_vec, dtype=np.float32)
        np.savez_compressed(npz_path, space_mean=self.mean_vec)

    def predict_depth_map(self, im: Image.Image) -> np.ndarray:
        """Predict normalized relative depth map in [0, 1] (1=near, 0=far)."""
        self._ensure_loaded()
        if self._backend == "depth_anything_v2":
            inputs = self._processor(images=im.convert("RGB"), return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with self._torch.no_grad():
                out = self._model(**inputs)
                pred = out.predicted_depth[0].detach().cpu().numpy().astype(np.float64)
            lo, hi = float(np.percentile(pred, 2)), float(np.percentile(pred, 98))
            return np.clip((pred - lo) / max(hi - lo, 1e-6), 0.0, 1.0).astype(np.float32)
        return _fallback_monocular_depth(im)

    def encode_image(
        self,
        im: Image.Image,
        *,
        apply_centering: bool = True,
        stereo_right: Image.Image | None = None,
    ) -> dict[str, Any]:
        """Encode a single 2D/3D rendered frame (or human binocular pair) into `space_vec` (64d) + `stats`."""
        d_mono = self.predict_depth_map(im)
        stereo_disp = None
        if stereo_right is not None:
            stereo_disp = compute_binocular_disparity(im, stereo_right, size=(d_mono.shape[1], d_mono.shape[0]))
            # Fuse retinal monocular depth with simulated binocular stereo parallax
            d_fused = np.clip(0.65 * d_mono + 0.35 * stereo_disp, 0.0, 1.0).astype(np.float32)
        else:
            d_fused = d_mono

        stats, raw_vec = extract_space_stats_and_vec(d_fused, stereo_disp=stereo_disp)
        vec = raw_vec
        if apply_centering and self.mean_vec is not None:
            vec = _l2_normalize(raw_vec - self.mean_vec)
        return {
            "space_vec": vec,
            "space_vec_raw": raw_vec,
            "stats": stats,
            "backend": self._backend,
        }

    def predict_depth_maps(self, images: list[Image.Image]) -> list[np.ndarray]:
        """Batch-predict normalized relative depth maps in [0, 1] (1=near, 0=far)."""
        self._ensure_loaded()
        if not images:
            return []
        if self._backend != "depth_anything_v2":
            return [_fallback_monocular_depth(im) for im in images]
        rgbs = [im.convert("RGB") for im in images]
        try:
            inputs = self._processor(images=rgbs, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with self._torch.no_grad():
                out = self._model(**inputs)
                preds = out.predicted_depth.detach().cpu().numpy().astype(np.float64)
            maps: list[np.ndarray] = []
            for pred in preds:
                lo, hi = float(np.percentile(pred, 2)), float(np.percentile(pred, 98))
                maps.append(np.clip((pred - lo) / max(hi - lo, 1e-6), 0.0, 1.0).astype(np.float32))
            return maps
        except Exception:
            return [self.predict_depth_map(im) for im in rgbs]

    def encode_images(
        self,
        images: list[Image.Image],
        *,
        apply_centering: bool = True,
    ) -> list[dict[str, Any]]:
        """Batch-encode a list of RGB images into `space_vec` (64d) + `stats`."""
        d_maps = self.predict_depth_maps(images)
        results: list[dict[str, Any]] = []
        for d_mono in d_maps:
            stats, raw_vec = extract_space_stats_and_vec(d_mono, stereo_disp=None)
            vec = raw_vec
            if apply_centering and self.mean_vec is not None:
                vec = _l2_normalize(raw_vec - self.mean_vec)
            results.append(
                {
                    "space_vec": vec,
                    "space_vec_raw": raw_vec,
                    "stats": stats,
                    "backend": self._backend,
                }
            )
        return results

    def encode_path(
        self,
        img_path: Path | str,
        *,
        apply_centering: bool = True,
        stereo_right_path: Path | str | None = None,
    ) -> dict[str, Any]:
        with Image.open(img_path) as im:
            if stereo_right_path is not None:
                with Image.open(stereo_right_path) as im_r:
                    return self.encode_image(im, apply_centering=apply_centering, stereo_right=im_r)
            return self.encode_image(im, apply_centering=apply_centering)
