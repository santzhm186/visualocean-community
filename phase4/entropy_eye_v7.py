r"""VisualOcean V3.2 — 7th Eye: Multi-Scale Visual Information Entropy Eye (`EntropyEye`, 96d).

Purpose:
- Measures *true structured visual information richness* across spatial scales and image regions
  so the organism endogenously senses whether a canvas meets its expected content richness vs
  being over-sparse/hollow (e.g. smooth empty gradients + 3 boxes) OR unstructured static noise.
- Strictly color-hue blind and global-brightness invariant (orthogonal to `color`, `comp`, `material`, `space`).
- Smooth-gradient immune: evaluates Difference-of-Gaussians (DoG) local-structure entropy &
  mid-scale (`128/64/32`) lossless complexity (`zlib`), so a smooth color ramp cannot fake high entropy!

Architecture (96d unit hypersphere, zero-leakage p2_* centered):
  1. Multi-Scale Local-Structure (DoG) Shannon Entropy Pyramid (16d):
     4 scales (256, 128, 64, 32) x [DoG global H, local tile mean H, p90 peak H, tile std contrast]
  2. Multi-Scale Contour & Orientation Entropy (16d):
     4 scales (256, 128, 64, 32) x [grad-mag H, 8-bin angle H, contour density, multi-scale persistence]
  3. Mid-Scale Lossless Complexity & Radial FFT Richness Spectrum (16d):
     4 scales DoG-quantized zlib compressibility + 12 radial bandpass spectral log-energy bins
  4. Soft 4x4 Spatial Information Richness Map (32d):
     16 tiles x [regional DoG structural H, regional contour richness] (gently smoothed)
  5. Global Richness Profile RBFs (16d):
     Smooth Gaussian RBFs over richness_index, midscale_detail, spatial_entropy_contrast, rich_area_share
"""

from __future__ import annotations

import math
from pathlib import Path
import zlib

import numpy as np
from PIL import Image

PHASE4_DIR = Path(__file__).resolve().parent
FROZEN_ENTROPY_V7_MEANS_NPZ = PHASE4_DIR / "corpora" / "frozen_entropy_v7_means_p2.npz"
ENTROPY_V7_DIM = 96


def _to_unit(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    return arr / n if n > 1e-12 else arr


def _shannon_hist_entropy(arr_01: np.ndarray, bins: int = 32) -> float:
    q = np.clip((arr_01 * (bins - 1e-6)).astype(np.int32), 0, bins - 1)
    counts = np.bincount(q.ravel(), minlength=bins).astype(np.float64)
    tot = float(counts.sum())
    if tot <= 0.0:
        return 0.0
    p = counts[counts > 0] / tot
    return float(-np.sum(p * np.log2(p)) / math.log2(bins))


def _block_entropies(arr_01: np.ndarray, grid: int = 8, bins: int = 16) -> np.ndarray:
    H, W = arr_01.shape
    bh, bw = H // grid, W // grid
    cropped = arr_01[: grid * bh, : grid * bw]
    tiles = cropped.reshape(grid, bh, grid, bw).transpose(0, 2, 1, 3).reshape(grid * grid, bh * bw)
    q = np.clip((tiles * (bins - 1e-6)).astype(np.int32), 0, bins - 1)
    n_pix = float(bh * bw)
    out = np.empty(grid * grid, dtype=np.float64)
    inv_log = 1.0 / math.log2(bins)
    for i in range(grid * grid):
        c = np.bincount(q[i], minlength=bins).astype(np.float64)
        p = c[c > 0] / n_pix
        out[i] = float(-np.sum(p * np.log2(p)) * inv_log)
    return out


def _box_blur_3x3(arr: np.ndarray, passes: int = 2) -> np.ndarray:
    out = arr
    for _ in range(passes):
        p = np.pad(out, 1, mode="edge")
        out = (
            p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:]
            + 2.0 * p[1:-1, :-2] + 4.0 * p[1:-1, 1:-1] + 2.0 * p[1:-1, 2:]
            + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
        ) / 16.0
    return out


def _dog_unit(lvl: np.ndarray) -> np.ndarray:
    """Smooth-gradient-immune local structural residual mapped smoothly to [0, 1]."""
    smooth = _box_blur_3x3(lvl, passes=3)
    res = lvl - smooth
    # Map signed local structure residual [-0.30, +0.30] -> [0, 1] (centered at 0.5)
    return np.clip(0.5 + res / 0.60, 0.0, 1.0)


def _sobel_xy(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = np.pad(gray, 1, mode="edge")
    gx = (
        -p[:-2, :-2] + p[:-2, 2:]
        - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:]
        - p[2:, :-2] + p[2:, 2:]
    ) * 0.25
    gy = (
        -p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:]
        + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
    ) * 0.25
    return gx, gy


def _downsample_2x(arr: np.ndarray) -> np.ndarray:
    H, W = arr.shape
    return 0.25 * (arr[0:H:2, 0:W:2] + arr[0:H:2, 1:W:2] + arr[1:H:2, 0:W:2] + arr[1:H:2, 1:W:2])


def _rbf_encode(val: float, centers: tuple[float, ...], sigma: float) -> list[float]:
    inv_2s2 = 0.5 / max(sigma * sigma, 1e-8)
    return [math.exp(-((val - c) ** 2) * inv_2s2) for c in centers]


def extract_entropy_features_and_stats(im: Image.Image) -> tuple[np.ndarray, dict]:
    """Compute raw 96d micro-grain-blind, multi-scale structural information richness vector + stats.

    Operates on an anti-aliased object-scale pyramid (`128 -> 64 -> 32 -> 16`, explicitly blind to
    fine pixel grain so it remains orthogonal to `material` and immune to film-grain noise!).
    """
    rgb = np.asarray(im.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float64) / 255.0
    gray_raw = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    # Gentle pre-blur strips fine pixel/paper micro-grain so EntropyEye measures OBJECT/SCENE richness!
    gray_sm = _box_blur_3x3(gray_raw, passes=1)
    std_g = float(np.std(gray_sm))
    if std_g > 1e-4:
        p02, p98 = float(np.quantile(gray_sm, 0.02)), float(np.quantile(gray_sm, 0.98))
        span = max(p98 - p02, 0.12)
        gray = np.clip((gray_sm - p02) / span, 0.0, 1.0)
    else:
        gray = gray_sm.copy()

    # 4-level anti-aliased object-scale pyramid: 128, 64, 32, 16
    pyr = [gray]
    for _ in range(3):
        pyr.append(_downsample_2x(pyr[-1]))

    # Smooth-gradient-immune DoG residual pyramid
    dogs = [_dog_unit(lvl) for lvl in pyr]

    # --- Block 1 (16d): Multi-Scale DoG Structural Shannon Entropy Pyramid ---
    b1: list[float] = []
    dog_H: list[float] = []
    block_grids = (8, 4, 4, 2)
    tile_h_mid = None
    for s_idx, (dg, gr) in enumerate(zip(dogs, block_grids)):
        h_glob = _shannon_hist_entropy(dg, bins=24)
        dog_H.append(h_glob)
        bh = _block_entropies(dg, grid=gr, bins=16)
        if s_idx == 0:
            tile_h_mid = bh
        b1.extend([
            h_glob,
            float(np.mean(bh)),
            float(np.quantile(bh, 0.90)),
            float(np.std(bh)) * 2.5,
        ])

    # --- Block 2 (16d): Multi-Scale Object-Contour & Orientation Entropy ---
    b2: list[float] = []
    edge_densities: list[float] = []
    orient_entropies: list[float] = []
    mag_64 = None
    for s_idx, lvl in enumerate(pyr):
        gx, gy = _sobel_xy(lvl)
        mag = np.hypot(gx, gy)
        if s_idx == 1:
            mag_64 = mag
        mag_norm = np.clip(mag / 0.35, 0.0, 1.0)
        h_mag = _shannon_hist_entropy(mag_norm, bins=20)

        active = mag > 0.032
        edge_frac = float(np.mean(active))
        edge_densities.append(edge_frac)
        if np.any(active):
            ang = (np.arctan2(gy[active], gx[active]) + math.pi) / (2.0 * math.pi)
            q_ang = np.clip((ang * 8.0).astype(np.int32), 0, 7)
            w_ang = mag[active]
            hist_a = np.bincount(q_ang, weights=w_ang, minlength=8).astype(np.float64)
            pa = hist_a[hist_a > 0] / (float(hist_a.sum()) + 1e-12)
            h_ang = float(-np.sum(pa * np.log2(pa)) / math.log2(8))
        else:
            h_ang = 0.0
        orient_entropies.append(h_ang)

        base_e = max(edge_densities[0], 0.025)
        persist = min(2.0, edge_frac / base_e) * 0.5
        b2.extend([h_mag, h_ang, min(1.0, edge_frac * 2.8), persist])

    # --- Block 3 (16d): Multi-Scale Structural Lossless Complexity (DoG zlib) + Low/Mid-Freq FFT ---
    b3: list[float] = []
    zlib_ratios: list[float] = []
    for dg in dogs:
        q5 = np.clip(dg * 31.0, 0, 31).astype(np.uint8)
        raw_bytes = q5.tobytes()
        comp_len = len(zlib.compress(raw_bytes, level=3))
        ratio = min(1.2, comp_len / max(1.0, float(len(raw_bytes))))
        zlib_ratios.append(ratio)
        b3.append(ratio)

    # Low-to-mid object spatial frequencies on 64x64 (strictly below fine texture!)
    g64 = pyr[1] - float(np.mean(pyr[1]))
    fft_pow = np.abs(np.fft.fftshift(np.fft.fft2(g64))) ** 2
    yy, xx = np.ogrid[-32:32, -32:32]
    rr = np.hypot(yy, xx)
    band_edges = np.geomspace(1.0, 28.0, 13)
    band_e = []
    for bi in range(12):
        mask = (rr >= band_edges[bi]) & (rr < band_edges[bi + 1])
        band_e.append(float(np.mean(fft_pow[mask])) if np.any(mask) else 0.0)
    log_be = np.log1p(np.asarray(band_e, dtype=np.float64))
    log_be = log_be / (float(np.linalg.norm(log_be)) + 1e-8)
    b3.extend([float(v) for v in log_be])

    # --- Block 4 (32d): Soft 4x4 Spatial Information Richness Map (evaluated on 64x64 object scale) ---
    assert mag_64 is not None
    tile_h_4x4 = _block_entropies(dogs[1], grid=4, bins=16)  # (16,)
    mag_tiles = mag_64.reshape(4, 16, 4, 16).transpose(0, 2, 1, 3).reshape(16, 256)
    tile_e_4x4 = np.clip(np.mean(mag_tiles > 0.032, axis=1) * 3.0, 0.0, 1.0)

    def _smooth_4x4(v16: np.ndarray) -> np.ndarray:
        g4 = v16.reshape(4, 4)
        gp = np.pad(g4, 1, mode="edge")
        nb = 0.25 * (gp[:-2, 1:-1] + gp[2:, 1:-1] + gp[1:-1, :-2] + gp[1:-1, 2:])
        return (0.70 * g4 + 0.30 * nb).ravel()

    sm_h4 = _smooth_4x4(tile_h_4x4)
    sm_e4 = _smooth_4x4(tile_e_4x4)
    b4 = [float(v) for v in sm_h4] + [float(v) for v in sm_e4]

    # --- Block 5 (16d): Global Richness Profile RBFs ---
    assert tile_h_mid is not None
    spatial_contrast = float(np.quantile(tile_h_mid, 0.90) - np.quantile(tile_h_mid, 0.10))
    struct_vs_noise = min(1.30, (0.5 * dog_H[1] + 0.5 * dog_H[2]) / max(dog_H[0], 0.08))
    midscale_zlib = 0.45 * zlib_ratios[0] + 0.35 * zlib_ratios[1] + 0.20 * zlib_ratios[2]
    midscale_dog = 0.40 * dog_H[0] + 0.35 * dog_H[1] + 0.25 * dog_H[2]
    midscale_edges = 0.50 * edge_densities[0] + 0.50 * edge_densities[1]
    noise_guard = min(1.0, max(0.25, struct_vs_noise / 0.85)) * min(1.0, max(0.30, spatial_contrast / 0.14))
    richness_index = float(np.clip(
        noise_guard * (
            0.35 * min(1.0, midscale_dog * 1.40)
            + 0.30 * min(1.0, midscale_zlib * 1.80)
            + 0.20 * min(1.0, midscale_edges * 3.0)
            + 0.15 * float(np.mean(orient_entropies[:3]))
        ),
        0.0,
        1.0,
    ))
    rich_area_share = float(np.mean((tile_h_4x4 > 0.30) | (tile_e_4x4 > 0.22)))

    b5: list[float] = []
    b5.extend(_rbf_encode(richness_index, (0.18, 0.40, 0.62, 0.84), sigma=0.18))
    b5.extend(_rbf_encode(min(1.0, midscale_dog * 1.4), (0.20, 0.45, 0.70, 0.95), sigma=0.18))
    b5.extend(_rbf_encode(spatial_contrast, (0.06, 0.20, 0.38, 0.56), sigma=0.15))
    b5.extend(_rbf_encode(rich_area_share, (0.15, 0.42, 0.70, 0.95), sigma=0.20))

    raw_vec = np.asarray(b1 + b2 + b3 + b4 + b5, dtype=np.float64)
    assert raw_vec.shape == (ENTROPY_V7_DIM,), f"Expected {ENTROPY_V7_DIM}d, got {raw_vec.shape}"

    stats = {
        "richness_index": round(richness_index, 4),
        "multiscale_dog_H": [round(float(h), 4) for h in dog_H],
        "midscale_zlib": round(float(midscale_zlib), 4),
        "structure_vs_noise": round(float(struct_vs_noise), 4),
        "orient_entropy": round(float(np.mean(orient_entropies[1:3])), 4),
        "spatial_entropy_contrast": round(spatial_contrast, 4),
        "rich_area_share": round(rich_area_share, 4),
        "midscale_edge_density": round(float(midscale_edges), 4),
    }
    return _to_unit(raw_vec), stats


class EntropyEye:
    """7th Eye: Multi-Scale Visual Information Entropy & Richness Eye (96d, zero-leakage centered)."""

    def __init__(
        self,
        *,
        means_npz: Path = FROZEN_ENTROPY_V7_MEANS_NPZ,
        apply_frozen_centering: bool = True,
    ) -> None:
        self.dim = ENTROPY_V7_DIM
        self.mean_vec: np.ndarray | None = None
        if apply_frozen_centering and Path(means_npz).exists():
            self.load_frozen_means(means_npz)

    def load_frozen_means(self, npz_path: str | Path) -> None:
        z = np.load(npz_path)
        self.mean_vec = z["mu_entropy"].astype(np.float64)

    def encode_image_with_stats(self, im: Image.Image, *, apply_centering: bool = True) -> tuple[np.ndarray, dict]:
        v, stats = extract_entropy_features_and_stats(im)
        if apply_centering and self.mean_vec is not None:
            v = _to_unit(v - self.mean_vec)
        return v, stats

    def encode_image(self, im: Image.Image, *, apply_centering: bool = True) -> np.ndarray:
        v, _ = self.encode_image_with_stats(im, apply_centering=apply_centering)
        return v

    def encode_path_with_stats(self, path: str | Path, *, apply_centering: bool = True) -> tuple[np.ndarray, dict]:
        with Image.open(path) as im:
            return self.encode_image_with_stats(im, apply_centering=apply_centering)
