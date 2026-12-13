r"""Phase-4 Four Independent Frozen Visual Eyes & High-Bandwidth Physical Statistics.

Visual Eyes (all unit-normalized float64 spheres, strictly zero training):
  1. `subject`  (1920d): Phase-2 frozen StructureEye (DINOv2 ViT-S/14 CLS + 4 interior patches)
                         honestly named `subject` for object/theme morphology.
  2. `comp`     (96d)  : Pure-geometry, color-blind, texture-blind Composition/Layout Eye.
                         Sensitive to spatial placement, symmetry, horizon, and cropping;
                         invariant to color edits and fine pixel grain.
  3. `color`    (128d) : Phase-2 frozen ColorLightEye (CIELAB distributions + spatial thirds).
  4. `material` (128d) : Pure spatially-invariant & mirror-invariant Surface/Material Microstructure Eye.
                         Zero (x,y) spatial layout grids (moved cleanly to `comp`).
                         Encodes 1/f^2 whitened radial spectrum, mirror-folded orientation anisotropy,
                         multi-scale Gabor response, multi-scale DoG roughness/kurtosis/skew,
                         micro-gradient & structure-tensor coherence, and glint/crevice reflectance physics.
"""

from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageFilter

sys.dont_write_bytecode = True
PHASE4_DIR = Path(__file__).resolve().parent
ROOT_DIR = PHASE4_DIR.parent
PHASE2_DIR = ROOT_DIR / "phase2"
if str(PHASE2_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE2_DIR))

from visual_eyes import (
    ColorLightEye,
    StructureEye,
    VisualEye,
    _EPS,
    _SIZE,
    _lab,
    _luma,
    _rgb256,
    _sobel,
    _thirds,
    _unit,
)

EYE_NAMES_V4 = ("subject", "comp", "color", "material")


@lru_cache(maxsize=32)
def _gauss_fft_kernel(h: int, w: int, sigma: float) -> np.ndarray:
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    return np.exp(-2.0 * (math.pi ** 2) * (sigma ** 2) * (fx * fx + fy * fy))


def _gaussian_blur_2d(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Fast exact reflect-padded 2D FFT Gaussian blur on float64 arrays."""
    if sigma <= 0.05:
        return arr.astype(np.float64, copy=True)
    pad = min(48, max(4, int(math.ceil(3.0 * sigma))))
    padded = np.pad(arr, ((pad, pad), (pad, pad)), mode="reflect")
    ph, pw = padded.shape
    kern = _gauss_fft_kernel(ph, pw, round(float(sigma), 4))
    out = np.fft.irfft2(np.fft.rfft2(padded) * kern, s=(ph, pw))
    return out[pad : ph - pad, pad : pw - pad]


def _downsample_grid(arr: np.ndarray, gh: int, gw: int) -> np.ndarray:
    h, w = arr.shape
    return arr.reshape(gh, h // gh, gw, w // gw).mean(axis=(1, 3))


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    aa = a.ravel() - a.mean()
    bb = b.ravel() - b.mean()
    denom = float(np.linalg.norm(aa) * np.linalg.norm(bb))
    if denom < 1e-10:
        return 0.0
    return float(np.clip(np.dot(aa, bb) / denom, -1.0, 1.0))


def _comp_fields(img: Image.Image) -> dict[str, np.ndarray | float | bool]:
    """Color-blind, exposure-normalized structural saliency & Notan fields at 256x256."""
    pixels = np.asarray(_rgb256(img))
    luma = _luma(pixels).astype(np.float64)
    std = float(luma.std())
    if std < 1e-4:
        zeros = np.zeros_like(luma)
        return {
            "luma": luma, "z": zeros, "g_fine": zeros, "g_mid": zeros, "g_coarse": zeros,
            "gx_mid": zeros, "gy_mid": zeros, "sal": np.ones_like(luma), "notan": zeros, "flat": True,
        }
    z = (luma - float(luma.mean())) / std
    g_fine = _gaussian_blur_2d(z, 1.5)
    g_mid = _gaussian_blur_2d(z, 4.0)
    g_coarse = _gaussian_blur_2d(z, 12.0)
    gx_mid, gy_mid = _sobel(g_mid)
    grad_mid = np.hypot(gx_mid, gy_mid)
    dog_macro = np.abs(g_fine - g_coarse)
    sal = 0.65 * (grad_mid / (float(grad_mid.mean()) + _EPS)) + 0.35 * (dog_macro / (float(dog_macro.mean()) + _EPS))
    return {
        "luma": luma, "z": z, "g_fine": g_fine, "g_mid": g_mid, "g_coarse": g_coarse,
        "gx_mid": gx_mid, "gy_mid": gy_mid, "sal": sal, "notan": g_coarse, "flat": False,
    }


class SubjectEye(VisualEye):
    """Phase-2 frozen DINOv2 ViT-S/14 honestly named `subject` (object/theme morphology)."""

    name = "subject"
    dim = 1920

    def __init__(self, device: str = "cpu", lazy: bool = True, *, force_device: bool = False):
        self._inner = StructureEye(device=device, lazy=lazy, force_device=force_device)

    def encode_image(self, img: Image.Image) -> np.ndarray:
        return self._inner.encode_image(img)


class CompLayoutEye(VisualEye):
    """Color-blind, texture-blind 96d geometric Composition & Layout Eye."""

    name = "comp"
    dim = 96

    def encode_image(self, img: Image.Image) -> np.ndarray:
        f = _comp_fields(img)
        if f["flat"]:
            vec = np.zeros(self.dim, dtype=np.float64)
            vec[32:41] = 1.0
            return _unit(vec, self.dim)

        sal = f["sal"]
        notan = f["notan"]
        gx, gy = f["gx_mid"], f["gy_mid"]
        g_fine, g_mid, g_coarse = f["g_fine"], f["g_mid"], f["g_coarse"]

        # Block A (16d): 4x4 structural saliency log-ratio
        s4 = _downsample_grid(sal, 4, 4)
        blk_a = np.log((s4 + 0.08) / (float(s4.mean()) + 0.08)).ravel()
        blk_a = (blk_a - blk_a.mean()) * 1.15

        # Block B (16d): 4x4 coarse Notan light-dark blocking
        n4 = _downsample_grid(notan, 4, 4)
        blk_b = np.tanh(n4.ravel() * 0.85) * 1.0

        # Block C (9d): 3x3 negative-space / calm-zone occupancy
        calm_mask = (sal < 0.45).astype(np.float64)
        calm_3x3 = np.array([
            [float(cell.mean()) for cell in np.array_split(row, 3, axis=1)]
            for row in np.array_split(calm_mask, 3, axis=0)
        ])
        blk_c = (calm_3x3.ravel() - 0.35) * 1.6

        # Block D (12d): Center of mass, spread, tilt, center-vs-ring, thirds, balances
        mass = np.maximum(sal - 0.35, 0.0) ** 1.25
        m_sum = float(mass.sum())
        coords = np.linspace(-1.0, 1.0, _SIZE, dtype=np.float64)
        yy, xx = np.meshgrid(coords, coords, indexing="ij")
        if m_sum > 1e-6:
            p = mass / m_sum
            cx = float((p * xx).sum())
            cy = float((p * yy).sum())
            sx = math.sqrt(max(float((p * (xx - cx) ** 2).sum()), 1e-6))
            sy = math.sqrt(max(float((p * (yy - cy) ** 2).sum()), 1e-6))
            cov_xy = float((p * (xx - cx) * (yy - cy)).sum()) / max(sx * sy, 1e-4)
        else:
            cx, cy, sx, sy, cov_xy = 0.0, 0.0, 0.55, 0.55, 0.0
            p = np.full((_SIZE, _SIZE), 1.0 / (_SIZE * _SIZE), dtype=np.float64)

        rr = np.hypot(xx, yy)
        center_vs_outer = (float(p[rr < 0.45].sum()) - float(p[rr > 0.72].sum())) * 2.2
        thirds_band = ((np.abs(np.abs(xx) - 1.0 / 3.0) < 0.14) | (np.abs(np.abs(yy) - 1.0 / 3.0) < 0.14))
        thirds_align = (float(p[thirds_band].sum()) - 0.48) * 2.5

        lr_sal = float(p[:, : _SIZE // 2].sum() - p[:, _SIZE // 2 :].sum()) * 2.2
        tb_sal = float(p[: _SIZE // 2, :].sum() - p[_SIZE // 2 :, :].sum()) * 2.2
        lr_notan = float(notan[:, : _SIZE // 2].mean() - notan[:, _SIZE // 2 :].mean()) * 0.9
        tb_notan = float(notan[: _SIZE // 2, :].mean() - notan[_SIZE // 2 :, :].mean()) * 0.9
        neg_total = (float(calm_mask.mean()) - 0.35) * 2.2

        blk_d = np.array([
            cx * 2.4, cy * 2.4,
            (sx - 0.52) * 3.0, (sy - 0.52) * 3.0,
            cov_xy * 1.8, center_vs_outer, thirds_align,
            lr_sal, tb_sal, lr_notan, tb_notan, neg_total,
        ], dtype=np.float64)

        # Block E (16d): 8 horizontal & 8 vertical structural partition bands
        abs_gy, abs_gx = np.abs(gy), np.abs(gx)
        h_prof = abs_gy.reshape(8, _SIZE // 8, _SIZE).mean(axis=(1, 2))
        v_prof = abs_gx.reshape(_SIZE, 8, _SIZE // 8).mean(axis=(0, 2))
        h_log = np.log((h_prof + 1e-4) / (float(h_prof.mean()) + 1e-4))
        v_log = np.log((v_prof + 1e-4) / (float(v_prof.mean()) + 1e-4))
        blk_e = np.r_[(h_log - h_log.mean()) * 1.1, (v_log - v_log.mean()) * 1.1]

        # Block F (12d): Multi-scale bilateral symmetry
        sym_vals = []
        for gsize in (16, 8, 4):
            ng = _downsample_grid(notan, gsize, gsize)
            sg = _downsample_grid(sal, gsize, gsize)
            sym_vals.extend([
                _pearson(ng, ng[:, ::-1]), _pearson(sg, sg[:, ::-1]),
                _pearson(ng, ng[::-1, :]), _pearson(sg, sg[::-1, :]),
            ])
        blk_f = np.asarray(sym_vals, dtype=np.float64) * 1.05

        # Block G (15d): 8-bin macro gradient orientation + 4 border-bleed + 3 macro scale shares
        mag = np.hypot(gx, gy)
        ang = np.mod(np.arctan2(gy, gx), np.pi)
        ori_hist = np.zeros(8, dtype=np.float64)
        bin_idx = np.clip((ang / np.pi * 8).astype(np.int64), 0, 7)
        for b in range(8):
            ori_hist[b] = float(mag[bin_idx == b].sum())
        ori_hist /= float(ori_hist.sum()) + _EPS
        ori_feat = (ori_hist - 0.125) * 5.0

        m_mean = float(sal.mean()) + _EPS
        strip = _SIZE // 10
        bleed = np.array([
            math.log((float(sal[:strip, :].mean()) + 0.08) / (m_mean + 0.08)),
            math.log((float(sal[-strip:, :].mean()) + 0.08) / (m_mean + 0.08)),
            math.log((float(sal[:, :strip].mean()) + 0.08) / (m_mean + 0.08)),
            math.log((float(sal[:, -strip:].mean()) + 0.08) / (m_mean + 0.08)),
        ], dtype=np.float64)

        v_coarse = float(np.var(g_coarse))
        v_mid = float(np.var(g_mid - g_coarse))
        v_fine = float(np.var(g_fine - g_mid))
        v_tot = v_coarse + v_mid + v_fine + _EPS
        scale_feat = np.array([
            (v_coarse / v_tot - 0.55) * 3.0,
            (v_mid / v_tot - 0.25) * 3.0,
            (v_fine / v_tot - 0.20) * 3.0,
        ], dtype=np.float64)

        feats = np.r_[blk_a, blk_b, blk_c, blk_d, blk_e, blk_f, ori_feat, bleed, scale_feat]
        return _unit(feats, self.dim)


@lru_cache(maxsize=1)
def _material_fft_geometry():
    """Precompute frequency grid, Hanning window, radial rings, mirror-folded angle bins, and Gabor filters."""
    win_1d = np.hanning(_SIZE)
    window = np.outer(win_1d, win_1d)
    fy = np.fft.fftfreq(_SIZE)[:, None] * _SIZE
    fx = np.fft.rfftfreq(_SIZE)[None, :] * _SIZE
    radius = np.hypot(fx, fy)
    # Fold angle symmetrically into [0, pi/2] so mirror L/R & T/B produce IDENTICAL angular spectrum!
    angle_abs = np.abs(np.arctan2(fy, fx))  # [0, pi/2] since fx >= 0
    angle_fold = np.minimum(angle_abs, np.pi - angle_abs)  # strictly in [0, pi/2]

    ring_edges = np.geomspace(2.0, _SIZE / 2.0, 17)
    ring_masks = [(radius >= ring_edges[i]) & (radius < ring_edges[i + 1]) for i in range(16)]
    ring_centers = np.sqrt(ring_edges[:-1] * ring_edges[1:])

    ang_edges = np.linspace(0.0, np.pi / 2.0 + 1e-9, 8)  # 7 mirror-symmetric bins from 0° to 90°
    mid_band = (radius >= 4.0) & (radius <= _SIZE * 0.45)
    ang_masks = [mid_band & (angle_fold >= ang_edges[i]) & (angle_fold < ang_edges[i + 1]) for i in range(7)]

    # Symmetrized frequency-domain Gabor filter pairs (theta and -theta combined -> strictly mirror-invariant!)
    gabor_filters = []
    for f0 in (6.0, 18.0, 48.0):  # coarse-mid, mid-pattern, fine-grain frequencies
        sig_r = f0 * 0.42
        for deg in (0.0, 30.0, 60.0, 90.0):
            th = math.radians(deg)
            u1 = fx * math.cos(th) + fy * math.sin(th)
            v1 = -fx * math.sin(th) + fy * math.cos(th)
            g_pos = np.exp(-0.5 * (((u1 - f0) / sig_r) ** 2 + (v1 / (sig_r * 0.75)) ** 2))
            if 0.0 < deg < 90.0:
                u2 = fx * math.cos(-th) + fy * math.sin(-th)
                v2 = -fx * math.sin(-th) + fy * math.cos(-th)
                g_neg = np.exp(-0.5 * (((u2 - f0) / sig_r) ** 2 + (v2 / (sig_r * 0.75)) ** 2))
                filt = 0.5 * (g_pos + g_neg)
            else:
                filt = g_pos
            gabor_filters.append(filt)
    return window, radius, ring_masks, ring_centers, ang_masks, gabor_filters


class MaterialEye(VisualEye):
    """Spatially-invariant & mirror-invariant 128d Surface Material & Microstructure Eye.

    Strictly zero (x, y) layout grids — purely characterizes surface grain, pattern density,
    directional anisotropy, edge crispness, smoothness, highlight glints, and pore crevices.
    """

    name = "material"
    dim = 128

    def encode_image(self, img: Image.Image) -> np.ndarray:
        pixels = np.asarray(_rgb256(img))
        luma = _luma(pixels).astype(np.float64)
        std = float(luma.std())
        if std < 1e-4:
            vec = np.zeros(self.dim, dtype=np.float64)
            vec[56:61] = 1.0  # pure smooth flat surface
            return _unit(vec, self.dim)

        z = (luma - float(luma.mean())) / std
        window, radius, ring_masks, ring_centers, ang_masks, gabor_filters = _material_fft_geometry()

        # 1. (16d) 1/f^2 whitened radial power spectrum
        fft_z = np.fft.rfft2(z * window)
        power = (fft_z.real ** 2 + fft_z.imag ** 2) / (_SIZE * _SIZE)
        # Double interior columns for rfft symmetry
        power[:, 1:-1] *= 2.0
        ring_e = np.array([float(power[m].mean()) for m in ring_masks], dtype=np.float64)
        # Analytical 1/f^2 whitening -> flat natural-image baseline
        whitened = np.log(ring_e * (ring_centers ** 2.0) + 1e-8)
        blk1 = (whitened - whitened.mean()) * 0.75

        # 2. (12d) Mirror-folded angular power spectrum (7 bins) + 5 spectral slope/entropy/anisotropy stats
        ang_e = np.array([float(power[m].mean()) for m in ang_masks], dtype=np.float64)
        ang_log = np.log(ang_e + 1e-8)
        ang_feat = (ang_log - ang_log.mean()) * 1.1

        p_norm = ang_e / (float(ang_e.sum()) + _EPS)
        ang_entropy = -float(np.sum(p_norm * np.log(p_norm + _EPS))) / math.log(7.0)
        hv_over_diag = math.log((ang_e[0] + ang_e[-1] + 1e-8) / (ang_e[2] + ang_e[3] + ang_e[4] + 1e-8))
        h_over_v = math.log((ang_e[0] + 1e-8) / (ang_e[-1] + 1e-8))
        # High-to-low whitened spectral tilt
        fine_vs_coarse = float(whitened[10:].mean() - whitened[:5].mean())
        mid_vs_ends = float(whitened[5:10].mean() - 0.5 * (whitened[:5].mean() + whitened[10:].mean()))
        blk2 = np.r_[ang_feat, (ang_entropy - 0.90) * 6.0, hv_over_diag * 0.9, h_over_v * 0.7, fine_vs_coarse * 0.7, mid_vs_ends * 0.7]

        # 3. (24d) Multi-scale symmetrized Gabor energy (12 means + 12 spatial-patchiness CV ratios)
        g_means, g_cvs = [], []
        for filt in gabor_filters:
            resp = np.abs(np.fft.irfft2(fft_z * filt, s=(_SIZE, _SIZE)))
            mu = float(resp.mean())
            sd = float(resp.std())
            g_means.append(math.log(mu + 1e-6))
            g_cvs.append((sd / (mu + 1e-6)) - 0.85)
        g_means_arr = np.asarray(g_means, dtype=np.float64)
        g_means_arr = (g_means_arr - g_means_arr.mean()) * 0.9
        blk3 = np.r_[g_means_arr, np.asarray(g_cvs, dtype=np.float64) * 1.1]

        # 4. (24d) Multi-scale DoG micro-roughness bands (RMS, kurtosis, skew, ratios, smooth fractions)
        s0 = _gaussian_blur_2d(luma, 0.7)
        s1 = _gaussian_blur_2d(luma, 1.5)
        s2 = _gaussian_blur_2d(luma, 3.2)
        s3 = _gaussian_blur_2d(luma, 6.5)
        s4 = _gaussian_blur_2d(luma, 13.0)
        bands = [luma - s0, s0 - s1, s1 - s2, s2 - s3, s3 - s4]
        rms_b, kurt_b, skew_b = [], [], []
        for bd in bands:
            r = math.sqrt(float(np.mean(bd * bd)) + 1e-10)
            norm_b = bd / r
            rms_b.append(math.log(r + 1e-5))
            kurt_b.append(math.log(float(np.mean(norm_b ** 4)) + 1.0) - 1.5)
            skew_b.append(float(np.clip(np.mean(norm_b ** 3), -4.0, 4.0)) * 0.4)
        rms_arr = np.asarray(rms_b, dtype=np.float64)
        # Band ratios (explicit high-frequency grain share vs mid-pattern vs macro)
        e_lin = np.exp(rms_arr)
        e_lin /= float(e_lin.sum()) + _EPS
        band_ratios = (e_lin[:4] - np.array([0.12, 0.16, 0.22, 0.25])) * 5.0

        gx0, gy0 = _sobel(luma)
        grad0 = np.hypot(gx0, gy0)
        smooth_fracs = np.array([
            float((grad0 < thr).mean()) - ref
            for thr, ref in ((0.01, 0.20), (0.025, 0.40), (0.05, 0.60), (0.10, 0.80), (0.20, 0.92))
        ], dtype=np.float64) * 2.5
        blk4 = np.r_[(rms_arr - (-3.5)) * 0.7, np.asarray(kurt_b) * 0.8, np.asarray(skew_b), band_ratios, smooth_fracs]

        # 5. (24d) Translation-invariant micro-gradient quantiles & local structure-tensor coherence
        grad_feats = []
        coh_feats = []
        aniso_glob = []
        sharp_feats = []
        for field in (luma - s3, s0 - s4):
            gx, gy = _sobel(field)
            mag = np.hypot(gx, gy)
            qs = np.percentile(mag, [10, 25, 50, 75, 90, 95])
            grad_feats.extend(np.log(qs + 1e-4) + 3.2)
            sharp_feats.append(math.log((qs[5] + 1e-4) / (qs[2] + 1e-4)) - 1.5)
            jxx = _gaussian_blur_2d(gx * gx, 3.0)
            jyy = _gaussian_blur_2d(gy * gy, 3.0)
            jxy = _gaussian_blur_2d(gx * gy, 3.0)
            tr = jxx + jyy + 1e-8
            coh = np.hypot(jxx - jyy, 2.0 * jxy) / tr
            cqs = np.percentile(coh, [25, 50, 75, 90])
            coh_feats.extend((cqs - 0.45) * 2.5)
            aniso_glob.append((float(math.hypot(jxx.mean() - jyy.mean(), 2.0 * jxy.mean()) / (jxx.mean() + jyy.mean() + 1e-8)) - 0.15) * 3.0)
        blk5 = np.r_[np.asarray(grad_feats) * 0.55, np.asarray(sharp_feats) * 1.1, np.asarray(coh_feats), np.asarray(aniso_glob)]

        # 6. (28d) Surface-finish reflectance (glint & crevice tails) + ORDER-SORTED patch roughness (ZERO spatial coords!)
        hp_surf = luma - s2
        glint_hist = np.array([
            math.log(float((hp_surf > thr).mean()) + 1e-4) + 5.0
            for thr in (0.02, 0.04, 0.07, 0.10, 0.14, 0.19, 0.25, 0.32)
        ], dtype=np.float64) * 0.45
        crevice_hist = np.array([
            math.log(float((hp_surf < -thr).mean()) + 1e-4) + 5.0
            for thr in (0.02, 0.04, 0.07, 0.10, 0.14, 0.19, 0.25, 0.32)
        ], dtype=np.float64) * 0.45

        # Local patch roughness sorted by value (translation & mirror invariant distribution of surface uniformity!)
        fine_sq = (luma - s1) ** 2
        patch_rms = np.sqrt(fine_sq.reshape(8, _SIZE // 8, 8, _SIZE // 8).mean(axis=(1, 3)).ravel() + 1e-10)
        p_qs = np.percentile(patch_rms, [5, 15, 30, 50, 70, 85, 92, 98])
        p_rel = np.log((p_qs + 1e-5) / (float(patch_rms.mean()) + 1e-5)) * 1.2
        iqr_ratio = (p_qs[5] - p_qs[1]) / (p_qs[3] + 1e-5)
        tail_ratio = p_qs[7] / (p_qs[3] + 1e-5)
        uniform_low = float((patch_rms < 0.015).mean()) - 0.35
        uniform_high = float((patch_rms > 0.055).mean()) - 0.20
        blk6 = np.r_[glint_hist, crevice_hist, p_rel, (iqr_ratio - 1.2) * 0.8, (math.log(tail_ratio + 1e-4) - 0.8) * 0.9, uniform_low * 2.2, uniform_high * 2.2]

        feats = np.r_[blk1, blk2, blk3, blk4, blk5, blk6]
        return _unit(feats, self.dim)


FROZEN_EYE_MEANS_NPZ = PHASE4_DIR / "corpora" / "frozen_eye_means_p2.npz"


class FourEyeEncoder:
    """Run all 4 independent frozen visual eyes (`subject`, `comp`, `color`, `material`).
    When `apply_frozen_centering=True` and `frozen_eye_means_p2.npz` exists, subtracts the
    frozen Phase-2 baseline DC mean per eye and re-normalizes onto the equatorial unit sphere.
    """

    def __init__(self, *, device: str = "cpu", lazy: bool = True, force_device: bool = False, apply_frozen_centering: bool = True):
        self.eyes: dict[str, VisualEye] = {
            "subject": SubjectEye(device=device, lazy=lazy, force_device=force_device),
            "comp": CompLayoutEye(),
            "color": ColorLightEye(),
            "material": MaterialEye(),
        }
        self._means: dict[str, np.ndarray] = {}
        if apply_frozen_centering and FROZEN_EYE_MEANS_NPZ.exists():
            z = np.load(FROZEN_EYE_MEANS_NPZ)
            self._means = {k: z[k].astype(np.float64) for k in EYE_NAMES_V4 if k in z}

    @property
    def eye_dims(self) -> dict[str, int]:
        return {name: eye.dim for name, eye in self.eyes.items()}

    def encode_image(self, img: Image.Image) -> dict[str, np.ndarray]:
        out = {}
        for name, eye in self.eyes.items():
            v = eye.encode_image(img)
            if name in self._means:
                vc = v - self._means[name]
                nrm = float(np.linalg.norm(vc))
                if nrm > 1e-10:
                    v = vc / nrm
            out[name] = v
        return out

    def encode_path(self, path) -> dict[str, np.ndarray]:
        with Image.open(path) as img:
            return self.encode_image(img)


def extract_physical_stats_v4(img: Image.Image) -> dict:
    """High-bandwidth objective physical statistics for ALL THREE actuator channels:
    `color`, `comp` (spatial geometry), and `material` (microstructure & surface finish).
    Strictly ZERO subjective aesthetic words or art-style dictionaries.
    """
    rgb_img = _rgb256(img)
    pixels = np.asarray(rgb_img)
    light, a, b = _lab(pixels)
    chroma = np.hypot(a, b)
    lab = np.stack((light, a, b), axis=-1)

    # ---- 1. Color & Light Physics ----
    reduced = rgb_img.quantize(colors=5, method=Image.Quantize.MEDIANCUT)
    pal_raw = reduced.getpalette()
    swatches = [
        "#" + bytes(pal_raw[idx * 3 : idx * 3 + 3]).hex()
        for _, idx in sorted(reduced.getcolors(), key=lambda row: (-row[0], row[1]))
    ]
    names3 = ("top", "mid", "bottom")
    rgb_thirds = {n: [round(float(x), 1) for x in part.mean(axis=(0, 1))] for n, part in zip(names3, _thirds(pixels, 0))}
    lab_thirds = {n: [round(float(x), 2) for x in part.mean(axis=(0, 1))] for n, part in zip(names3, _thirds(lab, 0))}
    luma = _luma(pixels).astype(np.float64)
    gx_raw, gy_raw = _sobel(luma)
    sobel_hv = float((np.abs(gy_raw).mean() + _EPS) / (np.abs(gx_raw).mean() + _EPS))

    # ---- 2. Composition & Spatial Geometry Physics ----
    cf = _comp_fields(rgb_img)
    sal = cf["sal"]
    notan = cf["notan"]
    calm_mask = (sal < 0.45).astype(np.float64)
    neg_ratio = float(calm_mask.mean())

    mass = np.maximum(sal - 0.35, 0.0) ** 1.25
    m_sum = float(mass.sum())
    c01 = np.linspace(0.0, 1.0, _SIZE, dtype=np.float64)
    yy, xx = np.meshgrid(c01, c01, indexing="ij")
    if m_sum > 1e-6 and not cf["flat"]:
        p = mass / m_sum
        fx = float((p * xx).sum())
        fy = float((p * yy).sum())
        sx = math.sqrt(max(float((p * (xx - fx) ** 2).sum()), 1e-6))
        sy = math.sqrt(max(float((p * (yy - fy) ** 2).sum()), 1e-6))
        diag_tilt = float((p * (xx - fx) * (yy - fy)).sum()) / max(sx * sy, 1e-4)
    else:
        fx, fy, sx, sy, diag_tilt = 0.5, 0.5, 0.28, 0.28, 0.0

    q_map = {
        "top-left": float(calm_mask[: _SIZE // 2, : _SIZE // 2].mean()),
        "top-right": float(calm_mask[: _SIZE // 2, _SIZE // 2 :].mean()),
        "bottom-left": float(calm_mask[_SIZE // 2 :, : _SIZE // 2].mean()),
        "bottom-right": float(calm_mask[_SIZE // 2 :, _SIZE // 2 :].mean()),
    }
    calmest_quad = max(q_map, key=q_map.get)

    row_e = np.abs(cf["gy_mid"]).mean(axis=1)
    col_e = np.abs(cf["gx_mid"]).mean(axis=0)
    m_pad = int(_SIZE * 0.06)
    r_inner = row_e[m_pad : _SIZE - m_pad]
    c_inner = col_e[m_pad : _SIZE - m_pad]
    horizon_y = float((int(np.argmax(r_inner)) + m_pad) / _SIZE)
    horizon_strength = float(r_inner.max() / (r_inner.mean() + _EPS))
    vert_x = float((int(np.argmax(c_inner)) + m_pad) / _SIZE)
    vert_strength = float(c_inner.max() / (c_inner.mean() + _EPS))

    n8 = _downsample_grid(notan, 8, 8)
    s8 = _downsample_grid(sal, 8, 8)
    lr_sym = 0.5 * (_pearson(n8, n8[:, ::-1]) + _pearson(s8, s8[:, ::-1]))
    tb_sym = 0.5 * (_pearson(n8, n8[::-1, :]) + _pearson(s8, s8[::-1, :]))

    sal_mean = float(sal.mean()) + _EPS
    density_3x3 = [
        [round(float(cell.mean()) / sal_mean, 2) for cell in np.array_split(row, 3, axis=1)]
        for row in np.array_split(sal, 3, axis=0)
    ]
    notan_3x3_L = [
        [round(float(cell.mean()), 1) for cell in np.array_split(row, 3, axis=1)]
        for row in np.array_split(light, 3, axis=0)
    ]

    # ---- 3. Material & Microstructure Physics ----
    g1 = _gaussian_blur_2d(luma, 1.0)
    g3 = _gaussian_blur_2d(luma, 3.0)
    g9 = _gaussian_blur_2d(luma, 9.0)
    e_fine = float(np.sqrt(np.mean((luma - g1) ** 2)))
    e_mid = float(np.sqrt(np.mean((g1 - g3) ** 2)))
    e_macro = float(np.sqrt(np.mean((g3 - g9) ** 2)))
    e_tot = e_fine + e_mid + e_macro + _EPS

    grad_raw = np.hypot(gx_raw, gy_raw)
    smooth_surface_ratio = float((grad_raw < 0.025).mean())
    edge_sharpness_norm = float(np.clip((np.percentile(grad_raw, 95) / (np.percentile(grad_raw, 60) + 0.015)) / 14.0, 0.0, 1.0))

    gx_t, gy_t = _sobel(luma - g9)
    jxx, jyy, jxy = float(np.mean(gx_t * gx_t)), float(np.mean(gy_t * gy_t)), float(np.mean(gx_t * gy_t))
    anisotropy = float(np.clip(math.hypot(jxx - jyy, 2.0 * jxy) / (jxx + jyy + _EPS), 0.0, 1.0))
    line_ang_deg = (math.degrees(0.5 * math.atan2(2.0 * jxy, jxx - jyy)) + 90.0) % 180.0
    specular_glint = float((((luma - g3) > 0.14) & (luma > 0.72)).mean())
    crevice_ratio = float((((g3 - luma) > 0.12) & (luma < 0.35)).mean())

    return {
        "palette": swatches,
        "rgb_means": rgb_thirds,
        "lab_means": lab_thirds,
        "rms_contrast": round(float(light.std()), 2),
        "warm_cool_index": round(float((b.mean() + 0.5 * a.mean()) / 45.0), 3),
        "mean_chroma": round(float(chroma.mean()), 2),
        "sobel_hv_ratio": round(sobel_hv, 3),
        "comp": {
            "focal_xy": [round(fx, 3), round(fy, 3)],
            "spread_xy": [round(sx, 3), round(sy, 3)],
            "negative_space_ratio": round(neg_ratio, 3),
            "calmest_quadrant": calmest_quad,
            "horizon_y": round(horizon_y, 3),
            "horizon_strength": round(horizon_strength, 2),
            "vertical_axis_x": round(vert_x, 3),
            "vertical_axis_strength": round(vert_strength, 2),
            "lr_symmetry": round(lr_sym, 3),
            "tb_symmetry": round(tb_sym, 3),
            "diagonal_tilt": round(diag_tilt, 3),
            "density_3x3": density_3x3,
            "notan_3x3_L": notan_3x3_L,
        },
        "material": {
            "fine_grain_share": round(e_fine / e_tot, 3),
            "fine_grain_rms": round(e_fine, 4),
            "mid_pattern_share": round(e_mid / e_tot, 3),
            "mid_pattern_rms": round(e_mid, 4),
            "macro_plane_share": round(e_macro / e_tot, 3),
            "smooth_surface_ratio": round(smooth_surface_ratio, 3),
            "edge_sharpness": round(edge_sharpness_norm, 3),
            "anisotropy": round(anisotropy, 3),
            "dominant_angle_deg": round(line_ang_deg, 1),
            "specular_glint_ratio": round(specular_glint, 4),
            "crevice_pore_ratio": round(crevice_ratio, 4),
        },
    }
