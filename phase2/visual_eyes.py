"""Frozen visual descriptors on three independent unit spheres.

Color assumes sRGB input. Texture uses the specified luma of sRGB code values
and discards its offset and scale before measuring spatial structure.
"""

from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from functools import lru_cache
from math import isqrt
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image, ImageOps


EYE_NAMES = ("struct", "color", "tex")
_ROOT = Path(__file__).resolve().parent.parent

_SIZE = 256
_EPS = 1e-8
_MODEL_LOAD_LOCK = Lock()
_SRGB = np.arange(256, dtype=np.float64) / 255
_LINEAR = np.where(_SRGB <= 0.04045, _SRGB / 12.92, ((_SRGB + 0.055) / 1.055) ** 2.4)
_RGB_TO_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
])
# Normalize each XYZ row by its D65 white response to keep gray achromatic.
_RGB_TO_RELATIVE_XYZ = _RGB_TO_XYZ / _RGB_TO_XYZ.sum(axis=1, keepdims=True)


def _rgb256(img):
    return ImageOps.exif_transpose(img).convert("RGB").resize(
        (_SIZE, _SIZE), Image.Resampling.BILINEAR,
    )


def _lab(rgb):
    relative_xyz = _LINEAR[rgb] @ _RGB_TO_RELATIVE_XYZ.T
    delta = 6 / 29
    f = np.where(relative_xyz > delta**3, np.cbrt(relative_xyz),
                 relative_xyz / (3 * delta**2) + 4 / 29)
    x, y, z = np.moveaxis(f, -1, 0)
    return 116 * y - 16, 500 * (x - y), 200 * (y - z)


def _unit(features, dim):
    vector = np.asarray(features, dtype=np.float64)
    if vector.shape != (dim,) or not np.isfinite(vector).all():
        raise ValueError(f"expected {dim} finite descriptor components")
    norm = np.linalg.norm(vector)
    if norm == 0:
        raise ValueError("cannot normalize a zero descriptor")
    return vector / norm


class VisualEye(ABC):
    """An image encoder with a fixed-dimensional, float64 unit descriptor."""

    name: str
    dim: int

    @abstractmethod
    def encode_image(self, img: Image.Image) -> np.ndarray:
        """Return a unit descriptor for a PIL image."""

    def encode_path(self, path) -> np.ndarray:
        """Open an image and encode it while its file is open."""
        with Image.open(path) as img:
            return self.encode_image(img)

    def encode_paths(self, paths) -> np.ndarray:
        """Return one row per path, including shape (0, dim) for empty input."""
        vectors = [self.encode_path(path) for path in paths]
        return np.stack(vectors) if vectors else np.empty((0, self.dim), dtype=np.float64)


class StructureEye(VisualEye):
    """Phase 1's frozen DINOv2 ViT-S/14, with CPU as the default device."""

    name = "struct"
    dim = 1920

    def __init__(self, device="cpu", lazy=True, *, force_device=False):
        if str(device).split(":")[0] != "cpu" and not force_device:
            raise ValueError("StructureEye requires CPU unless force_device=True")
        self.device = device
        self._eye = None
        if not lazy:
            self._load()

    def _load(self):
        if self._eye is not None:
            return self._eye
        with _MODEL_LOAD_LOCK:
            if self._eye is not None:
                return self._eye
            bytecode = sys.dont_write_bytecode
            prev_path = sys.path[:]
            sys.dont_write_bytecode = True
            if str(_ROOT) not in sys.path:
                sys.path.insert(0, str(_ROOT))
            try:
                from memory_v4 import Eye, MODEL_EYE
                try:
                    # timm uses the Hub's normal cache and HF_HUB_OFFLINE policy.
                    eye = Eye(device=self.device)
                except OSError as exc:
                    raise RuntimeError(
                        f"Could not load DINOv2 weights for {MODEL_EYE}. "
                        "Check network access or point HF_HUB_CACHE at a complete cache."
                    ) from exc
                eye.model.requires_grad_(False)
                self._eye = eye
            finally:
                sys.dont_write_bytecode = bytecode
                sys.path[:] = prev_path
            return self._eye

    def encode_image(self, img: Image.Image) -> np.ndarray:
        """Return the CLS token and the four Phase 1 interior patch tokens."""
        eye = self._load()
        rgb = ImageOps.pad(ImageOps.exif_transpose(img).convert("RGB"),
                           (518, 518), color=(124, 116, 104))
        torch = eye.torch
        pixels = torch.from_numpy(np.array(rgb)).permute(2, 0, 1).contiguous().float().div_(255)
        mean = pixels.new_tensor([0.485, 0.456, 0.406])[:, None, None]
        std = pixels.new_tensor([0.229, 0.224, 0.225])[:, None, None]
        with torch.inference_mode():
            tokens = eye.model.forward_features(((pixels - mean) / std)[None].to(eye.device))
            side = isqrt(tokens.shape[1] - 1)
            if side**2 != tokens.shape[1] - 1 or side < 3:
                raise ValueError("DINOv2 did not return the expected square patch grid")
            q = side // 3
            indices = [0] + [1 + row * side + col for row in (q, 2 * q) for col in (q, 2 * q)]
            features = tokens[0, indices].float().cpu().numpy().ravel()
        return _unit(features, self.dim)


def _soft_hist(values, bins, low, high, sigma, chroma_reliability=None):
    circular = chroma_reliability is not None
    centers = np.linspace(low, high, bins, endpoint=not circular)
    distance = values.ravel()[:, None] - centers
    if circular:
        period = high - low
        distance = (distance + period / 2) % period - period / 2
    logits = -0.5 * (distance / sigma)**2
    logits -= logits.max(axis=1, keepdims=True)
    weights = np.exp(logits)
    weights /= weights.sum(axis=1, keepdims=True)
    weights -= 1 / bins
    if circular:
        weights *= chroma_reliability.reshape(-1, 1)
    # For occupancy deviations, sqrt(K) expresses distance from a uniform
    # distribution in units of its fixed per-bin mass. No block uses its own norm.
    return weights.mean(axis=0) * np.sqrt(bins)


def _thirds(values, axis):
    return np.array_split(values, 3, axis=axis)


class ColorLightEye(VisualEye):
    """Signed CIELAB histograms, global moments and six spatial summaries."""

    name = "color"
    dim = 128

    def encode_image(self, img: Image.Image) -> np.ndarray:
        light, a, b = _lab(np.asarray(_rgb256(img)))
        chroma = np.hypot(a, b)
        hue = np.arctan2(b, a)
        histograms = [
            _soft_hist(light, 16, 0, 100, 8.0),
            _soft_hist(a, 12, -80, 80, 14.0),
            _soft_hist(b, 12, -80, 80, 14.0),
            _soft_hist(hue, 16, -np.pi, np.pi, np.pi / 8, np.tanh(chroma / 25)),
            _soft_hist(chroma, 8, 0, 100, 12.0),
        ]
        q05, *quantiles, q95 = np.percentile(light, [5, 10, 25, 50, 75, 90, 95])
        a_mean, b_mean = a.mean(), b.mean()
        contrast = light.std()  # RMS deviation from mean L*.
        moments = np.r_[
            (light.mean() - 50) / 50, a_mean / 45, b_mean / 45,
            (contrast - 22) / 22, (a.std() - 15) / 15, (b.std() - 15) / 15,
            (quantiles - np.array([15, 32, 50, 68, 85])) / 50,
            (contrast - 22) / 22, (q95 - q05 - 65) / 50,
            (b_mean + 0.5 * a_mean) / 45, (chroma.mean() - 25) / 30,
            2 * ((chroma > 40).mean() - 0.25),
        ]
        spatial = []
        for axis in (0, 1):
            for l, aa, bb, c in zip(*(_thirds(value, axis) for value in (light, a, b, chroma))):
                aa_mean, bb_mean = aa.mean(), bb.mean()
                spatial.extend(((l.mean() - 50) / 50, aa_mean / 45, bb_mean / 45,
                                (l.std() - 20) / 22, (c.mean() - 25) / 30,
                                (bb_mean + 0.5 * aa_mean) / 45,
                                2 * ((l < 30).mean() - 0.25), 2 * ((l > 70).mean() - 0.25)))
        return _unit(np.concatenate([*histograms, moments, spatial]), self.dim)


def _luma(rgb):
    # Exact integer coefficients before division keep equal-luma RGB pairs equal.
    r, g, b = np.moveaxis(rgb.astype(np.int32), -1, 0)
    return (2126 * r + 7152 * g + 722 * b) / (10000 * 255)


def _sobel(image):
    padded = np.pad(image, 1, mode="reflect")
    upper, middle, lower = padded[:-2], padded[1:-1], padded[2:]
    gx = (upper[:, 2:] - upper[:, :-2] + 2 * (middle[:, 2:] - middle[:, :-2])
          + lower[:, 2:] - lower[:, :-2]) / 8
    gy = (lower[:, :-2] - upper[:, :-2] + 2 * (lower[:, 1:-1] - upper[:, 1:-1])
          + lower[:, 2:] - upper[:, 2:]) / 8
    return gx, gy


@lru_cache(maxsize=1)
def _spectral_geometry():
    fy = np.fft.fftfreq(_SIZE)[:, None]
    fx = np.fft.rfftfreq(_SIZE)[None, :]
    radius = _SIZE * np.hypot(fy, fx)
    theta = np.arctan2(fy, fx)
    ring_mask = (radius >= 1) & (radius <= 128)
    ring = np.minimum(np.searchsorted(np.geomspace(1, 128, 17), radius[ring_mask],
                                      side="right") - 1, 15)
    angular_mask = (radius >= 4) & (radius <= 96)
    # Sector centers start at 0 (horizontal frequency) and repeat modulo pi.
    angles = theta[angular_mask]
    sector = np.floor(angles * 12 / np.pi + 0.5).astype(int) % 12
    multiplicity = np.broadcast_to(np.r_[1, np.full(_SIZE // 2 - 1, 2), 1], radius.shape)

    # Real, even Gabors in the frequency domain. The two Gaussian lobes are
    # the transform of a cosine carrier under a Gaussian spatial envelope.
    bank = []
    for wavelength in (4, 8, 16, 32):
        bandwidth = 1 / (2 * np.pi * 0.56 * wavelength)
        for angle in np.arange(4) * np.pi / 4:
            parallel = fx * np.cos(angle) + fy * np.sin(angle)
            normal = fy * np.cos(angle) - fx * np.sin(angle)
            spread = 2 * bandwidth**2
            wave = np.exp(-((parallel - 1 / wavelength)**2 + normal**2) / spread)
            wave += np.exp(-((parallel + 1 / wavelength)**2 + normal**2) / spread)
            wave[0, 0] = 0.0
            if angle:
                # Self-conjugate x columns must also be even in y.
                wave[:, -1] = (wave[:, -1] + wave[(-np.arange(_SIZE)) % _SIZE, -1]) / 2
            bank.append(wave)
    window = np.outer(np.hanning(_SIZE), np.hanning(_SIZE)).astype(np.float32)
    ring_counts = np.bincount(ring, weights=multiplicity[ring_mask], minlength=16)
    ring_edges = np.geomspace(1, 128, 17)
    ring_centers = np.sqrt(ring_edges[:-1] * ring_edges[1:])
    return (window, multiplicity, ring_mask, ring, ring_counts, ring_centers, radius[ring_mask],
            angular_mask, sector, np.cos(2 * angles), np.cos(4 * angles),
            np.asarray(bank, dtype=np.float32))


def _spectrum(image, geometry):
    window, multiplicity, mask, rings, counts, ring_centers, radii, ang_mask, sectors, cos2, cos4, _ = geometry
    fft = np.fft.rfft2(image * window)
    power = (fft.real**2 + fft.imag**2) * multiplicity
    band_power = np.bincount(rings, weights=power[mask], minlength=16)
    # Analytical 1/f^2 natural-image whitening: measure log-deviation from scale-invariant r^-2 power law.
    mean_power = band_power / np.maximum(counts, 1)
    whitened = np.log((ring_centers ** 2) * mean_power + _EPS)
    radial = (whitened - whitened.mean()) / 2.2
    angular_power = power[ang_mask]
    angle_mass = angular_power.sum()
    histogram = np.bincount(sectors, weights=angular_power, minlength=12) / max(angle_mass, _EPS)
    centered = (histogram - histogram.mean()) * (np.sqrt(12.0) * 1.6)
    h_vs_v = np.sum(angular_power * cos2) / max(angle_mass, _EPS)
    diag_vs_cardinal = -np.sum(angular_power * cos4) / max(angle_mass, _EPS)
    total = band_power.sum()
    centroid = np.sum(power[mask] * radii) / max(total, _EPS)
    shape = [np.sqrt(np.sum((histogram - histogram.mean())**2) * 12 / 11) * 2.5,
             h_vs_v * 1.4, diag_vs_cardinal * 1.4,
             (np.log2(max(1.0, centroid) / 16) if total else 0.0) * 0.7]
    return radial, np.r_[centered, shape], band_power


@lru_cache(maxsize=1)
def _gaussian_kernels():
    """Spectra of sampled 1D Gaussian kernels, truncated at three sigmas."""
    pad = 18
    length = _SIZE + 2 * pad
    distances = np.minimum(np.arange(length), length - np.arange(length))
    kernels = []
    for sigma in (1.0, 2.5, 6.0):
        weights = np.exp(-0.5 * (distances / sigma)**2)
        weights[distances > np.ceil(3 * sigma)] = 0
        kernels.append(np.fft.rfft((weights / weights.sum()).astype(np.float32)).real)
    return pad, length, np.stack(kernels)


def _gaussian_scales(image):
    pad, length, kernels = _gaussian_kernels()
    horizontal = np.pad(image, ((0, 0), (pad, pad)), mode="reflect")
    along_x = np.fft.rfft(horizontal, axis=-1)
    rows = np.fft.irfft(along_x[None, :, :] * kernels[:, None, :], n=length, axis=-1)
    vertical = np.pad(rows[..., pad:-pad], ((0, 0), (pad, pad), (0, 0)), mode="reflect")
    along_y = np.fft.rfft(np.swapaxes(vertical, -2, -1), axis=-1)
    cols = np.fft.irfft(along_y * kernels[:, None, :], n=length, axis=-1)
    return np.swapaxes(cols[..., pad:-pad], -1, -2)


def _gabor(image, bank):
    responses = np.fft.irfft2(np.fft.rfft2(image)[None] * bank, s=image.shape, axes=(-2, -1))
    np.square(responses, out=responses)
    energy = responses.mean(axis=(-2, -1), dtype=np.float64)
    std = responses.std(axis=(-2, -1), dtype=np.float64, mean=energy[:, None, None])
    # Whiten by analytical wavelength^-2 scale-invariance baseline so coarse/fine scales balance cleanly.
    scale_factors = np.repeat(np.array([4.0, 8.0, 16.0, 32.0], dtype=np.float64), 4)
    log_energy = np.log(energy / (scale_factors ** 1.5) + _EPS)
    log_cv = np.log1p(std / (energy + _EPS))
    return np.r_[(log_energy - log_energy.mean()) / 2.2, (log_cv - log_cv.mean()) * 1.4]


def _gradient_profile(image):
    gx, gy = _sobel(image)
    magnitude = np.hypot(gx, gy)
    angles = np.arctan2(gy, gx)
    bins = np.floor(angles * (8 / np.pi) + 0.5).astype(int) % 8
    hist = np.bincount(bins.ravel(), weights=magnitude.ravel(), minlength=8)
    mean = magnitude.mean()
    orient = hist / max(hist.sum(), _EPS)
    index = magnitude.size - magnitude.size // 10
    tail = np.partition(magnitude.ravel(), index)[index:]
    top_mass = tail.sum() / max(magnitude.sum(), _EPS)
    xx, yy, xy = np.mean(gx**2), np.mean(gy**2), np.mean(gx * gy)
    coherence = np.hypot(xx - yy, 2 * xy) / (xx + yy + _EPS)
    return np.r_[(orient - orient.mean()) * (np.sqrt(8.0) * 1.5),
                 np.log((mean + _EPS) / 0.1) / 2.2,
                 (np.log1p(magnitude.std() / (mean + _EPS)) - 0.7) * 1.2,
                 (top_mass - 0.30) * 2.5,
                 (coherence - 0.35) * 1.8], magnitude


def _spatial_rhythm(image, scales, gradient, bands):
    squared = gradient**2
    grid = squared.reshape(4, _SIZE // 4, 4, _SIZE // 4).mean(axis=(1, 3))
    local = np.log((grid + _EPS) / (squared.mean() + _EPS)) / 1.8
    dog = np.r_[np.mean((image - scales[0])**2),
                np.mean((scales[:-1] - scales[1:])**2, axis=(1, 2)),
                np.mean(scales[-1]**2)]
    # Four band energies relative to their shared mean express the scale tilt.
    dog_ratio = np.log((dog + _EPS) / (dog.mean() + _EPS)) / 2.2
    quadrant = squared.reshape(2, _SIZE // 2, 2, _SIZE // 2).mean(axis=(1, 3))
    quadrant_ratio = np.log((quadrant + _EPS) / (squared.mean() + _EPS)) / 1.6
    coarse_to_fine = bands.reshape(4, 4).sum(axis=1)
    # Analytical 1/f^2 whitened 4-band spectral tilt
    band_scales = np.array([1.8, 6.0, 20.0, 68.0], dtype=np.float64)
    spectral_ratio = np.log((coarse_to_fine * (band_scales ** 1.5) + _EPS) / (coarse_to_fine[0] * (band_scales[0] ** 1.5) + _EPS))
    spectral_ratio = (spectral_ratio - spectral_ratio.mean()) / 2.5
    return np.r_[local.ravel(), dog_ratio, quadrant_ratio.ravel(), spectral_ratio]


class SpectrumTextureEye(VisualEye):
    """Luma-only spectrum and texture, invariant to positive affine luma shifts
    above the variance floor. Clipping, quantization and luma-changing hue edits
    can change texture. Constant luma receives the shared no-detail descriptor.
    """

    name = "tex"
    dim = 128

    def encode_image(self, img: Image.Image) -> np.ndarray:
        luma = _luma(np.asarray(_rgb256(img)))
        centered = luma - luma.mean()
        image = (centered / max(luma.std(), 1e-4)).astype(np.float32)
        if luma.min() == luma.max():
            # Analytic flat limit: only the three absolute gradient levels
            # have information. Each has the same zero-signal log response.
            features = np.zeros(self.dim)
            features[64 + 8:100:12] = -1
            return _unit(features, self.dim)

        geometry = _spectral_geometry()
        radial, angular, bands = _spectrum(image, geometry)
        gabor = _gabor(image, geometry[-1])
        scales = _gaussian_scales(image)
        (fine, _), (middle, mid_gradient), (coarse, _) = map(_gradient_profile, scales)
        rhythm = _spatial_rhythm(image, scales, mid_gradient, bands)
        return _unit(np.r_[radial, angular, gabor, fine, middle, coarse, rhythm], self.dim)


class MultiEyeEncoder:
    """Run the three eyes on a single image or a shared sequence of paths."""

    def __init__(self, *, device="cpu", lazy=True, force_device=False):
        self.eyes = {eye.name: eye for eye in (
            StructureEye(device, lazy=lazy, force_device=force_device),
            ColorLightEye(),
            SpectrumTextureEye(),
        )}

    @property
    def eye_dims(self) -> dict[str, int]:
        return {name: eye.dim for name, eye in self.eyes.items()}

    def encode_image(self, img: Image.Image) -> dict[str, np.ndarray]:
        return {name: eye.encode_image(img) for name, eye in self.eyes.items()}

    def encode_path(self, path) -> dict[str, np.ndarray]:
        with Image.open(path) as img:
            return self.encode_image(img)

    def encode_paths(self, paths) -> dict[str, np.ndarray]:
        rows = [self.encode_path(path) for path in paths]
        return {name: np.stack([row[name] for row in rows]) if rows else
                np.empty((0, eye.dim), dtype=np.float64) for name, eye in self.eyes.items()}


def extract_physical_image_stats(img: Image.Image) -> dict:
    """Return median-cut swatches, CIELAB and RGB means, and contrast.

    RGB means use code values in [0, 255]. RMS contrast is in L* units.
    The Sobel ratio compares horizontal- and vertical-edge magnitudes.
    Images with fewer than five distinct colors return their available swatches.
    """
    rgb_image = _rgb256(img)
    pixels = np.asarray(rgb_image)
    light, a, b = _lab(pixels)
    lab = np.stack((light, a, b), axis=-1)
    reduced = rgb_image.quantize(colors=5, method=Image.Quantize.MEDIANCUT)
    palette = reduced.getpalette()
    swatches = ["#" + bytes(palette[index * 3:index * 3 + 3]).hex()
                for _, index in sorted(reduced.getcolors(), key=lambda row: (-row[0], row[1]))]
    names = ("top", "mid", "bottom")
    gx, gy = _sobel(_luma(pixels))
    # Objective 4x4 spatial average RGB hex grid (zero artistic presets)
    grid_rgb = pixels.reshape(4, _SIZE // 4, 4, _SIZE // 4, 3).mean(axis=(1, 3))
    grid_4x4_hex = [
        ["#{:02x}{:02x}{:02x}".format(int(round(r)), int(round(g)), int(round(b)))
         for r, g, b in row]
        for row in grid_rgb
    ]
    return {
        "palette": swatches,
        "lab_means": {name: part.mean(axis=(0, 1)).tolist() for name, part in zip(names, _thirds(lab, 0))},
        "rgb_means": {name: part.mean(axis=(0, 1)).tolist() for name, part in zip(names, _thirds(pixels, 0))},
        "grid_4x4_hex": grid_4x4_hex,
        "rms_contrast": float(light.std()),
        "warm_cool_index": float((b.mean() + 0.5 * a.mean()) / 45),
        "sobel_hv_ratio": float((np.abs(gy).mean() + _EPS) / (np.abs(gx).mean() + _EPS)),
    }
