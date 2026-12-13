"""Normalize, score, deduplicate and atomically store VisualOcean assets."""

from __future__ import annotations

import hashlib
import json
import os
import re
from contextlib import nullcontext
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image, ImageOps

if __package__:
    from .db import ASSETS_ROOT
else:
    from db import ASSETS_ROOT


def _scaled_size(width: int, height: int, longest_edge: int) -> tuple[int, int]:
    scale = longest_edge / max(width, height)
    return max(1, round(width * scale)), max(1, round(height * scale))


def compute_dhash64(img: Image.Image) -> str:
    gray = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray)
    return np.packbits(pixels[:, 1:] > pixels[:, :-1]).tobytes().hex()


def compute_blur_and_luma(img: Image.Image) -> tuple[float, float, float]:
    gray = img.convert("L").resize(_scaled_size(*img.size, 320), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, dtype=np.float32)
    # Use the valid 3x3 interior, with edge replication for unusually thin images.
    pad_y = int(pixels.shape[0] < 3)
    pad_x = int(pixels.shape[1] < 3)
    padded = np.pad(pixels, ((pad_y, pad_y), (pad_x, pad_x)), mode="edge") if pad_y or pad_x else pixels
    center = padded[1:-1, 1:-1]
    laplacian = -4 * center + padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:]
    return float(laplacian.var()), float(pixels.mean()), float(pixels.std())


def _decode_rgb(raw: bytes | BytesIO | Image.Image) -> Image.Image | None:
    try:
        if isinstance(raw, Image.Image):
            return ImageOps.exif_transpose(raw).convert("RGB")
        source = BytesIO(raw) if isinstance(raw, bytes) else raw
        with Image.open(source) as img:
            return ImageOps.exif_transpose(img).convert("RGB")
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        return None


def _safe_component(value: str) -> str:
    if (not value or re.search(r'[<>:"/\\|?*\x00-\x1f]', value)
            or value.endswith((" ", ".")) or PureWindowsPath(value).is_reserved()):
        raise ValueError(f"Unsafe asset path component: {value!r}")
    return value


def _atomic_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
            temp_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _save_asset(
    content: bytes,
    suffix: str,
    *,
    asset_id: str,
    reality_frame: str,
    source_medium: str,
    source_name: str,
    source_ref: str,
    caption: str,
    object_tags: list[str] | None,
    seen_sha: set[str] | None,
    lock,
    seen_dhash: set[str] | None = None,
    dhash64: str | None = None,
    width: int | None = None,
    height: int | None = None,
    blur_score: float | None = None,
    brightness_mean: float | None = None,
    brightness_std: float | None = None,
) -> dict | None:
    asset_id = _safe_component(asset_id)
    source_medium = _safe_component(source_medium)
    source_name = _safe_component(source_name)
    path = ASSETS_ROOT / source_medium / source_name / _safe_component(asset_id[:2]) / f"{asset_id}{suffix}"
    tags_json = json.dumps(object_tags if object_tags is not None else [], ensure_ascii=False)
    sha256 = hashlib.sha256(content).hexdigest()
    keys = [(seen_sha, sha256), (seen_dhash, dhash64)]
    reservations = [(seen, key) for seen, key in keys if seen is not None and key is not None]
    guard = lock if lock is not None else nullcontext()
    with guard:
        if any(key in seen for seen, key in reservations):
            return None
        for seen, key in reservations:
            seen.add(key)

    try:
        _atomic_write(path, content)
    except BaseException:
        with guard:
            for seen, key in reservations:
                seen.discard(key)
        raise

    return {
        "asset_id": asset_id,
        "reality_frame": reality_frame,
        "source_medium": source_medium,
        "source_name": source_name,
        "source_ref": source_ref,
        "local_path": str(path),
        "width": width,
        "height": height,
        "file_bytes": len(content),
        "sha256": sha256,
        "dhash64": dhash64,
        "blur_score": blur_score,
        "brightness_mean": brightness_mean,
        "brightness_std": brightness_std,
        "aspect_ratio": width / height if width is not None and height is not None else None,
        "caption": caption,
        "object_tags": tags_json,
        "prefilter_status": "kept",
        "assigned_pool_id": None,
        "gemini_status": "pending_gemini_review",
        "gemini_notes": None,
        "gpt_status": "pending_gpt_review",
        "gpt_notes": None,
        "final_review_status": "pending",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def process_and_save_image(
    raw_bytes_or_img: bytes | BytesIO | Path | Image.Image,
    *,
    asset_id: str,
    reality_frame: str,
    source_medium: str,
    source_name: str,
    source_ref: str,
    caption: str = "",
    object_tags: list[str] | None = None,
    min_side: int = 256,
    min_blur: float = 35.0,
    max_long_edge: int = 640,
    seen_sha: set[str] | None = None,
    seen_dhash: set[str] | None = None,
    lock=None,
) -> dict | None:
    """Return a DB row for an accepted image, or None for unreadable, filtered or duplicate input."""
    if min_side < 1 or max_long_edge < 1:
        raise ValueError("min_side and max_long_edge must be positive")
    if isinstance(raw_bytes_or_img, Path):
        # Open separately so filesystem failures propagate while decode errors can be filtered.
        img = _decode_rgb(raw_bytes_or_img.read_bytes())
    else:
        img = _decode_rgb(raw_bytes_or_img)
    if img is None:
        return None

    width, height = img.size
    if min(width, height) < min_side or not 0.35 <= width / height <= 2.85:
        return None
    blur_score, mean, std = compute_blur_and_luma(img)
    if blur_score < min_blur or not 10.0 <= mean <= 245.0 or std < 12.0:
        return None

    dhash64 = compute_dhash64(img)
    if max(width, height) > max_long_edge:
        img = img.resize(_scaled_size(width, height, max_long_edge), Image.Resampling.LANCZOS)
    with BytesIO() as output:
        img.save(output, format="JPEG", quality=85, optimize=True)
        content = output.getvalue()

    return _save_asset(
        content, ".jpg", asset_id=asset_id, reality_frame=reality_frame, source_medium=source_medium,
        source_name=source_name, source_ref=source_ref, caption=caption, object_tags=object_tags,
        seen_sha=seen_sha, lock=lock, seen_dhash=seen_dhash, dhash64=dhash64, width=img.width, height=img.height,
        blur_score=blur_score, brightness_mean=mean, brightness_std=std,
    )


def save_text_asset(
    *,
    asset_id: str,
    source_name: str,
    source_ref: str,
    text: str,
    caption: str = "",
    object_tags: list[str] | None = None,
    seen_sha: set[str] | None = None,
    lock=None,
) -> dict | None:
    """Store a nonempty UTF-8 literary asset and return its DB row."""
    if not text.strip():
        return None
    return _save_asset(
        text.encode("utf-8"), ".txt", asset_id=asset_id, reality_frame="world_within_world",
        source_medium="literary_imagined", source_name=source_name, source_ref=source_ref, caption=caption,
        object_tags=object_tags, seen_sha=seen_sha, lock=lock,
    )
