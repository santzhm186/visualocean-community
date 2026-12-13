"""VisualOcean V6.2 — Security helpers: output sanitization, path boundaries, and safe image/script handling."""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any

from PIL import Image, ImageOps

IMAGE_ALLOWED_EXTS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})
HTML_ALLOWED_EXTS: frozenset[str] = frozenset({".html", ".htm"})
MAX_REFLECT_IMAGE_BYTES: int = 64 * 1024 * 1024
SAFE_MAX_IMAGE_PIXELS: int = 40_000_000

_CTRL_AND_BIDI_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]+")
_SAFE_LABEL_RE = re.compile(r"[^\w\s\-/&.,'()]+", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")
_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_SCRIPT_CLOSE_RE = re.compile(r"</\s*script", re.IGNORECASE)

_PACKAGE_ROOT = Path(__file__).resolve().parent.parent
_PROTECTED_SUBDIRS = frozenset({".git", "v6", "v5", "phase4", "phase2", "v4_train", "v4_pipeline", "plugins"})


def sanitize_label(value: Any, *, max_len: int = 48, fallback: str = "entity") -> str:
    """Restrict bundle-derived labels to short single-line descriptors (mitigates indirect prompt injection)."""
    if value is None:
        return fallback
    text = _CTRL_AND_BIDI_RE.sub(" ", str(value))
    text = _SAFE_LABEL_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    if not text:
        return fallback
    if len(text) > max_len:
        text = text[:max_len].rstrip()
    return text or fallback


def sanitize_hex_color(value: Any) -> str | None:
    """Accept only canonical #RRGGBB hex colors."""
    if not isinstance(value, str):
        return None
    s = value.strip()
    if _HEX_COLOR_RE.fullmatch(s):
        return s.lower()
    return None


def sanitize_palette(values: Any, *, max_items: int = 5) -> list[str]:
    """Filter a palette sequence down to verified #RRGGBB strings."""
    if not isinstance(values, (list, tuple)):
        return []
    out: list[str] = []
    for item in values:
        hx = sanitize_hex_color(item)
        if hx is not None:
            out.append(hx)
            if len(out) >= max_items:
                break
    return out


def sanitize_finite_float(
    value: Any,
    *,
    default: float = 0.0,
    lo: float | None = None,
    hi: float | None = None,
    digits: int | None = None,
) -> float:
    """Coerce numeric output to a finite bounded float."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = float(default)
    if not math.isfinite(v):
        v = float(default)
    if lo is not None and v < lo:
        v = lo
    if hi is not None and v > hi:
        v = hi
    return round(v, digits) if digits is not None else v


def sanitize_entity_dict(ent: dict[str, Any]) -> dict[str, Any]:
    """Sanitize bundle-derived text and palette fields in an entity dictionary before exposing to an agent."""
    out = dict(ent)
    if "label" in out:
        out["label"] = sanitize_label(out["label"], max_len=48, fallback="entity")
    if "role" in out and out["role"] is not None:
        out["role"] = sanitize_label(out["role"], max_len=32, fallback="entity")
    if "prompt_anchor" in out and out["prompt_anchor"] is not None:
        out["prompt_anchor"] = sanitize_label(out["prompt_anchor"], max_len=64, fallback="")
    if "chromatic_palette" in out:
        out["chromatic_palette"] = sanitize_palette(out["chromatic_palette"], max_items=5)
    if "pal" in out:
        out["pal"] = sanitize_palette(out["pal"], max_items=5)
    if "top_labels" in out and isinstance(out["top_labels"], list):
        out["top_labels"] = [sanitize_label(lbl, max_len=48, fallback="") for lbl in out["top_labels"][:5] if lbl]
    if "co_occurring_neighbors" in out and isinstance(out["co_occurring_neighbors"], list):
        cleaned_nb = []
        for nb in out["co_occurring_neighbors"][:8]:
            if isinstance(nb, dict):
                nb_c = dict(nb)
                if "label" in nb_c:
                    nb_c["label"] = sanitize_label(nb_c["label"], max_len=48, fallback="entity")
                cleaned_nb.append(nb_c)
        out["co_occurring_neighbors"] = cleaned_nb
    return out


def allowed_io_roots() -> list[Path]:
    """Return resolved filesystem roots allowed for MCP file read/write tools.

    If `VISUALOCEAN_ALLOWED_IO_DIR` is set (os.pathsep-separated), strictly enforce those roots.
    Otherwise permit the current working directory and the OS temporary directory.
    """
    raw = os.environ.get("VISUALOCEAN_ALLOWED_IO_DIR", "").strip()
    if raw:
        roots = [Path(part).expanduser().resolve() for part in raw.split(os.pathsep) if part.strip()]
        if roots:
            return roots
    roots = [Path.cwd().resolve(), Path(tempfile.gettempdir()).resolve()]
    env_root = os.environ.get("VISUALOCEAN_ROOT", "").strip()
    if env_root:
        roots.append(Path(env_root).expanduser().resolve())
    # Deduplicate while preserving order
    seen: set[Path] = set()
    uniq: list[Path] = []
    for r in roots:
        if r not in seen:
            seen.add(r)
            uniq.append(r)
    return uniq


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _validate_path_chars(raw_path: str | Path) -> Path:
    s = str(raw_path or "").strip()
    if not s or any(ord(c) < 32 for c in s):
        raise ValueError("Invalid file path")
    return Path(s).expanduser()


def validate_read_image_path(raw_path: str | Path, *, max_bytes: int = MAX_REFLECT_IMAGE_BYTES) -> Path:
    """Validate an image path passed to `vo_v6_reflect` against allowed roots, extension, symlink, and size rules."""
    cand = _validate_path_chars(raw_path)
    if cand.suffix.lower() not in IMAGE_ALLOWED_EXTS:
        raise ValueError(f"Unsupported image extension '{cand.suffix}'; allowed: {sorted(IMAGE_ALLOWED_EXTS)}")
    if cand.is_symlink():
        raise ValueError("Symlink image inputs are not allowed")
    resolved = cand.resolve(strict=True)
    if not resolved.is_file():
        raise FileNotFoundError(f"Image file not found: {cand}")
    roots = allowed_io_roots()
    if not any(_is_within(resolved, root) for root in roots):
        raise ValueError(
            "Image path is outside allowed directories. Set VISUALOCEAN_ALLOWED_IO_DIR to permit another folder."
        )
    if resolved.stat().st_size > max_bytes:
        raise ValueError(f"Image file exceeds {max_bytes // (1024 * 1024)} MiB safety limit")
    return resolved


def validate_write_html_path(raw_path: str | Path) -> Path:
    """Validate an HTML output path passed to `vo_v6_assemble` against allowed roots, extension, and package protection."""
    cand = _validate_path_chars(raw_path)
    if cand.suffix.lower() not in HTML_ALLOWED_EXTS:
        raise ValueError(f"Output path must end with .html or .htm, got '{cand.suffix}'")
    if cand.exists() and cand.is_symlink():
        raise ValueError("Refusing to write through a symlink")
    resolved = cand.resolve(strict=False)
    roots = allowed_io_roots()
    if not any(_is_within(resolved, root) for root in roots):
        raise ValueError(
            "Output HTML path is outside allowed directories. Set VISUALOCEAN_ALLOWED_IO_DIR to permit another folder."
        )
    if _is_within(resolved, _PACKAGE_ROOT):
        rel = resolved.relative_to(_PACKAGE_ROOT)
        if rel.parts and rel.parts[0] in _PROTECTED_SUBDIRS:
            raise ValueError(f"Refusing to write assembled HTML into protected package directory '{rel.parts[0]}'")
    return resolved


def open_image_rgb_safe(
    path: Path | str,
    *,
    max_pixels: int = SAFE_MAX_IMAGE_PIXELS,
    exif_transpose: bool = False,
) -> Image.Image:
    """Open an image while enforcing a strict pixel-count ceiling against decompression bombs."""
    prev_limit = Image.MAX_IMAGE_PIXELS
    if prev_limit is None or prev_limit > max_pixels:
        Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        with Image.open(path) as raw_im:
            w, h = raw_im.size
            if w <= 0 or h <= 0 or w * h > max_pixels:
                raise Image.DecompressionBombError(
                    f"Image size {w}x{h} ({w * h} px) exceeds safety limit of {max_pixels} pixels"
                )
            im = ImageOps.exif_transpose(raw_im) if exif_transpose else raw_im
            return im.convert("RGB")
    finally:
        Image.MAX_IMAGE_PIXELS = prev_limit


def escape_inline_script_json(json_text: str) -> str:
    """Escape sequences that could terminate or corrupt an inline HTML <script> block."""
    return (
        json_text
        .replace("</", "<\\/")
        .replace("<!--", "<\\!--")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def has_script_close_tag(js_code: str) -> bool:
    """Detect raw </script> tags inside module JS that would break out of inline script blocks."""
    return bool(_SCRIPT_CLOSE_RE.search(js_code or ""))
