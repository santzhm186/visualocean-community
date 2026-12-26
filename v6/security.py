"""VisualOcean V6.2 — Security helpers: output sanitization, path boundaries, and safe image/script handling."""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Callable

from PIL import Image, ImageOps

IMAGE_ALLOWED_EXTS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})
IMAGE_ALLOWED_FORMATS: frozenset[str] = frozenset({"PNG", "JPEG", "WEBP", "BMP"})
_IMAGE_ALLOWED_FORMATS_TUPLE: tuple[str, ...] = ("PNG", "JPEG", "WEBP", "BMP")
HTML_ALLOWED_EXTS: frozenset[str] = frozenset({".html", ".htm"})
TOKENS_ALLOWED_EXTS: frozenset[str] = frozenset({".json"})
CODE_SCAN_ALLOWED_EXTS: frozenset[str] = frozenset({
    ".html", ".htm", ".css", ".scss", ".sass", ".less",
    ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx",
    ".vue", ".svelte", ".astro",
    ".gd", ".gdshader", ".tscn", ".tres", ".godot",
    ".cs", ".shader", ".glsl", ".wgsl", ".hlsl", ".frag", ".vert",
    ".py", ".rs", ".json", ".svg", ".xml", ".yaml", ".yml", ".toml",
})
CODE_SCAN_SKIP_DIRS: frozenset[str] = frozenset({
    ".git", "node_modules", ".venv", "venv", "__pycache__", ".godot",
    "dist", "build", ".next", "target", ".pytest_cache", ".mypy_cache",
})
MAX_REFLECT_IMAGE_BYTES: int = 64 * 1024 * 1024
MAX_CODE_SCAN_FILE_BYTES: int = 512 * 1024
MAX_CODE_SCAN_FILES: int = 160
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
    Otherwise permit the current working directory, host workspace roots (`VISUALOCEAN_WORKSPACE_DIR`),
    the OS temporary directory, and `VISUALOCEAN_ROOT`.
    """
    raw = os.environ.get("VISUALOCEAN_ALLOWED_IO_DIR", "").strip()
    if raw:
        roots = [Path(part).expanduser().resolve() for part in raw.split(os.pathsep) if part.strip()]
        if roots:
            return roots
    roots = [Path.cwd().resolve(), Path(tempfile.gettempdir()).resolve()]
    raw_ws = os.environ.get("VISUALOCEAN_WORKSPACE_DIR", "").strip()
    if raw_ws:
        for part in raw_ws.split(os.pathsep):
            if part.strip():
                roots.append(Path(part).expanduser().resolve())
    env_root = os.environ.get("VISUALOCEAN_ROOT", "").strip()
    if env_root:
        roots.append(Path(env_root).expanduser().resolve())
    # Allow read-only access to Godot's standard user:// screenshot directory via allowed_read_roots() only.
    seen: set[Path] = set()
    uniq: list[Path] = []
    for r in roots:
        if r not in seen:
            seen.add(r)
            uniq.append(r)
    return uniq


def allowed_write_roots() -> list[Path]:
    """Return resolved filesystem roots allowed for MCP file writes and code scans."""
    return allowed_io_roots()


def allowed_read_roots() -> list[Path]:
    """Return resolved filesystem roots allowed for read-only image reflection inputs."""
    roots = list(allowed_write_roots())
    if not os.environ.get("VISUALOCEAN_ALLOWED_IO_DIR", "").strip():
        appdata = os.environ.get("APPDATA", "").strip()
        if appdata:
            godot_ud = Path(appdata) / "Godot" / "app_userdata"
            if godot_ud.exists():
                resolved_gd = godot_ud.resolve()
                if resolved_gd not in roots:
                    roots.append(resolved_gd)
    return roots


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
    roots = allowed_read_roots()
    if not any(_is_within(resolved, root) for root in roots):
        raise ValueError(
            "Image path is outside allowed directories. Set VISUALOCEAN_ALLOWED_IO_DIR to permit another folder."
        )
    if resolved.stat().st_size > max_bytes:
        raise ValueError(f"Image file exceeds {max_bytes // (1024 * 1024)} MiB safety limit")
    prev_limit = Image.MAX_IMAGE_PIXELS
    if prev_limit is None or prev_limit > SAFE_MAX_IMAGE_PIXELS:
        Image.MAX_IMAGE_PIXELS = SAFE_MAX_IMAGE_PIXELS
    try:
        with Image.open(resolved, formats=_IMAGE_ALLOWED_FORMATS_TUPLE) as raw_im:
            fmt = str(raw_im.format or "").upper()
            if fmt not in IMAGE_ALLOWED_FORMATS:
                raise ValueError(
                    f"Unsupported image format '{fmt}'; allowed formats: {sorted(IMAGE_ALLOWED_FORMATS)}"
                )
            w, h = raw_im.size
            if w <= 0 or h <= 0 or w * h > SAFE_MAX_IMAGE_PIXELS:
                raise Image.DecompressionBombError(
                    f"Image size {w}x{h} ({w * h} px) exceeds safety limit of {SAFE_MAX_IMAGE_PIXELS} pixels"
                )
    except Image.UnidentifiedImageError as exc:
        raise ValueError(
            f"Unsupported or unrecognized image format for '{resolved.name}'; allowed formats: {sorted(IMAGE_ALLOWED_FORMATS)}"
        ) from exc
    finally:
        Image.MAX_IMAGE_PIXELS = prev_limit
    return resolved


def validate_write_html_path(raw_path: str | Path) -> Path:
    """Validate an HTML output path passed to `vo_v6_assemble` against allowed roots, extension, and package protection."""
    cand = _validate_path_chars(raw_path)
    if cand.suffix.lower() not in HTML_ALLOWED_EXTS:
        raise ValueError(f"Output path must end with .html or .htm, got '{cand.suffix}'")
    if cand.exists() and cand.is_symlink():
        raise ValueError("Refusing to write through a symlink")
    resolved = cand.resolve(strict=False)
    roots = allowed_write_roots()
    if not any(_is_within(resolved, root) for root in roots):
        raise ValueError(
            "Output HTML path is outside allowed directories. Set VISUALOCEAN_ALLOWED_IO_DIR to permit another folder."
        )
    if _is_within(resolved, _PACKAGE_ROOT):
        rel = resolved.relative_to(_PACKAGE_ROOT)
        if rel.parts and rel.parts[0] in _PROTECTED_SUBDIRS:
            raise ValueError(f"Refusing to write assembled HTML into protected package directory '{rel.parts[0]}'")
    return resolved


def validate_write_tokens_path(raw_path: str | Path) -> Path:
    """Validate a design-tokens `.json` output path against allowed roots, extension, symlink, and package protection."""
    cand = _validate_path_chars(raw_path)
    if cand.suffix.lower() not in TOKENS_ALLOWED_EXTS:
        raise ValueError(f"Tokens output path must end with .json, got '{cand.suffix}'")
    if cand.is_symlink():
        raise ValueError("Refusing to write design tokens through a symlink")
    resolved = cand.resolve(strict=False)
    roots = allowed_write_roots()
    if not any(_is_within(resolved, root) for root in roots):
        raise ValueError(
            "Tokens output path is outside allowed directories. Set VISUALOCEAN_ALLOWED_IO_DIR to permit another folder."
        )
    if _is_within(resolved, _PACKAGE_ROOT):
        rel = resolved.relative_to(_PACKAGE_ROOT)
        if rel.parts and rel.parts[0] in _PROTECTED_SUBDIRS:
            raise ValueError(f"Refusing to write design tokens into protected package directory '{rel.parts[0]}'")
    return resolved


def validate_read_code_paths(
    raw_paths: list[str | Path],
    *,
    max_files: int = MAX_CODE_SCAN_FILES,
    max_file_bytes: int = MAX_CODE_SCAN_FILE_BYTES,
    on_skip: Callable[[Path, str], None] | None = None,
) -> list[Path]:
    """Validate code scan paths, optionally reporting exclusions without changing the return type."""
    if not isinstance(raw_paths, (list, tuple)) or not raw_paths:
        raise ValueError("code_paths must be a non-empty list of file or directory paths")
    roots = allowed_write_roots()
    collected: list[Path] = []
    seen: set[Path] = set()
    truncated = False

    def _skip(fp: Path, reason: str) -> None:
        if on_skip is not None:
            on_skip(fp, reason)

    def _walk_error(exc: OSError) -> None:
        _skip(Path(exc.filename or "."), "unreadable")

    def _add_file(fp: Path) -> None:
        nonlocal truncated
        if fp.is_symlink():
            _skip(fp, "symlink")
            return
        resolved_fp = fp.resolve(strict=True)
        if resolved_fp in seen or not resolved_fp.is_file():
            return
        if resolved_fp.suffix.lower() not in CODE_SCAN_ALLOWED_EXTS:
            return
        if not any(_is_within(resolved_fp, r) for r in roots):
            raise ValueError(
                "Code scan path is outside allowed directories. Set VISUALOCEAN_ALLOWED_IO_DIR to permit another folder."
            )
        if resolved_fp.stat().st_size > max_file_bytes:
            _skip(fp, "too_large")
        elif len(collected) >= max_files:
            truncated = True
            _skip(fp, "file_limit")
        else:
            seen.add(resolved_fp)
            collected.append(resolved_fp)

    for raw in raw_paths:
        cand = _validate_path_chars(raw)
        if cand.is_symlink():
            raise ValueError("Symlink code paths are not allowed")
        resolved = cand.resolve(strict=True)
        if not any(_is_within(resolved, r) for r in roots):
            raise ValueError(
                "Code scan path is outside allowed directories. Set VISUALOCEAN_ALLOWED_IO_DIR to permit another folder."
            )
        if resolved.is_file():
            if resolved.suffix.lower() not in CODE_SCAN_ALLOWED_EXTS:
                raise ValueError(f"Unsupported code file extension '{resolved.suffix}'")
            _add_file(resolved)
        elif resolved.is_dir():
            if truncated:
                _skip(resolved, "file_limit")
                continue
            for dirpath, dirnames, filenames in os.walk(resolved, onerror=_walk_error, followlinks=False):
                included = []
                for name in sorted(dirnames):
                    if name in CODE_SCAN_SKIP_DIRS:
                        continue
                    if Path(dirpath, name).is_symlink():
                        _skip(Path(dirpath, name), "symlink")
                    else:
                        included.append(name)
                dirnames[:] = included
                for fn in sorted(filenames):
                    p = Path(dirpath, fn)
                    if p.suffix.lower() in CODE_SCAN_ALLOWED_EXTS:
                        try:
                            _add_file(p)
                        except OSError:
                            _skip(p, "unreadable")
                        if truncated:
                            break
                if truncated:
                    break
        else:
            raise FileNotFoundError(f"Code scan path not found: {cand}")
    return collected


def open_image_rgb_safe(
    path: Path | str,
    *,
    max_pixels: int = SAFE_MAX_IMAGE_PIXELS,
    exif_transpose: bool = False,
) -> Image.Image:
    """Open an image while enforcing container format whitelist and a strict pixel-count ceiling."""
    prev_limit = Image.MAX_IMAGE_PIXELS
    if prev_limit is None or prev_limit > max_pixels:
        Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        with Image.open(path, formats=_IMAGE_ALLOWED_FORMATS_TUPLE) as raw_im:
            fmt = str(raw_im.format or "").upper()
            if fmt not in IMAGE_ALLOWED_FORMATS:
                raise ValueError(
                    f"Unsupported image format '{fmt}'; allowed formats: {sorted(IMAGE_ALLOWED_FORMATS)}"
                )
            w, h = raw_im.size
            if w <= 0 or h <= 0 or w * h > max_pixels:
                raise Image.DecompressionBombError(
                    f"Image size {w}x{h} ({w * h} px) exceeds safety limit of {max_pixels} pixels"
                )
            im = ImageOps.exif_transpose(raw_im) if exif_transpose else raw_im
            return im.convert("RGB")
    except Image.UnidentifiedImageError as exc:
        raise ValueError(
            f"Unsupported or unrecognized image format for '{Path(path).name}'; allowed formats: {sorted(IMAGE_ALLOWED_FORMATS)}"
        ) from exc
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
