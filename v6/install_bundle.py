"""Install a SHA-256-verified, pickle-free V6.2.2 character bundle from Releases or a local archive."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import stat
import tempfile
from urllib.error import HTTPError
from urllib.request import urlopen
import zipfile

from ._cli import utf8_output
from .bundle_io import SAFE_BUNDLE_FILES
from .contracts_v6 import ALPHA11_CHARS_V6_DIR

RELEASE_TAG = "v6.2.2"
CHARACTER = "B1_V6.2"
URL = f"https://github.com/santzhm186/visualocean-community/releases/download/{RELEASE_TAG}/{CHARACTER}.zip"
SHA256 = "094d9bcd053dbc63d61ef865d65a7df336cc6a8b462cd8917018636283415d1e"
FILES: tuple[str, ...] = SAFE_BUNDLE_FILES + ("v6_manifest.json", "LICENSE", "B1.md")

MAX_ARCHIVE_BYTES: int = 160 * 1024 * 1024
MAX_MEMBER_EXTRACTED_BYTES: int = 200 * 1024 * 1024
MAX_TOTAL_EXTRACTED_BYTES: int = 512 * 1024 * 1024


def _is_zip_symlink(info: zipfile.ZipInfo) -> bool:
    mode = info.external_attr >> 16
    return stat.S_ISLNK(mode)


def _extract_member_bounded(
    z: zipfile.ZipFile,
    member_path: str,
    dest_path: Path,
    *,
    max_member_bytes: int,
    remaining_total: int,
) -> int:
    info = z.getinfo(member_path)
    if _is_zip_symlink(info):
        raise ValueError(f"Refusing symlink entry inside archive: {member_path}")
    if info.is_dir():
        raise ValueError(f"Expected file entry inside archive: {member_path}")
    if info.file_size > max_member_bytes or info.file_size > remaining_total:
        raise ValueError(f"Archive member exceeds safety extraction limit: {member_path}")
    written = 0
    with z.open(info, "r") as src, dest_path.open("xb") as dest:
        while True:
            chunk = src.read(1024 * 1024)
            if not chunk:
                break
            written += len(chunk)
            if written > max_member_bytes or written > remaining_total:
                raise ValueError(f"Decompressed stream exceeds safety limit (possible zip bomb): {member_path}")
            dest.write(chunk)
    return written


def install(archive: Path | None = None, root: Path = ALPHA11_CHARS_V6_DIR) -> Path:
    """Verify the entire archive SHA-256 before parsing it, with zip-slip/symlink/zip-bomb guards."""
    if len(SHA256) != 64 or any(c not in "0123456789abcdef" for c in SHA256.lower()):
        raise ValueError(
            "Bundle SHA-256 is not finalized for this unreleased build yet. "
            "Use the tagged release or convert a local bundle with `python -m v6.convert_bundle`."
        )
    root = root.expanduser().resolve()
    target = root / CHARACTER
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"{target} already exists. Pick a new VISUALOCEAN_CHARS_V6_DIR to reinstall.")
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".install-", dir=root) as scratch:
        local = Path(scratch) / "download.zip"
        source = archive.open("rb") if archive else urlopen(URL, timeout=120)
        digest = hashlib.sha256()
        with source, local.open("xb") as out:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
                out.write(chunk)
                if out.tell() > MAX_ARCHIVE_BYTES:
                    raise ValueError("Unexpected archive size")
        if digest.hexdigest() != SHA256.lower():
            raise ValueError(f"SHA-256 mismatch. Download the archive from the {RELEASE_TAG} release.")
        bundle = Path(scratch) / CHARACTER
        bundle.mkdir()
        remaining = MAX_TOTAL_EXTRACTED_BYTES
        with zipfile.ZipFile(local) as z:
            for name in FILES:
                if "/" in name or "\\" in name or name in ("", ".", ".."):
                    raise ValueError(f"Unsafe bundle member name: {name!r}")
                written = _extract_member_bounded(
                    z,
                    f"{CHARACTER}/{name}",
                    bundle / name,
                    max_member_bytes=MAX_MEMBER_EXTRACTED_BYTES,
                    remaining_total=remaining,
                )
                remaining -= written
        meta = json.loads((bundle / "v6_manifest.json").read_text(encoding="utf-8"))
        if meta.get("char_id") != CHARACTER:
            raise ValueError("Unexpected character ID")
        bundle.rename(target)
    return target


def main() -> int:
    utf8_output()
    parser = argparse.ArgumentParser(description=f"Install the official {CHARACTER} bundle ({RELEASE_TAG}) after checking SHA-256")
    parser.add_argument("--archive", type=Path, help=f"Local {CHARACTER}.zip downloaded from release {RELEASE_TAG}")
    args = parser.parse_args()
    try:
        target = install(args.archive)
    except HTTPError as exc:
        parser.error(
            f"Download returned HTTP {exc.code}. If access requires sign-in, download {URL} "
            f"from your browser and use --archive {CHARACTER}.zip."
        )
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))
    print(f"Verified {SHA256}\nInstalled {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
