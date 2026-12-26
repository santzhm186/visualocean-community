"""Install SHA-256-verified, pickle-free V6.2 character bundles from Releases or local archives."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import stat
import tempfile
from typing import Any
from urllib.error import HTTPError
from urllib.request import urlopen
import zipfile

from ._cli import utf8_output
from .bundle_io import SAFE_BUNDLE_FILES
from .contracts_v6 import ALPHA11_CHARS_V6_DIR

REPO_BASE_URL = "https://github.com/santzhm186/visualocean-community/releases/download"
RELEASE_TAG = "v6.4.0"

V64_EXTRA_FILES: tuple[str, ...] = (
    "v63_scene_extensions.safetensors",
    "v63_scene_extensions.json.gz",
    "v64_seven_eye_entities.safetensors",
    "v64_seven_eye_entities.json.gz",
)


def _bundle_entry(
    short_id: str,
    release_tag: str,
    sha256: str,
    name_en: str,
    name_zh: str,
    *,
    suffix: str = "V6.2",
    extra_files: tuple[str, ...] = (),
    max_archive_bytes: int | None = None,
    max_member_bytes: int | None = None,
    max_total_bytes: int | None = None,
) -> dict[str, Any]:
    char_id = f"{short_id}_{suffix}"
    doc_file = f"{short_id}.md"
    entry: dict[str, Any] = {
        "id": short_id,
        "character": char_id,
        "release_tag": release_tag,
        "url": f"{REPO_BASE_URL}/{release_tag}/{char_id}.zip",
        "sha256": sha256,
        "files": SAFE_BUNDLE_FILES + extra_files + ("v6_manifest.json", "LICENSE", doc_file),
        "doc_file": doc_file,
        "name_en": name_en,
        "name_zh": name_zh,
    }
    if max_archive_bytes is not None:
        entry["max_archive_bytes"] = max_archive_bytes
    if max_member_bytes is not None:
        entry["max_member_bytes"] = max_member_bytes
    if max_total_bytes is not None:
        entry["max_total_bytes"] = max_total_bytes
    return entry


# Source-pinned SHA-256 registry for all 18 official pickle-free character bundles
# (16 initial 10-year V6.2 bundles + B1_20yr_V6.2 20-year bundle + B1_27yr_V6.4 27-year seven-eye bundle).
# B1_V6.2 preserves its exact v6.2.2 release archive and checksum unchanged.
BUNDLES: dict[str, dict[str, Any]] = {
    entry["character"]: entry
    for entry in (
        _bundle_entry("B1", "v6.2.2", "094d9bcd053dbc63d61ef865d65a7df336cc6a8b462cd8917018636283415d1e", "Mountain Wind", "山野逐风"),
        _bundle_entry("B2", "v6.2.3", "30b8ddfd67bad7c934f00ffddede29f3891fee002f67bba0732122dc4becdeb5", "Campfire", "营火探险"),
        _bundle_entry("B3", "v6.2.3", "bebb952f6c2e853e1c08478a6f04b3d7c41644aaa881ca9e06862793681cc3ba", "Clockwork", "拆装机械"),
        _bundle_entry("B4", "v6.2.3", "23474317bbf63dfcaac075a686f95c8462fa1449df3de0ab5aac25a734ddb467", "Street Motion", "街头穿行"),
        _bundle_entry("B5", "v6.2.3", "b6e44ee38c70deab357e3f9a91b93df9340f476010a24183265c0ebb475bf9d4", "Old Courtyards", "古建寻幽"),
        _bundle_entry("B6", "v6.2.3", "1c99717b7cc444a514b7e680aa2f8d4bd124f9bee2f9511850524850f4f105a6", "Star Machines", "星海机甲"),
        _bundle_entry("B7", "v6.2.3", "d937970dba3ca6e088e0777722c496ef0590f72352f21e10a038665ec29dfd17", "Sword Tales", "剑影奇谭"),
        _bundle_entry("B8", "v6.2.3", "52f5777aa9dc672145968f72cd92f1dc2d0155f30741687d5535fb0594c532ef", "Midnight Sky", "午夜观测"),
        _bundle_entry("G1", "v6.2.3", "64031118533e675f61694a84e51a090dd38042400adffbe523f9e96c4f8cc01d", "Greenhouse", "晴日花房"),
        _bundle_entry("G2", "v6.2.3", "16107c4b3d34506eb2057b56ccda703b57c7c99e272e8696bd7f09933e82c83b", "Coast Road", "海风旅途"),
        _bundle_entry("G3", "v6.2.3", "1e00d00918c9e4aae7a7820aa2f3364fff16b95242808eb003264b61576f31bc", "Market Days", "烟火市集"),
        _bundle_entry("G4", "v6.2.3", "7f7e4eb90a03535bf8df09d8e37386af0c3cd60ef7fb8e18b0b3bf2288a40239", "Modern Gallery", "摩登画廊"),
        _bundle_entry("G5", "v6.2.3", "ab965830e2d43d96acfb49b2c3ad89e9904c6fb2a2e6f79d88faebd00328948f", "Picture Books", "童话绘本"),
        _bundle_entry("G6", "v6.2.3", "4759b6f9c933f42359444ce8c3b5b6c1cee1851e64769c80408c2c0f6662dbf5", "Rain Garden", "青瓦园林"),
        _bundle_entry("G7", "v6.2.3", "1f3953a34eab612b196b21cee9bc95b6252a340b278108293cebc454572e92b8", "Stage Lights", "星梦剧场"),
        _bundle_entry("G8", "v6.2.3", "2fd312d956e77ffbc6e1d07861a8be6a2b43707399eb7ea8cdfedf62a5d87082", "Dusk Cinema", "暮夜影院"),
        _bundle_entry("B1_20yr", "v6.2.3.1", "2ac4593f5112a7d5be625880052a664fca4c01b3197f107c3723b57faceb6419", "Mountain Wind (20yr)", "山野逐风（20岁成长版）"),
        _bundle_entry(
            "B1_27yr",
            "v6.4.0",
            "d314c93f90b7b6151529d55b6e370db361a6a362039e653e1d7fb350cdbd0aea",
            "Mountain Wind (27yr V6.4 Seven-Eye)",
            "山野逐风（27岁七眼完全体）",
            suffix="V6.4",
            extra_files=V64_EXTRA_FILES,
            max_archive_bytes=1800 * 1024 * 1024,
            max_member_bytes=1200 * 1024 * 1024,
            max_total_bytes=2200 * 1024 * 1024,
        ),
    )
}

_SHORT_TO_CHAR: dict[str, str] = {entry["id"].upper(): char_id for char_id, entry in BUNDLES.items()}

# Backward-compatible defaults (B1_V6.2)
CHARACTER = "B1_V6.2"
URL = BUNDLES[CHARACTER]["url"]
SHA256 = BUNDLES[CHARACTER]["sha256"]
FILES: tuple[str, ...] = BUNDLES[CHARACTER]["files"]

MAX_ARCHIVE_BYTES: int = 160 * 1024 * 1024
MAX_MEMBER_EXTRACTED_BYTES: int = 200 * 1024 * 1024
MAX_TOTAL_EXTRACTED_BYTES: int = 512 * 1024 * 1024


def resolve_character_name(name: str | None) -> str:
    """Resolve a shorthand (`B2`) or full (`B2_V6.2`) official bundle identifier."""
    if not name or not str(name).strip():
        return CHARACTER
    raw = str(name).strip()
    if raw in BUNDLES:
        return raw
    upper = raw.upper()
    if upper in _SHORT_TO_CHAR:
        return _SHORT_TO_CHAR[upper]
    for cid in BUNDLES:
        if cid.upper() == upper:
            return cid
    valid = ", ".join(_SHORT_TO_CHAR.keys())
    raise ValueError(f"Unknown official character bundle {name!r}. Choose one of: {valid} (or <ID>_V6.2).")


def _get_bundle_spec(character: str | None) -> tuple[str, str, str, str, tuple[str, ...]]:
    cid = resolve_character_name(character)
    spec = BUNDLES[cid]
    # Preserve module-level override compatibility for default CHARACTER (e.g. unit tests monkeypatching SHA256/URL/FILES)
    if cid == CHARACTER:
        return cid, spec["release_tag"], URL, SHA256, FILES
    return cid, spec["release_tag"], spec["url"], spec["sha256"], spec["files"]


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


def install(
    archive: Path | None = None,
    root: Path = ALPHA11_CHARS_V6_DIR,
    *,
    character: str | None = None,
) -> Path:
    """Verify the entire archive SHA-256 before parsing it, with zip-slip/symlink/zip-bomb guards."""
    char_id, tag, url, expected_sha, files = _get_bundle_spec(character)
    if len(expected_sha) != 64 or any(c not in "0123456789abcdef" for c in expected_sha.lower()):
        raise ValueError(
            f"Bundle SHA-256 is not finalized for {char_id}. "
            "Use a tagged release or convert a local bundle with `python -m v6.convert_bundle`."
        )
    root = root.expanduser().resolve()
    target = root / char_id
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"{target} already exists. Pick a new VISUALOCEAN_CHARS_V6_DIR to reinstall.")
    root.mkdir(parents=True, exist_ok=True)
    spec = BUNDLES[char_id]
    max_arch = int(spec.get("max_archive_bytes") or MAX_ARCHIVE_BYTES)
    max_memb = int(spec.get("max_member_bytes") or MAX_MEMBER_EXTRACTED_BYTES)
    max_tot = int(spec.get("max_total_bytes") or MAX_TOTAL_EXTRACTED_BYTES)
    with tempfile.TemporaryDirectory(prefix=".install-", dir=root) as scratch:
        local = Path(scratch) / "download.zip"
        source = archive.open("rb") if archive else urlopen(url, timeout=300)
        digest = hashlib.sha256()
        with source, local.open("xb") as out:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
                out.write(chunk)
                if out.tell() > max_arch:
                    raise ValueError("Unexpected archive size")
        if digest.hexdigest() != expected_sha.lower():
            raise ValueError(f"SHA-256 mismatch for {char_id}. Download the archive from the {tag} release.")
        bundle = Path(scratch) / char_id
        bundle.mkdir()
        remaining = max_tot
        with zipfile.ZipFile(local) as z:
            for name in files:
                if "/" in name or "\\" in name or name in ("", ".", ".."):
                    raise ValueError(f"Unsafe bundle member name: {name!r}")
                written = _extract_member_bounded(
                    z,
                    f"{char_id}/{name}",
                    bundle / name,
                    max_member_bytes=max_memb,
                    remaining_total=remaining,
                )
                remaining -= written
        meta = json.loads((bundle / "v6_manifest.json").read_text(encoding="utf-8"))
        if meta.get("char_id") != char_id:
            raise ValueError(f"Unexpected character ID: {meta.get('char_id')!r} != {char_id!r}")
        bundle.rename(target)
    return target


def install_all(
    root: Path = ALPHA11_CHARS_V6_DIR,
    *,
    archive_dir: Path | None = None,
) -> tuple[list[Path], list[str]]:
    """Install all official bundles in the registry (currently 18), skipping any already present in `root`."""
    resolved_root = root.expanduser().resolve()
    installed: list[Path] = []
    skipped: list[str] = []
    for char_id in BUNDLES:
        if (resolved_root / char_id).exists():
            skipped.append(char_id)
            continue
        archive_path: Path | None = None
        if archive_dir is not None:
            candidate = archive_dir / f"{char_id}.zip"
            if not candidate.is_file():
                raise FileNotFoundError(f"Missing local archive for {char_id}: {candidate}")
            archive_path = candidate
        installed.append(install(archive=archive_path, root=resolved_root, character=char_id))
    return installed, skipped


def format_bundle_table(root: Path = ALPHA11_CHARS_V6_DIR) -> str:
    resolved_root = root.expanduser().resolve()
    lines = [f"Official VisualOcean V6.4 / V6.2 Character Bundles (target dir: {resolved_root}):"]
    for char_id, entry in BUNDLES.items():
        status = "installed" if (resolved_root / char_id).is_dir() else "available"
        lines.append(
            f"  {entry['id']:<8s}  {char_id:<14s}  [{status:<9s}]  {entry['release_tag']:<8s}  "
            f"{entry['name_en']} / {entry['name_zh']}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    utf8_output()
    parser = argparse.ArgumentParser(
        description="Install one or all official SHA-256-verified V6.4 / V6.2 character bundles"
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all official character bundles and their local installation status",
    )
    parser.add_argument(
        "--character",
        "-c",
        default="",
        help="Official bundle ID to install (e.g. B1..B8, G1..G8, B1_20yr, B1_27yr, or B1_27yr_V6.4; default: B1_V6.2)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Install all official character bundles (skipping any already installed)",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        help="Local <ID>_V6.4.zip or <ID>_V6.2.zip downloaded from GitHub Releases",
    )
    parser.add_argument(
        "--archive-dir",
        type=Path,
        help="Directory containing local official bundle ZIP archives (<ID>_V6.4.zip / <ID>_V6.2.zip, used with --all)",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=ALPHA11_CHARS_V6_DIR,
        help="Target parent directory for installed character bundles",
    )
    args = parser.parse_args(argv)

    if args.list:
        print(format_bundle_table(args.root))
        return 0

    if args.all:
        if args.archive:
            parser.error("Use --archive-dir (not --archive) together with --all.")
        try:
            installed, skipped = install_all(root=args.root, archive_dir=args.archive_dir)
        except HTTPError as exc:
            parser.error(f"Download returned HTTP {exc.code}. Try downloading the release zips manually and using --archive-dir.")
        except (OSError, ValueError, zipfile.BadZipFile) as exc:
            parser.error(str(exc))
        for target in installed:
            cid = target.name
            print(f"Verified {BUNDLES[cid]['sha256']}\nInstalled {target}")
        if skipped:
            print(f"Skipped already installed ({len(skipped)}): {', '.join(skipped)}")
        return 0

    try:
        char_id, tag, url, expected_sha, _ = _get_bundle_spec(args.character or None)
        target = install(args.archive, root=args.root, character=char_id)
    except HTTPError as exc:
        parser.error(
            f"Download returned HTTP {exc.code}. If access requires sign-in, download {url} "
            f"from your browser and use --character {char_id} --archive {char_id}.zip."
        )
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))
    print(f"Verified {expected_sha}\nInstalled {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
