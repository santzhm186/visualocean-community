"""Build VisualOcean Windows One-Click release packages (both Lite & WithMemory variants).

In a checkout, stage new release files before building. Without Git metadata,
build only from a clean, trusted source archive.

Examples:
  # 1. Lite (no memory bundle pre-installed; ~1 MB, users download/import any memory pack on demand):
  python packaging/build_windows.py --variant lite --out dist/v6.4.0/stage-lite

  # 2. WithMemory (pre-bundles a verified character ZIP, e.g. B1_27yr_V6.4.zip or B1_20yr_V6.2.zip):
  python packaging/build_windows.py dist/v6.4.0/B1_27yr_V6.4.zip --character B1_27yr --out dist/v6.4.0/stage-b1-27yr
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from v6.install_bundle import install, resolve_character_name

PLUGIN = "plugins/dsh-visual-ocean"
INCLUDED_PLUGINS = (
    "plugins/dsh-visual-ocean/",
    "plugins/antigravity-visualocean/",
    "plugins/cursor-visualocean/",
    "plugins/pi-visualocean/",
)
RUNTIME = {"v5", "phase2", "phase4", "pelican_svg_trial", "v4_train", "v4_pipeline"}
TOP = {
    "LICENSE", "CHANGELOG.md", "SECURITY.md", "THIRD_PARTY_NOTICES.md",
    "pyproject.toml", "requirements.txt", "ocean_kernel.py", "dual_ocean.py", "memory_v4.py",
}


def _source_names(root: Path) -> list[str]:
    if (root / ".git").exists():
        # Use the index for membership and the working tree for content. A failed
        # Git command must never switch a checkout to directory discovery.
        tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=root)
        names = set(tracked.decode("utf-8").split("\0")) - {""}
    else:
        print(
            "Warning: no Git metadata. Build only from a clean source archive. "
            "Local files in release directories may be included.",
            file=sys.stderr,
        )
        names = set(TOP)
        names.add("v6/ui/visualocean_app.html")
        names.update(path.relative_to(root).as_posix() for path in (root / "v6").glob("*.py"))
        for directory in (*RUNTIME, "packaging/windows", *INCLUDED_PLUGINS):
            for path in (root / directory).rglob("*"):
                rel = path.relative_to(root)
                if any(p.startswith(".") or p in {"__pycache__", "node_modules"} for p in rel.parts):
                    continue
                if path.name == "LICENSE" or path.suffix in {
                    ".py", ".npz", ".js", ".ts", ".json", ".yml", ".md", ".mdc",
                    ".txt", ".svg", ".ps1", ".bat",
                }:
                    names.add(rel.as_posix())
    return sorted(name for name in names if (root / name).is_file())


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(4 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", nargs="?", type=Path, default=None, help="Optional pinned character ZIP (required for --variant with-memory)")
    parser.add_argument("--variant", choices=["with-memory", "lite"], default=None, help="Package variant: with-memory or lite (auto-inferred if bundle is omitted)")
    parser.add_argument("--character", default="B1_27yr", help="Character ID matching `bundle` (e.g. B1_27yr or B1_20yr)")
    parser.add_argument("--out", type=Path, required=True, help="Use a fresh staging directory")
    args = parser.parse_args()

    variant = args.variant or ("with-memory" if args.bundle is not None else "lite")
    if variant == "with-memory" and args.bundle is None:
        raise SystemExit("--variant with-memory requires a pinned character ZIP path")

    all_files = _source_names(ROOT)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    meta = json.loads((ROOT / PLUGIN / "package.json").read_text(encoding="utf-8"))
    version = meta["visualoceanVersion"]

    if variant == "lite":
        folder_name = f"VisualOcean-{version}-Windows-OneClick-Lite"
    else:
        cid = resolve_character_name(args.character)
        folder_name = f"VisualOcean-{version}-Windows-OneClick-{cid}"

    folder = out / folder_name
    (folder / "characters_v6").mkdir(parents=True, exist_ok=True)
    if variant == "with-memory":
        assert args.bundle is not None
        install(args.bundle, folder / "characters_v6", character=args.character)

    for name in all_files:
        rel = Path(name)
        if name.startswith("packaging/windows/"):
            dest = folder / rel.relative_to("packaging/windows")
        elif (
            name in TOP
            or rel.parts[0] in RUNTIME
            or name == "v6/ui/visualocean_app.html"
            or (rel.parent == Path("v6") and rel.suffix == ".py")
            or (
                any(name.startswith(pref) for pref in INCLUDED_PLUGINS)
                and "/test/" not in name
                and "/artifacts/" not in name
            )
        ):
            dest = folder / rel
        else:
            continue
        if (ROOT / rel).resolve() != ROOT / rel:
            raise ValueError(f"Release source cannot be a redirected path: {name}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, dest)

    npm = shutil.which("npm.cmd" if sys.platform == "win32" else "npm")
    if not npm:
        raise SystemExit("npm is required to build the release")
    plugin = folder / PLUGIN
    result = subprocess.check_output(
        [npm, "pack", "--json", "--offline", "--ignore-scripts", "--pack-destination", str(out)],
        cwd=plugin,
        encoding="utf-8",
    )
    info, = json.loads(result)
    if info["version"] != meta["version"] or info["name"] != meta["name"]:
        raise ValueError("Unexpected plugin identity")
    tgz = out / f"{meta['name']}-{version}.tgz"
    (out / info["filename"]).rename(tgz)
    (plugin / "artifacts").mkdir(exist_ok=True)
    shutil.copyfile(tgz, plugin / "artifacts" / tgz.name)

    zip_path = out / f"{folder_name}.zip"
    compress_lvl = 1 if variant == "with-memory" else 6
    with ZipFile(zip_path, "x", ZIP_DEFLATED, compresslevel=compress_lvl) as archive:
        for member in sorted(folder.rglob("*")):
            if member.is_file():
                archive.write(member, member.relative_to(out))
    sha = _sha256_file(zip_path)
    (out / f"{zip_path.name}.sha256").write_text(f"{sha}  {zip_path.name}\n", encoding="utf-8")
    print(f"Built {zip_path.name} ({zip_path.stat().st_size / 1048576:.2f} MiB) | SHA256={sha}")


if __name__ == "__main__":
    main()

