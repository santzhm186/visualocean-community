"""Build from a Git checkout and a local, pinned character ZIP. Requires npm and runtime dependencies.

Example: python packaging/build_windows.py dist/v6.2.3.1/B1_20yr_V6.2.zip --out dist/stage
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from v6.install_bundle import install

PLUGIN = "plugins/dsh-visual-ocean"
RUNTIME = {"v5", "phase2", "phase4", "pelican_svg_trial", "v4_pipeline", "v4_train"}
TOP = {"LICENSE", "CHANGELOG.md", "SECURITY.md", "THIRD_PARTY_NOTICES.md", "pyproject.toml",
       "requirements.txt", "ocean_kernel.py", "dual_ocean.py", "memory_v4.py"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="Use a fresh staging directory")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    meta = json.loads((ROOT / PLUGIN / "package.json").read_text(encoding="utf-8"))
    version = meta["visualoceanVersion"]
    folder = out / f"VisualOcean-{version}-Windows-OneClick"
    install(args.bundle, folder / "characters_v6", character="B1_20yr")
    names = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode("utf-8")
    for name in filter(None, names.split("\0")):
        rel = Path(name)
        if name.startswith("packaging/windows/"):
            dest = folder / rel.relative_to("packaging/windows")
        elif (name in TOP or rel.parts[0] in RUNTIME or name == "v6/ui/visualocean_app.html"
              or (rel.parent == Path("v6") and rel.suffix == ".py")
              or (name.startswith(PLUGIN + "/") and not name.startswith(PLUGIN + "/test/"))):
            dest = folder / rel
        else:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, dest)

    npm = shutil.which("npm.cmd" if sys.platform == "win32" else "npm")
    if not npm:
        raise SystemExit("npm is required to build the release")
    # Pack only the curated release files, never local development artifacts.
    plugin = folder / PLUGIN
    result = subprocess.check_output(
        [npm, "pack", "--json", "--offline", "--ignore-scripts", "--pack-destination", str(out)],
        cwd=plugin, encoding="utf-8",
    )
    info, = json.loads(result)
    if info["version"] != meta["version"] or info["name"] != meta["name"]:
        raise ValueError("Unexpected plugin identity")
    tgz = out / f"{meta['name']}-{version}.tgz"
    (out / info["filename"]).rename(tgz)
    (plugin / "artifacts").mkdir()
    shutil.copyfile(tgz, plugin / "artifacts" / tgz.name)
    with ZipFile(out / (folder.name + ".zip"), "x", ZIP_DEFLATED, compresslevel=6) as archive:
        for member in sorted(folder.rglob("*")):
            if member.is_file():
                archive.write(member, member.relative_to(out))
    print(f"Built release in {out}")


if __name__ == "__main__":
    main()
