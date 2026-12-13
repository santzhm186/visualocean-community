"""Install the verified B1 archive from the release or a local download."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.error import HTTPError
from urllib.request import urlopen
import zipfile

from .contracts_v6 import ALPHA11_CHARS_V6_DIR
from ._cli import utf8_output

CHARACTER = "B1_V6.2"
URL = "https://github.com/santzhm186/visualocean-community/releases/download/v6.2.1/B1_V6.2.zip"
SHA256 = "7c977bc24c3814d8ad92766bfb027cc5cd9f26a67eb6c6fa16af1dea007be285"
FILES = ("v6_scene_ocean.pkl.gz", "v6_entity_spatial.pkl.gz", "v6_bchain_fp16.pt",
         "v6_manifest.json", "LICENSE", "B1.md")


def install(archive: Path | None = None, root: Path = ALPHA11_CHARS_V6_DIR) -> Path:
    """Verify the entire archive before parsing it. Never replace an installed character."""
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
                if out.tell() > 100 * 1024 * 1024:
                    raise ValueError("Unexpected B1 archive size")
        if digest.hexdigest() != SHA256:
            raise ValueError("SHA-256 mismatch. Download the B1 archive from the v6.2.1 release.")
        bundle = Path(scratch) / CHARACTER
        bundle.mkdir()
        with zipfile.ZipFile(local) as z:
            for name in FILES:
                with z.open(f"{CHARACTER}/{name}") as src, (bundle / name).open("xb") as dest:
                    shutil.copyfileobj(src, dest)
        meta = json.loads((bundle / "v6_manifest.json").read_text(encoding="utf-8"))
        if meta["char_id"] != CHARACTER:
            raise ValueError("Unexpected character ID")
        bundle.rename(target)
    return target


def main() -> int:
    utf8_output()
    parser = argparse.ArgumentParser(description="Install the official B1 V6.2 bundle after checking SHA-256")
    parser.add_argument("--archive", type=Path, help="Local B1_V6.2.zip downloaded from release v6.2.1")
    args = parser.parse_args()
    try:
        target = install(args.archive)
    except HTTPError as exc:
        parser.error(f"Download returned HTTP {exc.code}. If access requires sign-in, download {URL} "
                     "from your browser and use --archive B1_V6.2.zip.")
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))
    print(f"Verified {SHA256}\nInstalled {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
