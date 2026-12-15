"""Build a self-contained, zero-key deployment tarball for https://hncszqt.art/ft1/.

Contains ONLY:
  - server.py
  - data/trials_public.json (rewritten to .webp URLs; zero arm/run_id/key data)
  - images/<16hex>.webp (178 full-resolution 1280x800 WebP screenshots, quality=90)
"""

from __future__ import annotations

import json
import tarfile
import tempfile
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
OUT_TAR = Path(r"C:\Users\Samst\.gemini\antigravity\brain\73ae90e8-acaf-4a64-afb8-96bad500c965\scratch\ft1-deploy.tar.gz")


def main() -> None:
    pub_raw = (DATA_DIR / "trials_public.json").read_text(encoding="utf-8")
    pub_webp = pub_raw.replace(".png", ".webp")
    key_data = json.loads((DATA_DIR / "trials_key.json").read_text(encoding="utf-8"))
    image_map: dict[str, str] = key_data["image_map"]

    with tempfile.TemporaryDirectory(prefix="ft1_pkg_") as td:
        stage = Path(td)
        (stage / "data").mkdir()
        (stage / "images").mkdir()
        (stage / "server.py").write_bytes((HERE / "server.py").read_bytes())
        (stage / "data" / "trials_public.json").write_text(pub_webp, encoding="utf-8")

        total_webp = 0
        for oid_png, src_path in image_map.items():
            oid_webp = oid_png.replace(".png", ".webp")
            im = Image.open(src_path).convert("RGB")
            dst = stage / "images" / oid_webp
            im.save(dst, "WEBP", quality=90, method=4)
            total_webp += dst.stat().st_size

        with tarfile.open(OUT_TAR, "w:gz") as tf:
            tf.add(stage / "server.py", arcname="server.py")
            tf.add(stage / "data" / "trials_public.json", arcname="data/trials_public.json")
            for f in sorted((stage / "images").iterdir()):
                tf.add(f, arcname=f"images/{f.name}")

    print(f"Packaged {len(image_map)} WebP images ({total_webp/1024/1024:.2f} MB) -> {OUT_TAR} ({OUT_TAR.stat().st_size/1024/1024:.2f} MB)")


if __name__ == "__main__":
    main()
