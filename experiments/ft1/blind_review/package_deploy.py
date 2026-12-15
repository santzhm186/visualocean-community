"""Build zero-key v3 deployment tarball for tinxie.art/ft1/ & hncszqt.art/ft1/.

Contains:
  - server.py (v3: single-click UX, async queue, IP-hash rate limit, 7-day cutoff)
  - data/trials_public.json (.webp URLs, zero arm/run_id/key data)
  - images/<16hex>.webp (178 full-res 1280x800 WebP for zoom)
  - thumbs/<16hex>.webp (178 fast 640x400 WebP for mobile/card display, ~20 KB each)
"""

from __future__ import annotations

import json
import tarfile
import tempfile
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
OUT_TAR = Path(r"C:\Users\Samst\.gemini\antigravity\brain\73ae90e8-acaf-4a64-afb8-96bad500c965\scratch\ft1-deploy-v3.tar.gz")


def main() -> None:
    pub_raw = (DATA_DIR / "trials_public.json").read_text(encoding="utf-8")
    pub_webp = pub_raw.replace(".png", ".webp")
    key_data = json.loads((DATA_DIR / "trials_key.json").read_text(encoding="utf-8"))
    image_map: dict[str, str] = key_data["image_map"]

    with tempfile.TemporaryDirectory(prefix="ft1_pkg_v3_") as td:
        stage = Path(td)
        (stage / "data").mkdir()
        (stage / "images").mkdir()
        (stage / "thumbs").mkdir()
        (stage / "server.py").write_bytes((HERE / "server.py").read_bytes())
        (stage / "data" / "trials_public.json").write_text(pub_webp, encoding="utf-8")

        tot_img, tot_th = 0, 0
        for oid_png, src_path in image_map.items():
            oid_webp = oid_png.replace(".png", ".webp")
            im = Image.open(src_path).convert("RGB")
            dst_full = stage / "images" / oid_webp
            im.save(dst_full, "WEBP", quality=90, method=4)
            tot_img += dst_full.stat().st_size

            th = im.resize((640, 400), Image.Resampling.LANCZOS)
            dst_th = stage / "thumbs" / oid_webp
            th.save(dst_th, "WEBP", quality=82, method=4)
            tot_th += dst_th.stat().st_size

        with tarfile.open(OUT_TAR, "w:gz") as tf:
            tf.add(stage / "server.py", arcname="server.py")
            tf.add(stage / "data" / "trials_public.json", arcname="data/trials_public.json")
            for f in sorted((stage / "images").iterdir()):
                tf.add(f, arcname=f"images/{f.name}")
            for f in sorted((stage / "thumbs").iterdir()):
                tf.add(f, arcname=f"thumbs/{f.name}")

    print(
        f"Packaged {len(image_map)} full WebP ({tot_img/1024/1024:.2f} MB) + "
        f"640px thumbs ({tot_th/1024/1024:.2f} MB, avg {tot_th/len(image_map)/1024:.1f} KB) -> "
        f"{OUT_TAR} ({OUT_TAR.stat().st_size/1024/1024:.2f} MB)"
    )


if __name__ == "__main__":
    main()
