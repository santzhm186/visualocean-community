"""Build zero-key v3 deployment tarball for tinxie.art/ft1/ & hncszqt.art/ft1/.

Contains:
  - server.py (v3: single-click UX, async queue, IP-hash rate limit, 7-day cutoff)
  - data/trials_public.json (.webp URLs, zero arm/run_id/key data)
  - images/<16hex>.webp (178 full-res 1280x800 WebP for zoom)
  - thumbs/<16hex>.webp (178 fast 640x400 WebP for mobile/card display, ~20 KB each)
"""

from __future__ import annotations

import json
import os
import tarfile
import tempfile
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("DATA_DIR") or (HERE / "data"))
OUT_TAR = Path(os.environ.get("FT1_DEPLOY_TAR") or (HERE / "ft1-deploy-v3.tar.gz"))


def main() -> None:
    pub_raw = (DATA_DIR / "trials_public.json").read_text(encoding="utf-8")
    pub_webp = pub_raw.replace(".png", ".webp")
    key_path = DATA_DIR / "trials_key.json"
    if not key_path.is_file():
        raise SystemExit("Missing private trials_key.json. Run build_blind_trials.py or set DATA_DIR to the matching bank.")
    key_data = json.loads(key_path.read_text(encoding="utf-8"))
    trials = json.loads(pub_raw)["trials"]
    if set(key_data["trials_key"]) != set(trials):
        raise SystemExit("The public trials and private key belong to different banks.")
    # The private map can also contain runs excluded by the leakage audit.
    referenced = set()
    for t in trials.values():
        groups = ([t["left_images"], t["right_images"]] if t["kind"] == "pairwise"
                  else [o["images"] for o in t["options"]])
        referenced.update(Path(i["url"]).name for group in groups for i in group)
    if not referenced or not referenced.issubset(key_data["image_map"]):
        raise SystemExit("Missing image mapping for the public trial bank.")
    image_map = {i: key_data["image_map"][i] for i in sorted(referenced)}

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
