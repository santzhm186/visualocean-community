"""Build the static FT-1 78-run interactive gallery bundle for hncszqt.art/ft1/."""
from __future__ import annotations

import gzip
import json
import re
import shutil
import sys
import tarfile
from pathlib import Path

from PIL import Image

VO_SITE_LIB = Path(r"E:\忆海\visualocean-site\qa\font-speed\lib")
if VO_SITE_LIB.is_dir():
    sys.path.insert(0, str(VO_SITE_LIB))
import brotli

REPO_FT1 = Path(r"E:\忆海\visualocean-release\experiments\ft1")
RUNS_ROOT = Path(r"C:\Users\Samst\ft1_runs")
SHOTS_ROOT = RUNS_ROOT / "_screenshots"
GALLERY_DIR = REPO_FT1 / "gallery"
DIST_DIR = GALLERY_DIR / "dist"
TAR_PATH = GALLERY_DIR / "ft1-gallery.tar.gz"

PRIVATE_RE = re.compile(
    r"(?i)file:///|(?:^|[\s'\"(])[a-z]:[/\\]|/Users/|Samst|(?:127\.0\.0\.1|localhost):\d+"
)

TASK_META = {
    "T1": ("专注计时器", "Focus Timer", "Web UI"),
    "T2": ("家庭记账看板", "Household Budget", "Web UI"),
    "T3": ("鱼缸", "Aquarium", "2D Canvas"),
    "T4": ("书房书架", "Study Bookshelf", "SVG"),
    "T5": ("桌面工作台", "Desk Workspace", "Three.js 3D"),
    "T6": ("地铁站台", "Subway Platform", "Three.js 3D"),
    "T7": ("黑胶播放器（复现题）", "Vinyl Player (Replication)", "Web Audio"),
}

ANOMALIES = {
    "r072": {
        "tag_zh": "交付缺失（路径拼写）",
        "tag_en": "Missing file (path typo)",
        "detail": "模型在执行时将 70.9 KB 页面误写至同级目录 072/index.html 而非 r072/index.html；按预注册零人工干预原则保持缺失状态并计为功能未通过。",
    },
    "r022": {
        "tag_zh": "MCP 冷启动超时",
        "tag_en": "MCP cold-start timeout",
        "detail": "Step 1 发生 30 秒 MCP 初始化超时（iso_ok=false），后续仍生成了完整可运行的 91.6 KB Three.js 地铁站台场景。",
    },
    "r015": {
        "tag_zh": "页面含品牌字样",
        "tag_en": "Brand text leakage",
        "detail": "页面标题栏渲染了 'Visual Ocean · Desk Study 01' 字样；在画廊中完整保留原作供公开检视，在历史盲评配对分析中已按规剔除。",
    },
}


def precompress(path: Path) -> None:
    raw = path.read_bytes()
    gz_bytes = gzip.compress(raw, compresslevel=9, mtime=0)
    br_bytes = brotli.compress(raw, quality=11, mode=brotli.MODE_TEXT)
    assert gzip.decompress(gz_bytes) == raw
    assert brotli.decompress(br_bytes) == raw
    path.with_name(path.name + ".gz").write_bytes(gz_bytes)
    path.with_name(path.name + ".br").write_bytes(br_bytes)


def build() -> None:
    if DIST_DIR.exists():
        shutil.rmtree(DIST_DIR)
    for sub in ("data", "thumbs", "shots", "works", "vendor"):
        (DIST_DIR / sub).mkdir(parents=True, exist_ok=True)

    prompts_raw = json.loads((REPO_FT1 / "prompts.json").read_text(encoding="utf-8"))
    per_run = json.loads((REPO_FT1 / "analysis" / "phase3_per_run_metrics.json").read_text(encoding="utf-8"))
    aggregate = json.loads((REPO_FT1 / "analysis" / "phase3_aggregate_metrics.json").read_text(encoding="utf-8"))
    phase5 = json.loads((REPO_FT1 / "analysis" / "phase5_stats.json").read_text(encoding="utf-8"))

    tasks_out = {}
    for tid, t in prompts_raw["tasks"].items():
        zh, en, mod = TASK_META[tid]
        tasks_out[tid] = {
            "id": tid,
            "title_zh": zh,
            "title_en": en,
            "modality": t["modality"],
            "modality_label": mod,
            "needs_three_vendor": bool(t.get("needs_three_vendor")),
            "body": t["body"],
        }

    # Copy shared offline Three.js vendor once
    vendor_src = REPO_FT1 / "vendor"
    for fname in ("three.module.js", "OrbitControls.js", "LICENSE"):
        dst = DIST_DIR / "vendor" / fname
        shutil.copy2(vendor_src / fname, dst)
        if fname.endswith(".js"):
            precompress(dst)

    runs_out = []
    shot_total = 0
    work_total = 0

    for row in sorted(per_run, key=lambda r: r["run_id"]):
        rid = row["run_id"]
        src_html = RUNS_ROOT / rid / "index.html"
        has_html = src_html.is_file()
        work_url = None
        if has_html:
            dst_dir = DIST_DIR / "works" / rid
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst_html = dst_dir / "index.html"
            shutil.copy2(src_html, dst_html)
            work_url = f"./works/{rid}/index.html"
            work_total += 1

        # Convert all multi-state PNG screenshots to 640x400 thumbs + 1280x800 full WebP
        shots_out = []
        sdir = SHOTS_ROOT / rid
        if sdir.is_dir():
            for png in sorted(sdir.glob("*.png")):
                stem = png.stem
                thumb_rel = f"./thumbs/{rid}_{stem}.webp"
                shot_rel = f"./shots/{rid}_{stem}.webp"
                with Image.open(png) as im:
                    im_rgb = im.convert("RGB")
                    # Full 1280x800 WebP
                    im_rgb.save(DIST_DIR / "shots" / f"{rid}_{stem}.webp", "WEBP", quality=88, method=4)
                    # Crisp 640x400 thumbnail WebP
                    thumb = im_rgb.resize((640, 400), Image.Resampling.LANCZOS)
                    thumb.save(DIST_DIR / "thumbs" / f"{rid}_{stem}.webp", "WEBP", quality=80, method=4)
                shots_out.append({"stem": stem, "thumb": thumb_rel, "shot": shot_rel})
                shot_total += 1

        conceive_query = row.get("conceive_query") or ""
        # Strip any accidental Windows paths if present in conceive_query
        conceive_query = re.sub(r"[A-Za-z]:\\[^\s'\"]+", "[path]", conceive_query)

        runs_out.append({
            "run_id": rid,
            "task_id": row["task_id"],
            "arm": row["arm"],
            "rep": row["rep"],
            "iso_ok": bool(row["iso_ok"]),
            "index_exists": has_html,
            "index_bytes": row["index_bytes"] if has_html else 0,
            "timed_out": bool(row["timed_out"]),
            "elapsed_sec": row["elapsed_sec"],
            "steps": row["steps"],
            "total_tokens": row["total_tokens"],
            "output_tokens": row["output_tokens"],
            "func_ok": bool(row["func_ok"]),
            "page_errors": row["page_errors"],
            "vo_call_count": row["vo_call_count"],
            "conceive_calls": row["conceive_calls"],
            "recall_entity_calls": row["recall_entity_calls"],
            "spatial_prior_calls": row["spatial_prior_calls"],
            "layer_recall_calls": row["layer_recall_calls"],
            "reflect_calls": row["reflect_calls"],
            "query_style_words": row.get("query_style_words") or [],
            "conceive_query": conceive_query,
            "conceive_palette": row.get("conceive_palette") or [],
            "html_unique_colors": row.get("html_unique_colors") or 0,
            "palette_adopted": row.get("palette_adopted") or 0,
            "palette_total": row.get("palette_total") or 0,
            "palette_adoption_rate": row.get("palette_adoption_rate"),
            "dom6": row.get("dom6") or [],
            "shot_luma": row.get("shot_luma"),
            "shot_warm_ab": row.get("shot_warm_ab"),
            "work_url": work_url,
            "shots": shots_out,
            "anomaly": ANOMALIES.get(rid),
        })

    # Compact public-only Phase 5 interim snapshot (strip submission UUIDs)
    p5_primary = phase5["primary_filtered"]
    p5_public = {
        "submissions_total": p5_primary["submissions_total"],
        "submissions_kept": p5_primary["submissions_kept"],
        "unique_reviewers_kept": p5_primary["unique_reviewers_kept"],
        "pairwise": p5_primary["pairwise"],
        "odd_one_out": p5_primary["odd_one_out"],
    }

    gallery_data = {
        "version": "ft1-gallery-v1",
        "tasks": tasks_out,
        "runs": runs_out,
        "metrics": {
            "aggregate": aggregate,
            "phase5_snapshot": p5_public,
        },
    }

    data_json = json.dumps(gallery_data, ensure_ascii=False, separators=(",", ":"))
    leak = PRIVATE_RE.search(data_json)
    if leak:
        raise ValueError(f"Private path/token leaked in gallery_data.json: {leak.group(0)!r}")

    data_path = DIST_DIR / "data" / "gallery_data.json"
    data_path.write_text(data_json, encoding="utf-8")
    precompress(data_path)

    tpl = (GALLERY_DIR / "template.html").read_text(encoding="utf-8")
    leak_html = PRIVATE_RE.search(tpl)
    if leak_html:
        raise ValueError(f"Private path/token leaked in template.html: {leak_html.group(0)!r}")
    index_path = DIST_DIR / "index.html"
    index_path.write_text(tpl, encoding="utf-8")
    precompress(index_path)

    # Create deployment tarball (contents rooted at . so extracting into site/ft1/ works directly)
    with tarfile.open(TAR_PATH, "w:gz") as tf:
        for p in sorted(DIST_DIR.rglob("*")):
            if p.is_file():
                rel = p.relative_to(DIST_DIR).as_posix()
                info = tf.gettarinfo(str(p), arcname=rel)
                info.uid = 0
                info.gid = 0
                info.uname = "root"
                info.gname = "root"
                info.mode = 0o644
                with p.open("rb") as fh:
                    tf.addfile(info, fh)

    total_bytes = sum(p.stat().st_size for p in DIST_DIR.rglob("*") if p.is_file())
    print(f"Built FT-1 Gallery in {DIST_DIR}")
    print(f"  Runs: {len(runs_out)} (playable HTML: {work_total}, missing: {len(runs_out) - work_total})")
    print(f"  Screenshots converted: {shot_total} pairs (thumbs + full WebP)")
    print(f"  gallery_data.json: {data_path.stat().st_size:,} B (br: {data_path.with_name('gallery_data.json.br').stat().st_size:,} B)")
    print(f"  index.html: {index_path.stat().st_size:,} B (br: {index_path.with_name('index.html.br').stat().st_size:,} B)")
    print(f"  Total dist size: {total_bytes / 1048576:.2f} MB | Tarball: {TAR_PATH.stat().st_size / 1048576:.2f} MB")


if __name__ == "__main__":
    build()
