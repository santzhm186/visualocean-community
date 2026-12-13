"""Recheck the V4 asset manifest and remove cross-source duplicates."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import hashlib
import logging
import os
from pathlib import Path
import sqlite3
import stat

from build_manifest import OUTPUT_DIR, write_json
from db import DB_PATH, STAGING_ROOT, _connect


LOG = logging.getLogger(__name__)
LITERARY = "literary_imagined"
LIVED = "lived_reality"
BAND_LIMIT = 2_000
STAGING_SUFFIXES = {".zip", ".mkv", ".mp4", ".mov", ".parquet"}
LARGE_FILE_BYTES = 10 * 1024**2


def present_file(path):
    try:
        info = os.stat(path)
    except (OSError, ValueError, TypeError):
        return False
    return stat.S_ISREG(info.st_mode) and info.st_size > 0


def visual_quality(row):
    lived = row["source_medium"] == LIVED
    dimensions = row["width"], row["height"]
    blur, mean, deviation = row["blur_score"], row["brightness_mean"], row["brightness_std"]
    if not all(value is not None for value in (*dimensions, blur, mean, deviation)):
        return False
    width, height = dimensions
    aspect = row["aspect_ratio"]
    return (
        min(dimensions) >= (256 if lived else 300)
        and blur >= (35.0 if lived else 40.0)
        and 0.35 <= width / height <= 2.85
        and (aspect is None or 0.35 <= aspect <= 2.85)
        and (10 if lived else 12) <= mean <= 245
        and deviation >= (12 if lived else 14)
    )


def initial_status(row):
    path = row["local_path"]
    if not present_file(path):
        return "rejected_missing"
    if row["source_medium"] != LITERARY:
        return "kept" if visual_quality(row) else "rejected_quality"
    try:
        length = len(Path(path).read_text(encoding="utf-8-sig").strip())
    except OSError:
        return "rejected_missing"
    except UnicodeError:
        return "rejected_quality"
    return "kept" if length >= 40 else "rejected_quality"


def parse_dhash(value):
    try:
        number = int(value, 16)
    except (ValueError, TypeError):
        return None
    return number if 0 <= number < 2**64 else None


def bands(value):
    return tuple((value >> shift) & 0xFFFF for shift in (0, 16, 32, 48))


def reject_near_duplicates(visual, status, threshold):
    """Process best-first using only surviving hashes in four band indexes."""
    unique = {}
    fingerprints = []
    frequencies = [Counter() for _ in range(4)]
    for row in visual:
        asset_id = row["asset_id"]
        value = parse_dhash(row["dhash64"])
        if value is None:
            continue
        if value in unique:
            status[asset_id] = "rejected_dup"
            continue
        unique[value] = asset_id
        chunks = bands(value)
        fingerprints.append((asset_id, value, chunks))
        for frequency, chunk in zip(frequencies, chunks):
            frequency[chunk] += 1

    oversized = [{chunk for chunk, count in frequency.items() if count > BAND_LIMIT}
                 for frequency in frequencies]
    if threshold:
        indexes = [defaultdict(list) for _ in range(4)]
        for asset_id, value, chunks in fingerprints:
            buckets = [index[chunk] for index, chunk, skip in zip(indexes, chunks, oversized)
                       if chunk not in skip]
            if any((value ^ candidate).bit_count() <= threshold
                   for bucket in buckets for candidate in bucket):
                status[asset_id] = "rejected_dup"
                continue
            for bucket in buckets:
                bucket.append(value)
    return sum(map(len, oversized))


def prefilter(connection, threshold):
    rows = connection.execute("""
        SELECT asset_id, local_path, source_medium, source_name, width, height, sha256, dhash64,
               blur_score, brightness_mean, brightness_std, aspect_ratio, prefilter_status
          FROM assets
         ORDER BY asset_id
    """).fetchall()
    status, recovered_shas = {}, {}
    visual, literary = [], []
    for row in rows:
        asset_id = row["asset_id"]
        status[asset_id] = initial_status(row)
        if status[asset_id] != "kept":
            continue
        if not row["sha256"]:
            try:
                with open(row["local_path"], "rb") as stream:
                    recovered_shas[asset_id] = hashlib.file_digest(stream, "sha256").hexdigest()
            except OSError:
                status[asset_id] = "rejected_missing"
                continue
        (literary if row["source_medium"] == LITERARY else visual).append(row)

    visual.sort(key=lambda row: (
        -row["blur_score"] * min(row["width"], row["height"]), row["asset_id"]
    ))
    seen = set()
    for group in (visual, literary):
        for row in group:
            asset_id = row["asset_id"]
            digest = (row["sha256"] or recovered_shas[asset_id]).lower()
            if digest in seen:
                status[asset_id] = "rejected_dup"
            else:
                seen.add(digest)
    oversized = reject_near_duplicates(
        (row for row in visual if status[row["asset_id"]] == "kept"), status, threshold
    )

    connection.executemany(
        "UPDATE assets SET prefilter_status = ? WHERE asset_id = ?",
        ((status[row["asset_id"]], row["asset_id"]) for row in rows
         if status[row["asset_id"]] != row["prefilter_status"]),
    )
    connection.executemany(
        "UPDATE assets SET sha256 = ? WHERE asset_id = ?",
        ((digest, asset_id) for asset_id, digest in recovered_shas.items()),
    )
    grouped = Counter((row["source_medium"], row["source_name"], status[row["asset_id"]]) for row in rows)
    return {
        "assets": len(rows),
        "hamming_thresh": threshold,
        "oversized_bands": oversized,
        "by_status": dict(Counter(status.values())),
        "breakdown": [
            {"source_medium": medium, "source_name": source, "prefilter_status": state, "count": count}
            for (medium, source, state), count in sorted(grouped.items())
        ],
    }


def clean_staging(root):
    root = root.absolute()
    if root.is_junction() or root.is_symlink() or root.resolve() != root:
        raise ValueError(f"Staging root must not redirect outside {root}")
    removed, reclaimed, errors = 0, 0, []
    for directory, subdirectories, files in root.walk(follow_symlinks=False):
        subdirectories[:] = [
            name for name in subdirectories
            if not (directory / name).is_junction() and not (directory / name).is_symlink()
        ]
        for name in files:
            candidate = directory / name
            if candidate.suffix.lower() not in STAGING_SUFFIXES:
                continue
            try:
                info = candidate.lstat()
                if not stat.S_ISREG(info.st_mode) or info.st_size < LARGE_FILE_BYTES:
                    continue
                if not candidate.resolve(strict=True).is_relative_to(root):
                    continue
                candidate.unlink()
            except OSError as error:
                LOG.warning("Could not remove %s: %s", candidate, error)
                errors.append(str(error))
                continue
            removed += 1
            reclaimed += info.st_size
    LOG.info("Staging cleanup removed %s files and reclaimed %.3f GB", removed, reclaimed / 10**9)
    return {"files_removed": removed, "bytes_reclaimed": reclaimed, "errors": errors}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-staging", action="store_true")
    parser.add_argument("--hamming-thresh", type=int, default=5)
    args = parser.parse_args(argv)
    if not 0 <= args.hamming_thresh <= 64:
        parser.error("--hamming-thresh must be between 0 and 64")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not DB_PATH.is_file():
        parser.exit(1, f"Asset DB is missing: {DB_PATH}\n")
    with closing(_connect(DB_PATH)) as connection, connection:
        connection.row_factory = sqlite3.Row
        connection.execute("BEGIN IMMEDIATE")
        report = prefilter(connection, args.hamming_thresh)
    if args.clean_staging:
        report["staging_cleanup"] = clean_staging(STAGING_ROOT)
    write_json(OUTPUT_DIR / "prefilter_report.json", report)
    LOG.info("Prefilter status: %s", report["by_status"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
