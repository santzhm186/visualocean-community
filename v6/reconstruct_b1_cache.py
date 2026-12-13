"""VisualOcean V6.0 — Crash-Safe Sharded V6 3D+Entity Cache Builder for B1 Lineage (41,830 Images).

Extracts the exact 41,830 unique images experienced by `B1` across its 120-month life,
runs `V6Perceptual3DEngine` in GPU batches, and flushes atomic NVMe shards (`shard_XXXX.npz` +
`shard_XXXX.meta.json`) every `shard_size` images so the job can resume cleanly from any crash
or interruption with zero duplicate work.
"""

from __future__ import annotations

import os
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sqlite3
import sys
from time import perf_counter
from typing import Any

import torch

sys.dont_write_bytecode = True
ALPHA11_ROOT = Path(os.environ.get("VISUALOCEAN_ROOT") or Path(__file__).resolve().parent.parent)
if str(ALPHA11_ROOT) not in sys.path:
    sys.path.insert(0, str(ALPHA11_ROOT))

from v5.contracts import DEFAULT_SQLITE_DB
from v5.export_lightweight import load_v5_ocean
from v6.cache_v6 import V6FeatureCache, V6ShardWriter
from v6.contracts_v6 import ALPHA11_OUTPUTS_V6_DIR, V6_CACHE_DIR, ensure_v6_dirs
from v6.perceptual_3d import V6Perceptual3DEngine


def export_b1_asset_manifest(manifest_path: Path) -> list[dict[str, Any]]:
    """Build deterministic ordered list of all unique visual assets in B1's 120-month lineage."""
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    o = load_v5_ocean(ALPHA11_ROOT / "characters_v5" / "B1" / "v5_ocean.pkl")
    vh = list(getattr(o, "visual_history", []))

    con = sqlite3.connect(DEFAULT_SQLITE_DB, timeout=30)
    path_map = dict(con.execute("SELECT asset_id, local_path FROM assets WHERE local_path IS NOT NULL").fetchall())
    con.close()

    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    for aid, month, med_idx, is_cold in vh:
        s_aid = str(aid)
        if s_aid in seen:
            continue
        lpath = path_map.get(s_aid)
        if not lpath or not Path(lpath).exists():
            continue
        seen.add(s_aid)
        rows.append(
            {
                "asset_id": s_aid,
                "path": str(lpath),
                "first_month": int(month),
                "medium_idx": int(med_idx),
                "is_cold": bool(is_cold),
            }
        )

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--shard-size", type=int, default=500)
    parser.add_argument("--marigold-res", type=int, default=384)
    parser.add_argument("--sparse-grid", type=int, default=8)
    parser.add_argument("--max-entities", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0, help="Optional cap for smoke test (0=all 41830)")
    parser.add_argument("--start-idx", type=int, default=0, help="Inclusive start index into manifest (for multi-GPU)")
    parser.add_argument("--end-idx", type=int, default=0, help="Exclusive end index into manifest (0=end)")
    parser.add_argument("--shard-offset", type=int, default=0, help="Base shard ID offset (avoids multi-GPU collisions)")
    parser.add_argument("--tag", type=str, default="GPU0", help="Worker label for logs")
    args = parser.parse_args()

    ensure_v6_dirs()
    cache_dir = V6_CACHE_DIR / "b1_41830"
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = ALPHA11_OUTPUTS_V6_DIR / "b1_41830_asset_manifest.json"
    all_rows = export_b1_asset_manifest(manifest_path)
    if args.limit > 0:
        all_rows = all_rows[: args.limit]
    end_i = args.end_idx if args.end_idx > 0 else len(all_rows)
    slice_rows = all_rows[args.start_idx : end_i]

    existing = V6FeatureCache(cache_dir)
    pending = [r for r in slice_rows if r["asset_id"] not in existing]
    next_shard_id = int(args.shard_offset)
    for mp in cache_dir.glob("shard_*.meta.json"):
        sid = int(mp.stem.split(".")[0].split("_")[1])
        if args.shard_offset <= sid < args.shard_offset + 4000:
            next_shard_id = max(next_shard_id, sid + 1)

    print(
        f"[V6 Cache:{args.tag}] Slice [{args.start_idx}:{end_i}] ({len(slice_rows)}) | "
        f"Already cached: {len(slice_rows)-len(pending)} | Pending: {len(pending)} | Next shard: {next_shard_id}",
        flush=True,
    )
    if not pending:
        print("[V6 Cache] 100% complete! Nothing left to extract.", flush=True)
        return

    engine = V6Perceptual3DEngine(
        device="cuda",
        marigold_res=args.marigold_res,
        max_entities=args.max_entities,
        sparse_grid_side=args.sparse_grid,
    )
    import transformers
    transformers.utils.logging.set_verbosity_error()
    print(f"[V6 Cache] Engine ready (marigold_res={args.marigold_res}, sparse_grid={args.sparse_grid}, bs={args.batch_size})", flush=True)

    t0 = perf_counter()
    writer = V6ShardWriter(cache_dir, shard_id=next_shard_id)
    processed = 0
    errors = 0

    for start in range(0, len(pending), args.batch_size):
        chunk = pending[start : start + args.batch_size]
        paths = [r["path"] for r in chunk]
        try:
            pks = engine.parse_batch(paths)
            for rec, pk in zip(chunk, pks):
                writer.add(rec["asset_id"], pk)
                processed += 1
        except Exception as batch_exc:
            # Fallback to single-image isolation so one corrupt JPEG never kills a batch
            print(f"  [WARN] batch {start} failed ({batch_exc}), falling back per-image...", flush=True)
            for rec in chunk:
                try:
                    pk = engine.parse_batch([rec["path"]])[0]
                    writer.add(rec["asset_id"], pk)
                    processed += 1
                except Exception as exc:
                    errors += 1
                    print(f"  [ERR] skipped {rec['asset_id']}: {exc}", flush=True)

        if len(writer.records) >= args.shard_size:
            writer.flush()
            next_shard_id += 1
            writer = V6ShardWriter(cache_dir, shard_id=next_shard_id)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elapsed = perf_counter() - t0
            spi = elapsed / max(1, processed)
            rem_h = (len(pending) - processed) * spi / 3600.0
            print(
                f"  [V6 Cache:{args.tag}] {len(slice_rows) - len(pending) + processed}/{len(slice_rows)} "
                f"(+{processed} this run, err={errors}) | {spi:.3f} s/img | ETA: {rem_h:.2f}h",
                flush=True,
            )

    if writer.records:
        writer.flush()

    elapsed = perf_counter() - t0
    print(
        f"[V6 Cache] FINISHED +{processed} images (err={errors}) in {elapsed/60:.1f} min ({elapsed/max(1,processed):.3f} s/img)",
        flush=True,
    )


if __name__ == "__main__":
    main()
