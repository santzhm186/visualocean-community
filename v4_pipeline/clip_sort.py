"""Resume offline SigLIP2 image embeddings, enrich tags, and fill V4 pools."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing, contextmanager, nullcontext
from datetime import datetime, timezone
import json
import logging
from math import isfinite
import os
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from audit_manifest import read_jsonl
from build_manifest import MEDIA, OUTPUT_DIR, TIERS, write_json
from db import ASSETS_ROOT, DB_PATH, _connect
from prefilter import LITERARY, LIVED


LOG = logging.getLogger(__name__)
MODEL_ID = "google/siglip2-base-patch16-224"
HF_CACHE = Path(os.environ.get("HF_HUB_CACHE") or (Path.home() / ".cache" / "huggingface" / "hub"))
CACHE_DIR = ASSETS_ROOT / "_clip_cache"
EMBED_FILE = "siglip2_img_embeds.npy"
IDS_FILE = "siglip2_img_ids.json"
DIM = 768
CHECKPOINT_ROWS = 8_192
COLD = "cold_pool_L3"
PASSES = 10
TAG_MARGIN = 0.045
ROLE_ORDER = {"interest_tilt": 0, "cross_encounter": 0, "gender_consensus": 1, "common_daily": 2}
LENS_HINTS = {
    "night": "at night", "day": "in daylight", "dusk_dawn": "at dawn or dusk",
    "wide": "wide shot", "closeup": "close-up view",
    "solo": "one person alone", "group": "people together",
    "minimal_neat": "few objects, arranged neatly", "lively_dense": "many objects in view",
}
CORE_OBJECTS = (
    "person", "hand", "table", "chair", "door", "window", "wall", "floor", "bed",
    "book", "paper", "pencil", "bottle", "cup", "bowl", "plate", "spoon", "bag",
    "shirt", "shoe", "clock", "lamp", "shelf", "box", "basket", "bicycle", "car",
    "bus", "building", "tree", "grass", "flower", "rock", "cloud", "dog", "cat",
)
ASSIGNMENT_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS pool_assignments (
      asset_id TEXT PRIMARY KEY,
      asset_pool_id TEXT NOT NULL,
      source_medium TEXT NOT NULL,
      sim_score REAL,
      rank_in_pool INTEGER,
      assigned_at TEXT
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_pa_pool ON pool_assignments(asset_pool_id)",
    "CREATE INDEX IF NOT EXISTS idx_pa_medium ON pool_assignments(source_medium)",
)


class SigLIP:
    def __init__(self, device):
        from transformers import AutoModel, AutoProcessor

        self.device = torch.device(device)
        self.gpu = self.device.type == "cuda"
        if self.gpu and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this Python environment")
        options = {"cache_dir": str(HF_CACHE)}
        self.processor = AutoProcessor.from_pretrained(MODEL_ID, **options)
        self.model = AutoModel.from_pretrained(MODEL_ID, **options)
        self.model.eval().requires_grad_(False).to(self.device)

    @torch.inference_mode()
    def encode(self, inputs, modality):
        inputs = {key: value.to(self.device, non_blocking=self.gpu) for key, value in inputs.items()}
        autocast = torch.autocast("cuda", dtype=torch.float16) if self.gpu else nullcontext()
        features = self.model.get_image_features if modality == "image" else self.model.get_text_features
        with autocast:
            output = features(**inputs)
        vectors = getattr(output, "pooler_output", None)
        if vectors is None:
            vectors = getattr(output, f"{modality}_embeds", output)
        return normalize(vectors.float(), dim=-1).to(torch.float16 if self.gpu else torch.float32)

    def texts(self, samples, batch_size):
        batches = []
        for start in range(0, len(samples), batch_size):
            inputs = self.processor(
                text=samples[start:start + batch_size], padding="max_length", max_length=64,
                truncation=True, return_tensors="pt",
            )
            batches.append(self.encode(inputs, "text"))
        return torch.cat(batches) if batches else torch.empty((0, DIM), device=self.device)


class ImageFiles(Dataset):
    def __init__(self, files):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        asset_id, path = self.files[index]
        try:
            with Image.open(path) as image:
                return asset_id, ImageOps.exif_transpose(image).convert("RGB")
        except (OSError, ValueError, SyntaxError, OverflowError, Image.DecompressionBombError):
            return asset_id, None


class ImageBatch:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, samples):
        ids, images, failed = [], [], []
        for asset_id, image in samples:
            if image is None:
                failed.append(asset_id)
            else:
                ids.append(asset_id)
                images.append(image)
        inputs = dict(self.processor(images=images, return_tensors="pt")) if images else {}
        return ids, inputs, failed


@contextmanager
def sort_lock():
    """Serialize cache publishing and assignment replacement across sorter runs."""
    import msvcrt

    with DB_PATH.with_suffix(".sqlite.m3.lock").open("a+b") as stream:
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise RuntimeError("Another M3 sorter is active") from error
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def load_cache(directory):
    index_path = directory / IDS_FILE
    if not index_path.exists():
        return [], np.empty((0, DIM), dtype=np.float16)
    ids = json.loads(index_path.read_text(encoding="utf-8"))
    vectors = np.load(directory / EMBED_FILE, allow_pickle=False)
    if (not isinstance(ids, list) or not all(isinstance(asset_id, str) for asset_id in ids)
            or len(set(ids)) != len(ids) or vectors.ndim != 2 or vectors.shape[1] != DIM
            or len(vectors) < len(ids) or vectors.dtype != np.float16):
        raise ValueError(f"Invalid SigLIP2 image cache at {directory}")
    # New embeddings are appended. If a checkpoint stopped between the two replacements,
    # the old ID list still describes the committed prefix of the new array.
    return ids, vectors[:len(ids)]


def save_cache(directory, ids, vectors):
    directory.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=directory, suffix=".npy", delete=False) as stream:
            temporary = Path(stream.name)
            np.save(stream, vectors, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(directory / EMBED_FILE)
        write_json(directory / IDS_FILE, ids)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def embed_images(model, rows, args, directory):
    ids, vectors = load_cache(directory)
    known = set(ids)
    missing = [(asset_id, row["local_path"]) for asset_id, row in rows.items() if asset_id not in known]
    LOG.info("Kept visuals: %s cached, %s uncached", len(rows) - len(missing), len(missing))
    if args.skip_embed or not missing:
        return ids, vectors, []

    loader = DataLoader(
        ImageFiles(missing), batch_size=args.batch_size, num_workers=args.num_workers,
        collate_fn=ImageBatch(model.processor.image_processor), pin_memory=model.gpu,
    )
    pending_ids, pending_vectors, failed = [], [], []
    for batch_ids, inputs, bad_ids in tqdm(loader, desc="SigLIP2 images", unit="batch"):
        failed.extend(bad_ids)
        if batch_ids:
            vectors_cpu = model.encode(inputs, "image").cpu().numpy().astype(np.float16, copy=False)
            valid = np.isfinite(vectors_cpu).all(axis=1) & np.any(vectors_cpu != 0, axis=1)
            pending_ids.extend(asset_id for asset_id, usable in zip(batch_ids, valid) if usable)
            failed.extend(asset_id for asset_id, usable in zip(batch_ids, valid) if not usable)
            pending_vectors.append(vectors_cpu[valid])
        if len(pending_ids) >= CHECKPOINT_ROWS:
            ids.extend(pending_ids)
            vectors = np.concatenate([vectors, *pending_vectors])
            save_cache(directory, ids, vectors)
            pending_ids.clear()
            pending_vectors.clear()
    if pending_ids:
        ids.extend(pending_ids)
        vectors = np.concatenate([vectors, *pending_vectors])
        save_cache(directory, ids, vectors)
    if failed:
        LOG.warning("Skipped %s failed image embeddings, including %s", len(failed), failed[:5])
    return ids, vectors, failed


def clean_tags(values):
    seen, tags = set(), []
    for value in values:
        if not isinstance(value, str):
            continue
        tag = " ".join(value.split())
        key = tag.casefold()
        if key not in seen and 0 < len(tag) <= 100 and any(char.isalnum() for char in tag):
            tags.append(tag)
            seen.add(key)
    return tags


def decode_tags(raw):
    try:
        values = json.loads(raw or "[]")
    except (ValueError, TypeError):
        return []
    return values if isinstance(values, list) else []


def enrich_tags(connection, model, pools, rows, ids, vectors, batch_size):
    if not ids:
        return 0
    anchors = clean_tags(anchor for pool in pools for anchor in pool["expected_object_anchors_en"])
    tags = clean_tags([*anchors, *CORE_OBJECTS])
    queries = model.texts([f"a photo of {tag}" for tag in tags], batch_size)
    updates = []
    for start in tqdm(range(0, len(ids), 16_384), desc="Object tags", unit="chunk"):
        end = min(len(ids), start + 16_384)
        scores = vectors[start:end] @ queries.T
        ranks = torch.topk(scores, k=min(5, len(tags)), dim=1)
        top = ranks.indices.cpu().numpy()
        close = (ranks.values >= ranks.values[:, :1] - TAG_MARGIN).cpu().numpy()
        for asset_id, indices, retained in zip(ids[start:end], top, close):
            original = decode_tags(rows[asset_id]["object_tags"])
            additions = [tags[index] for index, usable in zip(indices, retained) if usable]
            merged = clean_tags([*original, *additions])[:12]
            if merged != original:
                updates.append((json.dumps(merged, ensure_ascii=False), asset_id))
    with connection:
        connection.executemany(
            "UPDATE assets SET object_tags = ? WHERE asset_id = ? AND prefilter_status = 'kept'",
            updates,
        )
    return len(updates)


def pool_query(pool, medium):
    prompt = pool["clip_prompt_en"]
    if medium == LITERARY:
        return f'{pool["core_scene_summary"]} {prompt}'
    lens = pool["temperament_lens_quota"]["lens_tags"].values()
    hints = [LENS_HINTS[tag] for tag in lens if tag in LENS_HINTS]
    anchors = ", ".join(pool["expected_object_anchors_en"])
    return ". ".join([prompt, *hints, f"Objects include {anchors}"])


def cold_eligible(row):
    source = row["source_name"].casefold()
    reference = (row["source_ref"] or "").casefold()
    nasa = (row["asset_id"].casefold().startswith("nasa_")
            or "nasa.gov" in reference or (source.startswith("nasa") and source != "nasa_wikimedia"))
    return (
        row["source_medium"] == LIVED and row["reality_frame"] == TIERS[0]
        and (row["blur_score"] or 0) >= 50.0
        and min(row["width"] or 0, row["height"] or 0) >= 300
        and not nasa
    )


def rank_candidates(vectors, queries):
    """Compute cosine scores and sort candidate rows on-device in bounded pool blocks."""
    count, pool_count = len(vectors), len(queries)
    order = np.empty((pool_count, count), dtype=np.int32)
    ranked_scores = np.empty((pool_count, count), dtype=np.float16)
    for first in tqdm(range(0, pool_count, 32), desc="Similarity ranking", unit="block"):
        last = min(first + 32, pool_count)
        matrix = queries[first:last] @ vectors.T
        scores, indices = matrix.sort(dim=1, descending=True, stable=True)
        order[first:last] = indices.to(torch.int32).cpu().numpy()
        ranked_scores[first:last] = scores.to(torch.float16).cpu().numpy()
    return order, ranked_scores


def balanced_assign(ids, vectors, pools, queries, medium, *, cold=False):
    if not ids or not pools:
        return []
    order, scores = rank_candidates(vectors, queries)
    available = np.ones(len(ids), dtype=np.bool_)
    quotas = [pool["medium_counts"][medium] for pool in pools]
    remaining = quotas.copy()
    cursors = [0] * len(pools)
    assigned = []
    passes = max(quotas) if cold else PASSES
    for round_index in range(1, passes + 1):
        for column, pool in enumerate(pools):
            # Cumulative quotas finish on the last pass and spread small pools over the run.
            target = min(round_index, quotas[column]) if cold else (
                (round_index * quotas[column] + passes - 1) // passes
            )
            needed = target - (quotas[column] - remaining[column])
            while needed > 0 and cursors[column] < len(ids):
                start = cursors[column]
                candidates = order[column, start:start + max(256, needed)]
                hits = np.flatnonzero(available[candidates])[:needed]
                cursors[column] = start + (int(hits[-1]) + 1 if len(hits) == needed else len(candidates))
                selected = candidates[hits]
                available[selected] = False
                assigned.extend(
                    (ids[index], pool["asset_pool_id"], medium, float(scores[column, start + hit]))
                    for hit, index in zip(hits, selected)
                )
                remaining[column] -= len(hits)
                needed -= len(hits)
                if len(assigned) == len(ids):
                    return assigned
    return assigned


def collect_assignments(model, pools, visual_rows, visual_ids, vectors, text_rows, batch_size):
    grouped = defaultdict(list)
    for index, asset_id in enumerate(visual_ids):
        grouped[visual_rows[asset_id]["source_medium"]].append(index)

    cold = [index for index in grouped[LIVED] if cold_eligible(visual_rows[visual_ids[index]])]
    priority = [(LIVED, True, cold), *((medium, False, grouped[medium]) for medium in MEDIA[:-1])]
    assigned = []
    used = set()
    for medium, is_cold, indices in priority:
        relevant = [pool for pool in pools if pool["medium_counts"][medium]
                    and (pool["dev_phase"] == COLD) == is_cold]
        relevant.sort(key=lambda pool: (ROLE_ORDER.get(pool["role_bucket"], 0), pool["asset_pool_id"]))
        indices = [index for index in indices if visual_ids[index] not in used]
        if not relevant or not indices:
            continue
        LOG.info("Assigning %s (%s pools, %s candidates)", "cold pool" if is_cold else medium,
                 len(relevant), len(indices))
        queries = model.texts([pool_query(pool, medium) for pool in relevant], batch_size)
        new = balanced_assign(
            [visual_ids[index] for index in indices], vectors[indices], relevant, queries, medium, cold=is_cold,
        )
        assigned.extend(new)
        used.update(row[0] for row in new)

    texts, failed = {}, []
    for asset_id, row in text_rows.items():
        try:
            with Path(row["local_path"]).open(encoding="utf-8-sig") as stream:
                text = stream.read(400).strip()
            if len(text) < 40:
                raise ValueError("fewer than 40 characters")
        except (OSError, ValueError):
            failed.append(asset_id)
            continue
        texts[asset_id] = text
    if failed:
        LOG.warning("Skipped %s unreadable literary assets, including %s", len(failed), failed[:5])
    relevant = [pool for pool in pools if pool["medium_counts"][LITERARY]]
    relevant.sort(key=lambda pool: (ROLE_ORDER.get(pool["role_bucket"], 0), pool["asset_pool_id"]))
    if texts and relevant:
        literary_vectors = model.texts(list(texts.values()), batch_size)
        queries = model.texts([pool_query(pool, LITERARY) for pool in relevant], batch_size)
        assigned.extend(balanced_assign(list(texts), literary_vectors, relevant, queries, LITERARY))
    return assigned, failed


def write_assignments(connection, assignments):
    """Replace both representations together and roll back if eligibility changed."""
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    ranked = sorted(assignments, key=lambda row: (row[1], -row[3], row[0]))
    ranks = Counter()
    records = []
    for asset_id, pool_id, medium, score in ranked:
        if not isfinite(score):
            raise ValueError(f"Invalid cosine similarity for {asset_id} in {pool_id}")
        ranks[pool_id] += 1
        records.append((asset_id, pool_id, medium, score, ranks[pool_id], timestamp))
    with connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute("DELETE FROM pool_assignments")
        connection.executemany(
            "INSERT INTO pool_assignments VALUES (?, ?, ?, ?, ?, ?)", records,
        )
        invalid = connection.execute("""
            SELECT COUNT(*) FROM pool_assignments AS p LEFT JOIN assets AS a USING (asset_id)
            WHERE a.asset_id IS NULL OR a.prefilter_status IS NOT 'kept'
               OR a.source_medium IS NOT p.source_medium
        """).fetchone()[0]
        if invalid:
            raise RuntimeError(f"{invalid} assignments lost eligibility while sorting. Rerun prefilter and sort.")
        connection.execute("""
            UPDATE assets SET assigned_pool_id = (
                SELECT p.asset_pool_id FROM pool_assignments AS p WHERE p.asset_id = assets.asset_id
            )
            WHERE assigned_pool_id IS NOT NULL
               OR asset_id IN (SELECT asset_id FROM pool_assignments)
        """)


def summarize(pools, assignments):
    phase_by_pool = {pool["asset_pool_id"]: pool["dev_phase"] for pool in pools}
    counts, targets = Counter(), Counter()
    medium_scores, phase_scores, phase_medium_scores = defaultdict(list), defaultdict(list), defaultdict(list)
    for _, pool_id, medium, score in assignments:
        counts[pool_id, medium] += 1
        phase = phase_by_pool[pool_id]
        medium_scores[medium].append(score)
        phase_scores[phase].append(score)
        phase_medium_scores[phase, medium].append(score)

    def metric(scores, target):
        return {"filled": len(scores), "target": target, "deficit": target - len(scores),
                "average_cosine_similarity": sum(scores) / len(scores) if scores else None}

    deficits = []
    for pool in pools:
        pool_id = pool["asset_pool_id"]
        phase = pool["dev_phase"]
        for medium, target in pool["medium_counts"].items():
            targets[phase, medium] += target
            filled = counts[pool_id, medium]
            if filled < target:
                deficits.append({"asset_pool_id": pool_id, "source_medium": medium, "dev_phase": phase,
                                 "target": target, "filled": filled, "deficit": target - filled})
    phases = sorted(set(phase_by_pool.values()))
    return {
        "pool_count": len(pools), "target": targets.total(), "filled": len(assignments),
        "by_medium": {
            medium: metric(medium_scores[medium], sum(targets[phase, medium] for phase in phases))
            for medium in MEDIA
        },
        "by_dev_phase": {
            phase: {
                **metric(phase_scores[phase], sum(targets[phase, medium] for medium in MEDIA)),
                "by_medium": {medium: metric(phase_medium_scores[phase, medium], targets[phase, medium])
                              for medium in MEDIA},
            }
            for phase in phases
        },
        "deficits": deficits,
    }


def run(connection, pools, args):
    with connection:
        for statement in ASSIGNMENT_SCHEMA:
            connection.execute(statement)
    visual, literary = {}, {}
    for row in connection.execute("""
        SELECT asset_id, source_medium, source_name, source_ref, reality_frame, local_path,
               width, height, blur_score, object_tags
          FROM assets WHERE prefilter_status = 'kept' ORDER BY asset_id
    """):
        destination = literary if row["source_medium"] == LITERARY else visual
        destination[row["asset_id"]] = row

    model = SigLIP(args.device)
    cache_ids, cache_vectors, bad_images = embed_images(model, visual, args, CACHE_DIR)
    indexes = [index for index, asset_id in enumerate(cache_ids) if asset_id in visual]
    visual_ids = [cache_ids[index] for index in indexes]
    vectors = torch.from_numpy(cache_vectors[indexes]).to(
        device=model.device, dtype=torch.float16 if model.gpu else torch.float32,
    )
    tag_updates = enrich_tags(connection, model, pools, visual, visual_ids, vectors, args.batch_size)
    assignments, bad_texts = collect_assignments(
        model, pools, visual, visual_ids, vectors, literary, args.batch_size,
    )
    write_assignments(connection, assignments)
    report = summarize(pools, assignments)
    report["embedding"] = {
        "kept_visual": len(visual), "usable_visual": len(visual_ids),
        "uncached_visual": len(visual) - len(visual_ids), "failed_images": bad_images,
        "failed_texts": bad_texts, "tag_updates": tag_updates,
    }
    write_json(OUTPUT_DIR / "pool_fill_summary.json", report)
    LOG.info("Assigned %s/%s assets across %s pools", report["filled"], report["target"], report["pool_count"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--skip-embed", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("--batch-size must be positive and --num-workers cannot be negative")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not DB_PATH.is_file():
        parser.exit(1, f"Asset DB is missing: {DB_PATH}\n")
    pools = list(read_jsonl(OUTPUT_DIR / "unique_pools.jsonl"))
    if (len({pool["asset_pool_id"] for pool in pools}) != 1_401 or len(pools) != 1_401
            or any(pool["medium_counts"].keys() != set(MEDIA) for pool in pools)):
        parser.exit(1, "Expected 1,401 unique V4 pools with the frozen medium schema\n")
    with sort_lock(), closing(_connect(DB_PATH)) as connection:
        connection.row_factory = sqlite3.Row
        run(connection, pools, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
