"""VisualOcean V6.0 — Sharded Crash-Safe NVMe V6 Feature Cache Reader/Writer.

Stores Write-Once parsed V6 3D Scene Packets (`camera + scene_summary + entities + fp16 vectors`)
in compact compressed NPZ + JSONL shards under <CACHE_ROOT>/_v6_3d_entity_cache,
so reconstructing or re-growing any V6 character NEVER needs to touch raw images again.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .contracts_v6 import ENTITY_OPTICAL_DIM, ENTITY_SEM_DIM, ENTITY_SHAPE_DIM, V6_CACHE_DIR


class V6ShardWriter:
    """Appends parsed V6 scene packets into self-contained atomic shards (`shard_XXXX.npz` + `.meta.json`)."""

    def __init__(self, cache_dir: Path | str = V6_CACHE_DIR, shard_id: int = 0) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.shard_id = int(shard_id)
        self.records: list[dict[str, Any]] = []
        self.sem_chunks: list[np.ndarray] = []
        self.shape_chunks: list[np.ndarray] = []
        self.opt_chunks: list[np.ndarray] = []
        self.cam_vecs: list[np.ndarray] = []
        self._ent_offset = 0

    def add(self, asset_id: str, packet: dict[str, Any]) -> None:
        n_ent = len(packet["entities"])
        start = self._ent_offset
        end = start + n_ent
        self._ent_offset = end

        self.records.append(
            {
                "asset_id": str(asset_id),
                "ent_start": start,
                "ent_end": end,
                "camera": packet["camera"],
                "scene_summary": packet["scene_summary"],
                "has_subject": bool(packet["has_subject"]),
                "subject_entity_id": packet["subject_entity_id"],
                "subject_pos_3d": packet["subject_pos_3d"],
                "subject_size_3d": packet["subject_size_3d"],
                "entities": packet["entities"],
            }
        )
        self.cam_vecs.append(np.asarray(packet["camera_vec"], dtype=np.float32))
        if n_ent > 0:
            self.sem_chunks.append(np.asarray(packet["entity_sem_fp16"], dtype=np.float16))
            self.shape_chunks.append(np.asarray(packet["entity_shape_fp16"], dtype=np.float16))
            self.opt_chunks.append(np.asarray(packet["entity_optical_fp16"], dtype=np.float16))

    def flush(self) -> tuple[Path, Path]:
        stem = f"shard_{self.shard_id:04d}"
        npz_path = self.cache_dir / f"{stem}.npz"
        meta_path = self.cache_dir / f"{stem}.meta.json"
        tmp_npz = self.cache_dir / f"{stem}.tmp.npz"
        tmp_meta = self.cache_dir / f"{stem}.meta.tmp.json"

        sem_all = np.concatenate(self.sem_chunks, axis=0) if self.sem_chunks else np.zeros((0, ENTITY_SEM_DIM), dtype=np.float16)
        shape_all = np.concatenate(self.shape_chunks, axis=0) if self.shape_chunks else np.zeros((0, ENTITY_SHAPE_DIM), dtype=np.float16)
        opt_all = np.concatenate(self.opt_chunks, axis=0) if self.opt_chunks else np.zeros((0, ENTITY_OPTICAL_DIM), dtype=np.float16)
        cam_all = np.stack(self.cam_vecs, axis=0).astype(np.float32) if self.cam_vecs else np.zeros((0, 12), dtype=np.float32)

        np.savez(
            tmp_npz,
            entity_sem_fp16=sem_all,
            entity_shape_fp16=shape_all,
            entity_optical_fp16=opt_all,
            camera_vecs=cam_all,
        )
        tmp_meta.write_text(json.dumps(self.records, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        tmp_npz.replace(npz_path)
        tmp_meta.replace(meta_path)
        return npz_path, meta_path


class V6FeatureCache:
    """Fast indexed reader across all completed V6 shards on NVMe."""

    def __init__(self, cache_dir: Path | str = V6_CACHE_DIR) -> None:
        self.cache_dir = Path(cache_dir)
        self.index: dict[str, tuple[int, int]] = {}  # asset_id -> (shard_id, local_idx)
        self._meta_cache: dict[int, list[dict[str, Any]]] = {}
        self._npz_cache: dict[int, dict[str, np.ndarray]] = {}
        self._scan()

    def _scan(self) -> None:
        if not self.cache_dir.exists():
            return
        for mp in sorted(self.cache_dir.glob("shard_*.meta.json")):
            sid = int(mp.stem.split(".")[0].split("_")[1])
            npz_p = self.cache_dir / f"shard_{sid:04d}.npz"
            if not npz_p.exists():
                continue
            recs = json.loads(mp.read_text(encoding="utf-8"))
            self._meta_cache[sid] = recs
            for i, r in enumerate(recs):
                self.index[str(r["asset_id"])] = (sid, i)

    def __len__(self) -> int:
        return len(self.index)

    def __contains__(self, asset_id: str) -> bool:
        return str(asset_id) in self.index

    def _get_npz(self, shard_id: int) -> dict[str, np.ndarray]:
        if shard_id not in self._npz_cache:
            # Keep at most 8 shards resident in RAM (~250 MB max)
            if len(self._npz_cache) >= 8:
                oldest = next(iter(self._npz_cache))
                del self._npz_cache[oldest]
            with np.load(self.cache_dir / f"shard_{shard_id:04d}.npz") as data:
                self._npz_cache[shard_id] = {k: data[k] for k in data.files}
        return self._npz_cache[shard_id]

    def get(self, asset_id: str) -> dict[str, Any] | None:
        loc = self.index.get(str(asset_id))
        if loc is None:
            return None
        sid, lidx = loc
        rec = self._meta_cache[sid][lidx]
        arrs = self._get_npz(sid)
        s, e = rec["ent_start"], rec["ent_end"]
        return {
            **rec,
            "camera_vec": arrs["camera_vecs"][lidx],
            "entity_sem_fp16": arrs["entity_sem_fp16"][s:e],
            "entity_shape_fp16": arrs["entity_shape_fp16"][s:e],
            "entity_optical_fp16": arrs["entity_optical_fp16"][s:e],
        }
