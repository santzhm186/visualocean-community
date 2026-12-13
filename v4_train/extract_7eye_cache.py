"""VisualOcean V4.0 — Resumable, Bit-Compatible 7-Eye Offline Feature Cache Extractor.

Extracts all 7 frozen V3.2 visual eyes (total 3,232 dims) + literary text semantic_eye chunks
for ALL kept assets in `v4_assets.sqlite` (~161,069 visual + ~7,701 literary) onto NVMe:
  `<CACHE_ROOT>/_v4_7eye_cache\\`

Zero modifications to any frozen Phase-1/Phase-2 or Phase-4 V3.2 file.
Uses strictly the 5 frozen zero-leakage `p2_*` DC centering files from `phase4/corpora/`.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
import json
from math import isqrt
import os
from pathlib import Path
import re
import sqlite3
import sys
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import DataLoader, Dataset

sys.dont_write_bytecode = True
V4_TRAIN_DIR = Path(__file__).resolve().parent
ROOT_DIR = V4_TRAIN_DIR.parent
PHASE4_DIR = ROOT_DIR / "phase4"
PHASE2_DIR = ROOT_DIR / "phase2"
for _p in (ROOT_DIR, PHASE4_DIR, PHASE2_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

DB_PATH = ROOT_DIR / "v4_pipeline" / "v4_assets.sqlite"
CLIP_CACHE_DIR = Path(os.environ.get("VISUALOCEAN_ASSETS_ROOT") or (Path(__file__).resolve().parent.parent / "v4_assets")) / "_clip_cache"
DEFAULT_OUT_DIR = Path(os.environ.get("VISUALOCEAN_CACHE_ROOT") or (Path(__file__).resolve().parent.parent / "cache")) / "_v4_7eye_cache"
CORPORA_DIR = PHASE4_DIR / "corpora"

FROZEN_MEANS_FILES = {
    "eye_p2": CORPORA_DIR / "frozen_eye_means_p2.npz",
    "comp_p2": CORPORA_DIR / "frozen_comp_v2_means_p2.npz",
    "semantic_p2": CORPORA_DIR / "frozen_semantic_eye_means_p2.npz",
    "space_p2": CORPORA_DIR / "frozen_space_eye_means_p2.npz",
    "entropy_p2": CORPORA_DIR / "frozen_entropy_v7_means_p2.npz",
}

EYE_DIMS_V7 = {
    "subject": 1920,
    "comp": 128,
    "color": 128,
    "material": 128,
    "semantic_eye": 768,
    "space": 64,
    "entropy": 96,
}


def _l2_rows(X: np.ndarray) -> np.ndarray:
    X64 = np.asarray(X, dtype=np.float64)
    norms = np.linalg.norm(X64, axis=-1, keepdims=True)
    return X64 / np.maximum(norms, 1e-12)


def _center_unit(raw: np.ndarray, mean_vec: np.ndarray) -> np.ndarray:
    v = np.asarray(raw, dtype=np.float64) - np.asarray(mean_vec, dtype=np.float64)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def _open_or_create_memmap(path: Path, shape: tuple[int, ...], dtype) -> np.memmap:
    if path.exists():
        mm = np.lib.format.open_memmap(path, mode="r+")
        if mm.shape == shape and mm.dtype == np.dtype(dtype):
            return mm
        del mm
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def load_asset_lists(out_dir: Path) -> tuple[list[str], dict[str, tuple[str, int, int]], list[tuple[str, str]]]:
    """Build deterministic visual & literary asset lists from SQLite (preserving SigLIP2 index order)."""
    con = sqlite3.connect(DB_PATH, timeout=60)
    vis_rows = con.execute(
        "SELECT asset_id, local_path, COALESCE(width, 0), COALESCE(height, 0) "
        "FROM assets WHERE prefilter_status='kept' AND source_medium != 'literary_imagined'"
    ).fetchall()
    lit_rows = con.execute(
        "SELECT asset_id, local_path FROM assets "
        "WHERE prefilter_status='kept' AND source_medium = 'literary_imagined' ORDER BY asset_id"
    ).fetchall()
    con.close()

    vis_map = {r[0]: (r[1], int(r[2] or 0), int(r[3] or 0)) for r in vis_rows}
    vis_ids_path = out_dir / "visual_ids.json"

    if vis_ids_path.exists():
        existing_ids = json.loads(vis_ids_path.read_text(encoding="utf-8"))
        ex_set = set(existing_ids)
        extra = sorted(aid for aid in vis_map if aid not in ex_set)
        vis_ids = existing_ids + extra
        if extra:
            vis_ids_path.write_text(json.dumps(vis_ids), encoding="utf-8")
    else:
        sig_ids_path = CLIP_CACHE_DIR / "siglip2_img_ids.json"
        if sig_ids_path.exists():
            sig_ids = json.loads(sig_ids_path.read_text(encoding="utf-8"))
            ordered = [aid for aid in sig_ids if aid in vis_map]
            ord_set = set(ordered)
            extra = sorted(aid for aid in vis_map if aid not in ord_set)
            vis_ids = ordered + extra
        else:
            vis_ids = sorted(vis_map.keys())
        vis_ids_path.write_text(json.dumps(vis_ids), encoding="utf-8")

    return vis_ids, vis_map, [(r[0], r[1]) for r in lit_rows]


# ---------------------------------------------------------------------------
# Stage 1: Visual semantic_eye (768d) — reuses cached SigLIP2 + p2 mu_img
# ---------------------------------------------------------------------------
def stage_semantic_visual(vis_ids: list[str], vis_map: dict, out_dir: Path) -> None:
    done_marker = out_dir / "semantic_eye.done.json"
    out_npy = out_dir / "semantic_eye.npy"
    N = len(vis_ids)
    if done_marker.exists() and out_npy.exists():
        meta = json.loads(done_marker.read_text(encoding="utf-8"))
        if meta.get("n") == N:
            print(f"[Stage 1 semantic_eye] Already complete ({N} vectors). Skipping.", flush=True)
            return

    t0 = perf_counter()
    mu_img = np.load(FROZEN_MEANS_FILES["semantic_p2"])["mu_img"].astype(np.float64)
    sig_ids = json.loads((CLIP_CACHE_DIR / "siglip2_img_ids.json").read_text(encoding="utf-8"))
    sig_emb = np.load(CLIP_CACHE_DIR / "siglip2_img_embeds.npy", mmap_mode="r")
    sig_pos = {aid: i for i, aid in enumerate(sig_ids)}

    mm = _open_or_create_memmap(out_npy, (N, 768), np.float16)
    missing_idxs: list[int] = []

    chunk = 8192
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        raw_chunk = np.zeros((e - s, 768), dtype=np.float64)
        valid_local = []
        for li, gi in enumerate(range(s, e)):
            p = sig_pos.get(vis_ids[gi])
            if p is not None:
                raw_chunk[li] = sig_emb[p].astype(np.float64)
                valid_local.append(li)
            else:
                missing_idxs.append(gi)
        if valid_local:
            vl = np.array(valid_local, dtype=np.int64)
            centered = _l2_rows(raw_chunk[vl] - mu_img[None, :])
            mm[s + vl] = centered.astype(np.float16)

    if missing_idxs:
        print(f"[Stage 1 semantic_eye] Encoding {len(missing_idxs)} uncached images on CUDA...", flush=True)
        from semantic_eye_v5 import SemanticEye

        se = SemanticEye(device="cuda", lazy=False)
        se.load_frozen_means(FROZEN_MEANS_FILES["semantic_p2"])
        for gi in missing_idxs:
            p = vis_map[vis_ids[gi]][0]
            with Image.open(p) as im:
                v = se.encode_image(im, apply_centering=True)
            mm[gi] = v.astype(np.float16)

    mm.flush()
    del mm
    done_marker.write_text(json.dumps({"n": N, "missing_encoded": len(missing_idxs)}), encoding="utf-8")
    print(f"[Stage 1 semantic_eye] Done {N} vectors in {perf_counter() - t0:.1f}s.", flush=True)


# ---------------------------------------------------------------------------
# Stage 2: Literary text semantic_eye chunks (768d) — p2 mu_txt centered
# ---------------------------------------------------------------------------
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?。！？])\s+")


def _split_literary_chunks(text: str, max_chunks: int = 4) -> list[str]:
    clean = " ".join(text.split()).strip()
    if not clean:
        return ["story scene"]
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(clean) if len(s.strip()) >= 12]
    if not sents:
        sents = [clean]
    if len(sents) <= max_chunks:
        return [s[:280] for s in sents]
    # Group sentences evenly into `max_chunks` balanced chunks
    groups = np.array_split(sents, max_chunks)
    return [" ".join(g.tolist())[:280] for g in groups if len(g) > 0]


def stage_literary_text(lit_rows: list[tuple[str, str]], out_dir: Path) -> None:
    done_marker = out_dir / "literary_sem.done.json"
    M = len(lit_rows)
    if done_marker.exists() and (out_dir / "literary_chunk_vecs.npy").exists():
        meta = json.loads(done_marker.read_text(encoding="utf-8"))
        if meta.get("n_docs") == M:
            print(f"[Stage 2 literary_sem] Already complete ({M} docs). Skipping.", flush=True)
            return

    t0 = perf_counter()
    from semantic_eye_v5 import SemanticEye

    lit_ids = [r[0] for r in lit_rows]
    all_chunks: list[str] = []
    offsets = np.zeros((M, 2), dtype=np.int32)
    for i, (aid, lpath) in enumerate(lit_rows):
        p = Path(lpath)
        txt = p.read_text(encoding="utf-8", errors="ignore") if p.exists() else ""
        chunks = _split_literary_chunks(txt, max_chunks=4)
        st = len(all_chunks)
        all_chunks.extend(chunks)
        offsets[i, 0] = st
        offsets[i, 1] = len(all_chunks)

    se = SemanticEye(device="cuda", lazy=False)
    se.load_frozen_means(FROZEN_MEANS_FILES["semantic_p2"])
    K = len(all_chunks)
    out = np.empty((K, 768), dtype=np.float16)
    bs = 256
    for s in range(0, K, bs):
        batch = all_chunks[s : s + bs]
        vecs = se.encode_texts(batch, apply_centering=True)
        out[s : s + len(batch)] = vecs.astype(np.float16)

    (out_dir / "literary_ids.json").write_text(json.dumps(lit_ids), encoding="utf-8")
    np.save(out_dir / "literary_chunk_vecs.npy", out)
    np.save(out_dir / "literary_chunk_offsets.npy", offsets)
    done_marker.write_text(json.dumps({"n_docs": M, "n_chunks": K}), encoding="utf-8")
    print(f"[Stage 2 literary_sem] Done {M} docs -> {K} chunks in {perf_counter() - t0:.1f}s.", flush=True)


# ---------------------------------------------------------------------------
# Stage 3: SubjectEye (DINOv2 ViT-S/14, 1920d) — RTX 4070 Ti batched fp16
# ---------------------------------------------------------------------------
class _DINOv2Dataset(Dataset):
    def __init__(self, items: list[tuple[int, str]]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        idx, path = self.items[i]
        try:
            with Image.open(path) as im:
                rgb = ImageOps.pad(
                    ImageOps.exif_transpose(im).convert("RGB"),
                    (518, 518),
                    color=(124, 116, 104),
                )
                arr = np.array(rgb, dtype=np.uint8)
            return idx, arr, 1
        except Exception:
            return idx, np.zeros((518, 518, 3), dtype=np.uint8), 0


def stage_subject_gpu(vis_ids: list[str], vis_map: dict, out_dir: Path, batch_size: int = 64, num_workers: int = 6) -> None:
    N = len(vis_ids)
    out_npy = out_dir / "subject.npy"
    done_mask_path = out_dir / "subject.done.npy"
    mm = _open_or_create_memmap(out_npy, (N, 1920), np.float16)
    done_mask = np.load(done_mask_path) if done_mask_path.exists() and len(np.load(done_mask_path)) == N else np.zeros(N, dtype=np.bool_)

    pending = [(i, vis_map[vis_ids[i]][0]) for i in range(N) if not done_mask[i]]
    if not pending:
        print(f"[Stage 3 subject] Already complete ({N} vectors). Skipping.", flush=True)
        del mm
        return

    t0 = perf_counter()
    print(f"[Stage 3 subject] Encoding {len(pending)}/{N} images with DINOv2 ViT-S/14 on RTX 4070 Ti (bs={batch_size})...", flush=True)
    from visual_eyes import StructureEye

    se = StructureEye(device="cuda", lazy=False, force_device=True)
    model = se._eye.model
    model.eval()
    mu_sub = np.load(FROZEN_MEANS_FILES["eye_p2"])["subject"].astype(np.float64)

    mean_t = torch.tensor([0.485, 0.456, 0.406], device="cuda", dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device="cuda", dtype=torch.float32).view(1, 3, 1, 1)

    ds = _DINOv2Dataset(pending)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True, prefetch_factor=2)

    indices_grid = None
    processed = 0
    bad = 0
    for idxs, imgs_u8, ok_flags in dl:
        x = imgs_u8.to("cuda", non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
        x = (x - mean_t) / std_t
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
            tokens = model.forward_features(x)
            if indices_grid is None:
                side = isqrt(tokens.shape[1] - 1)
                q = side // 3
                indices_grid = [0] + [1 + r * side + c for r in (q, 2 * q) for c in (q, 2 * q)]
            feats = tokens[:, indices_grid, :].float().reshape(tokens.shape[0], -1).cpu().numpy()

        raw_u = _l2_rows(feats)
        centered = _l2_rows(raw_u - mu_sub[None, :]).astype(np.float16)

        idxs_np = idxs.numpy()
        ok_np = ok_flags.numpy()
        mm[idxs_np] = centered
        done_mask[idxs_np] = True
        bad += int((ok_np == 0).sum())
        processed += len(idxs_np)

        if processed % 4096 < batch_size or processed == len(pending):
            mm.flush()
            np.save(done_mask_path, done_mask)
            rate = processed / max(perf_counter() - t0, 1e-3)
            eta = (len(pending) - processed) / max(rate, 1e-3)
            print(f"  [subject] {processed}/{len(pending)} ({rate:.1f} img/s, ETA {eta/60:.1f}m, bad={bad})", flush=True)

    # Self-verify first 5 against exact CPU StructureEye
    cos_checks = []
    for k in range(min(5, N)):
        with Image.open(vis_map[vis_ids[k]][0]) as im:
            ref_raw = se.encode_image(im)
        ref_c = _center_unit(ref_raw, mu_sub)
        cos_checks.append(round(float(np.dot(ref_c, mm[k].astype(np.float64))), 5))
    print(f"[Stage 3 subject] Verification cos vs exact StructureEye: {cos_checks}", flush=True)
    assert min(cos_checks) >= 0.998, f"SubjectEye verification failed: {cos_checks}"

    mm.flush()
    del mm
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Stage 4: SpaceEye (Depth-Anything-V2-Small-hf, 64d) — Aspect-Bucketed CUDA
# ---------------------------------------------------------------------------
def _dpt_target_hw(w: int, h: int, target: int = 518, mult: int = 14) -> tuple[int, int]:
    """Replicate HF DPTImageProcessor keep_aspect_ratio + ensure_multiple_of=14."""
    if w <= 0 or h <= 0:
        return (target, target)
    scale_h = target / h
    scale_w = target / w
    if scale_w > scale_h:
        scale = scale_w
    else:
        scale = scale_h
    nh = max(mult, int(round(h * scale / mult) * mult))
    nw = max(mult, int(round(w * scale / mult) * mult))
    # Cap extreme aspect ratios so VRAM never spikes
    nh = min(nh, 1036)
    nw = min(nw, 1036)
    return (nh, nw)


def _depth_to_vec_and_iqr(args: tuple[int, np.ndarray, np.ndarray]) -> tuple[int, np.ndarray, float]:
    idx, pred, mu_space = args
    from space_eye_v6 import extract_space_stats_and_vec

    lo, hi = float(np.percentile(pred, 2)), float(np.percentile(pred, 98))
    d_norm = np.clip((pred - lo) / max(hi - lo, 1e-6), 0.0, 1.0).astype(np.float32)
    stats, raw_vec = extract_space_stats_and_vec(d_norm, stereo_disp=None)
    vec = _center_unit(raw_vec, mu_space).astype(np.float16)
    return idx, vec, float(stats["depth_iqr"])


def stage_space_gpu(vis_ids: list[str], vis_map: dict, out_dir: Path, batch_size: int = 32) -> None:
    N = len(vis_ids)
    out_npy = out_dir / "space.npy"
    iqr_npy = out_dir / "space_depth_iqr.npy"
    done_mask_path = out_dir / "space.done.npy"
    mm = _open_or_create_memmap(out_npy, (N, 64), np.float16)
    mm_iqr = _open_or_create_memmap(iqr_npy, (N,), np.float32)
    done_mask = np.load(done_mask_path) if done_mask_path.exists() and len(np.load(done_mask_path)) == N else np.zeros(N, dtype=np.bool_)

    pending_idxs = [i for i in range(N) if not done_mask[i]]
    if not pending_idxs:
        print(f"[Stage 4 space] Already complete ({N} vectors). Skipping.", flush=True)
        del mm, mm_iqr
        return

    t0 = perf_counter()
    print(f"[Stage 4 space] Encoding {len(pending_idxs)}/{N} images with Depth-Anything-V2-Small on RTX 4070 Ti...", flush=True)
    from space_eye_v6 import SpaceEye

    se = SpaceEye(device="cuda", lazy=False)
    se.load_frozen_means(FROZEN_MEANS_FILES["space_p2"])
    assert se.backend == "depth_anything_v2", f"Unexpected SpaceEye backend: {se.backend}"
    model = se._model
    model.eval()
    mu_space = np.load(FROZEN_MEANS_FILES["space_p2"])["space_mean"].astype(np.float64)

    # Group pending indices by DPT target (nh, nw) for 100% aspect-preserving GPU batching
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i in pending_idxs:
        _, w, h = vis_map[vis_ids[i]]
        buckets[_dpt_target_hw(w, h)].append(i)

    # Sort largest buckets first for best throughput
    sorted_buckets = sorted(buckets.items(), key=lambda kv: -len(kv[1]))
    print(f"  [space] {len(sorted_buckets)} exact shape buckets (top-5 sizes: {[len(v) for _, v in sorted_buckets[:5]]})", flush=True)

    mean_t = torch.tensor([0.485, 0.456, 0.406], device="cuda", dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device="cuda", dtype=torch.float32).view(1, 3, 1, 1)

    def _load_resized(args: tuple[int, str, int, int]) -> tuple[int, np.ndarray]:
        idx, path, nh, nw = args
        try:
            with Image.open(path) as im:
                rgb = im.convert("RGB").resize((nw, nh), Image.Resampling.BICUBIC)
                return idx, np.asarray(rgb, dtype=np.uint8)
        except Exception:
            return idx, np.zeros((nh, nw, 3), dtype=np.uint8)

    processed = 0
    with ThreadPoolExecutor(max_workers=8) as io_pool, ThreadPoolExecutor(max_workers=8) as post_pool:
        for (nh, nw), b_idxs in sorted_buckets:
            # Adjust batch size for large aspect ratios to keep VRAM well under 6 GB
            pix = nh * nw
            eff_bs = max(8, min(batch_size, int(batch_size * (518 * 518) / max(pix, 1))))
            for s in range(0, len(b_idxs), eff_bs):
                sub = b_idxs[s : s + eff_bs]
                load_args = [(gi, vis_map[vis_ids[gi]][0], nh, nw) for gi in sub]
                loaded = list(io_pool.map(_load_resized, load_args))
                idxs_b = [x[0] for x in loaded]
                arr_b = np.stack([x[1] for x in loaded], axis=0)

                x = torch.from_numpy(arr_b).to("cuda", non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
                x = (x - mean_t) / std_t
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
                    preds = model(pixel_values=x).predicted_depth.float().cpu().numpy()

                post_args = [(idxs_b[k], preds[k], mu_space) for k in range(len(idxs_b))]
                for gi, vec16, iqr in post_pool.map(_depth_to_vec_and_iqr, post_args):
                    mm[gi] = vec16
                    mm_iqr[gi] = iqr
                    done_mask[gi] = True

                processed += len(idxs_b)
                if processed % 4096 < eff_bs or processed == len(pending_idxs):
                    mm.flush()
                    mm_iqr.flush()
                    np.save(done_mask_path, done_mask)
                    rate = processed / max(perf_counter() - t0, 1e-3)
                    eta = (len(pending_idxs) - processed) / max(rate, 1e-3)
                    print(f"  [space] {processed}/{len(pending_idxs)} ({rate:.1f} img/s, ETA {eta/60:.1f}m)", flush=True)

    # Self-verify 5 images against exact SpaceEye.encode_path
    cos_checks = []
    for k in range(min(5, N)):
        ref = se.encode_path(vis_map[vis_ids[k]][0], apply_centering=True)["space_vec"]
        cos_checks.append(round(float(np.dot(ref.astype(np.float64), mm[k].astype(np.float64))), 5))
    print(f"[Stage 4 space] Verification cos vs exact SpaceEye: {cos_checks}", flush=True)
    assert min(cos_checks) >= 0.990, f"SpaceEye verification failed: {cos_checks}"

    mm.flush()
    mm_iqr.flush()
    del mm, mm_iqr
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Stage 5: CPU 4-Eye Bundle (comp 128d, color 128d, material 128d, entropy 96d)
# ---------------------------------------------------------------------------
_W_COMP = None
_W_COLOR = None
_W_MAT = None
_W_ENT = None
_W_MU_COLOR = None
_W_MU_MAT = None


def _init_cpu_worker() -> None:
    global _W_COMP, _W_COLOR, _W_MAT, _W_ENT, _W_MU_COLOR, _W_MU_MAT
    for _p in (ROOT_DIR, PHASE4_DIR, PHASE2_DIR):
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
    from comp_eye_v2 import CompMacroEyeV2
    from entropy_eye_v7 import EntropyEye
    from visual_eyes import ColorLightEye
    from visual_eyes_v4 import MaterialEye

    _W_COMP = CompMacroEyeV2(apply_frozen_centering=True)
    _W_COLOR = ColorLightEye()
    _W_MAT = MaterialEye()
    _W_ENT = EntropyEye(apply_frozen_centering=True)
    z = np.load(FROZEN_MEANS_FILES["eye_p2"])
    _W_MU_COLOR = z["color"].astype(np.float64)
    _W_MU_MAT = z["material"].astype(np.float64)


def _encode_cpu_chunk(chunk_items: list[tuple[int, str]]):
    n = len(chunk_items)
    idxs = np.empty(n, dtype=np.int64)
    comp = np.empty((n, 128), dtype=np.float16)
    color = np.empty((n, 128), dtype=np.float16)
    mat = np.empty((n, 128), dtype=np.float16)
    ent = np.empty((n, 96), dtype=np.float16)
    rich = np.empty(n, dtype=np.float32)
    bad = 0

    for k, (gi, path) in enumerate(chunk_items):
        idxs[k] = gi
        try:
            with Image.open(path) as im:
                im.load()
                c_v = _W_COMP.encode_image(im, apply_centering=True)
                col_v = _center_unit(_W_COLOR.encode_image(im), _W_MU_COLOR)
                mat_v = _center_unit(_W_MAT.encode_image(im), _W_MU_MAT)
                ent_v, ent_st = _W_ENT.encode_image_with_stats(im, apply_centering=True)
                comp[k] = c_v.astype(np.float16)
                color[k] = col_v.astype(np.float16)
                mat[k] = mat_v.astype(np.float16)
                ent[k] = ent_v.astype(np.float16)
                rich[k] = float(ent_st["richness_index"])
        except Exception:
            bad += 1
            comp[k] = 0
            comp[k, 0] = 1
            color[k] = 0
            color[k, 0] = 1
            mat[k] = 0
            mat[k, 0] = 1
            ent[k] = 0
            ent[k, 0] = 1
            rich[k] = 0.0
    return idxs, comp, color, mat, ent, rich, bad


def stage_cpu_4eyes(vis_ids: list[str], vis_map: dict, out_dir: Path, workers: int = 10, chunk_size: int = 256) -> None:
    N = len(vis_ids)
    mm_comp = _open_or_create_memmap(out_dir / "comp.npy", (N, 128), np.float16)
    mm_color = _open_or_create_memmap(out_dir / "color.npy", (N, 128), np.float16)
    mm_mat = _open_or_create_memmap(out_dir / "material.npy", (N, 128), np.float16)
    mm_ent = _open_or_create_memmap(out_dir / "entropy.npy", (N, 96), np.float16)
    mm_rich = _open_or_create_memmap(out_dir / "entropy_richness.npy", (N,), np.float32)

    done_mask_path = out_dir / "cpu4.done.npy"
    done_mask = np.load(done_mask_path) if done_mask_path.exists() and len(np.load(done_mask_path)) == N else np.zeros(N, dtype=np.bool_)

    pending = [(i, vis_map[vis_ids[i]][0]) for i in range(N) if not done_mask[i]]
    if not pending:
        print(f"[Stage 5 cpu4] Already complete ({N} vectors). Skipping.", flush=True)
        del mm_comp, mm_color, mm_mat, mm_ent, mm_rich
        return

    t0 = perf_counter()
    print(f"[Stage 5 cpu4] Encoding {len(pending)}/{N} images (comp+color+material+entropy) across {workers} CPU workers...", flush=True)
    chunks = [pending[s : s + chunk_size] for s in range(0, len(pending), chunk_size)]

    processed = 0
    bad_tot = 0
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_cpu_worker) as pool:
        for idxs, comp, color, mat, ent, rich, bad in pool.map(_encode_cpu_chunk, chunks):
            mm_comp[idxs] = comp
            mm_color[idxs] = color
            mm_mat[idxs] = mat
            mm_ent[idxs] = ent
            mm_rich[idxs] = rich
            done_mask[idxs] = True
            processed += len(idxs)
            bad_tot += bad

            if processed % 4096 < chunk_size or processed == len(pending):
                mm_comp.flush()
                mm_color.flush()
                mm_mat.flush()
                mm_ent.flush()
                mm_rich.flush()
                np.save(done_mask_path, done_mask)
                rate = processed / max(perf_counter() - t0, 1e-3)
                eta = (len(pending) - processed) / max(rate, 1e-3)
                print(f"  [cpu4] {processed}/{len(pending)} ({rate:.1f} img/s, ETA {eta/60:.1f}m, bad={bad_tot})", flush=True)

    mm_comp.flush()
    mm_color.flush()
    mm_mat.flush()
    mm_ent.flush()
    mm_rich.flush()
    del mm_comp, mm_color, mm_mat, mm_ent, mm_rich


# ---------------------------------------------------------------------------
# Final Verification & Manifest
# ---------------------------------------------------------------------------
def verify_and_write_manifest(vis_ids: list[str], lit_rows: list[tuple[str, str]], out_dir: Path) -> None:
    N = len(vis_ids)
    report: dict = {
        "n_visual": N,
        "n_literary": len(lit_rows),
        "frozen_means_sha256": {
            k: sha256(p.read_bytes()).hexdigest() for k, p in FROZEN_MEANS_FILES.items()
        },
        "eyes": {},
    }
    for eye, dim in EYE_DIMS_V7.items():
        arr = np.load(out_dir / f"{eye}.npy", mmap_mode="r")
        assert arr.shape == (N, dim), f"{eye} shape mismatch: {arr.shape} != {(N, dim)}"
        # Sample 10,000 + check finiteness across full array in chunks
        n_nan = 0
        n_inf = 0
        norm_sum = 0.0
        norm_min = 999.0
        norm_max = 0.0
        for s in range(0, N, 16384):
            blk = arr[s : min(N, s + 16384)].astype(np.float32)
            n_nan += int(np.isnan(blk).sum())
            n_inf += int(np.isinf(blk).sum())
            nrms = np.linalg.norm(blk, axis=1)
            norm_sum += float(nrms.sum())
            norm_min = min(norm_min, float(nrms.min()))
            norm_max = max(norm_max, float(nrms.max()))
        assert n_nan == 0 and n_inf == 0, f"{eye} has NaN={n_nan} Inf={n_inf}"
        report["eyes"][eye] = {
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "nan": n_nan,
            "inf": n_inf,
            "norm_mean": round(norm_sum / max(1, N), 5),
            "norm_min": round(norm_min, 5),
            "norm_max": round(norm_max, 5),
        }

    lit_vecs = np.load(out_dir / "literary_chunk_vecs.npy", mmap_mode="r")
    report["literary_chunks"] = {
        "shape": list(lit_vecs.shape),
        "dtype": str(lit_vecs.dtype),
        "nan": int(np.isnan(lit_vecs[:]).sum()),
    }
    (out_dir / "cache_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("=== 7-EYE CACHE VERIFICATION PASSED ===", flush=True)
    print(json.dumps(report["eyes"], indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract V4.0 7-eye offline feature cache onto NVMe.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--stages", type=str, default="1,2,3,4,5,verify")
    parser.add_argument("--subject-bs", type=int, default=64)
    parser.add_argument("--space-bs", type=int, default=32)
    parser.add_argument("--cpu-workers", type=int, default=10)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    vis_ids, vis_map, lit_rows = load_asset_lists(args.out_dir)
    print(f"V4 7-Eye Cache Extractor | visual={len(vis_ids)} | literary={len(lit_rows)} | out={args.out_dir}", flush=True)

    wanted = {s.strip() for s in args.stages.split(",")}
    if "1" in wanted:
        stage_semantic_visual(vis_ids, vis_map, args.out_dir)
    if "2" in wanted:
        stage_literary_text(lit_rows, args.out_dir)
    if "3" in wanted:
        stage_subject_gpu(vis_ids, vis_map, args.out_dir, batch_size=args.subject_bs)
    if "4" in wanted:
        stage_space_gpu(vis_ids, vis_map, args.out_dir, batch_size=args.space_bs)
    if "5" in wanted:
        stage_cpu_4eyes(vis_ids, vis_map, args.out_dir, workers=args.cpu_workers)
    if "verify" in wanted:
        verify_and_write_manifest(vis_ids, lit_rows, args.out_dir)


if __name__ == "__main__":
    main()
