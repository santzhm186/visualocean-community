"""VisualOcean V4.0 — Outer-Skin Strict 1-Hop Object Semantic Co-Occurrence Engine (`V4-D10`).

Strict Compliance with `V4-D10`:
  1. Built EXCLUSIVELY from the individual character's own live A-chain (`L0-L3`) `obs_ids`
     and their objective `object_tags` (ZERO external encyclopedias, ZERO manual aesthetic dicts).
  2. Separated by epistemic `reality_frame` (`first_person_world` vs `world_within_world`).
  3. STRICTLY 1-HOP ONLY (`multi-anchor intersection + weighted PMI + IDF denoising`):
     prevents transitive drift (e.g. campfire -> forest -> graphics card).
  4. Optional lightweight SigLIP2 cosine (>0.85) soft-synonym alignment to unify lexical aliases.
  5. 7th-Eye `EntropyEye` richness-gap budgeted injection (`1..6` complementary objects).
"""

from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np

from v4_ocean_engine import EYE_NAMES_V7, V4DevelopmentalOcean, strip_obs_suffix

REALITY_FRAME_KEYS = ("first_person_world", "world_within_world")

# Upstream dataset/VLM metadata & captioner filler tics (NOT physical scene objects).
# Real physical objects (e.g. feral pigeon, lighthouse, swan, ferry, squirrel, stone bridge,
# camera, window frame, sketchbook) are strictly preserved.
METADATA_FILLER_EXACT: frozenset[str] = frozenset({
    "photograph", "photo", "image", "picture", "pictures", "painting", "paintings",
    "drawing", "drawings", "illustration", "illustrations", "film frame", "fine art",
    "art", "modern art", "chinese art", "japanese art", "art catalog", "genre painting",
    "abstract painting", "sketch and study", "3d world", "illustrated guide",
    "picture card", "page", "number", "text", "word", "font", "logo", "caption",
    "label", "background", "backgrounds", "foreground", "texture", "color", "colour",
    "dark", "darkness", "bright", "warm", "cool", "mood", "moody", "happy mood",
    "calm", "fast", "fast shutter", "slow", "pose", "bokeh", "blur", "close up",
    "close-up", "closeup", "aerial view", "macro photography", "photography",
    "portrait", "scenery", "scene", "outdoors", "indoors", "nature",
    "animal", "mammal", "vertebrate", "invertebrate", "organism", "terrestrial animal",
    "leisure activities", "working out", "walking", "reading", "hiking", "flight",
    "object", "thing", "real-world wildlife photograph", "children's book illustration",
    "architectural drawing", "card stock", "color swatch", "visual arts",
    "stock photo", "screenshot", "wallpaper", "digital art", "concept art",
    "indian and southeast asian art", "european painting and sculpture",
    "modern european painting and sculpture", "eastern classical art and gardens",
    "poetic exploration and cozy nature", "coastal and oceanic landforms",
})

METADATA_FILLER_SUFFIXES: tuple[str, ...] = (
    " photograph", " photography", " illustration", " illustrations",
    " painting", " painting and sculpture", " art", " art and gardens",
    " shutter", " mood", " view", " shot", " style", " aesthetic",
    " render", " wallpaper",
)

METADATA_FILLER_PREFIXES: tuple[str, ...] = (
    "real-world ", "stock ", "high resolution ", "close up ", "macro ", "poetic ",
)


def _clean_tag(t: str) -> str:
    return " ".join(str(t).strip().lower().split())


def is_metadata_filler_tag(tag: str) -> bool:
    """Return True if `tag` is an upstream dataset slug, medium label, or captioner tic rather than an object."""
    t = _clean_tag(tag)
    if not t or len(t) <= 1 or len(t) > 38:
        return True
    if "/" in t or "_" in t or len(t.split()) > 5:
        return True
    if t in METADATA_FILLER_EXACT:
        return True
    if any(t.endswith(sfx) for sfx in METADATA_FILLER_SUFFIXES):
        return True
    if any(t.startswith(pfx) for pfx in METADATA_FILLER_PREFIXES):
        return True
    return False


class V4ObjectSkin:
    """Character-specific 1-hop object co-occurrence skin derived purely from live A-chain memories."""

    def __init__(self, char_id: str = "") -> None:
        self.char_id = char_id
        # Per reality_frame:
        #   tag_weight[tag] -> weighted live activity mass
        #   tag_df[tag]     -> distinct weighted asset count (for IDF suppression of ubiquitous words)
        #   cooc[a][b]      -> direct same-image weighted co-occurrence (1-hop only!)
        #   total_mass      -> sum of asset weights in this frame
        #   total_docs      -> count of unique assets with tags in this frame
        self.frames: dict[str, dict[str, Any]] = {
            rf: {
                "tag_weight": {},
                "tag_df": {},
                "cooc": {},
                "total_mass": 0.0,
                "total_docs": 0,
            }
            for rf in REALITY_FRAME_KEYS
        }
        self.synonym_map: dict[str, str] = {}

    @classmethod
    def build_from_ocean(
        cls,
        v4_ocean: V4DevelopmentalOcean,
        object_tags_lookup: dict[str, list[str]],
        frame_lookup: dict[str, int],
        *,
        char_id: str = "",
        tag_embed_fn: Callable[[list[str]], np.ndarray] | None = None,
        synonym_cos_threshold: float = 0.85,
        max_neighbors_per_tag: int = 48,
    ) -> "V4ObjectSkin":
        skin = cls(char_id=char_id or v4_ocean.branch_id)

        # 1. Gather live A-chain activity weight per observed base `asset_id` across L0-L3
        asset_w: dict[str, float] = defaultdict(float)
        for e in EYE_NAMES_V7:
            oc = v4_ocean.ocean.eyes[e]
            p = oc.params
            for L in (0, 1, 2):
                kappa = p.deep_kappa if L == 0 else p.fatigue_kappa[L]
                for isl in oc.layers[L].values():
                    act = max(0.0, float(isl.heat) - kappa * float(isl.fatigue))
                    if act <= 1e-4 or not isl.obs_ids:
                        continue
                    w = act * math.log1p(max(1, isl.contact_count)) / max(1, len(isl.obs_ids))
                    for oid in isl.obs_ids:
                        asset_w[strip_obs_suffix(oid)] += w
            for lid, depth in oc._depth[3].items():
                if depth <= 0:
                    continue
                isl = oc.layers[3].get(lid)
                if isl is None or not isl.obs_ids:
                    continue
                w = p.cold_heat * math.log1p(depth) / max(1, len(isl.obs_ids))
                for oid in isl.obs_ids:
                    asset_w[strip_obs_suffix(oid)] += w

        # Also include surviving visual_history items with small base weight if compacted out of obs_ids cap
        for aid, _gm, _med, is_cold in v4_ocean.visual_history:
            if aid not in asset_w and aid in object_tags_lookup:
                asset_w[aid] = 0.15 if is_cold else 0.05

        # 2. Optional SigLIP2 soft-synonym clustering over observed vocabulary
        raw_tag_totals: dict[str, float] = defaultdict(float)
        for aid, w in asset_w.items():
            tags = object_tags_lookup.get(aid)
            if not tags:
                continue
            for t in set(_clean_tag(x) for x in tags if _clean_tag(x) and not is_metadata_filler_tag(x)):
                raw_tag_totals[t] += w

        syn_map: dict[str, str] = {}
        if tag_embed_fn is not None and len(raw_tag_totals) >= 2:
            vocab = sorted(raw_tag_totals.keys(), key=lambda t: -raw_tag_totals[t])
            vecs = np.asarray(tag_embed_fn(vocab), dtype=np.float32)
            nrms = np.linalg.norm(vecs, axis=1, keepdims=True)
            vecs = vecs / np.maximum(nrms, 1e-12)
            canon_list: list[str] = []
            canon_vecs: list[np.ndarray] = []
            for idx, tag in enumerate(vocab):
                v = vecs[idx]
                merged = False
                if canon_vecs:
                    sims = np.dot(np.stack(canon_vecs, axis=0), v)
                    best_i = int(np.argmax(sims))
                    if float(sims[best_i]) >= synonym_cos_threshold:
                        syn_map[tag] = canon_list[best_i]
                        merged = True
                if not merged:
                    syn_map[tag] = tag
                    canon_list.append(tag)
                    canon_vecs.append(v)
        else:
            syn_map = {t: t for t in raw_tag_totals}
        skin.synonym_map = syn_map

        # 3. Accumulate 1-hop direct same-image co-occurrence split by reality_frame
        acc_tw = {rf: defaultdict(float) for rf in REALITY_FRAME_KEYS}
        acc_df = {rf: defaultdict(int) for rf in REALITY_FRAME_KEYS}
        acc_cooc = {rf: defaultdict(lambda: defaultdict(float)) for rf in REALITY_FRAME_KEYS}
        acc_mass = {rf: 0.0 for rf in REALITY_FRAME_KEYS}
        acc_docs = {rf: 0 for rf in REALITY_FRAME_KEYS}

        for aid, w in asset_w.items():
            raw_tags = object_tags_lookup.get(aid)
            if not raw_tags or w <= 0.0:
                continue
            med_idx = int(frame_lookup.get(aid, 0))
            rf = "first_person_world" if med_idx == 0 else "world_within_world"
            uniq = sorted(
                set(
                    syn_map.get(_clean_tag(t), _clean_tag(t))
                    for t in raw_tags
                    if _clean_tag(t) and not is_metadata_filler_tag(t)
                )
            )
            if len(uniq) < 1:
                continue
            acc_mass[rf] += w
            acc_docs[rf] += 1
            for t in uniq:
                acc_tw[rf][t] += w
                acc_df[rf][t] += 1
            # Strictly 1-hop: only direct co-occurrence inside the SAME single asset!
            for i in range(len(uniq)):
                a = uniq[i]
                for j in range(i + 1, len(uniq)):
                    b = uniq[j]
                    acc_cooc[rf][a][b] += w
                    acc_cooc[rf][b][a] += w

        # 4. Prune to compact top-K neighbors per tag for lightweight JSON packaging
        for rf in REALITY_FRAME_KEYS:
            compact_cooc: dict[str, dict[str, float]] = {}
            for a, nbrs in acc_cooc[rf].items():
                top_n = sorted(nbrs.items(), key=lambda kv: -kv[1])[:max_neighbors_per_tag]
                compact_cooc[a] = {b: round(float(v), 5) for b, v in top_n}
            skin.frames[rf] = {
                "tag_weight": {t: round(float(v), 5) for t, v in acc_tw[rf].items()},
                "tag_df": {t: int(v) for t, v in acc_df[rf].items()},
                "cooc": compact_cooc,
                "total_mass": round(float(acc_mass[rf]), 5),
                "total_docs": int(acc_docs[rf]),
            }

        return skin

    def _canonicalize(self, tag: str) -> str:
        t = _clean_tag(tag)
        return self.synonym_map.get(t, t)

    def suggest_complementary_objects(
        self,
        anchor_tags: list[str],
        *,
        entropy_gap: float = 0.5,
        reality_frame: str = "first_person_world",
        min_k: int = 1,
        max_k: int = 6,
    ) -> list[dict[str, Any]]:
        """Strict 1-hop multi-anchor intersection + PMI + IDF object suggestion, budgeted by 7th-eye entropy gap."""
        rf = reality_frame if reality_frame in REALITY_FRAME_KEYS else "first_person_world"
        f = self.frames[rf]
        total_mass = float(f["total_mass"])
        total_docs = max(1, int(f["total_docs"]))
        if total_mass <= 0.0:
            # Fallback to the other reality frame only if current frame is completely empty
            other = "world_within_world" if rf == "first_person_world" else "first_person_world"
            f = self.frames[other]
            rf = other
            total_mass = float(f["total_mass"])
            total_docs = max(1, int(f["total_docs"]))
            if total_mass <= 0.0:
                return []

        tw = f["tag_weight"]
        df = f["tag_df"]
        cooc = f["cooc"]

        anchors = [self._canonicalize(a) for a in anchor_tags if _clean_tag(a)]
        anchor_set = set(anchors)
        active_anchors = [a for a in dict.fromkeys(anchors) if a in cooc]
        if not active_anchors:
            return []

        # Strictly 1-hop candidates: union of DIRECT neighbors of active_anchors only!
        cand_pmi: dict[str, float] = defaultdict(float)
        cand_hits: dict[str, int] = defaultdict(int)
        cand_raw_w: dict[str, float] = defaultdict(float)

        for a in active_anchors:
            wa = float(tw.get(a, 0.0))
            if wa <= 0.0:
                continue
            pa = wa / total_mass
            for b, wab in cooc[a].items():
                if b in anchor_set or is_metadata_filler_tag(b):
                    continue
                wb = float(tw.get(b, 0.0))
                if wb <= 0.0 or wab <= 0.0:
                    continue
                pb = wb / total_mass
                pab = float(wab) / total_mass
                pmi = math.log((pab + 1e-9) / (pa * pb + 1e-9))
                if pmi <= 0.0:
                    continue
                cand_pmi[b] += pmi
                cand_hits[b] += 1
                cand_raw_w[b] += float(wab)

        if not cand_pmi:
            return []

        # Multi-anchor intersection boost + IDF suppression of ubiquitous generic terms
        scored: list[dict[str, Any]] = []
        n_anc = len(active_anchors)
        for b, sum_pmi in cand_pmi.items():
            hits = cand_hits[b]
            doc_freq = max(1, int(df.get(b, 1)))
            doc_ratio = doc_freq / total_docs
            # Smooth IDF factor: terms appearing in >65% of all images are strongly suppressed
            idf = math.log((total_docs + 1.0) / (1.0 + doc_freq))
            if doc_ratio > 0.65:
                idf *= max(0.05, (1.0 - doc_ratio) / 0.35)
            # Intersection synergy: objects directly co-occurring with MULTIPLE scene anchors rank highest
            intersect_boost = (1.0 + (hits - 1) * 0.85) if n_anc > 1 else 1.0
            activity_factor = math.log1p(cand_raw_w[b])
            score = (sum_pmi / hits) * intersect_boost * max(0.01, idf) * max(0.25, activity_factor)
            scored.append({
                "tag": b,
                "score": round(float(score), 4),
                "anchor_hits": int(hits),
                "pmi_mean": round(float(sum_pmi / hits), 4),
                "idf": round(float(idf), 4),
                "frame": rf,
            })

        scored.sort(key=lambda r: (-r["score"], -r["anchor_hits"], r["tag"]))
        gap = max(0.0, min(1.0, float(entropy_gap)))
        budget = max(min_k, min(max_k, int(round(min_k + (max_k - min_k) * gap))))
        if n_anc >= 2:
            # Strict V4-D10 multi-anchor intersection priority: prefer candidates co-occurring with >=2 anchors
            strict_inter = [r for r in scored if r["anchor_hits"] >= 2]
            if len(strict_inter) >= min_k:
                return strict_inter[:budget]
        return scored[:budget]

    def save(self, path: Path | str) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "v4_d10_1hop_object_skin",
            "char_id": self.char_id,
            "synonym_map": self.synonym_map,
            "frames": self.frames,
        }
        p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: Path | str) -> "V4ObjectSkin":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        skin = cls(char_id=str(data.get("char_id", "")))
        skin.synonym_map = dict(data.get("synonym_map", {}))
        skin.frames = dict(data.get("frames", {}))
        return skin
