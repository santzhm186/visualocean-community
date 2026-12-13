r"""VisualOcean V3.2 — Two-Tier Reality-Frame Epistemic Tag Registry for Visual & Text Memories.

Two-Level Epistemic Taxonomy (Human Source Monitoring):
  Tier 1 (`reality_frame`):
    1. `first_person_world`  : “我作为个体眼中的世界” — direct first-person physical reality seen through my own eyes
    2. `world_within_world`  : “我眼中看到的世界中的世界” — framed/mediated/imagined worlds nested inside reality

  Tier 2 (`source_medium`, 5 canonical channels for neural & ocean embedding):
    0. `lived_reality`       (`first_person_world`)  — real streets, home, nature, people, animals, tactile craft
    1. `print_art_magazine`  (`world_within_world`)  — picture books, magazines, paintings, printmaking, gallery photos
    2. `film_tv`             (`world_within_world`)  — cinema frames, TV stills, film cinematography
    3. `game_virtual`        (`world_within_world`)  — video game frames, interactive 3D virtual worlds
    4. `literary_imagined`   (`world_within_world`)  — novels, fables, poetry & prose evoking mental imagery

Zero modifications to frozen Phase-1/Phase-2 files (`ocean_kernel.py` etc.):
- Registry maps every `asset_id` / `doc_id` -> `(reality_frame, source_medium, channel_idx)`.
- Every ocean island automatically derives its empirical 5-channel `reality_frame_dist` from its `obs_ids`.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import numpy as np

PHASE4_DIR = Path(__file__).resolve().parent
CORP_V6_DIR = PHASE4_DIR / "corpora_v6"
V6_INDEX_JSON = CORP_V6_DIR / "step14_v6_index.json"
REALITY_FRAME_REGISTRY_JSON = CORP_V6_DIR / "reality_frame_registry.json"

REALITY_FRAMES = ("first_person_world", "world_within_world")
SOURCE_MEDIA = (
    "lived_reality",       # 0: first_person_world
    "print_art_magazine",  # 1: world_within_world
    "film_tv",             # 2: world_within_world
    "game_virtual",        # 3: world_within_world
    "literary_imagined",   # 4: world_within_world
)
SOURCE_MEDIUM_TO_IDX = {name: i for i, name in enumerate(SOURCE_MEDIA)}
NUM_SOURCE_MEDIA = len(SOURCE_MEDIA)

MEDIUM_TO_REALITY_FRAME = {
    "lived_reality": "first_person_world",
    "print_art_magazine": "world_within_world",
    "film_tv": "world_within_world",
    "game_virtual": "world_within_world",
    "literary_imagined": "world_within_world",
}

MEDIUM_LABELS_ZH = {
    "lived_reality": "个体亲历世界(双眼所见)",
    "print_art_magazine": "画册/绘本/杂志/艺术(世界中世界)",
    "film_tv": "电视/电影镜头(世界中世界)",
    "game_virtual": "游戏/虚拟世界(世界中世界)",
    "literary_imagined": "小说/文字脑海意象(世界中世界)",
}

# Explicit deterministic mapping of existing V6 sub-buckets to canonical epistemic channels
_VISUAL_SUBBUCKET_TO_MEDIUM = {
    # World-within-world: print, art, picturebook, magazine/curated editorial photography
    "simple_picturebook": "print_art_magazine",
    "storybook_watercolor_crayon": "print_art_magazine",
    "p2_picturebook_craft": "print_art_magazine",
    "printmaking_line_ink": "print_art_magazine",
    "contemporary_photo": "print_art_magazine",
    # Future explicit visual sub-buckets
    "film_tv": "film_tv",
    "cinema_stills": "film_tv",
    "movie_frames": "film_tv",
    "game_virtual": "game_virtual",
    "game_screenshots": "game_virtual",
    "virtual_worlds": "game_virtual",
    "magazine_illustration": "print_art_magazine",
}


def classify_visual_item(item: dict) -> dict:
    """Classify a visual memory item into Tier-1 `reality_frame` and Tier-2 `source_medium`."""
    explicit_med = item.get("source_medium")
    if explicit_med in SOURCE_MEDIUM_TO_IDX:
        med = str(explicit_med)
    else:
        sb = str(item.get("sub_bucket") or "").strip().lower()
        med = _VISUAL_SUBBUCKET_TO_MEDIUM.get(sb, "lived_reality")
    rf = MEDIUM_TO_REALITY_FRAME[med]
    return {
        "reality_frame": rf,
        "source_medium": med,
        "medium_idx": SOURCE_MEDIUM_TO_IDX[med],
    }


def classify_text_item(item: dict) -> dict:
    """Classify a text/literary memory item -> `world_within_world / literary_imagined`."""
    explicit_med = item.get("source_medium")
    med = str(explicit_med) if explicit_med in SOURCE_MEDIUM_TO_IDX else "literary_imagined"
    rf = MEDIUM_TO_REALITY_FRAME[med]
    return {
        "reality_frame": rf,
        "source_medium": med,
        "medium_idx": SOURCE_MEDIUM_TO_IDX[med],
    }


def build_and_save_reality_frame_registry(
    index_json: Path = V6_INDEX_JSON,
    out_json: Path = REALITY_FRAME_REGISTRY_JSON,
) -> dict:
    """Tag all 10,354 visual items + 3,500 text items and save immutable epistemic registry."""
    meta = json.loads(index_json.read_text(encoding="utf-8"))
    items_map: dict[str, dict] = {}
    vis_rf_c, vis_med_c = Counter(), Counter()
    txt_rf_c, txt_med_c = Counter(), Counter()

    for it in meta["visual_items"]:
        aid = str(it["asset_id"])
        tag = classify_visual_item(it)
        items_map[aid] = tag
        vis_rf_c[tag["reality_frame"]] += 1
        vis_med_c[tag["source_medium"]] += 1

    for it in meta.get("text_items", []):
        did = str(it["doc_id"])
        tag = classify_text_item(it)
        items_map[did] = tag
        txt_rf_c[tag["reality_frame"]] += 1
        txt_med_c[tag["source_medium"]] += 1

    # Also tag every text chunk label (`doc_id#chunk`) if present
    for clab in meta.get("doc_chunk_labels", []):
        s_clab = str(clab)
        if s_clab not in items_map:
            base = s_clab.split("#", 1)[0]
            items_map[s_clab] = items_map.get(base, {
                "reality_frame": "world_within_world",
                "source_medium": "literary_imagined",
                "medium_idx": SOURCE_MEDIUM_TO_IDX["literary_imagined"],
            })

    registry = {
        "version": "v3.2_reality_frames",
        "reality_frames": list(REALITY_FRAMES),
        "source_media": list(SOURCE_MEDIA),
        "medium_labels_zh": MEDIUM_LABELS_ZH,
        "summary": {
            "visual_total": len(meta["visual_items"]),
            "visual_by_reality_frame": dict(vis_rf_c),
            "visual_by_source_medium": dict(vis_med_c),
            "text_total": len(meta.get("text_items", [])),
            "text_by_reality_frame": dict(txt_rf_c),
            "text_by_source_medium": dict(txt_med_c),
            "ready_extensible_slots": ["film_tv", "game_virtual", "print_art_magazine", "literary_imagined"],
        },
        "items": items_map,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(registry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return registry


def load_reality_frame_lookup(registry_json: Path = REALITY_FRAME_REGISTRY_JSON) -> dict[str, int]:
    """Fast `obs_id -> medium_idx (0..4)` lookup for ocean islands & Memory Transformer KV tokens."""
    if not registry_json.exists():
        reg = build_and_save_reality_frame_registry(out_json=registry_json)
    else:
        reg = json.loads(registry_json.read_text(encoding="utf-8"))
    return {k: int(v["medium_idx"]) for k, v in reg["items"].items()}


def island_reality_frame_dist(obs_ids: list[str], lookup: dict[str, int]) -> np.ndarray:
    """Compute empirical 5-channel source-medium probability vector for an ocean island."""
    vec = np.zeros(NUM_SOURCE_MEDIA, dtype=np.float32)
    for oid in obs_ids:
        idx = lookup.get(str(oid))
        if idx is None and "#" in str(oid):
            idx = lookup.get(str(oid).split("#", 1)[0])
        if idx is not None and 0 <= idx < NUM_SOURCE_MEDIA:
            vec[idx] += 1.0
    s = float(vec.sum())
    if s > 0.0:
        vec /= s
    else:
        # Unlabeled live self-experience defaults to `lived_reality` (0)
        vec[0] = 1.0
    return vec
