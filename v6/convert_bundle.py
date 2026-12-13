"""Migrate a trusted legacy `.pkl.gz` / `.pt` V6 bundle to the pickle-free `safetensors` + `json.gz` format."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import torch

from v5.contracts import assert_frozen_core_intact
from v5.export_lightweight import verify_lightweight_equivalence

from ._cli import utf8_output
from .bchain_v6 import V6UnifiedMemoryTransformer
from .bundle_io import (
    BUNDLE_FORMAT_V1,
    SAFE_BCHAIN_TENSORS,
    SAFE_BUNDLE_FILES,
    has_legacy_pickle_bundle,
    has_safe_bundle,
)
from .ocean_v6 import VisualOceanV6


def verify_v6_equivalence(orig: VisualOceanV6, reloaded: VisualOceanV6) -> dict[str, Any]:
    """Verify lossless mathematical equivalence across Level 1, Level 2 entities, spatial field, and stats."""
    l1 = verify_lightweight_equivalence(orig.scene_ocean, reloaded.scene_ocean)

    eo_a, eo_b = orig.entity_ocean, reloaded.entity_ocean
    if set(eo_a.prototypes.keys()) != set(eo_b.prototypes.keys()):
        raise ValueError("Entity prototype IDs differ after reload.")
    if eo_a.l3_sealed_pids != eo_b.l3_sealed_pids:
        raise ValueError("Entity L3 sealed PIDs differ after reload.")
    max_ent_cos_err = 0.0
    for pid, pa in eo_a.prototypes.items():
        pb = eo_b.prototypes[pid]
        if pa.tier != pb.tier or pa.count != pb.count or pa.dominant_label() != pb.dominant_label():
            raise ValueError(f"Entity {pid} metadata mismatch after reload.")
        cos_err = abs(1.0 - float(np.dot(pa.sem_center, pb.sem_center)))
        if cos_err > 1e-3:
            raise ValueError(f"Entity {pid} semantic cosine error {cos_err}")
        max_ent_cos_err = max(max_ent_cos_err, cos_err)

    sf_a, sf_b = orig.spatial_field, reloaded.spatial_field
    if set(sf_a.pairs.keys()) != set(sf_b.pairs.keys()):
        raise ValueError("Spatial pair keys differ after reload.")
    max_sp_err = 0.0
    for key, ma in sf_a.pairs.items():
        mb = sf_b.pairs[key]
        if len(ma) != len(mb):
            raise ValueError(f"Spatial mode count mismatch for {key}")
        for x, y in zip(ma, mb):
            err = float(np.max(np.abs(x.center_xyz - y.center_xyz)))
            if err > 5e-2:
                raise ValueError(f"Spatial mode center drift {err} for {key}")
            max_sp_err = max(max_sp_err, err)

    if set(orig.island_stats.keys()) != set(reloaded.island_stats.keys()):
        raise ValueError("IslandSceneStats keys differ after reload.")
    if orig.scene_to_entity != reloaded.scene_to_entity:
        raise ValueError("scene_to_entity bridge differs after reload.")

    return {
        "ok": True,
        "l1_max_center_cosine_error": round(float(l1["max_center_cosine_error"]), 8),
        "l2_entities": len(eo_b.prototypes),
        "l2_max_sem_cosine_error": round(float(max_ent_cos_err), 8),
        "spatial_pairs": len(sf_b.pairs),
        "spatial_max_center_abs_error": round(float(max_sp_err), 6),
        "island_stats": len(reloaded.island_stats),
    }


def convert_bundle(
    src_dir: Path | str,
    out_dir: Path | str,
    *,
    allow_legacy_pickle: bool = False,
    verify: bool = True,
    release_tag: str | None = None,
) -> dict[str, Any]:
    """Convert a V6 bundle directory into a clean pickle-free `safetensors` + `json.gz` directory."""
    assert_frozen_core_intact()
    src = Path(src_dir).expanduser().resolve()
    dst = Path(out_dir).expanduser().resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"Source bundle directory not found: {src}")
    if dst == src:
        raise ValueError("Output directory must be different from source directory.")
    if dst.exists() and (not dst.is_dir() or any(dst.iterdir())):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {dst}")

    if not has_safe_bundle(src) and has_legacy_pickle_bundle(src) and not allow_legacy_pickle:
        raise ValueError(
            "Source uses legacy pickle files. Pass --allow-legacy-pickle only if you trust this local bundle."
        )

    v6_ocean = VisualOceanV6.load_portable_bundle(src, allow_legacy_pickle=allow_legacy_pickle)
    bchain_src = src / SAFE_BCHAIN_TENSORS if (src / SAFE_BCHAIN_TENSORS).is_file() else (src / "v6_bchain_fp16.pt")
    if not bchain_src.is_file():
        raise FileNotFoundError(f"Missing B-chain weights in {src}")
    model = V6UnifiedMemoryTransformer.load_v6_checkpoint(bchain_src, device="cpu")

    dst.mkdir(parents=True, exist_ok=True)
    ocean_info = v6_ocean.save_portable_bundle(dst)
    bchain_cfg = {
        "d_model": model.d_model,
        "n_heads": model.blocks[0].n_heads,
        "n_layers": len(model.blocks),
        "n_modes": model.n_modes,
        "spatial_modes": model.spatial_modes,
        "dropout": model.blocks[0].attn_drop.p,
    }
    bchain_dst = model.export_v6_fp16(dst / SAFE_BCHAIN_TENSORS, bchain_cfg)
    bchain_mb = round(bchain_dst.stat().st_size / 1_000_000, 2)

    # Copy documentation & license files if present
    for extra in sorted(src.iterdir()):
        if extra.is_file() and (extra.name == "LICENSE" or extra.suffix.lower() == ".md"):
            shutil.copy2(extra, dst / extra.name)

    # Preserve manifest metadata while recording the new pickle-free format & sizes
    manifest_src = next((src / n for n in ("v6_manifest.json", "manifest_v6.json") if (src / n).is_file()), None)
    manifest: dict[str, Any] = {}
    if manifest_src is not None:
        try:
            loaded_meta = json.loads(manifest_src.read_text(encoding="utf-8-sig"))
            if isinstance(loaded_meta, dict):
                manifest = loaded_meta
        except (OSError, ValueError):
            manifest = {}

    manifest["bundle_format"] = BUNDLE_FORMAT_V1
    if release_tag:
        manifest["release_tag"] = release_tag
    manifest["bchain_mb"] = bchain_mb
    manifest["ocean_mb"] = ocean_info["ocean_total_mb"]
    manifest["total_bundle_mb"] = round(float(ocean_info["ocean_total_mb"]) + bchain_mb, 2)
    prev_bd = manifest.get("bundle_breakdown") if isinstance(manifest.get("bundle_breakdown"), dict) else {}
    prev_audit = prev_bd.get("audit") if isinstance(prev_bd.get("audit"), dict) else {}
    new_audit = dict(ocean_info["audit"])
    # Preserve original pre-prune training spatial pair count when converting an already-exported bundle
    if isinstance(prev_audit.get("training_spatial_pairs"), int):
        new_audit["training_spatial_pairs"] = prev_audit["training_spatial_pairs"]
    manifest["bundle_breakdown"] = {**ocean_info, "audit": new_audit}
    manifest["binary_sha256"] = {
        fname: hashlib.sha256((dst / fname).read_bytes()).hexdigest()
        for fname in SAFE_BUNDLE_FILES
    }
    (dst / "v6_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    verification: dict[str, Any] = {"skipped": True}
    if verify:
        reloaded = VisualOceanV6.load_portable_bundle(dst, allow_legacy_pickle=False)
        verification = verify_v6_equivalence(v6_ocean, reloaded)
        reloaded_model = V6UnifiedMemoryTransformer.load_v6_checkpoint(dst / SAFE_BCHAIN_TENSORS, device="cpu")
        sd_a = model.state_dict()
        sd_b = reloaded_model.state_dict()
        if sd_a.keys() != sd_b.keys():
            raise ValueError("B-chain state_dict keys differ after safetensors conversion.")
        max_w_err = max(float(torch.max(torch.abs(sd_a[k].float() - sd_b[k].float())).item()) for k in sd_a)
        if max_w_err > 1e-2:
            raise ValueError(f"B-chain weight drift too large after fp16 safetensors conversion: {max_w_err}")
        verification["bchain_max_abs_err"] = round(max_w_err, 6)

    return {
        "ok": True,
        "source": str(src),
        "output": str(dst),
        "bundle_format": BUNDLE_FORMAT_V1,
        "total_bundle_mb": manifest["total_bundle_mb"],
        "verification": verification,
    }


def main(argv: list[str] | None = None) -> int:
    utf8_output()
    parser = argparse.ArgumentParser(
        description="Convert a trusted legacy V6 bundle (.pkl.gz/.pt) into the pickle-free safetensors + json.gz format.",
    )
    parser.add_argument("source", type=Path, help="Path to existing character bundle directory")
    parser.add_argument("--out-dir", type=Path, required=True, help="New empty destination directory")
    parser.add_argument(
        "--allow-legacy-pickle",
        action="store_true",
        help="Explicitly opt in to loading legacy .pkl.gz files from a trusted local bundle",
    )
    parser.add_argument("--release-tag", default="", help="Optional release tag to stamp into v6_manifest.json")
    parser.add_argument("--no-verify", action="store_true", help="Skip post-conversion mathematical equivalence check")
    args = parser.parse_args(argv)
    try:
        res = convert_bundle(
            args.source,
            args.out_dir,
            allow_legacy_pickle=args.allow_legacy_pickle,
            verify=not args.no_verify,
            release_tag=(args.release_tag or None),
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
