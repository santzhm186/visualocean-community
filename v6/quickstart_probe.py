"""VisualOcean V6.2 — 1-Command Pure-CPU Quickstart Probe.

Verifies frozen-core integrity, loads a sealed V6 character bundle (e.g. B1_V6.2) purely
on CPU with zero raw images, runs an active `vo_v6_conceive` blueprint query and a
`vo_v6_recall_entity` lookup without mutating your `~/.visualocean` settings, and prints
a concise human-readable summary.

Usage:
  python -m v6.quickstart_probe --prompt "rainy night convenience store Three.js scene"
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter

REPO_ROOT = Path(os.environ.get("VISUALOCEAN_ROOT") or Path(__file__).resolve().parent.parent)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@contextmanager
def _isolated_state():
    previous = os.environ.get("VISUALOCEAN_DATA_DIR")
    with tempfile.TemporaryDirectory(prefix="vo_probe_state_") as tmp_state:
        os.environ["VISUALOCEAN_DATA_DIR"] = tmp_state
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop("VISUALOCEAN_DATA_DIR", None)
            else:
                os.environ["VISUALOCEAN_DATA_DIR"] = previous


def main() -> int:
    from v6._cli import utf8_output
    utf8_output()
    ap = argparse.ArgumentParser(description="VisualOcean V6.2 Pure-CPU Quickstart Probe")
    ap.add_argument("--prompt", default="rainy night street-corner convenience store Three.js scene")
    ap.add_argument("--character", default="", help="Bundle name under characters_v6/ (auto-detects first available if omitted)")
    ap.add_argument("--modality", default="three", choices=["three", "canvas", "svg", "pixel", "web"])
    ap.add_argument("--entity", default="streetlamp", help="Entity phrase to test CPU recall")
    ap.add_argument("--strength", type=int, default=60, help="Active probe strength 1..100")
    args = ap.parse_args()
    if not 1 <= args.strength <= 100:
        ap.error("--strength must be between 1 and 100 for the active probe")

    # Use an isolated temporary state dir so standby mode in ~/.visualocean never silences the probe
    with _isolated_state():
        from v6.visualocean_v6_mcp import VisualOceanV62Service

        t_boot = perf_counter()
        svc = VisualOceanV62Service(device="cpu")
        listing = svc.list_characters()
        chars = listing["characters"]
        names = [c["character"] for c in chars]
        print(f"[VisualOcean V6.2 CPU Probe] Discovered bundles: {names}", flush=True)
        if not names:
            print(
                f"\nNo complete V6 character bundle found in {svc.chars_dir}.\n"
                "See the README or run python -m v6.install_bundle --help to install a trusted bundle."
            )
            return 1

        if args.character and args.character not in names:
            ap.error(f"unknown --character {args.character!r}. Installed bundles: {names}")
        char_id = args.character or listing["settings"]["active_character"]
        print(f"Using character={char_id} | modality={args.modality} | strength={args.strength}% | boot={perf_counter()-t_boot:.2f}s", flush=True)

        t0 = perf_counter()
        res = svc.conceive(
            task_prompt=args.prompt,
            character=char_id,
            modality=args.modality,
            strength=args.strength,
            compact=True,
        )
        dt_conceive = perf_counter() - t0

        palette = (
            res.get("palette")
            or res.get("chromatic_palette")
            or res.get("atmosphere", {}).get("palette")
            or res.get("v6_blueprint", {}).get("scene_atmosphere", {}).get("palette")
            or []
        )
        hdr = res.get("hdr") or res.get("hdr_optics") or res.get("lighting") or {}
        cam = res.get("camera") or res.get("camera_3d") or {}
        print(f"\n[vo_v6_conceive] OK in {dt_conceive:.2f}s (pure CPU, active={res.get('active', True)})", flush=True)
        print(f"  Keys returned : {list(res.keys())[:10]}", flush=True)
        if palette:
            print(f"  Palette hexes : {palette[:6]}", flush=True)
        if hdr:
            print(f"  HDR / Lighting: {hdr}", flush=True)
        if cam:
            print(f"  Camera 3D     : {cam}", flush=True)

        t1 = perf_counter()
        ent = svc.recall_entity(phrase=args.entity, character=char_id, top_k=3)
        dt_ent_ms = (perf_counter() - t1) * 1000.0
        hits = ent.get("matched_entities") or []
        print(f"\n[vo_v6_recall_entity('{args.entity}')] OK in {dt_ent_ms:.1f} ms (pure CPU)", flush=True)
        for h in hits[:3]:
            print(
                f"  - label={h.get('label')} ({h.get('tier')}) | sim={h.get('similarity')} | "
                f"confident={h.get('confident_match')} | palette={h.get('chromatic_palette', [])[:3]} | "
                f"rough={h.get('roughness')} metal={h.get('metallic')} emis={h.get('emissive')}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
