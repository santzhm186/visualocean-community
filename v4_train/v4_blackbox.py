r"""VisualOcean V4.0 — Outer-Skin Aesthetic Black Box with Objective Luminance Reporting.

Strictly subclasses `phase4/aesthetic_dna_blackbox.py` (`AestheticDNABlackBox`) with ZERO edits
to any frozen Phase-1/2 file or existing `phase4/` file:
  1. Computes objective Rec.709 perceived luminance statistics (`mean_luminance`, `p10/p50/p90`,
     `dark_share`, `bright_share`) and shadow-robust `midtone_palette` (active only when the
     retrieved scene distribution is genuinely non-nocturnal, i.e., `mean_luminance >= 22`).
  2. Prevents the text-translation dark-attractor bug where dark shadow pixels (`#000000`)
     in a daylight photo mislead a text LLM into painting midnight skies, while faithfully
     preserving genuine night scenes (e.g., `B8` midnight scenes with `mean_luminance < 22`).
  3. Automatically normalizes `#m<month>` obs_id suffixes in `_decoder_banks`.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image

sys.dont_write_bytecode = True
V4_TRAIN_DIR = Path(__file__).resolve().parent
ROOT_DIR = V4_TRAIN_DIR.parent
PHASE4_DIR = ROOT_DIR / "phase4"
for _p in (ROOT_DIR, PHASE4_DIR, V4_TRAIN_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from aesthetic_dna_blackbox import AestheticDNABlackBox
from v4_ocean_engine import strip_obs_suffix


def compute_luminance_stats(im: Image.Image) -> dict[str, Any]:
    """Compute objective Rec.709 perceived luminance stats (0..100) and shadow-robust midtone palette."""
    rgb = np.asarray(im.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    y = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]  # (128, 128) in [0, 1]
    y_flat = y.reshape(-1)

    mean_l = float(y_flat.mean() * 100.0)
    p10, p50, p90 = [float(v * 100.0) for v in np.percentile(y_flat, [10, 50, 90])]
    dark_share = float((y_flat <= 0.18).mean())
    bright_share = float((y_flat >= 0.55).mean())

    # Shadow-robust quantized midtone palette (non-extreme shadow pixels Y >= 0.12)
    rgb_u8 = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8).reshape(-1, 3)
    mask = y_flat >= 0.12
    sel = rgb_u8[mask] if int(mask.sum()) >= 64 else rgb_u8
    # Quantize to 24-step bins to find true dominant midtone/surface hues quickly
    q = (sel // 24) * 24 + 12
    q = np.clip(q, 0, 255)
    packed = (q[:, 0].astype(np.int32) << 16) | (q[:, 1].astype(np.int32) << 8) | q[:, 2].astype(np.int32)
    uniq, counts = np.unique(packed, return_counts=True)
    order = np.argsort(-counts)[:4]
    mid_pal: list[str] = []
    for idx in order:
        code = int(uniq[idx])
        r, g, b = (code >> 16) & 255, (code >> 8) & 255, code & 255
        mid_pal.append(f"#{r:02x}{g:02x}{b:02x}")

    return {
        "mean_luminance": round(mean_l, 1),
        "p10_luminance": round(p10, 1),
        "p50_luminance": round(p50, 1),
        "p90_luminance": round(p90, 1),
        "dark_share": round(dark_share, 3),
        "bright_share": round(bright_share, 3),
        "midtone_palette": mid_pal,
    }


class V4AestheticBlackBox(AestheticDNABlackBox):
    """V4.0 drop-in subclass of `AestheticDNABlackBox` adding objective luminance reporting."""

    def _refresh_sealed_memory(self) -> None:
        super()._refresh_sealed_memory()
        for eye, (Cd, d_obs) in list(self._decoder_banks.items()):
            cleaned = [[strip_obs_suffix(a) for a in lst] for lst in d_obs]
            self._decoder_banks[eye] = (Cd, cleaned)

    def _decode_outer_skin(self, x_star: dict[str, np.ndarray], current_phys: dict | None = None) -> str:
        base_text = super()._decode_outer_skin(x_star, current_phys=current_phys)

        # Compute objective luminance summary from the exact same top-4 nearest `color` islands
        C_e, obs_e = self._decoder_banks["color"]
        c_pairs: list[tuple[str, float]] = []
        if C_e.shape[0] > 0:
            sims = C_e @ x_star["color"]
            top_j = np.argsort(-sims)[:4]
            w = np.exp((sims[top_j] - float(sims[top_j].max())) / 0.08)
            w /= float(w.sum()) + 1e-12
            for u, j in enumerate(top_j):
                aids = [a for a in obs_e[int(j)] if a in self._stats_map]
                if not aids:
                    continue
                we = float(w[u]) / len(aids)
                for a in aids:
                    c_pairs.append((a, we))
            tot = sum(wt for _, wt in c_pairs) or 1.0
            c_pairs = [(a, wt / tot) for a, wt in c_pairs]

        lum_pairs = [(a, wt) for a, wt in c_pairs if "luminance" in self._stats_map[a]]
        if not lum_pairs:
            return base_text

        tl = sum(wt for _, wt in lum_pairs) or 1.0
        lum_pairs = [(a, wt / tl) for a, wt in lum_pairs]
        mean_l = sum(wt * self._stats_map[a]["luminance"]["mean_luminance"] for a, wt in lum_pairs)
        p10_l = sum(wt * self._stats_map[a]["luminance"]["p10_luminance"] for a, wt in lum_pairs)
        p50_l = sum(wt * self._stats_map[a]["luminance"]["p50_luminance"] for a, wt in lum_pairs)
        p90_l = sum(wt * self._stats_map[a]["luminance"]["p90_luminance"] for a, wt in lum_pairs)
        dark_s = sum(wt * self._stats_map[a]["luminance"]["dark_share"] for a, wt in lum_pairs)
        bright_s = sum(wt * self._stats_map[a]["luminance"]["bright_share"] for a, wt in lum_pairs)

        # Use shadow-robust midtone palette when retrieved scenes are genuinely non-nocturnal (mean_L >= 22)
        pal_override = None
        if mean_l >= 22.0:
            mp_c: Counter = Counter()
            for a, wt in lum_pairs[:10]:
                mp = self._stats_map[a]["luminance"].get("midtone_palette") or []
                for r, hx in enumerate(mp[:3]):
                    mp_c[hx] += wt * (3 - r)
            if mp_c:
                pal_override = [hx for hx, _ in mp_c.most_common(4)]

        lum_tag = (
            f"mean_luminance={mean_l:.0f}/100 "
            f"(p10={p10_l:.0f}, p50={p50_l:.0f}, p90={p90_l:.0f}, dark={dark_s:.0%}, bright={bright_s:.0%})"
        )

        out_lines: list[str] = []
        for line in base_text.splitlines():
            if line.startswith("- Color field: "):
                if pal_override is not None and "palette=[" in line and "] |" in line:
                    i0 = line.index("palette=[")
                    i1 = line.index("] |", i0) + 1
                    line = line[:i0] + f"palette={pal_override}" + line[i1:]
                line = line + f" | {lum_tag}"
            elif line.startswith("- Current canvas measurement: ") and current_phys and "luminance" in current_phys:
                cl = current_phys["luminance"]
                line = (
                    line
                    + f", mean_luminance={cl['mean_luminance']:.0f}/100 "
                    f"(dark={cl['dark_share']:.0%}, bright={cl['bright_share']:.0%})"
                )
            out_lines.append(line)
        return "\n".join(out_lines)
