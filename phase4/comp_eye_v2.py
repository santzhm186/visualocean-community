r"""VisualOcean V2.1 — Macro-Gestalt Composition Eye (`CompMacroEyeV2`, 128d).

Why V2.1 replaces rigid 4x4 + 8x8 pixel-grid templates (96d -> 3,337 micro-islands):
- Human 0->8yr visual cognition organizes composition into ~O(10^2) macro Gestalt archetypes
  (symmetry, bisection, rule of thirds, golden ratio/spiral, high/low horizon, centered,
  asymmetrical balance, corner/L-shape, negative space, full-bleed/scattered, upright/inverted
  triangle, diagonal/X, cross/T, circle/C-curve, horizontal/vertical lines, S-curve/zigzag,
  leading/radial lines, framing/tunnel), NOT 3,337 rigid pixel-grid blueprints.
- Strictly color-blind (pure exposure-normalized luminance), fine-texture-blind (macro scales
  sigma >= 4.5 only, zero fine grain), and zero-training / zero-label on the unit sphere S^127.
- Uses smooth overlapping RBF/soft-basis encoding of macro composition invariants (mirroring
  ColorLightEye's smooth histogram geometry: ambient d=128, intrinsic PR ~ 7-8) so the frozen
  Phase-1 ocean naturally clusters 10,270 images into ~80-160 human-scale composition archetypes.
- Zero-leakage spherical DC centering uses strictly the 260 baseline `p2_*` images
  (`phase4/corpora/frozen_comp_v2_means_p2.npz`).
"""

from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.dont_write_bytecode = True
PHASE4_DIR = Path(__file__).resolve().parent
ROOT_DIR = PHASE4_DIR.parent
PHASE2_DIR = ROOT_DIR / "phase2"
for p in (PHASE4_DIR, PHASE2_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from visual_eyes import VisualEye, _EPS, _SIZE, _luma, _rgb256, _sobel, _unit
from visual_eyes_v4 import _downsample_grid, _gaussian_blur_2d, _pearson

COMP_V2_DIM = 128
COMP_V2_MEANS_NPZ = PHASE4_DIR / "corpora" / "frozen_comp_v2_means_p2.npz"

# 20 universal human composition archetypes (for read-only auditing & interpretability ONLY —
# NEVER used as supervised labels or weights inside the frozen ocean!)
ARCHETYPE_NAMES_20: tuple[str, ...] = (
    "bisect_split",        # 1. 二分法/平分构图
    "rule_of_thirds",      # 2. 三分法/九宫格
    "golden_spiral",       # 3. 黄金分割/黄金螺旋
    "high_low_horizon",    # 4. 高/低地平线
    "centered_bullseye",   # 5. 居中/靶心
    "symmetry",            # 6. 对称构图(左右/上下)
    "asym_balance",        # 7. 非对称杠杆平衡
    "corner_weighted",     # 8. 边角构图(马一角/夏半边)
    "negative_space",      # 9. 大留白/极简
    "full_bleed_pattern",  # 10. 满构图/散点重复
    "upright_triangle",    # 11. 正三角形/金字塔
    "inverted_triangle",   # 12. 倒三角形/斜三角
    "diagonal_x",          # 13. 对角线/X形
    "l_shape",             # 14. L形拐角
    "cross_t",             # 15. 十字形/T形
    "circle_c_curve",      # 16. 圆形/C形半包围
    "horiz_vert_lines",    # 17. 水平线/垂直线
    "s_curve_zigzag",      # 18. S形/之字形折线
    "leading_radial",      # 19. 汇聚引导线/放射状
    "framing_tunnel",      # 20. 框式/画中画
)


def _rbf_encode(val: float, centers: np.ndarray, sigma: float) -> np.ndarray:
    """Smooth Gaussian RBF soft-bin encoding (normalized to sum=1, centered by uniform mean)."""
    w = np.exp(-0.5 * ((val - centers) / sigma) ** 2)
    w /= float(w.sum()) + 1e-12
    return w - (1.0 / len(centers))


@lru_cache(maxsize=1)
def _comp_v2_geometry():
    """Precompute smooth spatial masks, RBF grids, hub directions, and coarse 2D Notan basis."""
    c = np.linspace(-1.0, 1.0, _SIZE, dtype=np.float64)
    c01 = np.linspace(0.0, 1.0, _SIZE, dtype=np.float64)
    yy, xx = np.meshgrid(c, c, indexing="ij")
    yy01, xx01 = np.meshgrid(c01, c01, indexing="ij")
    rr = np.hypot(xx, yy)

    # Smooth RBF bin centers (broad sigma -> smooth low-rank manifold like ColorLightEye)
    rbf6_01 = np.linspace(0.10, 0.90, 6, dtype=np.float64)
    rbf6_11 = np.linspace(-0.75, 0.75, 6, dtype=np.float64)
    rbf4_01 = np.linspace(0.12, 0.88, 4, dtype=np.float64)

    # 5 overlapping vertical/horizontal spine bands for C-curve / S-curve / Zigzag
    centers_5 = np.linspace(0.14, 0.86, 5, dtype=np.float64)
    k5 = np.exp(-0.5 * ((c01[:, None] - centers_5[None, :]) / 0.17) ** 2)
    k5 /= np.maximum(k5.sum(axis=0, keepdims=True), 1e-12)

    # 4 smooth concentric radial rings (bullseye -> inner -> ring -> outer border)
    ring_c = np.array([0.0, 0.36, 0.68, 1.02], dtype=np.float64)
    ring_w = np.stack([np.exp(-0.5 * ((rr - rc) / 0.25) ** 2) for rc in ring_c], axis=0)
    ring_w /= np.maximum(ring_w.sum(axis=0, keepdims=True), 1e-12)

    # Rule-of-thirds & Golden-ratio smooth masks
    thirds_line = (
        np.exp(-0.5 * ((np.abs(xx01 - 1.0 / 3.0)) / 0.085) ** 2)
        + np.exp(-0.5 * ((np.abs(xx01 - 2.0 / 3.0)) / 0.085) ** 2)
        + np.exp(-0.5 * ((np.abs(yy01 - 1.0 / 3.0)) / 0.085) ** 2)
        + np.exp(-0.5 * ((np.abs(yy01 - 2.0 / 3.0)) / 0.085) ** 2)
    )
    thirds_line = np.clip(thirds_line, 0.0, 1.0)
    thirds_pts = np.zeros_like(xx01)
    for px in (1.0 / 3.0, 2.0 / 3.0):
        for py in (1.0 / 3.0, 2.0 / 3.0):
            thirds_pts += np.exp(-0.5 * (((xx01 - px) ** 2 + (yy01 - py) ** 2) / (0.12 ** 2)))
    thirds_pts = np.clip(thirds_pts, 0.0, 1.0)

    phi = 0.381966
    golden_pts = np.zeros_like(xx01)
    for px in (phi, 1.0 - phi):
        for py in (phi, 1.0 - phi):
            golden_pts += np.exp(-0.5 * (((xx01 - px) ** 2 + (yy01 - py) ** 2) / (0.11 ** 2)))
    golden_pts = np.clip(golden_pts, 0.0, 1.0)

    # Diagonal bands (\ and /) & Cross central bands
    diag_main = np.exp(-0.5 * ((yy - xx) / 0.34) ** 2)
    diag_anti = np.exp(-0.5 * ((yy + xx) / 0.34) ** 2)
    band_h_mid = np.exp(-0.5 * (yy / 0.25) ** 2)
    band_v_mid = np.exp(-0.5 * (xx / 0.25) ** 2)

    # Outer border frame ring vs interior core
    edge_dist = np.minimum(np.minimum(xx01, 1.0 - xx01), np.minimum(yy01, 1.0 - yy01))
    outer_frame = np.exp(-0.5 * (edge_dist / 0.12) ** 2)
    inner_core = np.exp(-0.5 * (rr / 0.56) ** 2)

    # 5 convergence hubs (center + 4 rule-of-thirds points) unit direction fields
    hubs = [(0.0, 0.0), (-1.0 / 3.0, -1.0 / 3.0), (1.0 / 3.0, -1.0 / 3.0), (-1.0 / 3.0, 1.0 / 3.0), (1.0 / 3.0, 1.0 / 3.0)]
    hub_dirs = []
    for hx, hy in hubs:
        dx = hx - xx
        dy = hy - yy
        dn = np.maximum(np.hypot(dx, dy), 1e-6)
        hub_dirs.append((dx / dn, dy / dn))

    # Lowest 5 macro 2D DCT Notan harmonics ONLY: (0,1), (1,0), (0,2), (1,1), (2,0)
    # (captures global L-R light, T-B light, center-vs-side, diagonal chiaroscuro, top-bot framing — zero high-freq clutter!)
    u_coords = np.pi * (np.arange(_SIZE, dtype=np.float64) + 0.5) / _SIZE
    dct_modes = [(0, 1), (1, 0), (0, 2), (1, 1), (2, 0)]
    dct_basis = []
    for u, v in dct_modes:
        b = np.outer(np.cos(u * u_coords), np.cos(v * u_coords))
        b = b - b.mean()
        b = b / (np.linalg.norm(b) + 1e-12)
        dct_basis.append(b)
    dct_basis_arr = np.stack(dct_basis, axis=0)  # (5, H, W)

    # 4 smooth macro orientation centers: 0° (H), 45° (D1), 90° (V), 135° (D2)
    ori_centers_4 = np.array([0.0, math.pi / 4.0, math.pi / 2.0, 3.0 * math.pi / 4.0], dtype=np.float64)

    return {
        "xx": xx, "yy": yy, "xx01": xx01, "yy01": yy01, "rr": rr,
        "rbf6_01": rbf6_01, "rbf6_11": rbf6_11, "rbf4_01": rbf4_01,
        "k5": k5, "ring_w": ring_w,
        "thirds_line": thirds_line, "thirds_pts": thirds_pts, "golden_pts": golden_pts,
        "diag_main": diag_main, "diag_anti": diag_anti,
        "band_h_mid": band_h_mid, "band_v_mid": band_v_mid,
        "outer_frame": outer_frame, "inner_core": inner_core,
        "hub_dirs": hub_dirs, "dct_basis": dct_basis_arr,
        "ori_centers_4": ori_centers_4,
    }


def _macro_comp_fields(img: Image.Image) -> dict:
    """Pure color-blind, fine-texture-blind, exposure-normalized macro Gestalt fields at 256x256.

    Strictly uses macro blur scales (`sigma = 5.0` and `sigma = 18.0`, ZERO fine-grain `sigma = 1.5`)
    so surface texture/grain (`material`) and hue/saturation (`color`) cannot leak into `comp`.
    """
    pixels = np.asarray(_rgb256(img))
    luma = _luma(pixels).astype(np.float64)
    std = float(luma.std())
    if std < 1e-4:
        zeros = np.zeros_like(luma)
        return {
            "flat": True, "z": zeros, "g_macro": zeros, "notan": zeros,
            "gx": zeros, "gy": zeros, "grad": zeros, "sal": np.ones_like(luma),
        }
    z = (luma - float(luma.mean())) / std
    g_macro = _gaussian_blur_2d(z, 5.0)
    notan = _gaussian_blur_2d(z, 18.0)
    gx, gy = _sobel(g_macro)
    grad = np.hypot(gx, gy)
    dog = np.abs(g_macro - notan)
    sal = 0.60 * (grad / (float(grad.mean()) + _EPS)) + 0.40 * (dog / (float(dog.mean()) + _EPS))
    sal = _gaussian_blur_2d(sal, 4.0)
    sal = np.maximum(sal, 0.0)
    return {
        "flat": False, "z": z, "g_macro": g_macro, "notan": notan,
        "gx": gx, "gy": gy, "grad": grad, "sal": sal,
    }


def extract_macro_comp_features(img: Image.Image) -> tuple[np.ndarray, dict]:
    """Compute both the smooth low-rank 128d macro-Gestalt vector and 20-archetype geometric scores."""
    f = _macro_comp_fields(img)
    if f["flat"]:
        vec = np.zeros(COMP_V2_DIM, dtype=np.float64)
        vec[0] = 1.0
        arch = {k: 0.0 for k in ARCHETYPE_NAMES_20}
        arch["negative_space"] = 1.0
        return _unit(vec, COMP_V2_DIM), {"archetypes": arch}

    g = _comp_v2_geometry()
    xx, yy, rr = g["xx"], g["yy"], g["rr"]
    sal = f["sal"]
    notan = f["notan"]
    gx, gy, grad = f["gx"], f["gy"], f["grad"]
    sal_mean = float(sal.mean()) + _EPS
    sal_norm = sal / sal_mean

    mass = np.maximum(sal_norm - 0.40, 0.0) ** 1.15
    m_sum = float(mass.sum())
    if m_sum > 1e-6:
        p = mass / m_sum
    else:
        p = np.full((_SIZE, _SIZE), 1.0 / (_SIZE * _SIZE), dtype=np.float64)
    calm = np.clip((0.55 - sal_norm) / 0.55, 0.0, 1.0)

    # --- Core Macro Geometric Observables ---
    # 1. Visual centroid, spread, tilt
    cx = float((p * xx).sum())
    cy = float((p * yy).sum())
    sx = math.sqrt(max(float((p * (xx - cx) ** 2).sum()), 1e-6))
    sy = math.sqrt(max(float((p * (yy - cy) ** 2).sum()), 1e-6))
    cov_xy = float((p * (xx - cx) * (yy - cy)).sum()) / max(sx * sy, 1e-4)

    # 2. Dominant horizontal / vertical structural split (horizon_y, vert_x)
    row_e = np.abs(gy).mean(axis=1)
    col_e = np.abs(gx).mean(axis=0)
    m_pad = int(_SIZE * 0.08)
    r_in = row_e[m_pad : _SIZE - m_pad]
    c_in = col_e[m_pad : _SIZE - m_pad]
    hy = float((int(np.argmax(r_in)) + m_pad) / _SIZE)
    h_str = float(np.tanh((r_in.max() / (r_in.mean() + _EPS) - 1.5) * 0.7))
    vx = float((int(np.argmax(c_in)) + m_pad) / _SIZE)
    v_str = float(np.tanh((c_in.max() / (c_in.mean() + _EPS) - 1.5) * 0.7))

    # 3. Bisection, Rule-of-Thirds, Golden Ratio, High/Low Horizon
    top_notan = float(notan[: _SIZE // 2, :].mean())
    bot_notan = float(notan[_SIZE // 2 :, :].mean())
    left_notan = float(notan[:, : _SIZE // 2].mean())
    right_notan = float(notan[:, _SIZE // 2 :].mean())
    bisect_h = math.exp(-0.5 * ((hy - 0.5) / 0.11) ** 2) * min(1.0, abs(top_notan - bot_notan) * 0.9 + max(0.0, h_str) * 0.5)
    bisect_v = math.exp(-0.5 * ((vx - 0.5) / 0.11) ** 2) * min(1.0, abs(left_notan - right_notan) * 0.9 + max(0.0, v_str) * 0.5)
    thirds_score = float((p * (0.55 * g["thirds_line"] + 0.45 * g["thirds_pts"])).sum())
    golden_pt_score = float((p * g["golden_pts"]).sum())
    hi_lo_hz = max(0.0, abs(hy - 0.5) - 0.12) * 3.0 * (0.5 + 0.5 * max(0.0, h_str))

    # 4. 2x2 coarse Notan & Mass quadrants + 4 radial rings
    n2 = _downsample_grid(notan, 2, 2).ravel()
    n2 = np.tanh((n2 - n2.mean()) * 0.95)
    m2 = np.array([
        float(p[: _SIZE // 2, : _SIZE // 2].sum()),
        float(p[: _SIZE // 2, _SIZE // 2 :].sum()),
        float(p[_SIZE // 2 :, : _SIZE // 2].sum()),
        float(p[_SIZE // 2 :, _SIZE // 2 :].sum()),
    ], dtype=np.float64)
    ring_mass = np.array([float((p * g["ring_w"][k]).sum()) for k in range(4)], dtype=np.float64)
    center_vs_outer = float(ring_mass[0] + 0.5 * ring_mass[1] - (ring_mass[3] + 0.5 * ring_mass[2]))

    # 5. Coarse Symmetry, Negative Space, Entropy (Full-Bleed vs Minimalist)
    n4 = _downsample_grid(notan, 4, 4)
    s4 = _downsample_grid(sal_norm, 4, 4)
    lr_sym = 0.55 * _pearson(n4, n4[:, ::-1]) + 0.45 * _pearson(s4, s4[:, ::-1])
    tb_sym = 0.55 * _pearson(n4, n4[::-1, :]) + 0.45 * _pearson(s4, s4[::-1, :])
    rot_sym = 0.55 * _pearson(n4, n4[::-1, ::-1]) + 0.45 * _pearson(s4, s4[::-1, ::-1])
    neg_ratio = float(calm.mean())
    p4 = _downsample_grid(p, 4, 4).ravel()
    p4 = p4 / max(float(p4.sum()), 1e-12)
    ent4 = float(-np.sum(p4 * np.log(p4 + 1e-12)) / math.log(16.0))
    corner_dom = float(m2.max() - m2.min())

    # 6. Geometric Skeletons: Triangle / Pyramid, Diagonal-X, L-Shape, Cross-T, Circle/C-Curve
    thirds_slices = (slice(0, _SIZE // 3), slice(_SIZE // 3, 2 * _SIZE // 3), slice(2 * _SIZE // 3, _SIZE))
    m_tri, w_tri = [], []
    for sl in thirds_slices:
        p_sl = p[sl, :]
        ms = float(p_sl.sum())
        m_tri.append(ms)
        if ms > 1e-5:
            pn = p_sl / ms
            mx = float((pn * xx[sl, :]).sum())
            wx = math.sqrt(max(float((pn * (xx[sl, :] - mx) ** 2).sum()), 1e-6))
        else:
            wx = 0.0
        w_tri.append(wx)
    pyramid_taper = w_tri[2] - w_tri[0]
    pyramid_mass = m_tri[2] - m_tri[0]

    d_main = float((p * g["diag_main"]).sum())
    d_anti = float((p * g["diag_anti"]).sum())
    x_cross = min(d_main, d_anti)

    m_tl, m_tr, m_bl, m_br = m2[0], m2[1], m2[2], m2[3]
    l_bl = (m_tl + m_bl + m_br) - 2.2 * m_tr
    l_br = (m_tr + m_br + m_bl) - 2.2 * m_tl
    l_tl = (m_bl + m_tl + m_tr) - 2.2 * m_br
    l_tr = (m_br + m_tr + m_tl) - 2.2 * m_bl

    h_mid_m = float((p * g["band_h_mid"]).sum())
    v_mid_m = float((p * g["band_v_mid"]).sum())
    cross_m = min(h_mid_m, v_mid_m)
    t_top = min(m_tri[0], v_mid_m)
    t_bot = min(m_tri[2], v_mid_m)

    top_s = float(p[: _SIZE // 3, :].sum())
    bot_s = float(p[2 * _SIZE // 3 :, :].sum())
    left_s = float(p[:, : _SIZE // 3].sum())
    right_s = float(p[:, 2 * _SIZE // 3 :].sum())
    ring_enclose = float(ring_mass[2] - 0.65 * ring_mass[0])
    c_open_r = (top_s + bot_s + left_s) / 3.0 - right_s
    c_open_l = (top_s + bot_s + right_s) / 3.0 - left_s
    c_open_t = (left_s + right_s + bot_s) / 3.0 - top_s
    c_open_b = (left_s + right_s + top_s) / 3.0 - bot_s

    # 7. Macro Orientation (4-bin smooth H / D1 / V / D2), Radial Leading Lines, S-Curve Spine
    ang = np.mod(np.arctan2(gy, gx), math.pi)
    grad_sum = float(grad.sum()) + _EPS
    ori_4 = np.zeros(4, dtype=np.float64)
    for k, oc in enumerate(g["ori_centers_4"]):
        diff = np.abs(ang - oc)
        diff = np.minimum(diff, math.pi - diff)
        w_ang = np.exp(-0.5 * (diff / (math.pi / 4.5)) ** 2)
        ori_4[k] = float((grad * w_ang).sum()) / grad_sum
    ori_4 /= float(ori_4.sum()) + _EPS

    inv_g = 1.0 / np.maximum(grad, 1e-6)
    tx, ty = -gy * inv_g, gx * inv_g
    radial_scores = [float((grad * ((tx * ux + ty * uy) ** 2)).sum()) / grad_sum for ux, uy in g["hub_dirs"]]
    max_radial = max(radial_scores)
    max_circular = max(1.0 - r for r in radial_scores)

    p_x_by_y = (p * xx).sum(axis=1)
    p_y_mass = p.sum(axis=1)
    band_m = p_y_mass @ g["k5"]
    band_x = np.clip((p_x_by_y @ g["k5"]) / np.maximum(band_m, 1e-6), -1.0, 1.0)
    q5 = np.array([2.0, -1.0, -2.0, -1.0, 2.0]) / 4.0
    c5 = np.array([-1.0, 2.0, 0.0, -2.0, 1.0]) / 4.0
    quad_s = float(np.dot(band_x, q5) / np.dot(q5, q5))
    cubic_s = float(np.dot(band_x, c5) / np.dot(c5, c5))
    zigzag_s = float(np.abs(np.diff(band_x, n=2)).mean())

    p_y_by_x = (p * yy).sum(axis=0)
    p_x_mass = p.sum(axis=0)
    band_mx = p_x_mass @ g["k5"]
    band_y = np.clip((p_y_by_x @ g["k5"]) / np.maximum(band_mx, 1e-6), -1.0, 1.0)
    cubic_h = float(np.dot(band_y, c5) / np.dot(c5, c5))

    # 8. Framing / Tunnel + 4-Side Border Bleed + 5 lowest DCT Notan Harmonics
    of_w, ic_w = g["outer_frame"], g["inner_core"]
    outer_sal = float((sal_norm * of_w).sum()) / (float(of_w.sum()) + _EPS)
    inner_sal = float((sal_norm * ic_w).sum()) / (float(ic_w.sum()) + _EPS)
    outer_dark = float(((-notan) * of_w).sum()) / (float(of_w.sum()) + _EPS)
    inner_bright = float((notan * ic_w).sum()) / (float(ic_w.sum()) + _EPS)

    strip = _SIZE // 10
    bleed_sal = np.array([
        math.log((float(sal_norm[:strip, :].mean()) + 0.12) / 1.12),
        math.log((float(sal_norm[-strip:, :].mean()) + 0.12) / 1.12),
        math.log((float(sal_norm[:, :strip].mean()) + 0.12) / 1.12),
        math.log((float(sal_norm[:, -strip:].mean()) + 0.12) / 1.12),
    ], dtype=np.float64)
    bleed_notan = np.array([
        float(notan[:strip, :].mean()),
        float(notan[-strip:, :].mean()),
        float(notan[:, :strip].mean()),
        float(notan[:, -strip:].mean()),
    ], dtype=np.float64)
    sides_dark = np.sort(-bleed_notan)
    frame_3side = float(sides_dark[1:].mean())
    dct5 = np.einsum("khw,hw->k", g["dct_basis"], notan) / float(np.linalg.norm(notan) + 1e-8)

    # --- 20 Universal Composition Archetype Geometric Scores (Pure Math, Zero Labels) ---
    hv_lines = float(ori_4[0] + ori_4[2])
    diag_lines = float(ori_4[1] + ori_4[3])
    asym_bal = float(min(1.0, (1.0 - max(0.0, lr_sym)) * (1.0 - abs(cx) * 1.2) * (0.6 + 0.4 * abs(left_notan - right_notan))))
    golden_spiral_s = float(0.65 * golden_pt_score + 0.35 * max(0.0, abs(quad_s) + abs(cubic_s)))

    arch_scores = {
        "bisect_split": round(float(max(bisect_h, bisect_v)), 4),
        "rule_of_thirds": round(float(thirds_score), 4),
        "golden_spiral": round(golden_spiral_s, 4),
        "high_low_horizon": round(float(min(1.0, hi_lo_hz)), 4),
        "centered_bullseye": round(float(max(0.0, center_vs_outer + (0.35 - math.hypot(cx, cy)))), 4),
        "symmetry": round(float(max(0.0, max(lr_sym, tb_sym))), 4),
        "asym_balance": round(max(0.0, asym_bal), 4),
        "corner_weighted": round(float(corner_dom), 4),
        "negative_space": round(float(neg_ratio), 4),
        "full_bleed_pattern": round(float(max(0.0, ent4 - 0.55) * (1.0 - neg_ratio)), 4),
        "upright_triangle": round(float(max(0.0, pyramid_taper * 1.4 + pyramid_mass * 1.2)), 4),
        "inverted_triangle": round(float(max(0.0, -pyramid_taper * 1.4 - pyramid_mass * 1.2)), 4),
        "diagonal_x": round(float(max(abs(cov_xy) * 0.65, diag_lines * 1.3, x_cross * 0.9)), 4),
        "l_shape": round(float(max(0.0, max(l_bl, l_br, l_tl, l_tr))), 4),
        "cross_t": round(float(max(cross_m, t_top * 0.85, t_bot * 0.85)), 4),
        "circle_c_curve": round(float(max(0.0, ring_enclose * 1.5 + max(0.0, max_circular - 0.45) * 1.8 + max(c_open_r, c_open_l, c_open_t, c_open_b) * 0.6)), 4),
        "horiz_vert_lines": round(float(max(0.0, hv_lines - 0.50) * 3.0), 4),
        "s_curve_zigzag": round(float(max(abs(cubic_s), abs(cubic_h), zigzag_s * 1.4)), 4),
        "leading_radial": round(float(max(0.0, (max_radial - 0.50) * 3.0)), 4),
        "framing_tunnel": round(float(max(0.0, (outer_dark + inner_bright) * 0.55 + frame_3side * 0.55)), 4),
    }

    # =========================================================================
    # Smooth Low-Rank 128d Macro-Gestalt Sphere Vector (PR ~ 7-8, matching Color/Material)
    # Every primary macro axis uses broad overlapping RBF soft-bins so minor pixel jitters
    # never shatter a human composition archetype into thousands of micro-islands!
    # =========================================================================
    r6_01, r6_11, r4_01 = g["rbf6_01"], g["rbf6_11"], g["rbf4_01"]

    # 1. Smooth Spatial Placement & Division RBFs (48d = 8 x 6 smooth overlapping bins)
    rbf_cx = _rbf_encode(cx, r6_11, 0.42) * 3.6              # 6d: left <-> center <-> right
    rbf_cy = _rbf_encode(cy, r6_11, 0.42) * 3.6              # 6d: top <-> center <-> bottom
    rbf_hy = _rbf_encode(hy, r6_01, 0.24) * 2.8              # 6d: high / 1/3 / bisect / 2/3 / low horizon
    rbf_neg = _rbf_encode(neg_ratio, r6_01, 0.24) * 3.4      # 6d: full-bleed <-> balanced <-> minimalist negative space
    rbf_sym = _rbf_encode(lr_sym, r6_11, 0.42) * 3.0         # 6d: asymmetrical <-> balanced <-> symmetrical
    rbf_tri = _rbf_encode(pyramid_taper + 0.5 * pyramid_mass, r6_11, 0.42) * 3.0  # 6d: inverted <-> flat <-> upright pyramid
    rbf_diag = _rbf_encode(cov_xy, r6_11, 0.42) * 2.8        # 6d: anti-diag / <-> neutral <-> main-diag \
    rbf_frm = _rbf_encode(0.5 * (outer_dark + inner_bright), r6_11, 0.45) * 3.2   # 6d: open <-> framed/tunnel

    # 2. Smooth 20-Archetype Geometric Profile (20d, zero-mean, moderately weighted)
    arch_vec = np.array([arch_scores[k] for k in ARCHETYPE_NAMES_20], dtype=np.float64)
    arch_vec = (arch_vec - arch_vec.mean()) * 1.4

    # 3. Macro Notan & Quadrant Light-Mass Structure (24d)
    notan_macro = np.r_[
        n2 * 1.5,                        # 4d: 2x2 coarse light-dark balance
        (m2 - 0.25) * 4.5,               # 4d: 2x2 coarse visual mass (corner / L-shape / asym balance)
        (ring_mass - 0.25) * 3.8,        # 4d: bullseye -> inner -> ring -> outer border
        dct5 * 4.2,                      # 5d: lowest 5 global Notan harmonics (L-R, T-B, center, diag, frame)
        np.array([
            (top_notan - bot_notan) * 1.3,
            (left_notan - right_notan) * 1.3,
            center_vs_outer * 2.6,
            (ent4 - 0.85) * 3.2,
            tb_sym * 1.2,
            rot_sym * 0.9,
            (sx - sy) * 2.2,
        ], dtype=np.float64),            # 7d: global structural contrasts
    ]

    # 4. Directional Skeleton, Lines, Curves & Border Bleed (36d)
    rbf_ent = _rbf_encode(ent4, r4_01, 0.22) * 2.4           # 4d: isolated <-> scattered/all-over
    rbf_tb = _rbf_encode(tb_sym, r4_01 * 2.0 - 1.0, 0.48) * 2.0  # 4d: vertical reflection symmetry
    rbf_ori = (ori_4 - 0.25) * 4.8                           # 4d: H / D1 / V / D2 macro line orientation
    rbf_rad = _rbf_encode(max_radial, r4_01, 0.18) * 2.2     # 4d: circular/concentric <-> radial/leading lines
    skel_dir = np.r_[
        np.array([l_bl, l_br, l_tl, l_tr], dtype=np.float64) * 1.2,                     # 4d: L-shape direction
        np.array([c_open_r - c_open_l, c_open_t - c_open_b, ring_enclose, cross_m - 0.28], dtype=np.float64) * 1.8,  # 4d: C-curve & Cross
        np.array([bisect_h - 0.25, bisect_v - 0.25, thirds_score - 0.42, golden_pt_score - 0.28], dtype=np.float64) * 1.8,  # 4d: split/thirds/golden
        np.array([quad_s, cubic_s, cubic_h, zigzag_s - 0.12], dtype=np.float64) * 1.4,  # 4d: C / S / zigzag curvature
        bleed_sal * 0.95,                                                                # 4d: 4-side edge bleed / crop sensitivity
    ]

    raw_vec = np.r_[
        rbf_cx, rbf_cy, rbf_hy, rbf_neg, rbf_sym, rbf_tri, rbf_diag, rbf_frm,
        arch_vec,
        notan_macro,
        rbf_ent, rbf_tb, rbf_ori, rbf_rad, skel_dir,
    ]
    assert raw_vec.shape == (COMP_V2_DIM,), f"Expected {COMP_V2_DIM}d, got {raw_vec.shape}"
    unit_vec = _unit(raw_vec, COMP_V2_DIM)

    summary = {
        "archetypes": arch_scores,
        "focal_xy": [round(0.5 * (cx + 1.0), 3), round(0.5 * (cy + 1.0), 3)],
        "horizon_y": round(hy, 3),
        "lr_symmetry": round(lr_sym, 3),
        "tb_symmetry": round(tb_sym, 3),
        "neg_space": round(neg_ratio, 3),
        "spatial_entropy": round(ent4, 3),
        "pyramid_taper": round(pyramid_taper, 3),
        "border_bleed_top": round(float(bleed_sal[0]), 3),
        "framing_score": arch_scores["framing_tunnel"],
        "radial_max": round(float(max_radial), 3),
    }
    return unit_vec, summary


class CompMacroEyeV2(VisualEye):
    """V2.1 Color-blind, fine-texture-blind 128d Macro-Gestalt Composition Eye."""

    name = "comp"
    dim = COMP_V2_DIM

    def __init__(self, *, apply_frozen_centering: bool = True):
        self._mean: np.ndarray | None = None
        if apply_frozen_centering and COMP_V2_MEANS_NPZ.exists():
            z = np.load(COMP_V2_MEANS_NPZ)
            if "comp" in z:
                self._mean = z["comp"].astype(np.float64)

    def encode_image(self, img: Image.Image, *, apply_centering: bool = True) -> np.ndarray:
        v, _ = extract_macro_comp_features(img)
        if apply_centering and self._mean is not None:
            vc = v - self._mean
            nrm = float(np.linalg.norm(vc))
            if nrm > 1e-10:
                return vc / nrm
        return v

    def encode_with_summary(self, img: Image.Image, *, apply_centering: bool = True) -> tuple[np.ndarray, dict]:
        v, summary = extract_macro_comp_features(img)
        if apply_centering and self._mean is not None:
            vc = v - self._mean
            nrm = float(np.linalg.norm(vc))
            if nrm > 1e-10:
                v = vc / nrm
        return v, summary
