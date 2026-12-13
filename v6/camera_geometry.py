"""VisualOcean V6.0 — Single-View 3D Coordinate System & Perspective Calibration Engine.

Establishes a gravity-aligned right-handed 3D world frame per image (H_cam = 1.0 eye-height unit):
  - X: horizontal (left negative, right positive)
  - Y: vertical gravity-aligned (ground plane Y = 0, camera at Y = 1.0, up positive)
  - Z: forward depth away from camera (Z > 0)

Three-tier focal length & orientation calibration:
  Tier 1: EXIF focal length (FocalLengthIn35mmFilm / FocalLength)
  Tier 2: Perspective line vanishing points (VP) + Marigold Surface Normal ground/wall plane lock
  Tier 3: Canonical focal prior (~38mm equiv) + Surface Normal / Depth horizon fallback

Z-axis fusion:
  Combines perspective ground-plane projective depth Z_ground(v) with Marigold Surface Normal
  ground mask to fit a robust 2-parameter affine calibration (1/Z = a * disp + b) over
  Depth-Anything-V2 disparity — unifying BOTH grounded and floating objects into one 3D frame.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from .contracts_v6 import Camera3DCalibration


def extract_exif_focal_35mm(im: Image.Image) -> float | None:
    """Read 35mm-equivalent focal length from EXIF if present (Tier 1)."""
    try:
        ex = im.getexif()
        if not ex:
            return None
        sub = None
        try:
            sub = ex.get_ifd(0x8769)
        except Exception:
            sub = None

        for src in (sub, ex):
            if not src:
                continue
            f35 = src.get(41989)  # FocalLengthIn35mmFilm
            if f35 is not None:
                val = float(f35)
                if 10.0 <= val <= 400.0:
                    return val
        for src in (sub, ex):
            if not src:
                continue
            fl = src.get(37386)  # FocalLength (assume full-frame / APS-C heuristic if 35mm missing)
            if fl is not None:
                val = float(fl)
                if 12.0 <= val <= 300.0:
                    return val
    except Exception:
        return None
    return None


def _detect_perspective_vp_and_horizon(
    rgb_small: np.ndarray,
) -> dict[str, Any]:
    """Pure-NumPy fast edge-gradient line voting for horizon line & horizontal vanishing points.

    Uses Sobel edge orientation + weighted dual-line intersection voting (zero cv2 dependency).
    """
    h, w, _ = rgb_small.shape
    gray = (
        0.2126 * rgb_small[..., 0].astype(np.float32)
        + 0.7152 * rgb_small[..., 1].astype(np.float32)
        + 0.0722 * rgb_small[..., 2].astype(np.float32)
    ) / 255.0

    p = np.pad(gray, 1, mode="edge")
    gx = (
        -p[:-2, :-2] + p[:-2, 2:]
        - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:]
        - p[2:, :-2] + p[2:, 2:]
    ) * 0.25
    gy = (
        -p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:]
        + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
    ) * 0.25
    mag = np.hypot(gx, gy)
    thr = max(0.06, float(np.percentile(mag, 88)))
    ys, xs = np.nonzero(mag >= thr)
    if ys.size < 40:
        return {"has_vp": False, "horizon_y": None, "focal_px": None, "vp_conf": 0.0}

    # Subsample deterministically for speed
    if ys.size > 600:
        idx = np.linspace(0, ys.size - 1, 600, dtype=np.int32)
        ys, xs = ys[idx], xs[idx]

    gxv = gx[ys, xs]
    gyv = gy[ys, xs]
    mv = mag[ys, xs]
    # Edge tangent direction: (-gy, gx); normal line eq: gx*x + gy*y = gx*x0 + gy*y0
    ang = np.abs(np.arctan2(gxv, gyv))  # tangent angle from horizontal in [0, pi]
    # Keep oblique perspective edges (10 deg to 78 deg from horizontal)
    oblique = ((ang > math.radians(10.0)) & (ang < math.radians(78.0))) | (
        (ang > math.radians(102.0)) & (ang < math.radians(170.0))
    )
    if int(oblique.sum()) < 24:
        return {"has_vp": False, "horizon_y": None, "focal_px": None, "vp_conf": 0.0}

    xs = xs[oblique].astype(np.float32)
    ys = ys[oblique].astype(np.float32)
    a = gxv[oblique]
    b = gyv[oblique]
    c = a * xs + b * ys
    w_e = mv[oblique]

    # Sample deterministic pairs of oblique edges and intersect them
    n = xs.size
    rng = np.random.default_rng(20261209)
    n_pairs = min(1800, n * 6)
    i1 = rng.integers(0, n, size=n_pairs)
    i2 = rng.integers(0, n, size=n_pairs)
    valid = i1 != i2
    i1, i2 = i1[valid], i2[valid]

    det = a[i1] * b[i2] - a[i2] * b[i1]
    good_det = np.abs(det) > 1e-4
    if int(good_det.sum()) < 20:
        return {"has_vp": False, "horizon_y": None, "focal_px": None, "vp_conf": 0.0}
    i1, i2, det = i1[good_det], i2[good_det], det[good_det]

    ix = (c[i1] * b[i2] - c[i2] * b[i1]) / det
    iy = (a[i1] * c[i2] - a[i2] * c[i1]) / det
    pw = np.minimum(w_e[i1], w_e[i2])

    # Filter reasonable intersection bounds (allow VPs outside image horizontally up to +-2.5*W)
    in_bounds = (ix > -2.5 * w) & (ix < 3.5 * w) & (iy > -0.25 * h) & (iy < 1.25 * h)
    if int(in_bounds.sum()) < 16:
        return {"has_vp": False, "horizon_y": None, "focal_px": None, "vp_conf": 0.0}
    ix, iy, pw = ix[in_bounds], iy[in_bounds], pw[in_bounds]

    # Weighted histogram along Y to locate dominant horizon band
    bins_y = np.linspace(-0.2 * h, 1.2 * h, 43)
    hist_y, edges_y = np.histogram(iy, bins=bins_y, weights=pw)
    peak_i = int(np.argmax(hist_y))
    lo_y = edges_y[max(0, peak_i - 1)]
    hi_y = edges_y[min(len(edges_y) - 1, peak_i + 2)]
    on_hor = (iy >= lo_y) & (iy <= hi_y)
    hor_share = float(pw[on_hor].sum() / (pw.sum() + 1e-8))
    if int(on_hor.sum()) < 12 or hor_share < 0.14:
        return {"has_vp": False, "horizon_y": None, "focal_px": None, "vp_conf": 0.0}

    horizon_y_norm = float(np.clip(np.average(iy[on_hor], weights=pw[on_hor]) / h, 0.05, 0.92))

    # Try to find two dominant horizontal VPs on opposite sides of center x for focal estimation
    cx = 0.5 * w
    left_m = on_hor & (ix < cx - 0.15 * w)
    right_m = on_hor & (ix > cx + 0.15 * w)
    focal_norm = None
    if int(left_m.sum()) >= 6 and int(right_m.sum()) >= 6:
        vx1 = float(np.average(ix[left_m], weights=pw[left_m]))
        vx2 = float(np.average(ix[right_m], weights=pw[right_m]))
        prod = -(vx1 - cx) * (vx2 - cx)
        if prod > (0.35 * w) ** 2 and prod < (4.0 * w) ** 2:
            focal_norm = float(math.sqrt(prod) / w)  # focal_px / W

    return {
        "has_vp": True,
        "horizon_y": horizon_y_norm,
        "focal_norm": focal_norm,
        "vp_conf": float(np.clip((hor_share - 0.10) / 0.30, 0.15, 0.85)),
    }


def _estimate_ground_normal_and_tilt(
    normal_cam: np.ndarray | None,
    panoptic_ground_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Extract camera-frame ground-plane up-vector, pitch, roll, and horizontal ground mask from Marigold Normals.

    Marigold normals convention (diffusers `MarigoldNormalsPipeline`):
      shape (H, W, 3) in [-1, 1], OpenGL-like camera space: +X right, +Y up, +Z toward camera.
    Upward-facing horizontal ground surfaces therefore have strong positive Y (`ny > 0.55`).
    """
    if normal_cam is None or normal_cam.ndim != 3 or normal_cam.shape[-1] != 3:
        return {
            "has_normal": False,
            "up_vec": np.array([0.0, 1.0, 0.0], dtype=np.float32),
            "pitch_rad": 0.0,
            "roll_rad": 0.0,
            "ground_mask": None,
            "normal_conf": 0.0,
        }

    h, w, _ = normal_cam.shape
    nrm = np.asarray(normal_cam, dtype=np.float32)
    lens = np.linalg.norm(nrm, axis=-1, keepdims=True)
    nrm = nrm / np.maximum(lens, 1e-6)

    # Candidate horizontal upward surfaces in lower 65% of frame
    y_grid = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    up_cand = (nrm[..., 1] > 0.52) & (y_grid > 0.35)
    if panoptic_ground_mask is not None and panoptic_ground_mask.shape == (h, w):
        joint_g = up_cand & panoptic_ground_mask
        if int(joint_g.sum()) >= max(32, int(0.015 * h * w)):
            ground_seed = joint_g
        elif int(up_cand.sum()) >= max(32, int(0.015 * h * w)):
            ground_seed = up_cand
        else:
            ground_seed = panoptic_ground_mask & (nrm[..., 1] > 0.30)
    else:
        ground_seed = up_cand

    n_g = int(ground_seed.sum())
    if n_g >= max(24, int(0.01 * h * w)):
        g_vecs = nrm[ground_seed]
        # Robust median normal direction (resists noisy curbs/reflections)
        up_vec = np.median(g_vecs, axis=0).astype(np.float32)
        up_vec /= max(float(np.linalg.norm(up_vec)), 1e-6)
        # Ensure +Y orientation
        if up_vec[1] < 0:
            up_vec = -up_vec
        # Consistent ground mask: normals within 28 degrees of estimated up_vec in lower 72%
        cos_g = np.tensordot(nrm, up_vec, axes=([-1], [0]))
        ground_mask = (cos_g > 0.88) & (y_grid > 0.28)
        # Camera pitch & roll from gravity up_vec in camera frame (+X right, +Y up, +Z toward camera):
        # If camera pitches DOWN by alpha (negative pitch), world-up tilts toward +Z_cam (toward camera):
        #   up_cam = [sin(roll)*cos(pitch), cos(roll)*cos(pitch), -sin(pitch)]  (pitch>0 looking up -> up tilts -Z)
        # Let's verify sign: looking DOWN at ground -> ground normal points UP and slightly TOWARD camera (+Z_cam),
        # so up_vec[2] > 0 when camera looks DOWN (pitch < 0).
        pitch_rad = float(np.clip(-math.asin(float(np.clip(up_vec[2], -0.85, 0.85))), -0.95, 0.95))
        roll_rad = float(np.clip(math.atan2(float(up_vec[0]), max(float(up_vec[1]), 1e-4)), -0.35, 0.35))
        consistency = float(np.mean(cos_g[ground_seed]))
        conf = float(np.clip(0.55 + 0.45 * consistency * min(1.0, n_g / (0.08 * h * w)), 0.35, 0.96))
        return {
            "has_normal": True,
            "up_vec": up_vec,
            "pitch_rad": pitch_rad,
            "roll_rad": roll_rad,
            "ground_mask": ground_mask,
            "normal_conf": conf,
        }

    # Fallback: use vertical wall normals (|ny| < 0.25) to estimate up direction via cross/SVD
    wall_cand = np.abs(nrm[..., 1]) < 0.28
    if int(wall_cand.sum()) >= max(64, int(0.05 * h * w)):
        w_vecs = nrm[wall_cand]
        # Up vector is approximately orthogonal to vertical walls
        cov = (w_vecs.T @ w_vecs) / float(len(w_vecs))
        eigvals, eigvecs = np.linalg.eigh(cov)
        cand_up = eigvecs[:, 0].astype(np.float32)
        if cand_up[1] < 0:
            cand_up = -cand_up
        if cand_up[1] > 0.65:
            pitch_rad = float(np.clip(-math.asin(float(np.clip(cand_up[2], -0.75, 0.75))), -0.85, 0.85))
            roll_rad = float(np.clip(math.atan2(float(cand_up[0]), max(float(cand_up[1]), 1e-4)), -0.30, 0.30))
            return {
                "has_normal": True,
                "up_vec": cand_up,
                "pitch_rad": pitch_rad,
                "roll_rad": roll_rad,
                "ground_mask": (nrm[..., 1] > 0.55) & (y_grid > 0.45),
                "normal_conf": 0.48,
            }

    return {
        "has_normal": True,
        "up_vec": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "pitch_rad": 0.0,
        "roll_rad": 0.0,
        "ground_mask": None,
        "normal_conf": 0.25,
    }


def _rotation_cam_to_world(pitch_rad: float, roll_rad: float) -> np.ndarray:
    """Build 3x3 rotation matrix R mapping camera-frame coords (+X right, +Y up, +Z forward)
    to gravity-aligned world coords (+X right, +Y gravity-up, +Z horizontal-forward).
    """
    # Undo roll around Z, then undo pitch around X
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    # Roll undo
    r_roll = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    # Pitch undo: if camera pitches down (pitch < 0), camera +Z points downward; rotating by +pitch brings it horizontal
    r_pitch = np.array([[1.0, 0.0, 0.0], [0.0, cp, sp], [0.0, -sp, cp]], dtype=np.float32)
    return (r_pitch @ r_roll).astype(np.float32)


def calibrate_camera_and_3d_fields(
    im: Image.Image,
    depth_disp: np.ndarray,
    *,
    normal_cam: np.ndarray | None = None,
    panoptic_ground_mask: np.ndarray | None = None,
    work_size: tuple[int, int] = (160, 120),
) -> tuple[Camera3DCalibration, np.ndarray, np.ndarray]:
    """Calibrate camera intrinsics & build dense gravity-aligned 3D world coordinates (H, W, 3).

    Args:
        im: Input PIL RGB image.
        depth_disp: Relative disparity from Depth-Anything-V2 (1.0 = near, 0.0 = far).
        normal_cam: Optional Marigold surface normal map (H, W, 3) in [-1, 1] (+X right, +Y up, +Z cam).
        panoptic_ground_mask: Optional boolean mask of ground/road/floor/sidewalk pixels from Channel B.
        work_size: (W, H) grid size for dense 3D back-projection.

    Returns:
        (calibration, world_xyz_map[H, W, 3], world_normal_map[H, W, 3])
    """
    im_rgb = ImageOps.exif_transpose(im).convert("RGB")
    orig_w, orig_h = im_rgb.size
    w, h = work_size

    rgb_small = np.asarray(im_rgb.resize((w, h), Image.Resampling.BILINEAR), dtype=np.uint8)
    disp = np.clip(np.asarray(depth_disp, dtype=np.float32), 0.0, 1.0)
    if disp.shape != (h, w):
        d_pil = Image.fromarray(np.clip(disp * 255.0, 0, 255).astype(np.uint8), mode="L")
        disp = np.asarray(d_pil.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0

    nrm_small: np.ndarray | None = None
    if normal_cam is not None:
        n_arr = np.asarray(normal_cam, dtype=np.float32)
        if n_arr.shape[:2] != (h, w):
            # Resize per channel smoothly
            n_u8 = np.clip((n_arr * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
            n_res = np.asarray(Image.fromarray(n_u8, mode="RGB").resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)
            nrm_small = n_res / 127.5 - 1.0
        else:
            nrm_small = n_arr.copy()
        nrm_small /= np.maximum(np.linalg.norm(nrm_small, axis=-1, keepdims=True), 1e-6)

    g_pan: np.ndarray | None = None
    if panoptic_ground_mask is not None:
        gm = np.asarray(panoptic_ground_mask, dtype=bool)
        if gm.shape != (h, w):
            gm_u8 = (gm.astype(np.uint8) * 255)
            g_pan = np.asarray(Image.fromarray(gm_u8, mode="L").resize((w, h), Image.Resampling.NEAREST)) > 127
        else:
            g_pan = gm

    # 1. Tier 1: EXIF focal length
    exif_f35 = extract_exif_focal_35mm(im)

    # 2. Tier 2a: Perspective vanishing points & horizon
    vp_info = _detect_perspective_vp_and_horizon(rgb_small)

    # 3. Tier 2b: Marigold Surface Normal ground-plane orientation
    nrm_info = _estimate_ground_normal_and_tilt(nrm_small, panoptic_ground_mask=g_pan)

    # Fuse focal length (in work-grid pixels)
    if exif_f35 is not None:
        focal_35 = exif_f35
        focal_px_w = float(w * (focal_35 / 36.0))
        f_source = "exif"
    elif vp_info.get("focal_norm") is not None:
        focal_px_w = float(np.clip(vp_info["focal_norm"] * w, 0.55 * w, 2.8 * w))
        focal_35 = float(36.0 * focal_px_w / w)
        f_source = "vp"
    else:
        focal_35 = 38.0  # Canonical street/portrait photography prior (~50 deg HFOV)
        focal_px_w = float(w * (focal_35 / 36.0))
        f_source = "prior"

    fov_x_deg = float(math.degrees(2.0 * math.atan(0.5 * w / max(focal_px_w, 1e-4))))

    # Fuse pitch, roll, and horizon_y_norm
    roll_rad = float(nrm_info["roll_rad"]) if nrm_info["has_normal"] else 0.0
    if nrm_info["has_normal"] and nrm_info["normal_conf"] >= 0.45:
        pitch_rad = float(nrm_info["pitch_rad"])
        # Horizon row induced by camera pitch: y_h = cy + f * tan(pitch)
        # Wait: pitch < 0 (looking DOWN) -> horizon moves UP (smaller y_h < cy)!
        horizon_from_nrm = float(np.clip(0.5 + (focal_px_w / h) * math.tan(pitch_rad), 0.04, 0.92))
        if vp_info["has_vp"] and vp_info["horizon_y"] is not None:
            # Weighted blend of normal-derived horizon & VP horizon
            wn = nrm_info["normal_conf"]
            wv = 0.55 * vp_info["vp_conf"]
            horizon_y_norm = float((wn * horizon_from_nrm + wv * vp_info["horizon_y"]) / (wn + wv))
            pitch_rad = float(math.atan(((horizon_y_norm - 0.5) * h) / max(focal_px_w, 1e-4)))
        else:
            horizon_y_norm = horizon_from_nrm
    elif vp_info["has_vp"] and vp_info["horizon_y"] is not None:
        horizon_y_norm = float(vp_info["horizon_y"])
        pitch_rad = float(math.atan(((horizon_y_norm - 0.5) * h) / max(focal_px_w, 1e-4)))
    else:
        # Depth-gradient horizon prior (row where upper-half far depth meets lower-half)
        row_d = disp.mean(axis=1)
        horizon_y_norm = float(np.clip(0.38 + 0.14 * (0.5 - float(row_d[: h // 2].mean())), 0.25, 0.62))
        pitch_rad = float(math.atan(((horizon_y_norm - 0.5) * h) / max(focal_px_w, 1e-4)))

    # Assemble calibration source tag & z_confidence
    if f_source == "exif" and (vp_info["has_vp"] or nrm_info["normal_conf"] >= 0.55):
        cal_source = "exif+vp_normal"
        z_conf = 0.94
    elif f_source == "vp" and nrm_info["normal_conf"] >= 0.50:
        cal_source = "vp+normal"
        z_conf = float(np.clip(0.75 + 0.18 * nrm_info["normal_conf"], 0.72, 0.92))
    elif nrm_info["normal_conf"] >= 0.45:
        cal_source = "normal_ground"
        z_conf = float(np.clip(0.55 + 0.30 * nrm_info["normal_conf"], 0.55, 0.84))
    elif vp_info["has_vp"]:
        cal_source = "vp_only"
        z_conf = float(np.clip(0.50 + 0.25 * vp_info["vp_conf"], 0.48, 0.75))
    else:
        cal_source = "depth_prior"
        z_conf = 0.35

    # 4. Calibrate Z-axis: fit 1/Z = a * disp + b using ground plane projective depth
    # For a pixel at (u, v) on ground plane Y_world = 0 with camera at Y_world = H_cam = 1.0:
    # Camera ray in cam frame (+X right, +Y up, +Z forward): r_cam = [(u - cx)/f, -(v - cy)/f, 1.0]
    # Rotate ray to world frame: r_w = R_c2w @ r_cam
    # Ray hits ground plane Y_world = 0 when 1.0 + t * r_w_y = 0 -> t = -1.0 / r_w_y (requires r_w_y < -0.02)
    # Then Z_cam_forward = t * 1.0 = -1.0 / r_w_y, so inv_z_ground = -r_w_y!
    r_c2w = _rotation_cam_to_world(pitch_rad, roll_rad)
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float32) + 0.5, np.arange(h, dtype=np.float32) + 0.5)
    cx, cy = 0.5 * w, 0.5 * h
    rx = (uu - cx) / max(focal_px_w, 1e-4)
    ry = -(vv - cy) / max(focal_px_w, 1e-4)
    rz = np.ones_like(rx)
    # World ray Y component: r_w_y = r_c2w[1,0]*rx + r_c2w[1,1]*ry + r_c2w[1,2]*rz
    rw_y = r_c2w[1, 0] * rx + r_c2w[1, 1] * ry + r_c2w[1, 2] * rz

    g_mask = nrm_info.get("ground_mask")
    if g_mask is None or int(g_mask.sum()) < 24:
        g_mask = g_pan if (g_pan is not None and int(g_pan.sum()) >= 24) else None

    if g_mask is not None:
        fit_mask = g_mask & (rw_y < -0.03) & (disp > 0.05) & (disp < 0.98)
    else:
        # Fallback: bottom 30% strip below horizon
        fit_mask = (vv > max(horizon_y_norm * h + 4.0, 0.65 * h)) & (rw_y < -0.04) & (disp > 0.05)

    affine_a, affine_b = 0.55, 0.04
    if int(fit_mask.sum()) >= 24:
        d_fit = disp[fit_mask].astype(np.float64)
        invz_target = (-rw_y[fit_mask]).astype(np.float64)  # 1 / Z_cam_ground in H_cam units
        # Robust trimmed linear fit (2-pass Huber-like outlier rejection)
        if float(np.std(d_fit)) > 0.025:
            A_mat = np.stack([d_fit, np.ones_like(d_fit)], axis=1)
            sol, _, _, _ = np.linalg.lstsq(A_mat, invz_target, rcond=None)
            pred = A_mat @ sol
            resid = np.abs(invz_target - pred)
            inliers = resid <= max(0.05, float(np.percentile(resid, 75)) * 1.5)
            if int(inliers.sum()) >= 16:
                sol, _, _, _ = np.linalg.lstsq(A_mat[inliers], invz_target[inliers], rcond=None)
            a_cand, b_cand = float(sol[0]), float(sol[1])
            if 0.05 <= a_cand <= 4.0:
                affine_a = a_cand
                affine_b = float(np.clip(b_cand, 0.015, 0.40))
            else:
                # Keep monotonic scale from median ratio
                scale = float(np.median(invz_target) / max(float(np.median(d_fit)), 0.05))
                affine_a = float(np.clip(scale, 0.12, 2.5))
                affine_b = 0.03
        else:
            scale = float(np.median(invz_target) / max(float(np.median(d_fit)), 0.05))
            affine_a = float(np.clip(scale, 0.12, 2.5))
            affine_b = 0.03
    else:
        z_conf = min(z_conf, 0.40)

    # Dense Z_cam in normalized camera-height units (clipped cleanly to [0.35, 35.0])
    inv_z = np.maximum(affine_a * disp + affine_b, 1.0 / 35.0)
    z_cam = np.clip(1.0 / inv_z, 0.35, 35.0).astype(np.float32)

    # 5. Pinhole back-projection -> Camera 3D -> Gravity-aligned World 3D (camera at [0, 1.0, 0])
    x_cam = rx * z_cam
    y_cam = ry * z_cam
    pts_cam = np.stack([x_cam, y_cam, z_cam], axis=-1)  # (H, W, 3)
    pts_world = np.einsum("ij,hwj->hwi", r_c2w, pts_cam)
    pts_world[..., 1] += 1.0  # Camera sits at Y_world = +1.0 (ground = 0.0)

    # Rotate surface normals from OpenGL-cam (+X right, +Y up, +Z toward cam) to world (+X right, +Y up, +Z forward)
    if nrm_small is not None:
        # Flip Z sign of normal to match +Z forward camera basis before rotating by r_c2w
        n_basis = nrm_small.copy()
        n_basis[..., 2] = -n_basis[..., 2]
        nrm_world = np.einsum("ij,hwj->hwi", r_c2w, n_basis)
        nrm_world /= np.maximum(np.linalg.norm(nrm_world, axis=-1, keepdims=True), 1e-6)
    else:
        nrm_world = np.zeros((h, w, 3), dtype=np.float32)
        nrm_world[..., 2] = -1.0

    cal = Camera3DCalibration(
        width=int(orig_w),
        height=int(orig_h),
        focal_px=round(float(focal_px_w * (orig_w / float(w))), 2),
        focal_35mm_est=round(float(focal_35), 2),
        fov_x_deg=round(float(fov_x_deg), 2),
        horizon_y_norm=round(float(horizon_y_norm), 4),
        pitch_deg=round(float(math.degrees(pitch_rad)), 2),
        roll_deg=round(float(math.degrees(roll_rad)), 2),
        calibration_source=cal_source,
        z_confidence=round(float(z_conf), 3),
        ground_normal_cam=[round(float(v), 4) for v in nrm_info["up_vec"].tolist()],
        depth_affine_a=round(float(affine_a), 4),
        depth_affine_b=round(float(affine_b), 4),
    )
    return cal, pts_world.astype(np.float32), nrm_world.astype(np.float32)
