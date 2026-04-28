"""
Puzzle piece preprocessing (independent corner method):
1) Extract all contour points.
2) Detect 4 structural corners for pieces with 2/3/4 tab-notches.
3) Draw edge map and visualize corners on the piece.
"""

import json
import os
import itertools
from glob import glob
import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

# Self-check v2 tuning (aggressive by default to actually correct side-middle corners).
SELF_CHECK_V2_CFG = {
    "w_target": 4.20,              # alignment to global structural targets
    "w_move": 0.003,               # movement regularization (smaller => easier to move)
    "w_local_pen": 0.60,           # penalty for weak local cornerness
    "w_endpoint_pen": 0.45,        # penalty when side-peak pattern is abnormal
    "local_base": 0.62,
    "endpoint_base": 0.05,
    "jump_guard_max_ratio": 0.34,  # max allowed move ratio before guard
    "jump_guard_gain_min": 0.010,  # required effective gain if move is huge
    "init_bad_local": 0.72,        # if initial worse than this, force-switch is allowed
    "init_bad_endpoint": 0.08,
    "init_bad_target": 0.06,
    "force_target_improve": 0.002,
    "force_score_ratio": 1.25,     # alternative score can be a bit worse if geometry is much better
}


def load_or_synthesize(image_path=None):
    """Load image from default single-image path, or create a synthetic puzzle-like shape."""
    path = IMG_PATH if image_path is None else image_path
    if path is not None:
        img = cv.imread(path, cv.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Failed to read image at path='{path}'.")
        return img

    h, w = 512, 512
    img = np.full((h, w, 3), 255, np.uint8)
    pts = np.array([[150, 150], [360, 150], [380, 240], [360, 330], [150, 330], [130, 240]], dtype=np.int32)
    cv.fillPoly(img, [pts], (80, 80, 80))
    cv.circle(img, (380, 240), 35, (80, 80, 80), -1)
    return img


def to_gray(img_bgr):
    if img_bgr.ndim == 3:
        return cv.cvtColor(img_bgr, cv.COLOR_BGR2GRAY)
    return img_bgr.copy()


def otsu_mask(gray):
    """Foreground mask by Otsu threshold with polarity auto-selection."""
    gb = cv.GaussianBlur(gray, (5, 5), 0)
    _, th = cv.threshold(gb, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    m1 = th
    m2 = cv.bitwise_not(th)

    def mean_fg_intensity(mask):
        fg = gray[mask == 255]
        return float(fg.mean()) if fg.size > 0 else 255.0

    mask = m2 if mean_fg_intensity(m2) < mean_fg_intensity(m1) else m1
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel, iterations=1)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel, iterations=1)
    return mask


def largest_contour(mask):
    """Return largest external contour as (N, 2) float64 array."""
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    if not contours:
        return None
    c = max(contours, key=cv.contourArea)
    if cv.contourArea(c) < 50:
        return None
    return c[:, 0, :].astype(np.float64)


def resample_closed_contour(contour, n_samples=1200):
    """Uniform arc-length resampling for a closed contour."""
    pts = np.vstack([contour, contour[0]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(s[-1])
    if total < 1e-9:
        return contour.copy()
    si = np.linspace(0.0, total, int(n_samples), endpoint=False)
    x = np.interp(si, s, pts[:, 0])
    y = np.interp(si, s, pts[:, 1])
    return np.stack([x, y], axis=1)


def circular_gaussian_smooth(curve, sigma=2.0):
    """Circular Gaussian smoothing on contour coordinates."""
    sigma = float(max(0.5, sigma))
    radius = max(1, int(np.ceil(3.0 * sigma)))
    k = np.arange(-radius, radius + 1, dtype=np.float64)
    w = np.exp(-0.5 * (k / sigma) ** 2)
    w /= np.sum(w)
    out = np.zeros_like(curve, dtype=np.float64)
    for idx, wk in zip(k.astype(np.int32), w):
        out += wk * np.roll(curve, shift=int(idx), axis=0)
    return out


def ensure_ccw(curve):
    """Ensure contour orientation is counter-clockwise."""
    x = curve[:, 0]
    y = curve[:, 1]
    area2 = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return curve if area2 > 0.0 else curve[::-1].copy()


def cyclic_distance(i, j, n):
    d = abs(int(i) - int(j))
    return min(d, n - d)


def pca_line_fit(points):
    """Fit 2D line by PCA. Return centroid, unit direction, rmse."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 2:
        return pts.mean(axis=0) if len(pts) else np.array([0.0, 0.0]), np.array([1.0, 0.0]), 1e9

    c = pts.mean(axis=0)
    x = pts - c
    # 2x2 PCA closed-form principal direction, avoids heavy linalg calls.
    xx = float(np.mean(x[:, 0] * x[:, 0]))
    yy = float(np.mean(x[:, 1] * x[:, 1]))
    xy = float(np.mean(x[:, 0] * x[:, 1]))
    theta = 0.5 * np.arctan2(2.0 * xy, xx - yy)
    d = np.array([np.cos(theta), np.sin(theta)], dtype=np.float64)
    d = d / (np.linalg.norm(d) + 1e-12)
    cross = x[:, 0] * d[1] - x[:, 1] * d[0]
    rmse = float(np.sqrt(np.mean(cross * cross)))
    return c, d, rmse


def line_intersection(p1, d1, p2, d2):
    """Intersection of two 2D lines (p1+t*d1) and (p2+s*d2)."""
    den = float(d1[0] * d2[1] - d1[1] * d2[0])
    if abs(den) < 1e-12:
        return 0.5 * (p1 + p2)
    dp = p2 - p1
    t = float((dp[0] * d2[1] - dp[1] * d2[0]) / den)
    return p1 + t * d1


def wide_turning_angle(curve, w):
    """
    Turning angle at each point using a wide window:
    angle between (p[i]-p[i-w]) and (p[i+w]-p[i]).
    """
    prev = np.roll(curve, shift=int(w), axis=0)
    nxt = np.roll(curve, shift=-int(w), axis=0)
    v1 = curve - prev
    v2 = nxt - curve
    cross = np.abs(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0])
    dot = np.sum(v1 * v2, axis=1)
    return np.arctan2(cross, dot)


def contour_arc_indices(start_idx, end_idx, n):
    """CCW contour indices from start_idx to end_idx (inclusive) on cyclic contour."""
    a = int(start_idx) % int(n)
    b = int(end_idx) % int(n)
    if b >= a:
        return np.arange(a, b + 1, dtype=np.int32)
    return np.concatenate(
        [
            np.arange(a, n, dtype=np.int32),
            np.arange(0, b + 1, dtype=np.int32),
        ]
    )


def discrete_curvature_abs(curve):
    """Absolute discrete curvature for closed contour."""
    x = curve[:, 0]
    y = curve[:, 1]
    dx = 0.5 * (np.roll(x, -1) - np.roll(x, 1))
    dy = 0.5 * (np.roll(y, -1) - np.roll(y, 1))
    ddx = np.roll(x, -1) - 2.0 * x + np.roll(x, 1)
    ddy = np.roll(y, -1) - 2.0 * y + np.roll(y, 1)
    kappa = (dx * ddy - dy * ddx) / ((dx * dx + dy * dy) ** 1.5 + 1e-10)
    return np.abs(kappa)


def discrete_curvature_signed(curve):
    """Signed discrete curvature for closed contour."""
    x = curve[:, 0]
    y = curve[:, 1]
    dx = 0.5 * (np.roll(x, -1) - np.roll(x, 1))
    dy = 0.5 * (np.roll(y, -1) - np.roll(y, 1))
    ddx = np.roll(x, -1) - 2.0 * x + np.roll(x, 1)
    ddy = np.roll(y, -1) - 2.0 * y + np.roll(y, 1)
    return (dx * ddy - dy * ddx) / ((dx * dx + dy * dy) ** 1.5 + 1e-10)


def fit_line_cv_or_pca(points):
    """Fit line with cv.fitLine; fallback to PCA if needed."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 2:
        return pca_line_fit(pts)
    try:
        line = cv.fitLine(pts.astype(np.float32), cv.DIST_L2, 0, 0.01, 0.01)
        vx, vy, x0, y0 = [float(v) for v in line.reshape(-1)]
        c = np.array([x0, y0], dtype=np.float64)
        d = np.array([vx, vy], dtype=np.float64)
        d = d / (np.linalg.norm(d) + 1e-12)
        x = pts - c
        cross = x[:, 0] * d[1] - x[:, 1] * d[0]
        rmse = float(np.sqrt(np.mean(cross * cross)))
        return c, d, rmse
    except Exception:
        return pca_line_fit(pts)


def fit_side_lines_from_corners(curve, corner_idx):
    """
    Build 4 side lines from corner split points using low-curvature points.
    Returns:
      lines: list[(centroid, unit_dir, rmse)]
      intersections: (4,2), intersection of adjacent side lines
      side_point_ids: list[np.ndarray], indices used to fit each side line
    """
    c = ensure_ccw(np.asarray(curve, dtype=np.float64))
    n = len(c)
    idx = sorted([int(i) % n for i in corner_idx])
    if len(set(idx)) != 4:
        raise ValueError("corner_idx must contain 4 unique indices.")

    kappa_abs = discrete_curvature_abs(c)
    lines = []
    side_point_ids = []

    for k in range(4):
        a = idx[k]
        b = idx[(k + 1) % 4]
        ids = contour_arc_indices(a, b, n)
        m = len(ids)
        if m < 12:
            pts = c[ids]
            cl, dl, rl = fit_line_cv_or_pca(pts)
            lines.append((cl, dl, rl))
            side_point_ids.append(ids)
            continue

        guard = max(3, int(0.10 * m))
        if m - 2 * guard >= 10:
            core = ids[guard : m - guard]
        else:
            core = ids

        kc = kappa_abs[core]
        q = float(np.quantile(kc, 0.45))
        keep = core[kc <= q]
        min_keep = max(12, int(0.20 * len(core)))
        if len(keep) < min_keep:
            order = np.argsort(kc)
            keep_n = min(len(core), max(min_keep, int(0.35 * len(core))))
            keep = core[order[:keep_n]]

        pts = c[keep]
        cl, dl, rl = fit_line_cv_or_pca(pts)
        lines.append((cl, dl, rl))
        side_point_ids.append(keep)

    intersections = []
    for k in range(4):
        p1, d1, _ = lines[k]
        p2, d2, _ = lines[(k + 1) % 4]
        intersections.append(line_intersection(p1, d1, p2, d2))
    intersections = np.asarray(intersections, dtype=np.float64)
    return lines, intersections, side_point_ids


def _state_penalty(indices, n, min_gap):
    """Penalty for duplicate / too-close corner indices."""
    idx = [int(i) % n for i in indices]
    dup = 4 - len(set(idx))
    gap_pen = 0
    for i in range(4):
        for j in range(i + 1, 4):
            d = cyclic_distance(idx[i], idx[j], n)
            if d < min_gap:
                gap_pen += (min_gap - d)
    return 1000 * dup + gap_pen


def _weighted_percentile(values, weights, q):
    vals = np.asarray(values, dtype=np.float64).reshape(-1)
    if vals.size == 0:
        return 0.0
    if weights is None:
        return float(np.quantile(vals, q))
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if w.size != vals.size or np.sum(w) <= 1e-12:
        return float(np.quantile(vals, q))
    order = np.argsort(vals)
    v = vals[order]
    ww = np.maximum(w[order], 0.0)
    cdf = np.cumsum(ww)
    if cdf[-1] <= 1e-12:
        return float(np.quantile(vals, q))
    tgt = float(np.clip(q, 0.0, 1.0)) * cdf[-1]
    j = int(np.searchsorted(cdf, tgt, side="left"))
    j = int(np.clip(j, 0, len(v) - 1))
    return float(v[j])


def _kmeans_two_centers_1d(values, weights=None, n_iter=20):
    vals = np.asarray(values, dtype=np.float64).reshape(-1)
    if vals.size == 0:
        return 0.0, 0.0
    if vals.size == 1:
        x = float(vals[0])
        return x, x

    w = None if weights is None else np.asarray(weights, dtype=np.float64).reshape(-1)
    if w is not None and (w.size != vals.size or np.sum(w) <= 1e-12):
        w = None

    c1 = float(np.quantile(vals, 0.20))
    c2 = float(np.quantile(vals, 0.80))
    if c1 > c2:
        c1, c2 = c2, c1

    for _ in range(int(max(4, n_iter))):
        d1 = np.abs(vals - c1)
        d2 = np.abs(vals - c2)
        g1 = d1 <= d2
        g2 = ~g1
        if not np.any(g1) or not np.any(g2):
            break
        if w is None:
            c1 = float(np.median(vals[g1]))
            c2 = float(np.median(vals[g2]))
        else:
            c1 = _weighted_percentile(vals[g1], w[g1], 0.5)
            c2 = _weighted_percentile(vals[g2], w[g2], 0.5)
        if c1 > c2:
            c1, c2 = c2, c1
    return float(c1), float(c2)


def _global_frame_intersection_candidate(curve):
    """
    New self-check core:
    1) Build global oriented frame from convex-hull min-area-rect.
    2) Estimate four side support lines from straight contour subsets.
    3) Intersect side lines and snap to contour using cornerness + geometry.
    """
    c = ensure_ccw(np.asarray(curve, dtype=np.float64))
    n = len(c)
    if n < 40:
        raise ValueError("Contour too short.")

    # Smooth contour for robust frame/statistics; keep raw c for final snapping.
    n_s = int(np.clip(3 * n, 700, 1800))
    cs = resample_closed_contour(c, n_samples=n_s)
    cs = circular_gaussian_smooth(cs, sigma=1.8)
    cs = ensure_ccw(cs)

    hull = cv.convexHull(cs.astype(np.float32).reshape(-1, 1, 2))
    rect = cv.minAreaRect(hull if hull is not None and len(hull) >= 4 else cs.astype(np.float32).reshape(-1, 1, 2))
    box = cv.boxPoints(rect).astype(np.float64)

    e1 = box[1] - box[0]
    e2 = box[2] - box[1]
    if np.linalg.norm(e1) < 1e-9 or np.linalg.norm(e2) < 1e-9:
        idx = candidate_from_min_area_rect(c)
        return [int(i) for i in idx], {"method": "fallback_min_rect"}

    du = e1 / (np.linalg.norm(e1) + 1e-12)
    dv = e2 / (np.linalg.norm(e2) + 1e-12)
    center = np.mean(cs, axis=0)

    x = cs - center[None, :]
    u = x @ du
    v = x @ dv
    t = np.roll(cs, -1, axis=0) - np.roll(cs, 1, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    align_u = np.abs(t @ du)
    align_v = np.abs(t @ dv)
    kappa = discrete_curvature_abs(cs)
    k90 = float(np.quantile(kappa, 0.90)) + 1e-12
    straight_w = np.clip(1.0 - kappa / k90, 0.05, 1.0)
    straight = kappa <= float(np.quantile(kappa, 0.62))

    vert = straight & (align_v >= 0.72)
    hori = straight & (align_u >= 0.72)
    if int(np.sum(vert)) < 60:
        vert = align_v >= 0.60
    if int(np.sum(hori)) < 60:
        hori = align_u >= 0.60

    u_vals = u[vert]
    u_w = (0.6 + 0.4 * align_v[vert]) * straight_w[vert]
    v_vals = v[hori]
    v_w = (0.6 + 0.4 * align_u[hori]) * straight_w[hori]

    if len(u_vals) < 24 or len(v_vals) < 24:
        idx = candidate_from_min_area_rect(c)
        return [int(i) for i in idx], {"method": "fallback_min_rect_sparse"}

    u_left, u_right = _kmeans_two_centers_1d(u_vals, u_w)
    v_top, v_bottom = _kmeans_two_centers_1d(v_vals, v_w)
    if u_left > u_right:
        u_left, u_right = u_right, u_left
    if v_top > v_bottom:
        v_top, v_bottom = v_bottom, v_top

    targets_uv = np.array(
        [
            [u_left, v_top],       # 0: top-left
            [u_right, v_top],      # 1: top-right
            [u_right, v_bottom],   # 2: bottom-right
            [u_left, v_bottom],    # 3: bottom-left
        ],
        dtype=np.float64,
    )
    targets_xy = center[None, :] + targets_uv[:, :1] * du[None, :] + targets_uv[:, 1:] * dv[None, :]

    # Snap to raw contour with cornerness-aware local search.
    xr = c - center[None, :]
    ur = xr @ du
    vr = xr @ dv
    u_mid = 0.5 * (u_left + u_right)
    v_mid = 0.5 * (v_top + v_bottom)
    quad_signs = [(-1, -1), (1, -1), (1, 1), (-1, 1)]

    w_turn = int(np.clip(0.05 * n, 12, 90))
    turn = wide_turning_angle(c, w=w_turn)
    turn_norm = turn / (float(np.max(turn)) + 1e-12)
    diag = float(np.linalg.norm(np.max(c, axis=0) - np.min(c, axis=0))) + 1e-12

    cand_lists = []
    for k in range(4):
        su, sv = quad_signs[k]
        tar = targets_xy[k]
        d = np.linalg.norm(c - tar[None, :], axis=1)
        order = np.argsort(d)[:220]
        cand = []
        for j in order:
            jj = int(j)
            qu = -1 if ur[jj] < u_mid else 1
            qv = -1 if vr[jj] < v_mid else 1
            quad_pen = 0.0 if (qu == su and qv == sv) else 0.22
            cost = float(d[jj] / diag) - 0.34 * float(turn_norm[jj]) + float(quad_pen)
            cand.append((cost, jj))
        cand.sort(key=lambda x: x[0])
        cand_lists.append(cand[:16] if len(cand) > 16 else cand)

    min_gap = max(8, int(0.07 * n))
    best = None
    best_score = float("inf")
    if all(len(x) > 0 for x in cand_lists):
        for c0 in cand_lists[0]:
            for c1 in cand_lists[1]:
                for c2 in cand_lists[2]:
                    for c3 in cand_lists[3]:
                        idx4 = [int(c0[1]), int(c1[1]), int(c2[1]), int(c3[1])]
                        if len(set(idx4)) < 4:
                            continue
                        pen = 0.0
                        for i in range(4):
                            for j in range(i + 1, 4):
                                dcy = cyclic_distance(idx4[i], idx4[j], n)
                                if dcy < min_gap:
                                    pen += float(min_gap - dcy) / float(min_gap)
                        score = float(c0[0] + c1[0] + c2[0] + c3[0]) + 3.0 * pen
                        if score < best_score:
                            best_score = score
                            best = idx4

    if best is None:
        best = map_points_to_contour_indices(c, targets_xy)

    best = sorted([int(i) % n for i in best])
    if len(set(best)) != 4:
        best = fallback_corners_by_min_area_rect(c)
        best = sorted([int(i) % n for i in best])

    dbg = {
        "method": "global_frame_intersections",
        "targets_xy": targets_xy,
        "u_left": float(u_left),
        "u_right": float(u_right),
        "v_top": float(v_top),
        "v_bottom": float(v_bottom),
    }
    return best, dbg


def _best_target_alignment_cost(curve, corner_idx, targets_xy):
    """Best normalized corner-to-target alignment cost under cyclic shift and flip."""
    c = np.asarray(curve, dtype=np.float64)
    n = len(c)
    ids = [int(i) % n for i in corner_idx]
    if len(ids) != 4 or len(set(ids)) != 4:
        return 1e6

    pts = c[np.asarray(sorted(ids), dtype=np.int32)]
    tgt = np.asarray(targets_xy, dtype=np.float64).reshape(4, 2)
    diag = float(np.linalg.norm(np.max(c, axis=0) - np.min(c, axis=0))) + 1e-9

    seq = []
    seq.append(pts.copy())
    seq.append(pts[[0, 3, 2, 1], :].copy())  # reverse traversal

    best = float("inf")
    for s in seq:
        for sh in range(4):
            p = np.roll(s, -sh, axis=0)
            d = float(np.mean(np.linalg.norm(p - tgt, axis=1)) / diag)
            if d < best:
                best = d
    return float(best)


def _snap_targets_to_contour_points(curve, targets_xy):
    """Snap 4 target points to contour using distance + cornerness with spacing constraint."""
    c = ensure_ccw(np.asarray(curve, dtype=np.float64))
    n = len(c)
    tgt = np.asarray(targets_xy, dtype=np.float64).reshape(4, 2)
    diag = float(np.linalg.norm(np.max(c, axis=0) - np.min(c, axis=0))) + 1e-9

    w = int(np.clip(0.05 * n, 12, 90))
    turn = wide_turning_angle(c, w=w)
    turn_norm = turn / (float(np.max(turn)) + 1e-12)

    cand_lists = []
    for k in range(4):
        d = np.linalg.norm(c - tgt[k][None, :], axis=1)
        order = np.argsort(d)[:220]
        cand = []
        for j in order:
            jj = int(j)
            # Stronger cornerness encouragement when snapping to structural targets.
            cost = float(d[jj] / diag) - 0.90 * float(turn_norm[jj])
            cand.append((cost, jj))
        cand.sort(key=lambda x: x[0])
        cand_lists.append(cand[:20] if len(cand) > 20 else cand)

    if not all(len(x) > 0 for x in cand_lists):
        return map_points_to_contour_indices(c, tgt)

    min_gap = max(8, int(0.07 * n))
    best_idx = None
    best_score = float("inf")
    for c0 in cand_lists[0]:
        for c1 in cand_lists[1]:
            for c2 in cand_lists[2]:
                for c3 in cand_lists[3]:
                    ids = [int(c0[1]), int(c1[1]), int(c2[1]), int(c3[1])]
                    if len(set(ids)) < 4:
                        continue
                    pen = 0.0
                    for i in range(4):
                        for j in range(i + 1, 4):
                            dcy = cyclic_distance(ids[i], ids[j], n)
                            if dcy < min_gap:
                                pen += float(min_gap - dcy) / float(min_gap)
                    sc = float(c0[0] + c1[0] + c2[0] + c3[0]) + 3.0 * pen
                    if sc < best_score:
                        best_score = sc
                        best_idx = ids

    if best_idx is None:
        best_idx = map_points_to_contour_indices(c, tgt)
    return sorted([int(i) % n for i in best_idx])


def _project_candidate_via_line_intersections(curve, idx_seed):
    """Project a 4-corner seed to intersection-guided contour corners."""
    c = ensure_ccw(np.asarray(curve, dtype=np.float64))
    n = len(c)
    ids = sorted([int(i) % n for i in idx_seed])
    if len(ids) != 4 or len(set(ids)) != 4:
        return None, {}
    lines, inter, _ = fit_side_lines_from_corners(c, ids)
    idx_proj = _snap_targets_to_contour_points(c, inter)
    dbg = {
        "source": "line_intersections_projection",
        "intersections_xy": inter,
    }
    return sorted([int(i) % n for i in idx_proj]), dbg


def _core_rect_candidates_from_contour(curve):
    """
    Build core-rectangle corner candidates by shrinking filled mask with distance transform.
    This suppresses tab/notch influence before min-area-rect corner extraction.
    """
    c = ensure_ccw(np.asarray(curve, dtype=np.float64))
    n = len(c)
    if n < 40:
        return []

    mn = np.floor(np.min(c, axis=0)).astype(np.int32)
    mx = np.ceil(np.max(c, axis=0)).astype(np.int32)
    pad = 24
    w = int(max(40, mx[0] - mn[0] + 1 + 2 * pad))
    h = int(max(40, mx[1] - mn[1] + 1 + 2 * pad))
    off = np.array([pad - mn[0], pad - mn[1]], dtype=np.float64)

    poly = np.round(c + off[None, :]).astype(np.int32).reshape(-1, 1, 2)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv.fillPoly(mask, [poly], 255)
    area = int(np.count_nonzero(mask))
    if area < 200:
        return []

    dist = cv.distanceTransform(mask, cv.DIST_L2, 5)
    dmax = float(np.max(dist))
    if dmax < 2.0:
        return []

    out = []
    seen = set()
    for r in (0.16, 0.20, 0.24, 0.28, 0.32):
        thr = float(r * dmax)
        core = (dist >= thr).astype(np.uint8) * 255
        if int(np.count_nonzero(core)) < max(60, int(0.03 * area)):
            continue

        k = max(3, int(round(0.012 * min(h, w))))
        if k % 2 == 0:
            k += 1
        ker = cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k))
        core = cv.morphologyEx(core, cv.MORPH_OPEN, ker, iterations=1)
        core = cv.morphologyEx(core, cv.MORPH_CLOSE, ker, iterations=1)

        contours, _ = cv.findContours(core, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
        if not contours:
            continue
        cc = max(contours, key=cv.contourArea)
        if cv.contourArea(cc) < 40:
            continue
        rect = cv.minAreaRect(cc.astype(np.float32))
        box = cv.boxPoints(rect).astype(np.float64)
        box_world = box - off[None, :]
        idx = map_points_to_contour_indices(c, box_world)
        idx = sorted([int(i) % n for i in idx])
        if len(set(idx)) != 4:
            continue
        key = tuple(idx)
        if key in seen:
            continue
        seen.add(key)
        out.append(
            {
                "name": f"core_dt_{r:.2f}",
                "idx": idx,
                "extra": {
                    "source": "distance_transform_core_rect",
                    "ratio": float(r),
                    "threshold_px": float(thr),
                },
            }
        )
    return out


def self_check_and_refine_corners(curve, corner_idx_init):
    """
    New self-check strategy (independent from old local-shift logic):
    1) keep initial candidate
    2) add global-frame intersection candidate
    3) add independent global detectors (quantile box / global quad)
    4) score all candidates with a unified structural metric and select best
    """
    c = ensure_ccw(np.asarray(curve, dtype=np.float64))
    n = len(c)
    cfg = dict(SELF_CHECK_V2_CFG)
    idx_init = sorted([int(i) % n for i in corner_idx_init])
    if len(set(idx_init)) != 4:
        idx_init = fallback_corners_by_min_area_rect(c)
        idx_init = sorted([int(i) % n for i in idx_init])

    bbox_min = np.min(c, axis=0)
    bbox_max = np.max(c, axis=0)
    diag = float(np.linalg.norm(bbox_max - bbox_min)) + 1e-9

    # Build fixed global structural targets (independent of current candidate).
    global_targets_xy = None
    global_source = "none"
    try:
        idx_gfi, dbg_gfi = _global_frame_intersection_candidate(c)
        if isinstance(dbg_gfi, dict) and isinstance(dbg_gfi.get("targets_xy", None), np.ndarray):
            global_targets_xy = np.asarray(dbg_gfi["targets_xy"], dtype=np.float64).reshape(4, 2)
            global_source = str(dbg_gfi.get("method", "global_frame_intersections"))
        else:
            global_targets_xy = c[np.asarray(idx_gfi, dtype=np.int32)]
            global_source = "global_frame_indices"
    except Exception:
        pass

    if global_targets_xy is None:
        idx_box = candidate_from_min_area_rect(c)
        global_targets_xy = c[np.asarray(idx_box, dtype=np.int32)]
        global_source = "min_area_rect_fallback"

    candidates = []
    seen = set()

    def add_candidate(name, idx, extra=None):
        if idx is None:
            return
        ids = sorted([int(i) % n for i in idx])
        if len(ids) != 4 or len(set(ids)) != 4:
            return
        key = tuple(ids)
        if key in seen:
            return
        seen.add(key)
        sc, met = evaluate_corner_candidate(c, ids)
        target_cost = _best_target_alignment_cost(c, ids, global_targets_xy)
        move = np.linalg.norm(
            c[np.asarray(ids, dtype=np.int32)] - c[np.asarray(idx_init, dtype=np.int32)],
            axis=1,
        )
        move_mean = float(np.mean(move))
        move_max = float(np.max(move))
        # Strong global-target term; weak move penalty to allow meaningful corrections.
        score_eff = float(sc + cfg["w_target"] * target_cost + cfg["w_move"] * (move_mean / diag))
        # Extra penalties to discourage "corner stuck on side middle".
        local_max = float(met.get("corner_local_score_max", 1e9))
        endpoint_pen = float(met.get("endpoint_peak_pen_mean", 1e9))
        score_eff += cfg["w_local_pen"] * max(0.0, local_max - cfg["local_base"])
        score_eff += cfg["w_endpoint_pen"] * max(0.0, endpoint_pen - cfg["endpoint_base"])
        candidates.append(
            {
                "name": str(name),
                "idx": [int(i) for i in ids],
                "score": float(sc),
                "score_eff": float(score_eff),
                "target_cost": float(target_cost),
                "move_mean": move_mean,
                "move_max": move_max,
                "metrics": met,
                "extra": {} if extra is None else extra,
            }
        )

    add_candidate("initial", idx_init, {"source": "input"})

    try:
        idx_snap = _snap_targets_to_contour_points(c, global_targets_xy)
        idx_snap = align_corner_order_to_reference(c, idx_init, idx_snap)
        add_candidate("target_snap", idx_snap, {"source": global_source})
    except Exception:
        pass

    # Core-rectangle candidates from distance-transform shrink (strong for tab/notch suppression).
    try:
        core_cands = _core_rect_candidates_from_contour(c)
        for it in core_cands:
            idx_core = align_corner_order_to_reference(c, idx_init, it["idx"])
            add_candidate(str(it["name"]), idx_core, it.get("extra", {}))
    except Exception:
        pass

    try:
        idx_init_proj, dbg_init_proj = _project_candidate_via_line_intersections(c, idx_init)
        if idx_init_proj is not None:
            idx_init_proj = align_corner_order_to_reference(c, idx_init, idx_init_proj)
            add_candidate("initial_intersection_projection", idx_init_proj, dbg_init_proj)
    except Exception:
        pass

    try:
        idx_gfi, dbg_gfi = _global_frame_intersection_candidate(c)
        idx_gfi = align_corner_order_to_reference(c, idx_init, idx_gfi)
        add_candidate("global_frame_intersections", idx_gfi, dbg_gfi)
        try:
            idx_gfi_proj, dbg_gfi_proj = _project_candidate_via_line_intersections(c, idx_gfi)
            if idx_gfi_proj is not None:
                idx_gfi_proj = align_corner_order_to_reference(c, idx_init, idx_gfi_proj)
                add_candidate("gfi_intersection_projection", idx_gfi_proj, dbg_gfi_proj)
        except Exception:
            pass
    except Exception:
        pass

    try:
        idx_qb, _, _ = detect_four_corners_quantile_box(c)
        idx_qb = align_corner_order_to_reference(c, idx_init, idx_qb)
        add_candidate("quantile_box", idx_qb, {"source": "detect_four_corners_quantile_box"})
    except Exception:
        pass

    try:
        idx_gq, _, _ = detect_four_corners_global_quad(c)
        idx_gq = align_corner_order_to_reference(c, idx_init, idx_gq)
        add_candidate("global_quad", idx_gq, {"source": "detect_four_corners_global_quad"})
    except Exception:
        pass

    if not candidates:
        score_init, _ = evaluate_corner_candidate(c, idx_init)
        idx_ref = idx_init[:]
        score_ref = float(score_init)
        selected_score_eff = float(score_init)
        selected_name = "initial_fallback"
        candidates = [
            {
                "name": "initial",
                "idx": [int(i) for i in idx_init],
                "score": float(score_init),
                "score_eff": float(score_init),
                "target_cost": float(_best_target_alignment_cost(c, idx_init, global_targets_xy)),
                "move_mean": 0.0,
                "move_max": 0.0,
                "metrics": {},
                "extra": {"source": "fallback"},
            }
        ]
    else:
        candidates = sorted(candidates, key=lambda x: x["score_eff"])
        best = candidates[0]
        init_entry = next((x for x in candidates if x["name"] == "initial"), candidates[-1])

        idx_ref = [int(i) for i in best["idx"]]
        score_ref = float(best["score"])
        selected_score_eff = float(best["score_eff"])
        selected_name = str(best["name"])
        score_init = float(init_entry["score"])

        # Safety guard only for extreme jumps with weak gain.
        gain_eff = float(init_entry["score_eff"] - best["score_eff"])
        if selected_name != "initial":
            if best["move_max"] > cfg["jump_guard_max_ratio"] * diag and gain_eff < cfg["jump_guard_gain_min"]:
                idx_ref = idx_init[:]
                score_ref = float(init_entry["score"])
                selected_score_eff = float(init_entry["score_eff"])
                selected_name = "initial_guard_extreme_jump"

        # If initial is structurally poor, force-switch to best non-initial candidate.
        init_local_max = float(init_entry.get("metrics", {}).get("corner_local_score_max", 0.0))
        init_end_pen = float(init_entry.get("metrics", {}).get("endpoint_peak_pen_mean", 0.0))
        init_target_cost = float(init_entry.get("target_cost", 1e9))
        init_bad = (
            (init_local_max > cfg["init_bad_local"])
            or (init_end_pen > cfg["init_bad_endpoint"])
            or (init_target_cost > cfg["init_bad_target"])
        )
        if selected_name == "initial" and init_bad:
            alt = next((x for x in candidates if x.get("name") != "initial"), None)
            if alt is not None:
                better_target = float(alt.get("target_cost", 1e9)) <= init_target_cost - cfg["force_target_improve"]
                acceptable_score = float(alt.get("score", 1e9)) <= float(init_entry.get("score", 1e9)) * cfg["force_score_ratio"]
                if better_target and acceptable_score:
                    idx_ref = [int(i) for i in alt["idx"]]
                    score_ref = float(alt["score"])
                    selected_score_eff = float(alt["score_eff"])
                    selected_name = f"forced_{alt['name']}"

    idx_ref = align_corner_order_to_reference(c, idx_init, idx_ref)

    lines_init, intersections_init, _ = fit_side_lines_from_corners(c, idx_init)
    lines_ref, intersections_ref, side_ids_ref = fit_side_lines_from_corners(c, idx_ref)
    debug = {
        "idx_init": [int(i) for i in idx_init],
        "idx_refined": [int(i) for i in idx_ref],
        "score_init": float(score_init),
        "score_refined": float(score_ref),
        "moved_distance_px": [
            float(np.linalg.norm(c[idx_ref[k]] - c[idx_init[k]]))
            for k in range(4)
        ],
        "line_intersections_init": intersections_init,
        "line_intersections_refined": intersections_ref,
        "lines_refined": lines_ref,
        "side_ids_refined": side_ids_ref,
        "selection": {
            "selected_name": selected_name,
            "selected_score": float(score_ref),
            "selected_score_eff": float(selected_score_eff),
            "initial_score": float(score_init),
            "global_target_source": global_source,
            "global_targets_xy": global_targets_xy,
            "cfg": cfg,
            "candidates": candidates,
        },
    }
    return idx_ref, c[np.asarray(idx_ref, dtype=np.int32)], debug


def pick_spaced_indices(indices_sorted_by_score, n_total, min_gap, max_pick):
    """Greedy pick indices with cyclic spacing constraint."""
    chosen = []
    for idx in indices_sorted_by_score:
        ii = int(idx) % n_total
        if all(cyclic_distance(ii, jj, n_total) >= min_gap for jj in chosen):
            chosen.append(ii)
            if len(chosen) >= max_pick:
                break
    return chosen


def fallback_corners_by_min_area_rect(curve):
    """
    Fallback: use min-area rectangle and snap its 4 corners to nearest contour points.
    """
    c32 = curve.astype(np.float32).reshape(-1, 1, 2)
    rect = cv.minAreaRect(c32)
    box = cv.boxPoints(rect).astype(np.float64)
    n = len(curve)

    used = set()
    idx = []
    for b in box:
        d2 = np.sum((curve - b[None, :]) ** 2, axis=1)
        order = np.argsort(d2)
        pick = None
        for j in order:
            jj = int(j)
            if jj not in used:
                pick = jj
                break
        if pick is None:
            pick = int(order[0])
        used.add(pick)
        idx.append(pick)

    idx = sorted({int(i) % n for i in idx})
    while len(idx) < 4:
        idx.append((len(idx) * n) // 4)
        idx = sorted({int(i) % n for i in idx})
    return idx[:4]


def map_points_to_contour_indices(curve, points_xy):
    """Map given 2D points to unique nearest contour indices."""
    c = np.asarray(curve, dtype=np.float64)
    n = len(c)
    pts = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    used = set()
    idx = []
    for p in pts:
        d2 = np.sum((c - p[None, :]) ** 2, axis=1)
        order = np.argsort(d2)
        pick = None
        for j in order:
            jj = int(j)
            if jj not in used:
                pick = jj
                break
        if pick is None:
            pick = int(order[0])
        used.add(pick)
        idx.append(int(pick) % n)
    idx = sorted([int(i) % n for i in idx])
    if len(set(idx)) != 4:
        idx = fallback_corners_by_min_area_rect(c)
        idx = sorted([int(i) % n for i in idx])
    return idx


def candidate_from_min_area_rect(curve):
    """Corner candidate from min-area rectangle on contour."""
    c = np.asarray(curve, dtype=np.float64)
    c32 = c.astype(np.float32).reshape(-1, 1, 2)
    rect = cv.minAreaRect(c32)
    box = cv.boxPoints(rect).astype(np.float64)
    return map_points_to_contour_indices(c, box)


def generate_core_mask_candidates(mask, raw_contour):
    """
    Generate corner candidates from morphology-smoothed core mask.
    This removes tab/notch influence before min-area rectangle fitting.
    """
    raw = ensure_ccw(np.asarray(raw_contour, dtype=np.float64))
    m0 = (mask > 0).astype(np.uint8) * 255
    area = float(np.count_nonzero(m0))
    if area <= 1:
        return []

    scale = np.sqrt(area)
    frac_list = [0.035, 0.045, 0.055, 0.065, 0.08]
    seqs = [
        ("open", "close"),
        ("close", "open"),
    ]
    out = []
    seen = set()

    for frac in frac_list:
        rad = int(max(2, round(frac * scale)))
        k = int(2 * rad + 1)
        ker = cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k))
        for seq in seqs:
            m = m0.copy()
            for op in seq:
                if op == "open":
                    m = cv.morphologyEx(m, cv.MORPH_OPEN, ker, iterations=1)
                else:
                    m = cv.morphologyEx(m, cv.MORPH_CLOSE, ker, iterations=1)

            cnt = largest_contour(m)
            if cnt is None:
                continue
            cnt32 = cnt.astype(np.float32).reshape(-1, 1, 2)
            rect = cv.minAreaRect(cnt32)
            box = cv.boxPoints(rect).astype(np.float64)
            idx = map_points_to_contour_indices(raw, box)
            key = tuple(sorted([int(i) for i in idx]))
            if key in seen:
                continue
            seen.add(key)
            out.append(
                {
                    "idx": idx,
                    "name": f"core_rect_{seq[0]}_{seq[1]}_k{k}",
                }
            )

    # Extra robust candidate: min-area rectangle on convex hull.
    hull = cv.convexHull(raw.astype(np.float32).reshape(-1, 1, 2))
    if hull is not None and len(hull) >= 4:
        rect_h = cv.minAreaRect(hull)
        box_h = cv.boxPoints(rect_h).astype(np.float64)
        idx_h = map_points_to_contour_indices(raw, box_h)
        key_h = tuple(sorted([int(i) for i in idx_h]))
        if key_h not in seen:
            out.append({"idx": idx_h, "name": "hull_min_area_rect"})
    return out


def corner_gaps(idx_sorted, n):
    """Arc-length gaps for 4 sorted corner indices on cyclic contour."""
    idx = sorted([int(i) % n for i in idx_sorted])
    g = []
    for a, b in zip(idx, idx[1:] + [idx[0] + n]):
        g.append(int(b - a))
    return np.asarray(g, dtype=np.float64)


def align_corner_order_to_reference(curve, ref_idx, cand_idx):
    """
    Reorder cand_idx by cyclic shift to best match ref_idx geometrically.
    Both inputs must represent the same contour orientation (CCW set of 4 indices).
    """
    c = np.asarray(curve, dtype=np.float64)
    ref = np.asarray([int(i) % len(c) for i in ref_idx], dtype=np.int32)
    cand = np.asarray([int(i) % len(c) for i in cand_idx], dtype=np.int32)
    if len(ref) != 4 or len(cand) != 4:
        return [int(i) for i in cand.tolist()]

    # Sort first to ensure CCW order on contour, then find best cyclic start.
    ref = np.asarray(sorted(ref.tolist()), dtype=np.int32)
    cand = np.asarray(sorted(cand.tolist()), dtype=np.int32)

    ref_pts = c[ref]
    best_ord = cand.copy()
    best_dist = float("inf")
    for sh in range(4):
        ord_idx = np.roll(cand, -sh)
        d = float(np.sum(np.linalg.norm(c[ord_idx] - ref_pts, axis=1)))
        if d < best_dist:
            best_dist = d
            best_ord = ord_idx.copy()
    return [int(i) for i in best_ord.tolist()]


def evaluate_corner_candidate(curve, corner_idx):
    """
    Unified quality score for a 4-corner candidate.
    Lower is better.
    """
    c = ensure_ccw(np.asarray(curve, dtype=np.float64))
    n = len(c)
    idx = sorted([int(i) % n for i in corner_idx])
    if len(set(idx)) != 4:
        return 1e9, {"reason": "not_unique"}

    gaps = corner_gaps(idx, n)
    target = float(n) / 4.0
    gap_dev = float(np.mean(np.abs(gaps - target)) / (target + 1e-9))
    gap_cv = float(np.std(gaps) / (target + 1e-9))

    bbox_min = np.min(c, axis=0)
    bbox_max = np.max(c, axis=0)
    diag = float(np.linalg.norm(bbox_max - bbox_min)) + 1e-9

    # Local two-line quality near each corner (more robust than global side intersections).
    local_rmse = []
    local_ang_err = []
    corner_local_score = []
    w = int(np.clip(0.035 * n, 10, 90))
    turn = wide_turning_angle(c, w=w)
    turn_norm = turn / (float(np.max(turn)) + 1e-9)

    for k in range(4):
        i = int(idx[k])
        ip = int(idx[(k - 1) % 4])
        inx = int(idx[(k + 1) % 4])
        g_left = (i - ip) % n
        g_right = (inx - i) % n
        side_ref = max(20, min(g_left, g_right))
        win = int(np.clip(0.22 * side_ref, 16, 100))
        gap = int(np.clip(0.06 * side_ref, 5, 22))

        left_ids = (np.arange(i - win, i - gap + 1) % n).astype(np.int32)
        right_ids = (np.arange(i + gap, i + win + 1) % n).astype(np.int32)
        if len(left_ids) < 8 or len(right_ids) < 8:
            local_rmse.append(2.0)
            local_ang_err.append(1.0)
            corner_local_score.append(1.8 * 1.0 + 1.4 * 2.0)
            continue

        cl, dl, rl = fit_line_cv_or_pca(c[left_ids])
        cr, dr, rr = fit_line_cv_or_pca(c[right_ids])
        dot = float(np.clip(np.abs(np.dot(dl, dr)), 0.0, 1.0))
        ang = float(np.arccos(dot))
        ang_err_k = abs(ang - 0.5 * np.pi) / (0.5 * np.pi)
        rmse_k = (rl + rr) / max(1.5, 0.010 * diag)
        local_ang_err.append(ang_err_k)
        local_rmse.append(rmse_k)
        corner_local_score.append(1.8 * ang_err_k + 1.4 * rmse_k)

    local_rmse = float(np.mean(local_rmse))
    local_ang_err = float(np.mean(local_ang_err))
    corner_local_score = np.asarray(corner_local_score, dtype=np.float64)
    corner_turn = turn_norm[np.asarray(idx, dtype=np.int32)]
    turn_pen = float(np.mean(np.clip(0.42 - corner_turn, 0.0, None)))

    # Convexity consistency: structural corners should follow outer-convex sign.
    kappa_signed = discrete_curvature_signed(c)
    kappa_abs = np.abs(kappa_signed)
    centroid = np.mean(c, axis=0)
    rr = np.linalg.norm(c - centroid[None, :], axis=1)
    hi_thr = float(np.quantile(kappa_abs, 0.80))
    hi = kappa_abs >= hi_thr
    pos = hi & (kappa_signed > 0.0)
    neg = hi & (kappa_signed < 0.0)
    if np.any(pos) and np.any(neg):
        convex_sign = 1.0 if float(np.mean(rr[pos])) >= float(np.mean(rr[neg])) else -1.0
    elif np.any(pos):
        convex_sign = 1.0
    elif np.any(neg):
        convex_sign = -1.0
    else:
        convex_sign = 1.0
    k_idx = kappa_signed[np.asarray(idx, dtype=np.int32)]
    k_scale = max(float(np.quantile(kappa_abs, 0.90)), 1e-9)
    concave_soft = np.clip((-convex_sign * k_idx) / k_scale, 0.0, None)
    concave_hard = (convex_sign * k_idx < -0.15 * k_scale).astype(np.float64)
    convex_pen = float(np.mean(0.65 * concave_soft + 0.75 * concave_hard))

    # Structural corners should stay close to convex hull boundary.
    hull = cv.convexHull(c.astype(np.float32).reshape(-1, 1, 2))
    hull_dist = []
    if hull is not None and len(hull) >= 3:
        for i in idx:
            px, py = c[int(i)]
            d = abs(float(cv.pointPolygonTest(hull, (float(px), float(py)), True)))
            hull_dist.append(d / diag)
    if len(hull_dist) < 4:
        hull_dist = [0.0, 0.0, 0.0, 0.0]
    hull_pen_mean = float(np.mean(hull_dist))
    hull_pen_max = float(np.max(hull_dist))

    # Radius prior: true outer structural corners tend to be farther from centroid.
    rr_all = np.linalg.norm(c - np.mean(c, axis=0)[None, :], axis=1)
    rr_idx = rr_all[np.asarray(idx, dtype=np.int32)]
    radius_mean = float(np.mean(rr_idx) / (diag + 1e-9))
    radius_min = float(np.min(rr_idx) / (diag + 1e-9))

    # Side peak-location prior:
    # for each side, strongest tab/notch deviation should be around mid-side,
    # not glued to side endpoints (which indicates a corner drift to notch roots).
    endpoint_peak_pen = []
    for k in range(4):
        a = int(idx[k])
        b = int(idx[(k + 1) % 4])
        ids = contour_arc_indices(a, b, n)
        if len(ids) < 20:
            endpoint_peak_pen.append(0.0)
            continue
        pts = c[ids]
        cl, dl, _ = fit_line_cv_or_pca(pts)
        v = pts - cl[None, :]
        d = np.abs(v[:, 0] * dl[1] - v[:, 1] * dl[0])
        peak_i = int(np.argmax(d))
        t = float(peak_i) / max(1, len(ids) - 1)
        # penalize peaks too close to either side endpoint
        p = max(0.0, 0.22 - t) + max(0.0, t - 0.78)
        # Ignore nearly-flat sides where no meaningful peak exists.
        if float(np.max(d)) < max(1.2, 0.004 * diag):
            p *= 0.3
        endpoint_peak_pen.append(float(p))
    endpoint_peak_pen_mean = float(np.mean(endpoint_peak_pen)) if endpoint_peak_pen else 0.0

    score = (
        1.9 * gap_dev
        + 0.9 * gap_cv
        + 1.8 * local_ang_err
        + 1.4 * local_rmse
        + 1.1 * turn_pen
        + 2.1 * hull_pen_mean
        + 1.4 * hull_pen_max
        + 2.2 * convex_pen
        + 2.3 * endpoint_peak_pen_mean
        - 1.6 * radius_mean
        - 1.2 * radius_min
    )
    debug = {
        "gap_dev": gap_dev,
        "gap_cv": gap_cv,
        "local_angle_err": local_ang_err,
        "local_rmse_norm": local_rmse,
        "corner_local_score_mean": float(np.mean(corner_local_score)) if corner_local_score.size else 1e9,
        "corner_local_score_max": float(np.max(corner_local_score)) if corner_local_score.size else 1e9,
        "corner_local_score_list": [float(v) for v in corner_local_score.tolist()],
        "corner_turn_list": [float(v) for v in corner_turn.tolist()],
        "hull_pen_mean": hull_pen_mean,
        "hull_pen_max": hull_pen_max,
        "hull_dist_list": [float(v) for v in hull_dist],
        "endpoint_peak_pen_mean": endpoint_peak_pen_mean,
        "endpoint_peak_pen_list": [float(v) for v in endpoint_peak_pen],
        "radius_mean_norm": radius_mean,
        "radius_min_norm": radius_min,
        "convex_pen": convex_pen,
        "convex_sign": float(convex_sign),
        "corner_kappa_signed": [float(v) for v in k_idx.tolist()],
        "turn_pen": turn_pen,
        "score": float(score),
    }
    return float(score), debug

def detect_four_corners_from_contour(raw_contour):
    """
    Independent structural-corner detector for puzzle pieces.
    Returns:
      corner_idx_raw: 4 indices on raw contour (CCW sorted)
      corner_pts_raw: (4,2) points on raw contour
      curve_smooth: resampled/smoothed contour used internally
    """
    raw = ensure_ccw(np.asarray(raw_contour, dtype=np.float64))
    n_raw = len(raw)
    if n_raw < 40:
        raise ValueError("Contour is too short for robust corner detection.")

    n_samples = int(np.clip(4 * n_raw, 600, 1800))
    c = resample_closed_contour(raw, n_samples=n_samples)
    c = circular_gaussian_smooth(c, sigma=2.2)
    c = ensure_ccw(c)
    n = len(c)

    w = int(np.clip(0.09 * n, 24, 140))
    turn = wide_turning_angle(c, w=w)
    turn_norm = turn / (float(np.max(turn)) + 1e-9)

    thresh = float(np.quantile(turn, 0.62))
    coarse_candidates = np.where(turn >= thresh)[0]
    if len(coarse_candidates) < 12:
        coarse_candidates = np.arange(n, dtype=np.int32)

    coarse_sorted = sorted([int(i) for i in coarse_candidates], key=lambda i: float(turn[i]), reverse=True)
    local_nms_gap = max(8, int(0.03 * n))
    top_peaks = pick_spaced_indices(coarse_sorted, n_total=n, min_gap=local_nms_gap, max_pick=28)
    if len(top_peaks) < 8:
        top_peaks = coarse_sorted[: min(40, len(coarse_sorted))]

    bbox_min = np.min(c, axis=0)
    bbox_max = np.max(c, axis=0)
    diag = float(np.linalg.norm(bbox_max - bbox_min)) + 1e-9

    win = max(20, int(0.08 * n))
    gap = max(6, int(0.012 * n))
    sigma_angle = np.deg2rad(20.0)
    rmse_scale = max(1.5, 0.010 * diag)

    scored = []
    for i in top_peaks:
        left_ids = (np.arange(i - win, i - gap) % n).astype(np.int32)
        right_ids = (np.arange(i + gap, i + win) % n).astype(np.int32)
        if len(left_ids) < 8 or len(right_ids) < 8:
            continue

        cl, dl, rl = pca_line_fit(c[left_ids])
        cr, dr, rr = pca_line_fit(c[right_ids])
        dot = float(np.clip(np.abs(np.dot(dl, dr)), -1.0, 1.0))
        angle = float(np.arccos(dot))
        angle_score = float(np.exp(-0.5 * ((angle - (0.5 * np.pi)) / sigma_angle) ** 2))
        straight_score = float(np.exp(-(rl + rr) / rmse_scale))
        turn_score = float(turn_norm[i])

        score = turn_score * (0.55 + 0.45 * angle_score) * (0.55 + 0.45 * straight_score)

        p_int = line_intersection(cl, dl, cr, dr)
        d2 = np.sum((c - p_int[None, :]) ** 2, axis=1)
        nearest = int(np.argmin(d2))
        if float(np.min(d2)) > (0.25 * diag) ** 2:
            nearest = int(i)
            p_int = c[nearest]

        scored.append(
            {
                "coarse_idx": int(i),
                "refined_idx": int(nearest),
                "score": float(score),
                "point": p_int.astype(np.float64),
            }
        )

    if not scored:
        idx_res = fallback_corners_by_min_area_rect(c)
    else:
        scored_sorted = sorted(scored, key=lambda x: x["score"], reverse=True)
        idx_order = [int(x["refined_idx"]) for x in scored_sorted]

        idx_res = []
        for gap_ratio in (0.16, 0.12, 0.09, 0.06):
            idx_res = pick_spaced_indices(
                idx_order,
                n_total=n,
                min_gap=max(6, int(gap_ratio * n)),
                max_pick=4,
            )
            if len(idx_res) == 4:
                break

        if len(idx_res) < 4:
            idx_more = pick_spaced_indices(
                sorted(np.arange(n), key=lambda i: float(turn[i]), reverse=True),
                n_total=n,
                min_gap=max(4, int(0.05 * n)),
                max_pick=4,
            )
            merged = list(idx_res)
            for k in idx_more:
                if len(merged) >= 4:
                    break
                if all(cyclic_distance(k, z, n) >= max(4, int(0.04 * n)) for z in merged):
                    merged.append(int(k))
            idx_res = merged

        if len(idx_res) != 4:
            idx_res = fallback_corners_by_min_area_rect(c)

    idx_res = sorted([int(i) % n for i in idx_res])
    pts_res = c[np.asarray(idx_res, dtype=np.int32)]

    # Snap to raw contour for final output coordinates.
    idx_raw = []
    used = set()
    for p in pts_res:
        d2 = np.sum((raw - p[None, :]) ** 2, axis=1)
        order = np.argsort(d2)
        pick = None
        for j in order:
            jj = int(j)
            if jj not in used:
                pick = jj
                break
        if pick is None:
            pick = int(order[0])
        used.add(pick)
        idx_raw.append(pick)

    idx_raw = sorted([int(i) % n_raw for i in idx_raw])
    if len(set(idx_raw)) != 4:
        idx_raw = fallback_corners_by_min_area_rect(raw)
        idx_raw = sorted([int(i) % n_raw for i in idx_raw])

    pts_raw = raw[np.asarray(idx_raw, dtype=np.int32)]
    return idx_raw, pts_raw, c


def detect_four_corners_global_quad(raw_contour):
    """
    Global 4-corner search on a smoothed contour by quadrilateral optimization.
    This is independent from the local peak detector.
    """
    raw = ensure_ccw(np.asarray(raw_contour, dtype=np.float64))
    n_raw = len(raw)
    if n_raw < 40:
        raise ValueError("Contour is too short for robust corner detection.")

    n_samples = int(np.clip(3 * n_raw, 500, 1400))
    c = resample_closed_contour(raw, n_samples=n_samples)
    c = circular_gaussian_smooth(c, sigma=2.0)
    c = ensure_ccw(c)
    n = len(c)

    bbox_min = np.min(c, axis=0)
    bbox_max = np.max(c, axis=0)
    diag = float(np.linalg.norm(bbox_max - bbox_min)) + 1e-9

    # Cornerness and hull proximity priors.
    w = int(np.clip(0.08 * n, 20, 120))
    turn = wide_turning_angle(c, w=w)
    turn_norm = turn / (float(np.max(turn)) + 1e-9)
    hull = cv.convexHull(c.astype(np.float32).reshape(-1, 1, 2))
    hull_norm = np.zeros(n, dtype=np.float64)
    if hull is not None and len(hull) >= 3:
        for i, (x, y) in enumerate(c):
            hull_norm[i] = abs(float(cv.pointPolygonTest(hull, (float(x), float(y)), True))) / diag

    base_key = turn_norm - 1.5 * hull_norm
    order = np.argsort(base_key)[::-1].astype(np.int32)
    cand = pick_spaced_indices(order, n_total=n, min_gap=max(10, int(0.035 * n)), max_pick=26)
    if len(cand) < 10:
        cand = pick_spaced_indices(np.argsort(turn)[::-1], n_total=n, min_gap=max(8, int(0.03 * n)), max_pick=22)
    cand = sorted([int(i) % n for i in cand])

    def quad_score(ids4):
        ids4 = sorted([int(i) % n for i in ids4])
        gaps = corner_gaps(ids4, n)
        target = float(n) / 4.0
        gap_dev = float(np.mean(np.abs(gaps - target)) / (target + 1e-9))
        gap_cv = float(np.std(gaps) / (target + 1e-9))

        p = c[np.asarray(ids4, dtype=np.int32)]
        area = 0.5 * abs(
            np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
        )
        area_norm = float(area / (diag * diag + 1e-9))

        v = np.roll(p, -1, axis=0) - p
        lv = np.linalg.norm(v, axis=1) + 1e-9
        len_cv = float(np.std(lv) / np.mean(lv))

        ang_err = []
        for k in range(4):
            a = p[(k - 1) % 4] - p[k]
            b = p[(k + 1) % 4] - p[k]
            na = float(np.linalg.norm(a) + 1e-9)
            nb = float(np.linalg.norm(b) + 1e-9)
            dot = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
            ang = float(np.arccos(dot))
            ang_err.append(abs(ang - 0.5 * np.pi) / (0.5 * np.pi))
        ang_err = float(np.mean(ang_err))

        t = float(np.mean(turn_norm[np.asarray(ids4, dtype=np.int32)]))
        hp_m = float(np.mean(hull_norm[np.asarray(ids4, dtype=np.int32)]))
        hp_x = float(np.max(hull_norm[np.asarray(ids4, dtype=np.int32)]))

        score = (
            1.9 * gap_dev
            + 0.9 * gap_cv
            + 1.8 * ang_err
            + 1.3 * len_cv
            + 2.2 * hp_m
            + 1.5 * hp_x
            - 1.2 * t
            - 0.5 * area_norm
        )
        return float(score)

    best_ids = None
    best_score = float("inf")
    min_gap = max(8, int(0.14 * n))
    max_gap = int(0.36 * n)
    for comb in itertools.combinations(cand, 4):
        gaps = corner_gaps(comb, n)
        if np.any(gaps < min_gap) or np.any(gaps > max_gap):
            continue
        sc = quad_score(comb)
        if sc < best_score:
            best_score = sc
            best_ids = list(comb)

    if best_ids is None:
        idx_smooth = candidate_from_min_area_rect(c)
    else:
        idx_smooth = sorted([int(i) % n for i in best_ids])

    pts_smooth = c[np.asarray(idx_smooth, dtype=np.int32)]
    idx_raw = map_points_to_contour_indices(raw, pts_smooth)
    idx_raw = sorted([int(i) % n_raw for i in idx_raw])
    pts_raw = raw[np.asarray(idx_raw, dtype=np.int32)]
    return idx_raw, pts_raw, c


def detect_four_corners_quantile_box(raw_contour):
    """
    Detect 4 structural corners using rotated-frame quantile side lines.
    This suppresses tab/notch influence by using robust side quantiles.
    """
    raw = ensure_ccw(np.asarray(raw_contour, dtype=np.float64))
    n_raw = len(raw)
    if n_raw < 40:
        raise ValueError("Contour is too short for robust corner detection.")

    n_samples = int(np.clip(3 * n_raw, 700, 1800))
    c = resample_closed_contour(raw, n_samples=n_samples)
    c = circular_gaussian_smooth(c, sigma=1.8)
    c = ensure_ccw(c)
    n = len(c)

    # Cornerness and convexity priors on smooth contour.
    w = int(np.clip(0.07 * n, 18, 120))
    turn = wide_turning_angle(c, w=w)
    turn_norm = turn / (float(np.max(turn)) + 1e-9)
    kappa = discrete_curvature_signed(c)
    kappa_abs = np.abs(kappa)
    k_thr = max(1e-9, float(np.quantile(kappa_abs, 0.85)))
    concave_pen = np.clip(-kappa / k_thr, 0.0, None)

    # Oriented frame from min-area rectangle.
    rect = cv.minAreaRect(c.astype(np.float32).reshape(-1, 1, 2))
    box = cv.boxPoints(rect).astype(np.float64)
    e1 = box[1] - box[0]
    e2 = box[2] - box[1]
    if np.linalg.norm(e1) < 1e-9 or np.linalg.norm(e2) < 1e-9:
        idx = candidate_from_min_area_rect(c)
        pts = c[np.asarray(idx, dtype=np.int32)]
        idx_raw = map_points_to_contour_indices(raw, pts)
        pts_raw = raw[np.asarray(idx_raw, dtype=np.int32)]
        return idx_raw, pts_raw, c

    d1 = e1 / (np.linalg.norm(e1) + 1e-12)
    d2 = e2 / (np.linalg.norm(e2) + 1e-12)
    center = np.mean(c, axis=0)

    def run_one_frame(du, dv):
        x = c - center[None, :]
        u = x @ du
        v = x @ dv
        uv = np.stack([u, v], axis=1)

        cand_all = []
        q_list = [0.06, 0.08, 0.10, 0.12, 0.14]
        for q in q_list:
            u_l = float(np.quantile(u, q))
            u_r = float(np.quantile(u, 1.0 - q))
            v_t = float(np.quantile(v, q))
            v_b = float(np.quantile(v, 1.0 - q))
            targets = np.array(
                [
                    [u_l, v_t],  # top-left
                    [u_r, v_t],  # top-right
                    [u_r, v_b],  # bottom-right
                    [u_l, v_b],  # bottom-left
                ],
                dtype=np.float64,
            )

            idx = []
            used = set()
            for t in targets:
                dist2 = np.sum((uv - t[None, :]) ** 2, axis=1)
                order = np.argsort(dist2)[:120]
                best_j = int(order[0])
                best_s = float("inf")
                for j in order:
                    jj = int(j)
                    if jj in used:
                        continue
                    s = (
                        1.0 * float(dist2[jj])
                        - 0.22 * float(turn_norm[jj])
                        + 0.18 * float(concave_pen[jj])
                    )
                    if s < best_s:
                        best_s = s
                        best_j = jj
                used.add(best_j)
                idx.append(best_j)

            idx = sorted([int(i) % n for i in idx])
            if len(set(idx)) != 4:
                continue
            score, _ = evaluate_corner_candidate(c, idx)
            cand_all.append((float(score), idx))

        if not cand_all:
            return None
        cand_all.sort(key=lambda x: x[0])
        return cand_all[0]

    best1 = run_one_frame(d1, d2)
    best2 = run_one_frame(d2, -d1)
    best = None
    for b in (best1, best2):
        if b is None:
            continue
        if (best is None) or (b[0] < best[0]):
            best = b

    if best is None:
        idx = candidate_from_min_area_rect(c)
    else:
        idx = best[1]

    pts = c[np.asarray(idx, dtype=np.int32)]
    idx_raw = map_points_to_contour_indices(raw, pts)
    idx_raw = sorted([int(i) % n_raw for i in idx_raw])
    pts_raw = raw[np.asarray(idx_raw, dtype=np.int32)]
    return idx_raw, pts_raw, c


def draw_edge_image(shape_hw, contour):
    edge = np.zeros(shape_hw, dtype=np.uint8)
    c_int = contour.astype(np.int32).reshape(-1, 1, 2)
    cv.drawContours(edge, [c_int], contourIdx=-1, color=255, thickness=1)
    return edge


def export_piece_points_json(contour, corner_idx_init, corner_idx_refined, out_json_path):
    payload = {
        "num_contour_points": int(len(contour)),
        "contour_points_xy": [[float(x), float(y)] for x, y in contour],
        "corner_indices_initial": [int(i) for i in corner_idx_init],
        "corner_points_xy_initial": [[float(contour[i, 0]), float(contour[i, 1])] for i in corner_idx_init],
        "corner_indices_refined": [int(i) for i in corner_idx_refined],
        "corner_points_xy_refined": [[float(contour[i, 0]), float(contour[i, 1])] for i in corner_idx_refined],
    }
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def process_piece(corner_json_path=None, image_path=None):
    """
    Returns:
      img, gray, contour, edge_img,
      corner_idx_init, corner_pts_init,
      corner_idx_refined, corner_pts_refined,
      refine_debug
    """
    img = load_or_synthesize(image_path=image_path)
    gray = to_gray(img)
    mask = otsu_mask(gray)
    contour = largest_contour(mask)
    if contour is None:
        raise RuntimeError("No contour found. Check image/background/thresholding.")

    # Initial detector (the original method):
    # detect structural corners from contour using local peak + line-fit geometry.
    corner_idx_init, _, _ = detect_four_corners_from_contour(contour)
    corner_idx_init = align_corner_order_to_reference(contour, corner_idx_init, corner_idx_init)
    init_source = "local_peak"
    corner_pts_init = contour[np.asarray(corner_idx_init, dtype=np.int32)]

    # New self-check v2.
    corner_idx_refined, corner_pts_refined, refine_debug = self_check_and_refine_corners(contour, corner_idx_init)
    corner_idx_refined = align_corner_order_to_reference(contour, corner_idx_init, corner_idx_refined)
    corner_pts_refined = contour[np.asarray(corner_idx_refined, dtype=np.int32)]
    if "selection" in refine_debug and isinstance(refine_debug["selection"], dict):
        refine_debug["selection"]["init_source"] = init_source
    edge_img = draw_edge_image(gray.shape, contour)

    if corner_json_path is not None:
        export_piece_points_json(contour, corner_idx_init, corner_idx_refined, corner_json_path)

    return (
        img,
        gray,
        contour,
        edge_img,
        corner_idx_init,
        corner_pts_init,
        corner_idx_refined,
        corner_pts_refined,
        refine_debug,
    )


def draw_refined_panel(ax, edge_img, contour, corner_pts_init, corner_pts_refined, refine_debug):
    """Draw the third panel (self-check v2 + refined corners) on a provided axis."""
    ax.imshow(edge_img, cmap="gray")
    ax.plot(contour[:, 0], contour[:, 1], color="deepskyblue", lw=1.0, alpha=0.55)
    ax.scatter(
        corner_pts_init[:, 0],
        corner_pts_init[:, 1],
        s=80,
        facecolors="none",
        edgecolors="red",
        linewidths=1.5,
        zorder=4,
        label="initial",
    )
    ax.scatter(
        corner_pts_refined[:, 0],
        corner_pts_refined[:, 1],
        s=120,
        c="yellow",
        edgecolors="black",
        linewidths=1.4,
        zorder=5,
        label="refined",
    )

    moved = refine_debug.get("moved_distance_px", [0.0, 0.0, 0.0, 0.0])
    for k, ((x0, y0), (x1, y1)) in enumerate(zip(corner_pts_init, corner_pts_refined)):
        ax.plot([x0, x1], [y0, y1], color="magenta", lw=1.0, alpha=0.9, zorder=3)
        ax.text(float(x1) + 4.0, float(y1) - 4.0, f"{k}", color="red", fontsize=11, weight="bold")
        ax.text(float(x1) + 4.0, float(y1) + 10.0, f"{moved[k]:.1f}px", color="white", fontsize=8)

    inter_ref = refine_debug.get("line_intersections_refined", None)
    if isinstance(inter_ref, np.ndarray) and inter_ref.shape == (4, 2):
        ax.scatter(inter_ref[:, 0], inter_ref[:, 1], s=70, c="cyan", marker="x", linewidths=2.0, zorder=6, label="line intersections")

    ax.set_title("Self-check v2 + Refined Corners")
    ax.axis("off")
    ax.legend(loc="lower left", fontsize=8)


def save_refined_panel_image(edge_img, contour, corner_pts_init, corner_pts_refined, refine_debug, out_path):
    """Save only the refined-corner panel using OpenCV (stable for batch mode)."""
    canvas = cv.cvtColor(edge_img, cv.COLOR_GRAY2BGR)

    # contour in cyan-like tone
    c_int = np.round(contour).astype(np.int32).reshape(-1, 1, 2)
    cv.polylines(canvas, [c_int], isClosed=True, color=(255, 220, 0), thickness=2, lineType=cv.LINE_AA)

    moved = refine_debug.get("moved_distance_px", [0.0, 0.0, 0.0, 0.0])

    # initial and refined corners + move vectors
    for k, ((x0, y0), (x1, y1)) in enumerate(zip(corner_pts_init, corner_pts_refined)):
        p0 = (int(round(float(x0))), int(round(float(y0))))
        p1 = (int(round(float(x1))), int(round(float(y1))))

        cv.line(canvas, p0, p1, color=(255, 0, 255), thickness=1, lineType=cv.LINE_AA)
        cv.circle(canvas, p0, 9, color=(0, 0, 255), thickness=2, lineType=cv.LINE_AA)  # initial (red ring)
        cv.circle(canvas, p1, 9, color=(0, 255, 255), thickness=-1, lineType=cv.LINE_AA)  # refined (yellow fill)
        cv.circle(canvas, p1, 9, color=(0, 0, 0), thickness=2, lineType=cv.LINE_AA)  # refined black edge

        cv.putText(canvas, str(k), (p1[0] + 5, p1[1] - 6), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv.LINE_AA)
        cv.putText(canvas, f"{float(moved[k]):.1f}px", (p1[0] + 5, p1[1] + 16), cv.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv.LINE_AA)

    inter_ref = refine_debug.get("line_intersections_refined", None)
    if isinstance(inter_ref, np.ndarray) and inter_ref.shape == (4, 2):
        for (x, y) in inter_ref:
            px = int(round(float(x)))
            py = int(round(float(y)))
            cv.line(canvas, (px - 7, py - 7), (px + 7, py + 7), color=(255, 255, 0), thickness=2, lineType=cv.LINE_AA)
            cv.line(canvas, (px - 7, py + 7), (px + 7, py - 7), color=(255, 255, 0), thickness=2, lineType=cv.LINE_AA)

    # title + compact legend
    cv.putText(canvas, "Self-check v2 + Refined Corners", (14, 28), cv.FONT_HERSHEY_SIMPLEX, 0.8, (220, 220, 220), 2, cv.LINE_AA)
    y0 = max(canvas.shape[0] - 74, 20)
    cv.rectangle(canvas, (12, y0), (240, y0 + 62), (28, 28, 28), thickness=-1)
    cv.rectangle(canvas, (12, y0), (240, y0 + 62), (180, 180, 180), thickness=1)
    cv.circle(canvas, (26, y0 + 16), 7, (0, 0, 255), thickness=2, lineType=cv.LINE_AA)
    cv.putText(canvas, "initial", (46, y0 + 21), cv.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1, cv.LINE_AA)
    cv.circle(canvas, (26, y0 + 35), 7, (0, 255, 255), thickness=-1, lineType=cv.LINE_AA)
    cv.circle(canvas, (26, y0 + 35), 7, (0, 0, 0), thickness=2, lineType=cv.LINE_AA)
    cv.putText(canvas, "refined", (46, y0 + 40), cv.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1, cv.LINE_AA)
    cv.line(canvas, (18, y0 + 53), (34, y0 + 53), color=(255, 255, 0), thickness=2, lineType=cv.LINE_AA)
    cv.line(canvas, (26, y0 + 45), (26, y0 + 61), color=(255, 255, 0), thickness=2, lineType=cv.LINE_AA)
    cv.putText(canvas, "line intersections", (46, y0 + 58), cv.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1, cv.LINE_AA)

    ok = cv.imwrite(out_path, canvas)
    if not ok:
        raise IOError(f"Failed to save image: {out_path}")


def list_image_files(input_dir):
    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff")
    paths = []
    for ext in exts:
        paths.extend(glob(os.path.join(input_dir, ext)))
        paths.extend(glob(os.path.join(input_dir, ext.upper())))
    return sorted(set(paths))


def process_folder(input_dir, output_dir, save_json=False):
    """
    Batch process all puzzle piece images in input_dir.
    Output refined-corner panel images to output_dir.
    """
    os.makedirs(output_dir, exist_ok=True)
    image_paths = list_image_files(input_dir)
    if not image_paths:
        raise FileNotFoundError(f"No image files found in '{input_dir}'.")

    ok = 0
    fail = 0
    for idx, image_path in enumerate(image_paths, start=1):
        name = os.path.splitext(os.path.basename(image_path))[0]
        out_img_path = os.path.join(output_dir, f"{name}_corner.png")
        out_json_path = os.path.join(output_dir, f"{name}_contour_and_corners.json") if save_json else None
        try:
            (
                _img,
                _gray,
                contour,
                edge_img,
                corner_idx_init,
                corner_pts_init,
                corner_idx_refined,
                corner_pts_refined,
                refine_debug,
            ) = process_piece(corner_json_path=out_json_path, image_path=image_path)
            save_refined_panel_image(
                edge_img=edge_img,
                contour=contour,
                corner_pts_init=corner_pts_init,
                corner_pts_refined=corner_pts_refined,
                refine_debug=refine_debug,
                out_path=out_img_path,
            )
            ok += 1
            moved = [round(float(v), 1) for v in refine_debug.get("moved_distance_px", [])]
            sel = refine_debug.get("selection", {})
            sel_name = sel.get("selected_name", "n/a")
            sel_score = sel.get("selected_score", None)
            sel_score_eff = sel.get("selected_score_eff", None)
            if sel_score is None:
                print(
                    f"[{idx}/{len(image_paths)}] OK  {os.path.basename(image_path)} -> "
                    f"{os.path.basename(out_img_path)}  moved={moved}  method={sel_name}"
                )
            else:
                print(
                    f"[{idx}/{len(image_paths)}] OK  {os.path.basename(image_path)} -> "
                    f"{os.path.basename(out_img_path)}  moved={moved}  method={sel_name}  "
                    f"score={float(sel_score):.3f}  eff={float(sel_score_eff):.3f}"
                )
        except Exception as e:
            fail += 1
            print(f"[{idx}/{len(image_paths)}] FAIL {os.path.basename(image_path)}  reason={e}")

    print(f"Batch finished. success={ok}, fail={fail}, output_dir='{output_dir}'")


def visualize(img, edge_img, contour, corner_pts_init, corner_pts_refined, refine_debug):
    """1x3 visualization: initial corners, edge map, and self-check v2 refined corners."""
    fig, axes = plt.subplots(1, 3, figsize=(19, 6))

    axes[0].imshow(cv.cvtColor(img, cv.COLOR_BGR2RGB))
    axes[0].plot(contour[:, 0], contour[:, 1], color="deepskyblue", lw=1.0, alpha=0.85)
    axes[0].scatter(corner_pts_init[:, 0], corner_pts_init[:, 1], s=110, c="yellow", edgecolors="black", linewidths=1.4, zorder=5)
    for k, (x, y) in enumerate(corner_pts_init):
        axes[0].text(float(x) + 4.0, float(y) - 4.0, str(k), color="red", fontsize=11, weight="bold")
    axes[0].set_title("Original + Initial Corners")
    axes[0].axis("off")

    axes[1].imshow(edge_img, cmap="gray")
    axes[1].scatter(corner_pts_init[:, 0], corner_pts_init[:, 1], s=110, c="yellow", edgecolors="black", linewidths=1.4, zorder=5)
    for k, (x, y) in enumerate(corner_pts_init):
        axes[1].text(float(x) + 4.0, float(y) - 4.0, str(k), color="red", fontsize=11, weight="bold")
    axes[1].set_title("Edge Map + Initial Corners")
    axes[1].axis("off")

    draw_refined_panel(axes[2], edge_img, contour, corner_pts_init, corner_pts_refined, refine_debug)

    # Avoid tight_layout because some Windows numpy/matplotlib builds may crash in linalg.inv.
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.02, wspace=0.03)
    plt.show()


# Single-image input path (used when RUN_MODE == "single").
IMG_PATH = r"puzzle_pieces_output3\piece_003.jpg"


if __name__ == "__main__":
    RUN_MODE = "single"  # "single" or "folder"
    INPUT_FOLDER = r"puzzle_pieces_output3"
    OUTPUT_FOLDER = r"puzzle_corner"
    SAVE_JSON_IN_FOLDER_MODE = False

    if RUN_MODE == "folder":
        process_folder(
            input_dir=INPUT_FOLDER,
            output_dir=OUTPUT_FOLDER,
            save_json=SAVE_JSON_IN_FOLDER_MODE,
        )
    else:
        (
            img,
            gray,
            contour,
            edge_img,
            corner_idx_init,
            corner_pts_init,
            corner_idx_refined,
            corner_pts_refined,
            refine_debug,
        ) = process_piece(
            corner_json_path="piece_000_contour_and_corners.json",
            image_path=IMG_PATH,
        )
        print("Done. Contour points:", len(contour))
        print("Initial corner indices:", corner_idx_init)
        print("Refined corner indices:", corner_idx_refined)
        print("Initial corner points:", [[float(x), float(y)] for x, y in corner_pts_init])
        print("Refined corner points:", [[float(x), float(y)] for x, y in corner_pts_refined])
        print("Moved distance (px):", [round(float(v), 2) for v in refine_debug.get("moved_distance_px", [])])
        sel = refine_debug.get("selection", {})
        print("Selected method:", sel.get("selected_name"))
        print("Selected score/eff:", sel.get("selected_score"), sel.get("selected_score_eff"))
        for cand in sel.get("candidates", []):
            print(
                "  cand:",
                cand.get("name"),
                "score=", round(float(cand.get("score", 0.0)), 4),
                "eff=", round(float(cand.get("score_eff", cand.get("score", 0.0))), 4),
                "target=", round(float(cand.get("target_cost", 0.0)), 4),
                "move_mean=", round(float(cand.get("move_mean", 0.0)), 2),
            )
        print("Export JSON: piece_000_contour_and_corners.json")
        visualize(img, edge_img, contour, corner_pts_init, corner_pts_refined, refine_debug)
