"""
Puzzle piece preprocessing (independent corner method):
1) Extract all contour points.
2) Detect 4 structural corners for pieces with 2/3/4 tab-notches.
3) Draw edge map and visualize corners on the piece.
"""

import json
import os
from glob import glob
import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt


# Single-image input path.
IMG_PATH = r"puzzle_pieces_output3\piece_001.jpg"


def load_or_synthesize(image_path=None):
    """Load image from IMG_PATH, or create a simple synthetic puzzle-like shape."""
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


def self_check_and_refine_corners(curve, corner_idx_init):
    """
    Self-check and refine 4 corners:
    1) fit side lines from initial corners
    2) use adjacent-line intersections as expected corner targets
    3) re-search each corner locally around initial position
    4) resolve corner conflicts (duplicate / too-close)
    """
    c = ensure_ccw(np.asarray(curve, dtype=np.float64))
    n = len(c)
    idx_init = sorted([int(i) % n for i in corner_idx_init])
    if len(set(idx_init)) != 4:
        idx_init = fallback_corners_by_min_area_rect(c)
        idx_init = sorted([int(i) % n for i in idx_init])

    lines_init, intersections_init, _ = fit_side_lines_from_corners(c, idx_init)

    bbox_min = np.min(c, axis=0)
    bbox_max = np.max(c, axis=0)
    diag = float(np.linalg.norm(bbox_max - bbox_min)) + 1e-9

    w_ref = int(np.clip(0.035 * n, 10, 90))
    turn = wide_turning_angle(c, w=w_ref)
    turn_norm = turn / (float(np.max(turn)) + 1e-9)

    search_w = max(20, int(0.09 * n))
    min_gap = max(10, int(0.06 * n))

    candidate_lists = []
    for k in range(4):
        i0 = idx_init[k]
        p_tar = intersections_init[k]
        ids = (np.arange(i0 - search_w, i0 + search_w + 1) % n).astype(np.int32)
        uniq = np.unique(ids)
        cand = []
        for j in uniq:
            d_pred = float(np.linalg.norm(c[int(j)] - p_tar) / diag)
            d_init = float(cyclic_distance(int(j), i0, n) / max(1, search_w))
            t = float(turn_norm[int(j)])
            cost = 1.35 * d_pred + 0.20 * d_init - 0.65 * t
            cand.append((cost, int(j)))
        cand.sort(key=lambda x: x[0])
        candidate_lists.append(cand[:120] if len(cand) > 120 else cand)

    pos = [0, 0, 0, 0]
    idx_now = [candidate_lists[k][0][1] if candidate_lists[k] else idx_init[k] for k in range(4)]
    cost_now = [candidate_lists[k][0][0] if candidate_lists[k] else 1e9 for k in range(4)]

    for _ in range(240):
        pen = _state_penalty(idx_now, n, min_gap)
        if pen <= 0:
            break

        best_move = None
        best_score = float("inf")
        for k in range(4):
            if pos[k] + 1 >= len(candidate_lists[k]):
                continue
            new_pos = list(pos)
            new_pos[k] += 1
            idx_try = list(idx_now)
            cost_try = list(cost_now)
            cost_k, idx_k = candidate_lists[k][new_pos[k]]
            idx_try[k] = int(idx_k)
            cost_try[k] = float(cost_k)
            pen_try = _state_penalty(idx_try, n, min_gap)
            score = float(pen_try) * 1e6 + float(np.sum(cost_try))
            if score < best_score:
                best_score = score
                best_move = (k, new_pos[k], idx_try, cost_try)

        if best_move is None:
            break
        k_sel, p_sel, idx_sel, cost_sel = best_move
        pos[k_sel] = int(p_sel)
        idx_now = idx_sel
        cost_now = cost_sel

    if _state_penalty(idx_now, n, max(6, int(0.04 * n))) > 0:
        idx_candidate = idx_init[:]
    else:
        idx_candidate = [int(i) % n for i in idx_now]

    # Conservative acceptance gate: only keep moved corners when they improve target consistency.
    # Keep move cap tight to avoid jumping to tab/notch tips.
    move_cap = min(0.08 * diag, 80.0)
    idx_ref = []
    for k in range(4):
        i0 = int(idx_init[k])
        i1 = int(idx_candidate[k])
        p_tar = intersections_init[k]
        d0 = float(np.linalg.norm(c[i0] - p_tar))
        d1 = float(np.linalg.norm(c[i1] - p_tar))
        m01 = float(np.linalg.norm(c[i1] - c[i0]))
        t0 = float(turn_norm[i0])
        t1 = float(turn_norm[i1])
        improved = (d1 <= 0.92 * d0) or (t1 >= t0 + 0.03)
        accepted = improved and (m01 <= move_cap)
        idx_ref.append(i1 if accepted else i0)

    if _state_penalty(idx_ref, n, max(6, int(0.04 * n))) > 0 or len(set(idx_ref)) != 4:
        idx_ref = idx_init[:]

    # Global check: refined must beat initial under a unified structural score.
    score_init, _ = evaluate_corner_candidate(c, idx_init)
    score_ref, _ = evaluate_corner_candidate(c, idx_ref)
    if not np.isfinite(score_ref) or (score_ref > score_init * 0.985):
        idx_ref = idx_init[:]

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
            continue

        cl, dl, rl = fit_line_cv_or_pca(c[left_ids])
        cr, dr, rr = fit_line_cv_or_pca(c[right_ids])
        dot = float(np.clip(np.abs(np.dot(dl, dr)), 0.0, 1.0))
        ang = float(np.arccos(dot))
        local_ang_err.append(abs(ang - 0.5 * np.pi) / (0.5 * np.pi))
        local_rmse.append((rl + rr) / max(1.5, 0.010 * diag))

    local_rmse = float(np.mean(local_rmse))
    local_ang_err = float(np.mean(local_ang_err))
    corner_turn = turn_norm[np.asarray(idx, dtype=np.int32)]
    turn_pen = float(np.mean(np.clip(0.42 - corner_turn, 0.0, None)))

    score = (
        1.9 * gap_dev
        + 0.9 * gap_cv
        + 1.8 * local_ang_err
        + 1.4 * local_rmse
        + 1.1 * turn_pen
    )
    debug = {
        "gap_dev": gap_dev,
        "gap_cv": gap_cv,
        "local_angle_err": local_ang_err,
        "local_rmse_norm": local_rmse,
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

    corner_idx_init, corner_pts_init, _ = detect_four_corners_from_contour(contour)
    corner_idx_refined0, corner_pts_refined0, refine_debug = self_check_and_refine_corners(contour, corner_idx_init)

    # Multi-candidate selection: keep the geometrically best candidate.
    candidates = [
        {"idx": sorted([int(i) for i in corner_idx_init]), "name": "initial"},
        {"idx": sorted([int(i) for i in corner_idx_refined0]), "name": "self_check"},
        {"idx": sorted([int(i) for i in candidate_from_min_area_rect(contour)]), "name": "raw_min_area_rect"},
    ]
    candidates.extend(generate_core_mask_candidates(mask, contour))

    bbox_min = np.min(contour, axis=0)
    bbox_max = np.max(contour, axis=0)
    diag = float(np.linalg.norm(bbox_max - bbox_min)) + 1e-9
    score_init, dbg_init = evaluate_corner_candidate(contour, corner_idx_init)

    best = None
    scored_list = []
    for cand in candidates:
        idx_c = sorted([int(i) % len(contour) for i in cand["idx"]])
        if len(set(idx_c)) != 4:
            continue
        score_c, dbg_c = evaluate_corner_candidate(contour, idx_c)
        move_vec = np.linalg.norm(
            contour[np.asarray(idx_c, dtype=np.int32)] - contour[np.asarray(corner_idx_init, dtype=np.int32)],
            axis=1,
        )
        move_max = float(np.max(move_vec))
        move_mean = float(np.mean(move_vec))

        # Large-jump guard: only allow large movement when score improves significantly.
        if cand["name"] != "initial":
            if move_max > 0.30 * diag:
                continue
            if (move_max > 0.14 * diag) and (score_c > 0.80 * score_init):
                continue
            if (move_max > 0.10 * diag) and (score_c > 0.90 * score_init):
                continue

        score_eff = float(score_c + 0.12 * (move_mean / diag))
        item = {
            "name": cand["name"],
            "idx": idx_c,
            "score": float(score_c),
            "score_eff": float(score_eff),
            "move_max": move_max,
            "move_mean": move_mean,
            "metrics": dbg_c,
        }
        scored_list.append(item)
        if (best is None) or (score_eff < best["score_eff"]):
            best = item

    if best is None:
        corner_idx_refined = sorted([int(i) for i in corner_idx_refined0])
        corner_pts_refined = contour[np.asarray(corner_idx_refined, dtype=np.int32)]
        selected_name = "self_check_fallback"
        selected_score = None
        selected_score_eff = None
    else:
        corner_idx_refined = sorted([int(i) for i in best["idx"]])
        corner_pts_refined = contour[np.asarray(corner_idx_refined, dtype=np.int32)]
        selected_name = best["name"]
        selected_score = float(best["score"])
        selected_score_eff = float(best["score_eff"])

    refine_debug["selection"] = {
        "selected_name": selected_name,
        "selected_score": selected_score,
        "selected_score_eff": selected_score_eff,
        "initial_score": float(score_init),
        "initial_metrics": dbg_init,
        "candidates": scored_list,
    }
    refine_debug["idx_refined"] = [int(i) for i in corner_idx_refined]
    refine_debug["moved_distance_px"] = [
        float(np.linalg.norm(contour[corner_idx_refined[k]] - contour[corner_idx_init[k]]))
        for k in range(4)
    ]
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
    """Draw the third panel (self-check + refined corners) on a provided axis."""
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

    ax.set_title("Self-check + Refined Corners")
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
    cv.putText(canvas, "Self-check + Refined Corners", (14, 28), cv.FONT_HERSHEY_SIMPLEX, 0.8, (220, 220, 220), 2, cv.LINE_AA)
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
    """1x3 visualization: initial corners, edge map, and self-check refined corners."""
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


if __name__ == "__main__":
    RUN_MODE = "folder"  # "single" or "folder"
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
        print("Export JSON: piece_000_contour_and_corners.json")
        visualize(img, edge_img, contour, corner_pts_init, corner_pts_refined, refine_debug)
