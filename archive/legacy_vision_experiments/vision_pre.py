"""
vision_preprocessing.py
-----------------------
Functions extracted from vision_algorithm.ipynb (cell 1).

Pipeline overview:
  Stage 1: Contour extraction and smoothing
  1. to_gray
  2. otsu_mask
  3. largest_contour
  4. resample_contour
  5. estimate_tangent_normals
  6. tube_shortest_path_smoothing
  7. visualize_results

  Stage 2: Corner detection and edge segmentation
  8. ensure_ccw
  9. _discrete_curvature
  10. _fit_seg_line
  11. _intersect2d
  12. find_corners_by_line_approximation
  13. visualize_line_approximation
  14. visualize_edges

  Stage 3: Main pipeline entrypoints
  15. load_or_synthesize
  16. process_single_piece
"""

import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt
import json
import os
import time

# ---------------------------------------------------------------------------
# Image path (set to None to use a synthetic image)
# ---------------------------------------------------------------------------
# IMG_PATH = "5.jpg"
IMG_PATH = r"puzzle_pieces_output3\piece_003.jpg"


# ---------------------------------------------------------------------------
# 1. Grayscale conversion
# ---------------------------------------------------------------------------
def to_gray(img_bgr):
    """Convert a BGR image to grayscale; pass through if already 2-D."""
    if img_bgr.ndim == 3:
        return cv.cvtColor(img_bgr, cv.COLOR_BGR2GRAY)
    return img_bgr.copy()


# ---------------------------------------------------------------------------
# 2. Otsu thresholding and morphological cleanup
# ---------------------------------------------------------------------------
def otsu_mask(gray):
    """
    Return a binary mask (255 = foreground) using Otsu thresholding.
    The polarity is selected so that the foreground is darker on average,
    then small noise is reduced by morphological open/close.
    """
    gb = cv.GaussianBlur(gray, (5, 5), 0)
    _, th = cv.threshold(gb, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    m1 = th
    m2 = cv.bitwise_not(th)

    def mean_fg_intensity(mask):
        fg = gray[mask == 255]
        return float(fg.mean()) if fg.size > 0 else 255.0

    # Choose the polarity with darker foreground (piece on bright background).
    mask = m2 if mean_fg_intensity(m2) < mean_fg_intensity(m1) else m1

    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel, iterations=1)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel, iterations=1)
    return mask


# ---------------------------------------------------------------------------
# 3. Largest contour extraction
# ---------------------------------------------------------------------------
def largest_contour(mask):
    """
    Return the largest external contour as an (N, 2) float64 array,
    or None if no contour with area >= 50 pixels is found.
    """
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    if not contours:
        return None
    c = max(contours, key=cv.contourArea)
    if cv.contourArea(c) < 50:
        return None
    return c[:, 0, :].astype(np.float64)


# ---------------------------------------------------------------------------
# 4. Uniform arc-length resampling
# ---------------------------------------------------------------------------
def resample_contour(contour, n_samples=400, closed=True):
    """
    Resample contour to n_samples points with uniform arc-length spacing.
    If closed=True, treat the contour as a closed polygon.
    """
    pts = contour
    if closed:
        pts = np.vstack([pts, pts[0]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    L = s[-1]
    if L == 0:
        return contour.copy()
    si = np.linspace(0, L, n_samples, endpoint=not closed)
    x = np.interp(si, s, pts[:, 0])
    y = np.interp(si, s, pts[:, 1])
    return np.stack([x, y], axis=1)


# ---------------------------------------------------------------------------
# 5. Tangent and inward normal estimation
# ---------------------------------------------------------------------------
def estimate_tangent_normals(curve):
    """
    Estimate unit tangent t and inward normal n for each contour point.
    Uses central differences through numpy.gradient.
    Returns (t, n), each with shape (N, 2).
    """
    dp = np.gradient(curve, axis=0)
    t = dp / (np.linalg.norm(dp, axis=1, keepdims=True) + 1e-8)
    n = np.stack([-t[:, 1], t[:, 0]], axis=1)
    return t, n


# ---------------------------------------------------------------------------
# 6. Tube shortest-path smoothing
# ---------------------------------------------------------------------------
def tube_shortest_path_smoothing(curve, normals, epsilon=2.0, K=9):
    """
    Smooth curve by solving a shortest path inside a normal-direction tube.

    Parameters
    ----------
    curve   : (N, 2) array, resampled contour
    normals : (N, 2) array, inward unit normals
    epsilon : float, tube half-width in pixels
    K       : int, number of discrete normal offsets (typically odd)

    Returns
    -------
    smoothed : (N, 2) array
    """
    N = curve.shape[0]
    ks = np.linspace(-epsilon, epsilon, K)
    P = curve[:, None, :] + normals[:, None, :] * ks[None, :, None]

    INF = 1e18
    cost = np.full((N, K), INF, dtype=np.float64)
    prev = np.full((N, K), -1, dtype=np.int32)
    cost[0] = 0.0
    max_jump = max(1, K // 4)

    for i in range(1, N):
        Pi = P[i]
        Pim1 = P[i - 1]
        for k in range(K):
            k0 = max(0, k - max_jump)
            k1 = min(K, k + max_jump + 1)
            diffs = Pim1[k0:k1] - Pi[k]
            dists = np.sqrt(np.sum(diffs * diffs, axis=1))
            cand = cost[i - 1, k0:k1] + dists
            j = int(np.argmin(cand))
            cost[i, k] = cand[j]
            prev[i, k] = k0 + j

    kN = int(np.argmin(cost[-1]))
    ks_path = np.empty(N, dtype=np.int32)
    ks_path[-1] = kN
    for i in range(N - 1, 0, -1):
        ks_path[i - 1] = prev[i, ks_path[i]]

    smoothed = P[np.arange(N), ks_path]
    return smoothed


# ---------------------------------------------------------------------------
# 7. Visualization
# ---------------------------------------------------------------------------
def visualize_results(img, contour_raw, contour_smooth, title_prefix="Puzzle Piece"):
    """Overlay raw and smoothed contours on top of the input image."""
    plt.figure(figsize=(7, 7))
    if img.ndim == 2:
        plt.imshow(img, cmap="gray")
    else:
        plt.imshow(cv.cvtColor(img, cv.COLOR_BGR2RGB))
    plt.plot(contour_raw[:, 0], contour_raw[:, 1], lw=1.5, label="raw")
    plt.plot(contour_smooth[:, 0], contour_smooth[:, 1], lw=2.0, label="smoothed")
    plt.gca().invert_yaxis()
    plt.title(f"{title_prefix}: raw vs smoothed contours")
    plt.axis("equal")
    plt.legend()
    plt.show()


# ---------------------------------------------------------------------------
# 8. ensure_ccw: enforce counter-clockwise orientation
# ---------------------------------------------------------------------------
def ensure_ccw(curve):
    """Return curve in counter-clockwise order (flip if clockwise)."""
    x, y = curve[:, 0], curve[:, 1]
    area2 = np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    return curve if area2 > 0 else curve[::-1].copy()


# ---------------------------------------------------------------------------
# 9. _discrete_curvature: signed curvature from central differences
# ---------------------------------------------------------------------------
def _discrete_curvature(curve):
    """
    Compute signed curvature for each point on a closed curve using
    first and second central differences:

        kappa = (x' * y'' - y' * x'') / (x'^2 + y'^2)^(3/2)

    Periodic boundary handling is implemented with np.roll.
    """
    x, y = curve[:, 0], curve[:, 1]
    dx = (np.roll(x, -1) - np.roll(x, 1)) * 0.5
    dy = (np.roll(y, -1) - np.roll(y, 1)) * 0.5
    ddx = np.roll(x, -1) - 2 * x + np.roll(x, 1)
    ddy = np.roll(y, -1) - 2 * y + np.roll(y, 1)
    return (dx * ddy - dy * ddx) / ((dx**2 + dy**2) ** 1.5 + 1e-10)


# ---------------------------------------------------------------------------
# Private helpers used in corner-by-line-approximation
# ---------------------------------------------------------------------------
def _fit_seg_line(pts):
    """Fit one segment with OpenCV fitLine. Return (centroid, unit_dir)."""
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) == 0:
        return np.array([0.0, 0.0], dtype=np.float64), np.array([1.0, 0.0], dtype=np.float64)
    if len(pts) == 1:
        return pts[0].copy(), np.array([1.0, 0.0], dtype=np.float64)

    try:
        line = cv.fitLine(pts.astype(np.float32), cv.DIST_L2, 0, 0.01, 0.01)
        vx, vy, x0, y0 = [float(v) for v in line.reshape(-1)]
        c = np.array([x0, y0], dtype=np.float64)
        d = np.array([vx, vy], dtype=np.float64)
    except Exception:
        c = pts.mean(axis=0)
        d = pts[-1] - pts[0]

    nd = np.linalg.norm(d)
    if nd < 1e-12:
        d = np.array([1.0, 0.0], dtype=np.float64)
        nd = 1.0
    return c, d / nd


def _fit_seg_line_ransac(
    pts,
    distance_threshold=3.0,
    max_iterations=200,
    min_inlier_ratio=0.55,
    seed=0,
):
    """
    Robust line fitting with two-pass RANSAC:
      1) sample 2 points -> candidate line
      2) count inliers by perpendicular distance
      3) keep best support
      4) refine with PCA on inliers
      5) if weak/failed, relax threshold and retry once
    Returns (centroid, unit_dir).
    """
    pts = np.asarray(pts, dtype=np.float64)
    n = len(pts)
    if n < 2:
        return _fit_seg_line(pts)

    if n == 2:
        c = pts.mean(axis=0)
        d = pts[1] - pts[0]
        return c, d / (np.linalg.norm(d) + 1e-9)

    def _ransac_once(thresh, n_iter, seed_offset):
        rng = np.random.default_rng(seed + int(seed_offset))
        best_inliers_local = None
        best_count_local = -1
        best_err_local = np.inf

        for _ in range(int(n_iter)):
            i0, i1 = rng.choice(n, size=2, replace=False)
            p0, p1 = pts[i0], pts[i1]
            d = p1 - p0
            nd = np.linalg.norm(d)
            if nd < 1e-9:
                continue
            d = d / nd

            # 2D perpendicular distance via cross product magnitude.
            v = pts - p0[None, :]
            dist = np.abs(v[:, 0] * d[1] - v[:, 1] * d[0])
            inliers = dist <= float(thresh)
            count = int(np.sum(inliers))
            if count == 0:
                continue
            err = float(np.mean(dist[inliers]))

            if (count > best_count_local) or (count == best_count_local and err < best_err_local):
                best_count_local = count
                best_err_local = err
                best_inliers_local = inliers
        return best_inliers_local, best_count_local

    # Pass 1: strict thresholds.
    best_inliers, best_count = _ransac_once(
        thresh=distance_threshold,
        n_iter=max_iterations,
        seed_offset=0,
    )
    min_count = max(2, int(np.ceil(float(min_inlier_ratio) * n)))
    if (best_inliers is not None) and (best_count >= min_count):
        return _fit_seg_line(pts[best_inliers])

    # Pass 2: relaxed thresholds.
    relax_thresh = float(distance_threshold) * 1.8
    relax_ratio = max(0.25, float(min_inlier_ratio) * 0.6)
    best_inliers2, best_count2 = _ransac_once(
        thresh=relax_thresh,
        n_iter=max_iterations * 2,
        seed_offset=9973,
    )
    min_count2 = max(2, int(np.ceil(relax_ratio * n)))
    if (best_inliers2 is not None) and (best_count2 >= min_count2):
        return _fit_seg_line(pts[best_inliers2])

    # Final fallback (no full-point PCA): use farthest-point direction.
    d2 = np.sum((pts[:, None, :] - pts[None, :, :]) ** 2, axis=2)
    i, j = np.unravel_index(int(np.argmax(d2)), d2.shape)
    v = pts[j] - pts[i]
    nv = np.linalg.norm(v)
    if nv < 1e-9:
        v = pts[-1] - pts[0]
        nv = np.linalg.norm(v)
    if nv < 1e-9:
        v = np.array([1.0, 0.0], dtype=np.float64)
        nv = 1.0
    return pts.mean(axis=0), v / nv


def _intersect2d(p1, d1, p2, d2):
    """Intersection of lines p1+t*d1 and p2+s*d2 in 2D (determinant form)."""
    p1 = np.asarray(p1, dtype=np.float64)
    d1 = np.asarray(d1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)
    d2 = np.asarray(d2, dtype=np.float64)

    # Solve t from cross((p2-p1), d2) / cross(d1, d2)
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(float(den)) < 1e-12:
        # Nearly parallel: fallback midpoint between closest anchor points.
        return 0.5 * (p1 + p2)
    dp = p2 - p1
    num = dp[0] * d2[1] - dp[1] * d2[0]
    t = float(num / den)
    return p1 + t * d1


def _point_line_distance_sq(points, p0, d):
    """Squared perpendicular distance from points to line (p0, d)."""
    points = np.asarray(points, dtype=np.float64)
    p0 = np.asarray(p0, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    d = d / (np.linalg.norm(d) + 1e-12)
    v = points - p0[None, :]
    cross = v[:, 0] * d[1] - v[:, 1] * d[0]
    return cross * cross


def _select_low_curvature_ids_for_line_fit(
    C,
    seg_ids,
    kappa_abs,
    trim_ratio=0.12,
    trim_cap=12,
    keep_quantile=0.60,
    min_keep=8,
):
    """
    Select low-curvature points in one edge segment for robust line fitting.
    - Trims both ends to reduce corner influence.
    - Keeps only points below a curvature quantile.
    """
    seg_ids = np.asarray(seg_ids, dtype=np.int32)
    n = len(seg_ids)
    if n <= 2:
        return seg_ids

    trim_n = int(round(float(trim_ratio) * n))
    trim_n = max(0, min(trim_n, int(trim_cap), max(0, (n - 2) // 2)))
    core = seg_ids[trim_n : n - trim_n] if (n - 2 * trim_n) >= 2 else seg_ids
    if len(core) <= min_keep:
        return core

    kc = kappa_abs[core]
    thr = float(np.quantile(kc, keep_quantile))
    keep = core[kc <= thr]
    if len(keep) < min_keep:
        order = np.argsort(kc)
        m = min(len(core), max(min_keep, len(core) // 3))
        keep = core[order[:m]]
    return keep


def _reorder_lines_by_contour_affinity(
    C,
    lines,
    smooth_win=9,
    min_run_ratio=0.04,
):
    """
    Rebuild CCW adjacency of fitted lines from contour point-to-line assignments.
    Returns:
      lines_ccw, map_old_to_new, labels_new
    """
    C = np.asarray(C, dtype=np.float64)
    K = len(lines)
    N = len(C)
    if K <= 1 or N == 0:
        return lines, {i: i for i in range(K)}, np.zeros(N, dtype=np.int32)

    # 1) Hard assignment: each contour point -> nearest line.
    d2 = np.stack(
        [
            _point_line_distance_sq(C, p, d)
            for (p, d) in lines
        ],
        axis=1,
    )  # (N, K)
    labels = np.argmin(d2, axis=1).astype(np.int32)

    # 2) Circular mode-filter smoothing to suppress tiny oscillations.
    w = int(max(1, smooth_win))
    if w % 2 == 0:
        w += 1
    half = w // 2
    if half > 0:
        lbl_sm = labels.copy()
        for i in range(N):
            ids = _wrap_window_indices(i, half, N)
            hist = np.bincount(labels[ids], minlength=K)
            lbl_sm[i] = int(np.argmax(hist))
        labels = lbl_sm

    # 3) Merge short runs into neighboring runs.
    min_run = max(3, int(round(float(min_run_ratio) * N)))
    guard = 0
    while guard < 2 * N:
        guard += 1
        change = False
        runs = []
        s = 0
        while s < N:
            e = s + 1
            while e < N and labels[e] == labels[s]:
                e += 1
            runs.append((s, e, int(labels[s])))
            s = e
        if len(runs) >= 2 and runs[0][2] == runs[-1][2]:
            s0, e0, l0 = runs[0]
            sl, el, ll = runs[-1]
            runs = [(sl, e0 + N, l0)] + runs[1:-1]
        for r, (s, e, l) in enumerate(runs):
            run_len = e - s
            if run_len >= min_run:
                continue
            left = runs[(r - 1) % len(runs)][2]
            right = runs[(r + 1) % len(runs)][2]
            if left == right:
                repl = left
            else:
                left_len = runs[(r - 1) % len(runs)][1] - runs[(r - 1) % len(runs)][0]
                right_len = runs[(r + 1) % len(runs)][1] - runs[(r + 1) % len(runs)][0]
                repl = left if left_len >= right_len else right
            ids = np.arange(s, e, dtype=np.int32) % N
            labels[ids] = int(repl)
            change = True
            break
        if not change:
            break

    # 4) Order line IDs by first CCW appearance on contour.
    old_ids = []
    for v in labels.tolist():
        iv = int(v)
        if iv not in old_ids:
            old_ids.append(iv)
    for i in range(K):
        if i not in old_ids:
            old_ids.append(i)
    old_ids = old_ids[:K]

    lines_ccw = [lines[i] for i in old_ids]
    map_old_to_new = {old: new for new, old in enumerate(old_ids)}
    labels_new = np.array([map_old_to_new[int(v)] for v in labels], dtype=np.int32)
    return lines_ccw, map_old_to_new, labels_new


def _turning_angle_wide(curve, w=15):
    """
    Compute a wide-window turning-angle signal on a closed contour.

    Angle at index i is the angle between:
      - vector p[i] - p[i-w]
      - vector p[i+w] - p[i]
    """
    N = len(curve)
    if N < 3:
        return np.zeros(N, dtype=np.float64)

    idx = np.arange(N)
    p = curve[idx]
    p_prev = curve[(idx - w) % N]
    p_next = curve[(idx + w) % N]

    v1 = p - p_prev
    v2 = p_next - p
    n1 = np.linalg.norm(v1, axis=1)
    n2 = np.linalg.norm(v2, axis=1)

    # Robust angle computation in [0, pi].
    cross = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
    dot = np.sum(v1 * v2, axis=1)
    ang = np.arctan2(np.abs(cross), dot + 1e-12)

    valid = (n1 > 1e-9) & (n2 > 1e-9)
    out = np.zeros(N, dtype=np.float64)
    out[valid] = ang[valid]
    return out


def _wrap_window_indices(center, half_width, N):
    """Return circular indices [center-half_width, ..., center+half_width]."""
    offs = np.arange(-half_width, half_width + 1)
    return (center + offs) % N


def _wrap_to_pi(a):
    """Wrap an angle (or array of angles) to [-pi, pi)."""
    return (a + np.pi) % (2 * np.pi) - np.pi


# ---------------------------------------------------------------------------
# 10. Corner detection by line approximation
# ---------------------------------------------------------------------------
def find_corners_by_line_approximation(curve, n_corners=4):
    """
    Detect corner breakpoints from large-window turning angle, refine each
    corner via dual local PCA-line intersection, then split contour into edges.

    Returns
    -------
    corner_idx     : list[int], corner indices on the CCW contour
    approx_corners : (4, 2) float64, intersections of adjacent fitted lines
    lines          : list[(centroid, unit_direction)]
    edges          : list[(Mi, 2)] contour segments
    labels         : (N,) int, segment label for each contour point
    """
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks

    C = ensure_ccw(curve)
    N = len(C)
    if N < max(8, 2 * n_corners):
        raise ValueError("Contour is too short for robust corner detection.")

    # Step 1: large-window turning-angle signal (coarse structural corners).
    w_turn = 15
    turn = _turning_angle_wide(C, w=w_turn)
    turn_sm = gaussian_filter1d(turn, sigma=2.0, mode="wrap")

    # Step 2: local maxima with broad separation to avoid clustered peaks.
    peaks, _ = find_peaks(turn_sm, distance=max(1, N // 8))

    # Keep peaks above a relative threshold.
    if len(peaks) > 0:
        peaks = peaks[turn_sm[peaks] >= turn_sm[peaks].max() * 0.35]

    # Step 3: pick coarse corner candidates (exactly n_corners).
    if len(peaks) == 0:
        corner_idx = [i * (N // n_corners) for i in range(n_corners)]
    else:
        sorted_peaks = peaks[np.argsort(turn_sm[peaks])[::-1]].tolist()
        bbox_diag = float(np.linalg.norm(C.max(axis=0) - C.min(axis=0)))
        d_min = bbox_diag * 0.15

        selected = []
        for p in sorted_peaks:
            if all(np.linalg.norm(C[p] - C[q]) > d_min for q in selected):
                selected.append(p)
            if len(selected) == n_corners:
                break

        # Fallback: relax spacing constraint if not enough points were selected.
        if len(selected) < n_corners:
            for p in sorted_peaks:
                if p not in selected:
                    selected.append(p)
                if len(selected) == n_corners:
                    break
        corner_idx = sorted(selected)

    # Guarantee exactly n_corners coarse indices.
    corner_idx = sorted({int(i) % N for i in corner_idx})
    if len(corner_idx) < n_corners:
        min_gap = max(1, N // (2 * n_corners))
        while len(corner_idx) < n_corners:
            best_i = None
            best_score = -1
            for i in range(N):
                if i in corner_idx:
                    continue
                if not corner_idx:
                    score = N
                else:
                    dmin = min(min((i - j) % N, (j - i) % N) for j in corner_idx)
                    score = dmin
                if score > best_score:
                    best_i = i
                    best_score = score
            if best_i is None:
                break
            if best_score < min_gap and corner_idx:
                # Last-resort fallback: evenly spaced synthetic corners.
                corner_idx = [i * (N // n_corners) for i in range(n_corners)]
                break
            corner_idx.append(best_i)
            corner_idx.sort()
    elif len(corner_idx) > n_corners:
        order = np.argsort(turn_sm[corner_idx])[::-1][:n_corners]
        corner_idx = sorted([corner_idx[i] for i in order])

    # Step 4: refine each corner by local dual-line intersection, then
    # project the intersection back to a local contour neighborhood.
    line_w = 15
    proj_w = 40
    coarse_strength = {int(i): float(turn_sm[int(i)]) for i in corner_idx}
    refined_idx = []
    refined_geom = []
    local_fits = []
    for i in corner_idx:
        left_ids = (i - np.arange(line_w, 0, -1)) % N
        right_ids = (i + np.arange(1, line_w + 1)) % N

        # If contour is unusually short, keep windows minimally overlapping.
        if len(np.intersect1d(left_ids, right_ids)) > 1:
            half = max(3, min(line_w, N // 8))
            left_ids = (i - np.arange(half, 0, -1)) % N
            right_ids = (i + np.arange(1, half + 1)) % N

        pL, dL = _fit_seg_line(C[left_ids])
        pR, dR = _fit_seg_line(C[right_ids])
        x_int = _intersect2d(pL, dL, pR, dR)
        refined_geom.append(x_int)

        local_ids = _wrap_window_indices(i, proj_w, N)
        local_pts = C[local_ids]
        j = int(np.argmin(np.sum((local_pts - x_int) ** 2, axis=1)))
        refined_idx.append(int(local_ids[j]))

        local_fits.append(
            {
                "coarse_idx": int(i),
                "left": (pL, dL),
                "right": (pR, dR),
                "x_int": x_int,
                "proj_idx": int(local_ids[j]),
            }
        )

    # Deduplicate refined indices while preserving stronger structural corners.
    ranked = sorted(
        zip(corner_idx, refined_idx),
        key=lambda t: coarse_strength[int(t[0])],
        reverse=True,
    )
    unique_refined = []
    for coarse_i, ridx in ranked:
        if ridx not in unique_refined:
            unique_refined.append(ridx)
    if len(unique_refined) < n_corners:
        for coarse_i, _ in ranked:
            ci = int(coarse_i)
            if ci not in unique_refined:
                unique_refined.append(ci)
            if len(unique_refined) == n_corners:
                break
    if len(unique_refined) < n_corners:
        min_gap = max(1, N // (2 * n_corners))
        while len(unique_refined) < n_corners:
            best_i = None
            best_score = -1
            for i in range(N):
                if i in unique_refined:
                    continue
                dmin = min(min((i - j) % N, (j - i) % N) for j in unique_refined)
                if dmin > best_score:
                    best_i = i
                    best_score = dmin
            if best_i is None or best_score < min_gap:
                break
            unique_refined.append(best_i)
    corner_idx = sorted(unique_refined[:n_corners])

    # Keep a geometric corner set aligned with the final corner order.
    refined_map = {int(idx): geom for idx, geom in zip(refined_idx, refined_geom)}
    approx_corners_refined = np.array(
        [refined_map.get(int(i), C[int(i)]) for i in corner_idx],
        dtype=np.float64,
    )

    # Step 5: split contour into n_corners segments.
    edges = []
    labels = np.zeros(N, dtype=np.int32)
    idxs = corner_idx
    for seg_id, (a, b) in enumerate(zip(idxs, idxs[1:] + [idxs[0] + N])):
        a0, b0 = a, b % N
        if a0 < b0:
            seg = C[a0 : b0 + 1]
            labels[a0 : b0 + 1] = seg_id
        else:
            seg = np.vstack([C[a0:], C[: b0 + 1]])
            labels[a0:] = seg_id
            labels[: b0 + 1] = seg_id
        edges.append(seg)

    # Step 6: fit one PCA line per segment.
    lines = [_fit_seg_line(seg) for seg in edges]

    # Return refined geometric corners (from local dual-line intersections).
    return corner_idx, approx_corners_refined, lines, edges, labels, local_fits


def find_corners_by_dominant_edges(
    curve,
    n_corners=4,
    angle_thresh=np.deg2rad(20.0),
    min_len_ratio=0.06,
    smooth_sigma=5.019372484069526,
    proj_w=99,
    ransac_distance_threshold=3.519991437602303,
    ransac_max_iterations=200,
    ransac_min_inlier_ratio=0.5316696759072406,
    local_refine_w=37,
    local_refine_proj_w=62,
    merge_residual_weight=0.5,
    corner_straightness_weight=6.0,
    corner_curvature_quantile=0.90,
    corner_min_curvature_ratio=0.20,
    prefer_convex_corners=True,
    convex_signed_ratio=0.02,
    coarse_turn_w=20,
    coarse_turn_weight=0.60,
    coarse_linearity_tau=1.5,
    axis_corner_weight=2.5,
    axis_corner_half_w=8,
    enable_tab_notch_flatten=True,
    tab_notch_arc_ref=400.0,
    tab_notch_points_ref=40,
    tab_notch_strength=0.9815209073569491,
    tab_notch_dev_quantile=0.5304659723843802,
    tab_notch_endpoint_guard_ratio=0.1519412301476289,
    tab_notch_expand_ratio=0.3141970455249583,
    tab_notch_max_runs_per_seg=1,
    enable_piece_type_routing=True,
    straight_rms_norm_thr=0.016,
    straight_len_ratio_thr=0.13,
    straight_endpoint_window=18,
    straight_anchor_search_shrink=0.45,
    corner_run_max=2,
    border_run_target=3,
    interior_run_min=4,
    run_center_min_frac=0.18,
    run_endpoint_penalty_pow=1.6,
    run_peakiness_weight=0.8,
    run_center_weight=1.0,
    border_forbid_straight_runs=True,
    candidate_xy_sim_diag_ratio=0.0467,
    candidate_similar_run_len=6,
    candidate_future_start_min=1,
    return_debug=False,
):
    """
    Method C: detect structural corners by dominant direction-stable segments.

    Returns
    -------
    corner_idx    : list[int], 4 contour indices (CCW)
    approx_corners: (4, 2) line-intersection corners
    lines         : list[(centroid, unit_direction)] for 4 dominant edges
    edges         : list[(Mi, 2)] edge point arrays
    labels        : (N,) int edge id for each contour point
    """
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks

    C = ensure_ccw(curve)
    N = len(C)
    if N < max(16, 2 * n_corners):
        raise ValueError("Contour is too short for dominant-edge detection.")
    kappa_signed = _discrete_curvature(C)
    kappa_abs = np.abs(kappa_signed)
    curv_scale = float(np.quantile(kappa_abs, corner_curvature_quantile))
    curv_scale = max(curv_scale, 1e-9)
    curv_floor = float(corner_min_curvature_ratio) * curv_scale
    convex_floor = float(convex_signed_ratio) * curv_scale

    # Auto-estimate which signed-curvature direction corresponds to "outer convex".
    # We use high-curvature points and choose the sign with larger mean radius
    # from the contour centroid (more likely outer boundary turns).
    centroid = C.mean(axis=0)
    rr = np.linalg.norm(C - centroid[None, :], axis=1)
    hi_mask = kappa_abs >= float(np.quantile(kappa_abs, 0.80))
    pos = hi_mask & (kappa_signed > 0.0)
    neg = hi_mask & (kappa_signed < 0.0)
    if np.any(pos) and np.any(neg):
        r_pos = float(np.mean(rr[pos]))
        r_neg = float(np.mean(rr[neg]))
        convex_sign = 1.0 if r_pos >= r_neg else -1.0
    elif np.any(pos):
        convex_sign = 1.0
    elif np.any(neg):
        convex_sign = -1.0
    else:
        convex_sign = 1.0

    def _straightness_penalty(ids):
        """
        Penalize very straight locations (low curvature) to avoid corners drifting
        to long straight mid-edge regions.
        """
        kc = kappa_abs[np.asarray(ids, dtype=np.int32)]
        return 1.0 - np.clip(kc / curv_scale, 0.0, 1.0)

    def _pick_corner_idx(ids, score):
        """
        Select corner candidate index within ids:
        1) prefer outer-convex + sufficient curvature
        2) fallback to sufficient-curvature
        3) fallback to highest-curvature point
        """
        ids = np.asarray(ids, dtype=np.int32)
        score = np.asarray(score, dtype=np.float64)
        kc = kappa_abs[ids]
        valid_curv = kc >= curv_floor

        if prefer_convex_corners:
            ks = kappa_signed[ids]
            convex_mask = (ks * convex_sign) >= convex_floor
            valid = valid_curv & convex_mask
            if np.any(valid):
                idx_valid = np.flatnonzero(valid)
                return int(idx_valid[np.argmin(score[idx_valid])])

        if np.any(valid_curv):
            idx_valid = np.flatnonzero(valid_curv)
            return int(idx_valid[np.argmin(score[idx_valid])])

        return int(np.argmax(kc))

    def _axis_corner_penalty(ids):
        """
        Axis-based corner cue:
        near a true axis-like corner, one side is more vertical-ish (small dx)
        and the other side is more horizontal-ish (small dy), or vice versa.
        Lower penalty is better.
        """
        ids = np.asarray(ids, dtype=np.int32) % N
        h = max(2, int(axis_corner_half_w))
        il = (ids - h) % N
        ir = (ids + h) % N

        vL = C[ids] - C[il]
        vR = C[ir] - C[ids]
        nL = np.linalg.norm(vL, axis=1) + 1e-12
        nR = np.linalg.norm(vR, axis=1) + 1e-12

        dxL = np.abs(vL[:, 0]) / nL
        dyL = np.abs(vL[:, 1]) / nL
        dxR = np.abs(vR[:, 0]) / nR
        dyR = np.abs(vR[:, 1]) / nR

        p1 = dxL + dyR
        p2 = dyL + dxR
        return np.minimum(p1, p2)

    def _cyc_dist(a, b):
        a = int(a) % N
        b = int(b) % N
        return int(min((a - b) % N, (b - a) % N))

    stage0_start_idx_all = []
    gate1_start_idx_all = []
    gate2_start_idx_all = []
    gate2_coarse_filtered_idx_all = []
    candidate_start_idx_all = []
    final_start_idx_all = []

    def _detect_tab_notch_runs_global(C_src, q_override=None, max_keep=4):
        """
        Detect flatten-runs from forward (future-point) contour scanning.
        Legacy single-line deviation method is retained below for reference.
        """
        nonlocal stage0_start_idx_all, gate1_start_idx_all, gate2_start_idx_all, gate2_coarse_filtered_idx_all, candidate_start_idx_all, final_start_idx_all
        stage0_start_idx_all = []
        gate1_start_idx_all = []
        gate2_start_idx_all = []
        gate2_coarse_filtered_idx_all = []
        candidate_start_idx_all = []
        final_start_idx_all = []
        C_src = np.asarray(C_src, dtype=np.float64)
        Nloc = len(C_src)
        if Nloc < 24:
            return []
        stage0_start_idx_all = [int(i) for i in range(Nloc)]

        pts_ref = max(4, int(tab_notch_points_ref))
        bbox_diag = float(np.linalg.norm(C_src.max(axis=0) - C_src.min(axis=0))) + 1e-9
        k_search = int(np.clip(round(1.50 * pts_ref), 50, 70))
        k_search_min = int(np.clip(int(candidate_future_start_min), 1, max(1, k_search - 1)))
        k_span = min(20, max(8, Nloc - 1))
        k_refine = max(5, int(round(0.25 * pts_ref)))
        similar_run_len = int(np.clip(int(candidate_similar_run_len), 3, 8))
        xy_sim_thr = max(2.0, float(candidate_xy_sim_diag_ratio) * bbox_diag)
        gate1_line_dist_thr = max(2.0, 0.010 * bbox_diag)
        gate1_gain_thr = max(1.0, 0.0010 * bbox_diag)
        normal_dev_thr = max(3.0, 0.010 * bbox_diag)
        tangent_span_min = max(10.0, 0.020 * bbox_diag)
        min_run = max(similar_run_len + 1, int(round(0.16 * pts_ref)))
        max_run = max(min_run + 4, int(round(3.00 * pts_ref)))
        guard_pts = max(2, int(round(0.12 * pts_ref)))

        def _collect_ids(a, b):
            ids = []
            ii = int(a) % Nloc
            bb = int(b) % Nloc
            while True:
                ids.append(ii)
                if ii == bb:
                    break
                ii = (ii + 1) % Nloc
                if len(ids) > Nloc:
                    break
            return np.asarray(ids, dtype=np.int32)

        def _xy_similar(p, q):
            return (abs(float(p[0] - q[0])) <= xy_sim_thr) and (abs(float(p[1] - q[1])) <= xy_sim_thr)

        def _find_first_future_similar_block(i0):
            # Gate 1 (new):
            # In future offsets roughly [50, 70], slide a window with length
            # similar_run_len, fit one line per window, and pick the window whose
            # fitted line is closest to current point i0.
            # Accept only when this minimum distance is below threshold.
            #
            # Legacy Gate 1 (for rollback):
            #   - find first future block of similar_run_len consecutive points
            #     where each point is x/y-close to current point.
            #   - return the first point of that block.
            #
            #   p0 = C_src[int(i0) % Nloc]
            #   max_start = max(1, k_search - similar_run_len + 1)
            #   min_start = max(1, int(k_search_min))
            #   d_start = max(min_start, int(min_run) - 1)
            #   for d in range(d_start, max_start + 1):
            #       ok = True
            #       for t in range(similar_run_len):
            #           j = (int(i0) + d + t) % Nloc
            #           if not _xy_similar(p0, C_src[j]):
            #               ok = False
            #               break
            #       if ok:
            #           return int((int(i0) + d) % Nloc)
            #   return None
            d_lo = max(50, int(k_search_min))
            d_hi = min(70 - similar_run_len + 1, Nloc - similar_run_len)
            if d_hi < d_lo:
                return None, np.inf

            p0 = C_src[int(i0) % Nloc]
            best_d = None
            best_dist = np.inf
            dist_vals = []
            for d in range(d_lo, d_hi + 1):
                ids = (int(i0) + d + np.arange(similar_run_len, dtype=np.int32)) % Nloc
                p, u = _fit_seg_line(C_src[ids])
                v = p0 - p
                dist = abs(v[0] * u[1] - v[1] * u[0])
                dist_vals.append(float(dist))
                if dist < best_dist:
                    best_dist = float(dist)
                    best_d = int(d)
            ref_dist = float(np.median(np.asarray(dist_vals, dtype=np.float64))) if len(dist_vals) > 0 else np.inf
            gain = float(ref_dist - float(best_dist))

            # New gate: the best window should be not only close in absolute
            # distance, but also significantly better than typical windows.
            # This suppresses straight-edge points where all windows look similarly good.
            #
            # Legacy pass rule (for rollback):
            # if (best_d is not None) and (best_dist <= float(gate1_line_dist_thr)):
            #     return int((int(i0) + best_d) % Nloc), float(best_dist), float(gain)
            if (
                (best_d is not None)
                and (best_dist <= float(gate1_line_dist_thr))
                and (gain >= float(gate1_gain_thr))
            ):
                return int((int(i0) + best_d) % Nloc), float(best_dist), float(gain)
            return None, float(best_dist), float(gain)

        def _max_future_normal_dev(i0):
            # Gate 2 (new): use normal-direction deviation in next ~50 points.
            # This suppresses points that only move far along a straight edge.
            #
            # Legacy Gate 2 (for rollback):
            #   p0 = C_src[int(i0) % Nloc]
            #   dmax = 0.0
            #   for d in range(1, k_span + 1):
            #       j = (int(i0) + d) % Nloc
            #       dcur = float(np.linalg.norm(C_src[j] - p0))
            #       if dcur > dmax:
            #           dmax = dcur
            #   return dmax
            i0 = int(i0) % Nloc
            p0 = C_src[i0]
            im = (i0 - 1) % Nloc
            ip = (i0 + 1) % Nloc
            t = C_src[ip] - C_src[im]
            tn = float(np.linalg.norm(t))
            if tn <= 1e-12:
                t = np.array([1.0, 0.0], dtype=np.float64)
            else:
                t = t / tn
            n = np.array([-t[1], t[0]], dtype=np.float64)

            dn_max = 0.0
            dt_max = 0.0
            for d in range(1, k_span + 1):
                j = (i0 + d) % Nloc
                v = C_src[j] - p0
                dn = abs(float(np.dot(v, n)))
                dt = abs(float(np.dot(v, t)))
                if dn > dn_max:
                    dn_max = dn
                if dt > dt_max:
                    dt_max = dt
            return dn_max, dt_max

        def _run_geom(i0, j0):
            ids = _collect_ids(i0, j0)
            if len(ids) < 3:
                return None
            p_head = C_src[int(i0) % Nloc]
            p_tail = C_src[int(j0) % Nloc]
            u = p_tail - p_head
            un = float(np.linalg.norm(u))
            if un <= 1e-9:
                return None
            u = u / un
            v = C_src[ids] - p_head[None, :]
            dist = np.abs(v[:, 0] * u[1] - v[:, 1] * u[0])
            peak_pos = int(np.argmax(dist))
            center_idx = int(ids[peak_pos]) % Nloc
            peak_dev = float(np.max(dist))
            mean_dev = float(np.mean(dist)) + 1e-12
            return {
                "ids_run": np.asarray(ids, dtype=np.int32),
                "center_idx": center_idx,
                "anchor_idx": int(i0) % Nloc,
                "peak_dev": peak_dev,
                "run_len": int(len(ids)),
                "peak_to_mean": float(peak_dev / mean_dev),
                "center_frac_global": float(center_idx / max(1, Nloc - 1)),
                "start_idx": int(i0) % Nloc,
                "end_idx": int(j0) % Nloc,
                "synthetic": False,
            }

        # Legacy method retained for comparison/debug fallback:
        # def _legacy_single_line_deviation_signal():
        #     # Previous implementation mixed left+right sparse points into one line
        #     # and built active runs from thresholded deviation.
        #     pass
        _ = q_override  # kept for API compatibility.

        # Candidate stage: points passing gate1 + gate2.
        candidate = {}
        for i in range(Nloc):
            j_first, gate1_best_dist, gate1_gain = _find_first_future_similar_block(i)
            if j_first is None:
                continue
            gate1_start_idx_all.append(int(i))
            dn_max, dt_max = _max_future_normal_dev(i)
            if dn_max < normal_dev_thr:
                continue
            if dt_max < tangent_span_min:
                continue
            gate2_start_idx_all.append(int(i))
            gate2_coarse_filtered_idx_all.append(int(i))
            item = _run_geom(i, j_first)
            if item is None:
                continue
            if item["run_len"] < min_run or item["run_len"] > max_run:
                continue
            item["gate1_best_dist"] = float(gate1_best_dist)
            item["gate1_gain"] = float(gate1_gain)
            item["gate2_dn_max"] = float(dn_max)
            item["gate2_dt_max"] = float(dt_max)
            candidate[int(i)] = item

        candidate_start_idx_all = sorted(int(i) for i in candidate.keys())
        if len(candidate) == 0:
            return []

        # Finalize starts: pick the best-scored candidate in each local future window.
        # Legacy selection (for rollback):
        #   i_star = int(local[-1])  # keep last valid candidate in window
        consumed = np.zeros(Nloc, dtype=bool)
        runs = []
        i = 0
        while i < Nloc:
            if consumed[i] or (i not in candidate):
                i += 1
                continue
            local = []
            hi = min(Nloc - 1, i + int(k_refine))
            for k in range(i, hi + 1):
                if (k in candidate) and (not consumed[k]):
                    item = candidate[k]
                    if item["run_len"] >= min_run:
                        local.append(k)
            if len(local) == 0:
                i += 1
                continue
            best_k = None
            best_score = -1e18
            for k in local:
                it = candidate[int(k)]
                s_line = -float(it.get("gate1_best_dist", 1e6)) / max(1e-6, float(gate1_line_dist_thr))
                s_norm = float(it.get("gate2_dn_max", 0.0)) / max(1e-6, float(normal_dev_thr))
                s_peak = float(it.get("peak_dev", 0.0)) / max(1e-6, float(normal_dev_thr))
                s_shape = float(it.get("peak_to_mean", 1.0))
                score = 1.20 * s_line + 1.00 * s_norm + 0.80 * s_peak + 0.40 * s_shape
                if score > best_score:
                    best_score = score
                    best_k = int(k)
            i_star = int(best_k) if best_k is not None else int(local[-1])
            item = candidate[i_star]
            runs.append(item)
            ids_run = np.asarray(item["ids_run"], dtype=np.int32)
            consumed[ids_run] = True
            e = int(item["end_idx"]) % Nloc
            for g in range(1, guard_pts + 1):
                consumed[(e + g) % Nloc] = True
            i = i_star + 1

        if len(runs) == 0:
            final_start_idx_all = []
            return []

        runs = sorted(
            runs,
            key=lambda item: float(item["peak_dev"]) * np.sqrt(float(item["run_len"])),
            reverse=True,
        )[: max(1, int(max_keep))]
        final_start_idx_all = sorted(int(item.get("start_idx", -1)) % Nloc for item in runs if int(item.get("start_idx", -1)) >= 0)
        for item in runs:
            item["sparse_K"] = -1
            item["sparse_gap"] = -1
        return runs

    def _apply_flatten_with_runs(C_src, runs_list):
        """
        Rebuild flattened contour from externally selected global runs.
        """
        Cf = np.asarray(C_src, dtype=np.float64).copy()
        alpha = float(np.clip(tab_notch_strength, 0.0, 1.0))
        if alpha <= 0.0:
            return Cf

        for item in runs_list:
            gids = np.asarray(item["ids_run"], dtype=np.int32)
            if len(gids) < 3:
                continue
            p_head = C_src[gids[0]]
            p_tail = C_src[gids[-1]]
            tt = np.linspace(0.0, 1.0, len(gids))
            bridge = p_head[None, :] + tt[:, None] * (p_tail - p_head)[None, :]
            Cf[gids] = (1.0 - alpha) * C_src[gids] + alpha * bridge
        return Cf

    def _coarse_corner_candidates(C_src):
        """
        Coarse corner proposal from contour coordinates only (no curvature peaks):
          - for each point i, build left/right window vectors:
              vL = C_src[i] - C_src[i-h], vR = C_src[i+h] - C_src[i]
          - corner-likeness is driven by vector turning angle, side support,
            and local line-likeness of the two side windows.
        The downstream 8-line refinement remains unchanged.
        """
        h = max(3, min(int(coarse_turn_w), max(3, N // 6)))
        idx = np.arange(N, dtype=np.int32)
        il = (idx - h) % N
        ir = (idx + h) % N
        vL = C_src[idx] - C_src[il]
        vR = C_src[ir] - C_src[idx]
        nL = np.linalg.norm(vL, axis=1) + 1e-12
        nR = np.linalg.norm(vR, axis=1) + 1e-12

        cross = np.abs(vL[:, 0] * vR[:, 1] - vL[:, 1] * vR[:, 0])
        dot = np.sum(vL * vR, axis=1)
        ang = np.arctan2(cross, dot + 1e-12)  # [0, pi], pure coordinate turning

        # Side support: suppress tiny local wiggles by requiring both sides to be long enough.
        side_support = np.minimum(nL, nR)
        s_scale = float(np.quantile(side_support, 0.85)) + 1e-12
        support_norm = np.clip(side_support / s_scale, 0.0, 1.0)

        # Line-likeness on both sides:
        # windows with large residuals are likely tab/notch roots rather than structural corners.
        e_sum = np.zeros(N, dtype=np.float64)
        for i in range(N):
            lid = np.arange(i - h, i, dtype=np.int32) % N
            rid = np.arange(i + 1, i + h + 1, dtype=np.int32) % N
            if len(lid) < 2 or len(rid) < 2:
                e_sum[i] = np.inf
                continue
            pL, dL = _fit_seg_line(C_src[lid])
            pR, dR = _fit_seg_line(C_src[rid])
            eL = float(np.mean(_point_line_distance_sq(C_src[lid], pL, dL)))
            eR = float(np.mean(_point_line_distance_sq(C_src[rid], pR, dR)))
            e_sum[i] = eL + eR

        # Robust normalization of linearity residual and convert to weight in (0, 1].
        finite_mask = np.isfinite(e_sum)
        if np.any(finite_mask):
            e_scale = float(np.quantile(e_sum[finite_mask], 0.70)) + 1e-12
        else:
            e_scale = 1.0
        tau = max(1e-6, float(coarse_linearity_tau))
        linearity_weight = np.exp(-(e_sum / e_scale) / tau)
        linearity_weight[~np.isfinite(linearity_weight)] = 0.0

        # Coarse score from coordinates only:
        # high turning + sufficient side support + both side windows close to lines.
        score = ang * support_norm * linearity_weight
        score = gaussian_filter1d(score, sigma=max(1.0, float(smooth_sigma) * 0.35), mode="wrap")

        dist = max(1, N // 8)
        peaks, _ = find_peaks(score, distance=dist)
        if len(peaks) > 0:
            keep = score[peaks] >= float(np.max(score[peaks])) * 0.35
            peaks = peaks[keep]

        cand = peaks.tolist() if len(peaks) > 0 else np.argsort(score)[::-1].tolist()
        selected = []
        min_gap = max(1, N // 10)
        for i in cand:
            ii = int(i) % N
            if all(_cyc_dist(ii, j) >= min_gap for j in selected):
                selected.append(ii)
            if len(selected) == n_corners:
                break
        if len(selected) < n_corners:
            for i in np.argsort(score)[::-1]:
                ii = int(i) % N
                if ii not in selected:
                    selected.append(ii)
                if len(selected) == n_corners:
                    break
        return sorted(selected[:n_corners])

    # 1) Local tangent and direction angle.
    dxy = np.roll(C, -1, axis=0) - np.roll(C, 1, axis=0)
    dn = np.linalg.norm(dxy, axis=1, keepdims=True) + 1e-12
    t = dxy / dn

    # Smooth tangent components rather than angles to avoid wrap artifacts.
    tx = gaussian_filter1d(t[:, 0], sigma=smooth_sigma, mode="wrap")
    ty = gaussian_filter1d(t[:, 1], sigma=smooth_sigma, mode="wrap")
    tn = np.sqrt(tx * tx + ty * ty) + 1e-12
    tx, ty = tx / tn, ty / tn
    theta = np.arctan2(ty, tx)

    # 2) Direction-change boundaries:
    #    smooth step-turning signal first, then detect salient peaks.
    dtheta_step = np.abs(_wrap_to_pi(theta - np.roll(theta, 1)))
    dtheta_sm = gaussian_filter1d(
        dtheta_step,
        sigma=max(1.0, float(smooth_sigma) * 0.6),
        mode="wrap",
    )
    peak_dist = max(1, N // 8)
    peaks, _ = find_peaks(dtheta_sm, distance=peak_dist)
    if len(peaks) > 0:
        rel_thr = float(np.max(dtheta_sm[peaks])) * 0.35
        abs_thr = float(angle_thresh) * 0.75
        keep = dtheta_sm[peaks] >= max(rel_thr, abs_thr)
        peaks = peaks[keep]
    starts = sorted({int(i) % N for i in peaks.tolist()}) if len(peaks) > 0 else []
    if len(starts) == 0:
        starts = np.flatnonzero(dtheta_step > angle_thresh).tolist()
        starts = sorted({int(i) % N for i in starts})
    if len(starts) == 0:
        starts = [i * (N // n_corners) for i in range(n_corners)]

    # 3) Build ordered cyclic segments.
    segs = []
    for a, b in zip(starts, starts[1:] + [starts[0] + N]):
        ids = np.arange(a, b, dtype=np.int32) % N
        if len(ids) > 0:
            segs.append(ids)

    def seg_dir(ids):
        return float(np.arctan2(np.mean(ty[ids]), np.mean(tx[ids])))

    def merge_pair(segs_local, i):
        j = (i + 1) % len(segs_local)
        if i < j:
            merged = np.concatenate([segs_local[i], segs_local[j]])
            return segs_local[:i] + [merged] + segs_local[j + 1 :]
        merged = np.concatenate([segs_local[i], segs_local[0]])
        return [merged] + segs_local[1:i]

    def _line_fit_residual(ids):
        fit_ids = _select_low_curvature_ids_for_line_fit(C, ids, kappa_abs, min_keep=6)
        if len(fit_ids) < 2:
            return np.inf
        pts = C[fit_ids]
        p, d = _fit_seg_line(pts)
        return float(np.mean(_point_line_distance_sq(pts, p, d)))

    def _merge_cost(segs_local, i):
        j = (i + 1) % len(segs_local)
        a = abs(_wrap_to_pi(seg_dir(segs_local[i]) - seg_dir(segs_local[j])))
        merged_ids = np.concatenate([segs_local[i], segs_local[j]])
        r = _line_fit_residual(merged_ids)
        if not np.isfinite(r):
            r = 1e6
        return float(a + float(merge_residual_weight) * np.sqrt(r + 1e-12))

    # Merge tiny segments.
    min_len = max(8, int(round(float(min_len_ratio) * N)))
    guard = 0
    while len(segs) > 1 and guard < 8 * N:
        guard += 1
        lens = np.array([len(s) for s in segs], dtype=np.int32)
        i = int(np.argmin(lens))
        if lens[i] >= min_len:
            break
        left = (i - 1) % len(segs)
        right = (i + 1) % len(segs)
        # Choose merge side by combined angle + merged-line residual cost.
        cl = _merge_cost(segs, left)   # merge (left, i)
        cr = _merge_cost(segs, i)      # merge (i, right)
        segs = merge_pair(segs, left if cl <= cr else i)

    # Merge neighboring segments by direction similarity until 4 remain.
    guard = 0
    while len(segs) > n_corners and guard < 8 * N:
        guard += 1
        costs = [_merge_cost(segs, i) for i in range(len(segs))]
        segs = merge_pair(segs, int(np.argmin(np.array(costs))))

    # If fewer than 4, split longest segments.
    guard = 0
    while len(segs) < n_corners and guard < 4 * n_corners:
        guard += 1
        i = int(np.argmax(np.array([len(s) for s in segs], dtype=np.int32)))
        ids = segs[i]
        if len(ids) < 4:
            break
        m = len(ids) // 2
        segs = segs[:i] + [ids[:m], ids[m:]] + segs[i + 1 :]

    # Hard fallback.
    if len(segs) != n_corners:
        starts = [i * (N // n_corners) for i in range(n_corners)]
        segs = []
        for a, b in zip(starts, starts[1:] + [starts[0] + N]):
            segs.append(np.arange(a, b, dtype=np.int32) % N)

    # 4) Fit lines on dominant segments (RANSAC + PCA-on-inliers refinement).
    lines = []
    for i, ids in enumerate(segs):
        fit_ids = _select_low_curvature_ids_for_line_fit(C, ids, kappa_abs)
        lines.append(
            _fit_seg_line_ransac(
                C[fit_ids],
                distance_threshold=ransac_distance_threshold,
                max_iterations=ransac_max_iterations,
                min_inlier_ratio=ransac_min_inlier_ratio,
                seed=1000 + i,
            )
        )

    # Rebuild line CCW adjacency from contour-point affinity before intersections.
    lines, _, _ = _reorder_lines_by_contour_affinity(C, lines)

    # 5) Intersect adjacent lines.
    approx_corners = np.array(
        [
            _intersect2d(
                lines[k][0],
                lines[k][1],
                lines[(k + 1) % n_corners][0],
                lines[(k + 1) % n_corners][1],
            )
            for k in range(n_corners)
        ],
        dtype=np.float64,
    )

    # 6) Detect flatten-runs globally from coordinate variation (no side segmentation).
    if bool(enable_tab_notch_flatten):
        runs_global = _detect_tab_notch_runs_global(C)
    else:
        runs_global = []

    # Map each global run to current segment id (for type-aware pruning/debug only).
    seg_label = np.full(N, -1, dtype=np.int32)
    for si, ids in enumerate(segs):
        seg_label[np.asarray(ids, dtype=np.int32) % N] = int(si)
    for item in runs_global:
        cidx = int(item.get("center_idx", 0)) % N
        si = int(seg_label[cidx]) if int(seg_label[cidx]) >= 0 else -1
        item["seg_id"] = si
        if si >= 0:
            ids = np.asarray(segs[si], dtype=np.int32)
            pos = np.flatnonzero(ids == cidx)
            if len(pos) > 0:
                frac = float(pos[0]) / max(1, len(ids) - 1)
            else:
                frac = 0.5
        else:
            frac = 0.5
        item["center_frac"] = frac

    # Piece-type routing by straight-edge statistics.
    # Straightness is measured on a provisional flattened contour (all global runs applied).
    C_class = _apply_flatten_with_runs(C, runs_global) if len(runs_global) > 0 else C
    bbox_diag = float(np.linalg.norm(C_class.max(axis=0) - C_class.min(axis=0))) + 1e-9
    kappa_abs_class = np.abs(_discrete_curvature(C_class))
    seg_arc = []
    seg_rms_norm = []
    for i, ids in enumerate(segs):
        ids = np.asarray(ids, dtype=np.int32)
        pts = C_class[ids]
        if len(pts) >= 2:
            arc = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
        else:
            arc = 0.0
        seg_arc.append(arc)

        # Evaluate straightness on low-curvature points to suppress tab/notch bias.
        fit_ids = _select_low_curvature_ids_for_line_fit(C_class, ids, kappa_abs_class, min_keep=6)
        if len(fit_ids) < 2:
            fit_ids = ids
        p, d = _fit_seg_line(C_class[fit_ids])
        d2 = _point_line_distance_sq(C_class[fit_ids], p, d) if len(fit_ids) > 0 else np.array([np.inf])
        rms = float(np.sqrt(np.mean(d2))) if np.all(np.isfinite(d2)) else 1e6
        seg_rms_norm.append(float(rms / bbox_diag))

    total_arc = float(np.sum(seg_arc)) + 1e-9
    seg_len_ratio = [float(a / total_arc) for a in seg_arc]
    straight_seg_idx = [
        i
        for i in range(len(segs))
        if (seg_rms_norm[i] <= float(straight_rms_norm_thr))
        and (seg_len_ratio[i] >= float(straight_len_ratio_thr))
    ]
    n_straight = len(straight_seg_idx)
    run_total_type = int(len(runs_global))
    # Prioritize tab/notch count as structural cue:
    #   - 3 runs -> usually border
    #   - <=2 runs with >=2 straight edges -> corner
    #   - >=4 runs with few straight edges -> interior
    if run_total_type >= int(interior_run_min):
        piece_type = "border" if n_straight >= 1 else "interior"
    elif run_total_type == int(border_run_target):
        piece_type = "border"
    elif run_total_type <= int(corner_run_max):
        if n_straight >= 2:
            piece_type = "corner"
        elif n_straight == 1:
            piece_type = "border"
        else:
            piece_type = "interior"
    else:
        # Fallback to straight-edge-only rule.
        if n_straight >= 2:
            piece_type = "corner"
        elif n_straight == 1:
            piece_type = "border"
        else:
            piece_type = "interior"

    # Type-aware run pruning:
    # corner -> keep 2 runs, border -> keep 3 runs, interior -> keep up to 4 runs.
    # Also down-weight runs on straight segments so those edges remain structurally straight.
    target_runs = {"corner": 2, "border": 3, "interior": 4}[piece_type]
    # Enforce enough global runs before selection: progressively relax quantile.
    if bool(enable_tab_notch_flatten) and len(runs_global) < int(target_runs):
        def _run_quality(item):
            return float(item.get("peak_dev", 0.0)) * np.sqrt(float(item.get("run_len", len(item.get("ids_run", [])) + 1)))

        def _merge_unique_runs(base, extra, min_sep):
            out = list(base)
            for cand in sorted(extra, key=_run_quality, reverse=True):
                cc = int(cand.get("center_idx", 0)) % N
                ok = True
                for b in out:
                    bb = int(b.get("center_idx", 0)) % N
                    if _cyc_dist(cc, bb) < int(min_sep):
                        ok = False
                        break
                if ok:
                    out.append(cand)
            return out

        q0 = float(np.clip(tab_notch_dev_quantile, 0.35, 0.92))
        min_sep = max(6, N // 20)
        for dq in (0.05, 0.10, 0.15, 0.20):
            if len(runs_global) >= int(target_runs):
                break
            q_try = max(0.35, q0 - dq)
            extra = _detect_tab_notch_runs_global(C, q_override=q_try, max_keep=4)
            runs_global = _merge_unique_runs(runs_global, extra, min_sep=min_sep)
            runs_global = sorted(runs_global, key=_run_quality, reverse=True)[:4]

    # Default for debug_info compatibility across all branches.
    forbid_seg = None

    # If the global detector found exactly the expected count for this type,
    # trust that count and skip additional pruning/reranking.
    if int(len(runs_global)) == int(target_runs):
        runs_selected = list(runs_global)
    else:
        flat_runs = []
        if bool(border_forbid_straight_runs) and piece_type == "border" and len(straight_seg_idx) > 0:
            # For border pieces, keep at least one strongest straight side untouched.
            forbid_seg = int(min(straight_seg_idx, key=lambda si: seg_rms_norm[si]))

        for ri, item in enumerate(runs_global):
            si = int(item.get("seg_id", -1))
            if (forbid_seg is not None) and (si == int(forbid_seg)):
                continue
            cfrac = float(item.get("center_frac", 0.5))
            # 1) Endpoint proximity is handled as a soft penalty below.
            #    Do not hard-drop runs here; mis-segmentation can shift true runs near endpoints.
            raw = float(item.get("peak_dev", 0.0)) * np.sqrt(float(item.get("run_len", len(item.get("ids_run", [])) + 1)))
            # 2) Endpoint penalty: closer to segment ends -> lower confidence.
            end_dist = min(cfrac, 1.0 - cfrac)  # in [0, 0.5]
            endpoint_weight = (max(1e-6, end_dist) / 0.5) ** float(run_endpoint_penalty_pow)

            # 3) Prefer single-peak runs (tab/notch-like) over broad shoulder-like runs.
            p2m = float(item.get("peak_to_mean", 1.0))
            peakiness = 0.35 + float(run_peakiness_weight) * np.clip((p2m - 1.0) / 1.5, 0.0, 1.0)

            # 4) Prefer centered runs (usually true tab/notch is near side middle).
            center_weight = 1.0 + float(run_center_weight) * np.exp(-((cfrac - 0.5) / 0.23) ** 2)

            straight_penalty = 0.35 if si in straight_seg_idx else 1.0
            score = raw * straight_penalty * endpoint_weight * peakiness * center_weight
            flat_runs.append((score, int(ri)))
        flat_runs.sort(key=lambda t: t[0], reverse=True)

        keep_idx = set(ri for _, ri in flat_runs[: max(0, int(target_runs))])
        runs_selected = [item for i, item in enumerate(runs_global) if i in keep_idx]

    # Hard guarantee: runs_selected count must equal target_runs.
    # If fewer runs survive, backfill from remaining global runs by quality.
    if len(runs_selected) < int(target_runs):
        used_centers = {int(it.get("center_idx", 0)) % N for it in runs_selected}
        remaining = []
        for it in runs_global:
            cidx = int(it.get("center_idx", 0)) % N
            if cidx in used_centers:
                continue
            q = float(it.get("peak_dev", 0.0)) * np.sqrt(float(it.get("run_len", len(it.get("ids_run", [])) + 1)))
            remaining.append((q, it))
        remaining.sort(key=lambda t: t[0], reverse=True)
        for _, it in remaining:
            runs_selected.append(it)
            if len(runs_selected) >= int(target_runs):
                break

    # If still short, synthesize tiny runs at segment midpoints (last-resort).
    if len(runs_selected) < int(target_runs):
        taken_seg = {int(it.get("seg_id", -1)) for it in runs_selected}
        synth_half_w = max(4, int(round(float(tab_notch_points_ref) * 0.18)))
        for si, ids in enumerate(segs):
            if len(runs_selected) >= int(target_runs):
                break
            if int(si) in taken_seg:
                continue
            ids = np.asarray(ids, dtype=np.int32)
            if len(ids) < 3:
                continue
            mid_pos = int(len(ids) // 2)
            cidx = int(ids[mid_pos]) % N
            w = min(synth_half_w, max(1, len(ids) // 3))
            s = int((mid_pos - w) % len(ids))
            e = int((mid_pos + w) % len(ids))
            if s <= e:
                ids_run = ids[s : e + 1]
            else:
                ids_run = np.concatenate([ids[s:], ids[: e + 1]])
            if len(ids_run) < 3:
                continue
            runs_selected.append(
                {
                    "ids_run": np.asarray(ids_run, dtype=np.int32),
                    "center_idx": cidx,
                    "anchor_idx": cidx,
                    "peak_dev": 0.0,
                    "run_len": int(len(ids_run)),
                    "peak_to_mean": 1.0,
                    "center_frac_global": float(cidx / max(1, N - 1)),
                    "seg_id": int(si),
                    "center_frac": float(mid_pos / max(1, len(ids) - 1)),
                    "synthetic": True,
                }
            )
            taken_seg.add(int(si))

    # Trim if needed (keep strongest/largest first).
    if len(runs_selected) > int(target_runs):
        runs_selected = sorted(
            runs_selected,
            key=lambda it: float(it.get("peak_dev", 0.0)) * np.sqrt(float(it.get("run_len", len(it.get("ids_run", [])) + 1))),
            reverse=True,
        )[: int(target_runs)]
    C_for_coarse = _apply_flatten_with_runs(C, runs_selected)
    run_total_after_type = int(len(runs_selected))

    # Build per-segment run lists for debug compatibility.
    runs_by_seg = [[] for _ in range(len(segs))]
    for item in runs_selected:
        si = int(item.get("seg_id", -1))
        if 0 <= si < len(segs):
            runs_by_seg[si].append(item)

    #    - coarse corner candidates from coordinate-turning/curvature signal
    #    - for each coarse candidate, fit two local lines (left/right)
    #    - use nearest contour point to local-line intersection as corner
    coarse_idx = _coarse_corner_candidates(C_for_coarse)
    anchor_idx = []
    if bool(enable_piece_type_routing) and piece_type in ("border", "corner"):
        # For border/corner pieces, force anchors near endpoints of straight dominant sides.
        turn_anchor = gaussian_filter1d(
            _turning_angle_wide(C, w=max(8, int(coarse_turn_w))),
            sigma=max(1.0, float(smooth_sigma) * 0.35),
            mode="wrap",
        )
        w_ep = max(6, int(straight_endpoint_window))

        def _best_near(idx0):
            ids = _wrap_window_indices(int(idx0) % N, w_ep, N)
            j = int(np.argmax(turn_anchor[ids]))
            return int(ids[j])

        for si in straight_seg_idx:
            ids = np.asarray(segs[si], dtype=np.int32)
            if len(ids) == 0:
                continue
            a = _best_near(int(ids[0]))
            b = _best_near(int(ids[-1]))
            anchor_idx.extend([a, b])

        # Deduplicate anchors by circular distance.
        anchor_unique = []
        min_gap_anchor = max(4, N // 24)
        for i in anchor_idx:
            ii = int(i) % N
            if all(_cyc_dist(ii, j) >= min_gap_anchor for j in anchor_unique):
                anchor_unique.append(ii)
        anchor_idx = anchor_unique
        if len(anchor_idx) > 0:
            merged = list(anchor_idx)
            for i in coarse_idx:
                ii = int(i) % N
                if ii not in merged:
                    merged.append(ii)
                if len(merged) >= n_corners:
                    break
            coarse_idx = sorted(merged[:n_corners])

    if len(coarse_idx) < n_corners:
        # Fallback coarse seeds if peak picking under-detects.
        coarse_idx = sorted({int(i * (N // n_corners)) % N for i in range(n_corners)})
    coarse_idx = coarse_idx[:n_corners]
    boundary_centers = coarse_idx.copy()  # kept for debug plot compatibility
    search_centers = coarse_idx.copy()

    corner_idx = []
    local_fits = []
    ep_proj_w = max(6, int(round(float(local_refine_proj_w) * float(straight_anchor_search_shrink))))
    for i0 in search_centers:
        half = int(local_refine_w)
        half = max(6, min(half, max(6, (N - 2) // 4)))

        left_ids = (int(i0) - np.arange(half, 0, -1)) % N
        right_ids = (int(i0) + np.arange(1, half + 1)) % N

        while len(np.intersect1d(left_ids, right_ids)) > 1 and half > 6:
            half -= 1
            left_ids = (int(i0) - np.arange(half, 0, -1)) % N
            right_ids = (int(i0) + np.arange(1, half + 1)) % N

        if len(left_ids) < 2 or len(right_ids) < 2:
            corner_idx.append(int(i0) % N)
            continue

        pL, dL = _fit_seg_line_ransac(
            C[left_ids],
            distance_threshold=ransac_distance_threshold,
            max_iterations=ransac_max_iterations,
            min_inlier_ratio=ransac_min_inlier_ratio,
            seed=5000 + int(i0),
        )
        pR, dR = _fit_seg_line_ransac(
            C[right_ids],
            distance_threshold=ransac_distance_threshold,
            max_iterations=ransac_max_iterations,
            min_inlier_ratio=ransac_min_inlier_ratio,
            seed=6000 + int(i0),
        )
        x_int = _intersect2d(pL, dL, pR, dR)

        proj_w_use = int(local_refine_proj_w)
        if len(anchor_idx) > 0 and any(_cyc_dist(int(i0), a) <= max(8, int(straight_endpoint_window) * 2) for a in anchor_idx):
            proj_w_use = ep_proj_w
        cand_ids = _wrap_window_indices(int(i0), int(proj_w_use), N)
        cand_pts = C[cand_ids]
        j = int(np.argmin(np.sum((cand_pts - x_int[None, :]) ** 2, axis=1)))
        proj_idx = int(cand_ids[j])
        corner_idx.append(proj_idx)
        local_fits.append(
            {
                "coarse_idx": int(i0),
                "left": (pL, dL),
                "right": (pR, dR),
                "x_int": x_int,
                "proj_idx": proj_idx,
            }
        )
    corner_idx_initial = sorted({int(i) % N for i in corner_idx})

    # Ensure exactly n_corners unique corner indices.
    corner_idx = sorted({int(i) % N for i in corner_idx})
    while len(corner_idx) < n_corners:
        # Fill first from unused coarse seeds, then farthest-point fallback.
        appended = False
        for c in coarse_idx:
            cc = int(c) % N
            if cc not in corner_idx:
                corner_idx.append(cc)
                appended = True
                break
        if appended:
            continue
        best_i, best_score = None, -1
        for i in range(N):
            if i in corner_idx:
                continue
            dmin = min(min((i - j) % N, (j - i) % N) for j in corner_idx) if corner_idx else N
            if dmin > best_score:
                best_i, best_score = i, dmin
        if best_i is None:
            break
        corner_idx.append(int(best_i))
    if len(corner_idx) > n_corners:
        d = np.array(
            [np.min(np.sum((approx_corners - C[i]) ** 2, axis=1)) for i in corner_idx],
            dtype=np.float64,
        )
        keep = np.argsort(d)[:n_corners]
        corner_idx = [corner_idx[i] for i in keep]
    corner_idx = sorted(corner_idx)

    # 7) Local re-fit and nearest-to-intersection refinement (keeps corners on contour).
    refined_idx = []
    local_fits_refined = []
    for i0 in corner_idx:
        half = int(local_refine_w)
        half = max(6, min(half, max(6, (N - 2) // 4)))

        left_ids = (i0 - np.arange(half, 0, -1)) % N
        right_ids = (i0 + np.arange(1, half + 1)) % N

        # Keep overlap minimal (at most one shared point).
        while len(np.intersect1d(left_ids, right_ids)) > 1 and half > 6:
            half -= 1
            left_ids = (i0 - np.arange(half, 0, -1)) % N
            right_ids = (i0 + np.arange(1, half + 1)) % N

        if len(left_ids) < 2 or len(right_ids) < 2:
            refined_idx.append(int(i0))
            continue

        pL, dL = _fit_seg_line_ransac(
            C[left_ids],
            distance_threshold=ransac_distance_threshold,
            max_iterations=ransac_max_iterations,
            min_inlier_ratio=ransac_min_inlier_ratio,
            seed=3000 + int(i0),
        )
        pR, dR = _fit_seg_line_ransac(
            C[right_ids],
            distance_threshold=ransac_distance_threshold,
            max_iterations=ransac_max_iterations,
            min_inlier_ratio=ransac_min_inlier_ratio,
            seed=4000 + int(i0),
        )
        x_int = _intersect2d(pL, dL, pR, dR)

        proj_w_use = int(local_refine_proj_w)
        if len(anchor_idx) > 0 and any(_cyc_dist(int(i0), a) <= max(8, int(straight_endpoint_window) * 2) for a in anchor_idx):
            proj_w_use = ep_proj_w
        cand_ids = _wrap_window_indices(i0, int(proj_w_use), N)
        cand_pts = C[cand_ids]
        j = int(np.argmin(np.sum((cand_pts - x_int[None, :]) ** 2, axis=1)))
        proj_idx = int(cand_ids[j])
        refined_idx.append(proj_idx)
        local_fits_refined.append(
            {
                "coarse_idx": int(i0),
                "left": (pL, dL),
                "right": (pR, dR),
                "x_int": x_int,
                "proj_idx": proj_idx,
            }
        )
    if len(local_fits_refined) > 0:
        local_fits = local_fits_refined

    # Deduplicate refined corners and keep exactly n_corners.
    corner_idx = sorted({int(i) % N for i in refined_idx})
    while len(corner_idx) < n_corners:
        best_i = None
        best_score = -1
        for i in range(N):
            if i in corner_idx:
                continue
            dmin = min(min((i - j) % N, (j - i) % N) for j in corner_idx) if corner_idx else N
            if dmin > best_score:
                best_i = i
                best_score = dmin
        if best_i is None:
            break
        corner_idx.append(best_i)
    if len(corner_idx) > n_corners:
        anchor = np.array(refined_idx, dtype=np.int32) if len(refined_idx) > 0 else np.array([], dtype=np.int32)
        if anchor.size > 0:
            cyc_dist = []
            for i in corner_idx:
                d = np.min(np.minimum((i - anchor) % N, (anchor - i) % N))
                cyc_dist.append(int(d))
            keep = np.argsort(np.array(cyc_dist))[:n_corners]
            corner_idx = [corner_idx[i] for i in keep]
        else:
            corner_idx = corner_idx[:n_corners]
    corner_idx = sorted(corner_idx)

    # Build final edges/labels from final corner indices for compatibility.
    edges = []
    labels = np.zeros(N, dtype=np.int32)
    for seg_id, (a, b) in enumerate(zip(corner_idx, corner_idx[1:] + [corner_idx[0] + N])):
        a0, b0 = a, b % N
        if a0 < b0:
            ids = np.arange(a0, b0 + 1, dtype=np.int32)
            labels[a0 : b0 + 1] = seg_id
        else:
            ids = np.concatenate(
                [np.arange(a0, N, dtype=np.int32), np.arange(0, b0 + 1, dtype=np.int32)]
            )
            labels[a0:] = seg_id
            labels[: b0 + 1] = seg_id
        edges.append(C[ids])

    # Refit lines from final edges with RANSAC for robustness.
    lines = []
    for i, seg in enumerate(edges):
        seg_ids = np.where(labels == i)[0].astype(np.int32)
        if len(seg_ids) < 2:
            seg_ids = np.arange(max(2, N // 16), dtype=np.int32) % N
        fit_ids = _select_low_curvature_ids_for_line_fit(C, seg_ids, kappa_abs)
        lines.append(
            _fit_seg_line_ransac(
                C[fit_ids],
                distance_threshold=ransac_distance_threshold,
                max_iterations=ransac_max_iterations,
                min_inlier_ratio=ransac_min_inlier_ratio,
                seed=2000 + i,
            )
        )

    # Rebuild final line order in CCW before final intersections.
    lines, _, labels = _reorder_lines_by_contour_affinity(C, lines)
    approx_corners = np.array(
        [
            _intersect2d(
                lines[k][0],
                lines[k][1],
                lines[(k + 1) % n_corners][0],
                lines[(k + 1) % n_corners][1],
            )
            for k in range(n_corners)
        ],
        dtype=np.float64,
    )

    debug_info = {
        "piece_type": piece_type,
        "n_straight": int(n_straight),
        "run_total_for_type": int(run_total_type),
        "run_total_after_type": int(run_total_after_type),
        "target_runs_by_type": int(target_runs),
        "forbid_seg_for_border": (-1 if forbid_seg is None else int(forbid_seg)),
        "straight_seg_idx": [int(i) for i in straight_seg_idx],
        "straight_seg_rms_norm": [float(v) for v in seg_rms_norm],
        "straight_seg_len_ratio": [float(v) for v in seg_len_ratio],
        "anchor_idx": [int(i) for i in anchor_idx],
        "coarse_idx": [int(i) for i in coarse_idx],
        "run_total": int(sum(len(r) for r in runs_by_seg)),
        "global_run_total_before_type": int(len(runs_global)),
        "sparse_K": (int(runs_global[0]["sparse_K"]) if len(runs_global) > 0 and "sparse_K" in runs_global[0] else -1),
        "sparse_gap": (int(runs_global[0]["sparse_gap"]) if len(runs_global) > 0 and "sparse_gap" in runs_global[0] else -1),
        "run_count_per_seg": [int(len(r)) for r in runs_by_seg],
        "flatten_run_centers": [int(item.get("center_idx", 0)) % N for item in runs_selected],
        "stage0_start_idx_all": [int(i) for i in stage0_start_idx_all],
        "gate1_start_idx_all": [int(i) for i in gate1_start_idx_all],
        "gate2_start_idx_all": [int(i) for i in gate2_start_idx_all],
        "gate2_coarse_filtered_idx_all": [int(i) for i in gate2_coarse_filtered_idx_all],
        "candidate_start_idx_all": [int(i) for i in candidate_start_idx_all],
        "final_start_idx_all": [int(i) for i in final_start_idx_all],
        "boundary_centers": [int(i) for i in boundary_centers],
        "search_centers": [int(i) for i in search_centers],
        "corner_idx_initial": [int(i) for i in corner_idx_initial],
        "corner_idx_final": [int(i) for i in corner_idx],
        "coarse_curve": C_for_coarse,
        "tab_notch_flatten_enabled": bool(enable_tab_notch_flatten),
        "tab_notch_arc_ref": float(tab_notch_arc_ref),
        "tab_notch_points_ref": int(tab_notch_points_ref),
        "tab_notch_strength": float(tab_notch_strength),
        "tab_notch_dev_quantile": float(tab_notch_dev_quantile),
        "tab_notch_endpoint_guard_ratio": float(tab_notch_endpoint_guard_ratio),
        "tab_notch_expand_ratio": float(tab_notch_expand_ratio),
        "tab_notch_max_runs_per_seg": int(tab_notch_max_runs_per_seg),
        "local_fits": local_fits,
        "intersections": [item["x_int"] for item in local_fits],
    }
    if return_debug:
        return corner_idx, approx_corners, lines, edges, labels, debug_info
    return corner_idx, approx_corners, lines, edges, labels


def find_corners_hybrid(
    curve,
    return_debug=False,
    **kwargs,
):
    """
    Hybrid corner finder:
    1) enhanced mode (flatten + piece-type routing)
    2) baseline mode (no flatten, no piece-type routing)
    Choose the result with lower geometric objective score.
    """
    C_eval = ensure_ccw(curve)

    # Enhanced branch (current default pipeline).
    out_enh = find_corners_by_dominant_edges(
        curve,
        return_debug=True,
        **kwargs,
    )
    c1, a1, l1, e1, lab1, dbg1 = out_enh
    s1 = _score_corner_solution(C_eval, c1, a1, e1, dbg1)

    # Baseline branch (copy-style robust fallback: no flatten/type-routing).
    kw_base = dict(kwargs)
    kw_base["enable_tab_notch_flatten"] = False
    kw_base["enable_piece_type_routing"] = False
    out_base = find_corners_by_dominant_edges(
        curve,
        return_debug=True,
        **kw_base,
    )
    c2, a2, l2, e2, lab2, dbg2 = out_base
    s2 = _score_corner_solution(C_eval, c2, a2, e2, dbg2)

    if s2 < s1:
        chosen = "baseline"
        out = (c2, a2, l2, e2, lab2, dbg2)
        score_sel = s2
    else:
        chosen = "enhanced"
        out = (c1, a1, l1, e1, lab1, dbg1)
        score_sel = s1

    corner_idx, approx_corners, lines, edges, labels, debug_info = out
    debug_info = dict(debug_info)
    debug_info["hybrid_selected"] = chosen
    debug_info["hybrid_score_selected"] = float(score_sel)
    debug_info["hybrid_score_enhanced"] = float(s1)
    debug_info["hybrid_score_baseline"] = float(s2)

    if return_debug:
        return corner_idx, approx_corners, lines, edges, labels, debug_info
    return corner_idx, approx_corners, lines, edges, labels

# ---------------------------------------------------------------------------
# 11. Visualization: fitted lines and virtual corners
# ---------------------------------------------------------------------------
def visualize_line_approximation(
    img,
    curve,
    lines,
    approx_corners,
    labels,
    n_sides=4,
    title="Side approximation: fitted lines and virtual corners",
):
    """
    Plot 1:
    - contour points colored by edge label
    - fitted dashed lines
    - cyan virtual corners from line intersections
    """
    C = ensure_ccw(curve)
    COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
    span = max(img.shape[0], img.shape[1]) * 1.5

    plt.figure(figsize=(8, 8))
    if img.ndim == 2:
        plt.imshow(img, cmap="gray")
    else:
        plt.imshow(cv.cvtColor(img, cv.COLOR_BGR2RGB))

    # Contour points colored by segment label.
    for i in range(n_sides):
        pts = C[labels == i]
        plt.scatter(
            pts[:, 0],
            pts[:, 1],
            s=4,
            c=COLORS[i % 4],
            label=f"Side {i}",
            alpha=0.8,
            zorder=2,
        )

    # Dashed fitted lines.
    for i, (p, d) in enumerate(lines):
        ts = np.linspace(-span, span, 300)
        lx = p[0] + ts * d[0]
        ly = p[1] + ts * d[1]
        plt.plot(lx, ly, "--", lw=1.8, color=COLORS[i % 4], alpha=0.6, zorder=3)

    # Virtual corners from line intersections.
    plt.scatter(
        approx_corners[:, 0],
        approx_corners[:, 1],
        s=130,
        c="cyan",
        edgecolors="black",
        linewidths=1.5,
        zorder=5,
        label="virtual corners",
    )
    for k, (x, y) in enumerate(approx_corners):
        plt.text(x + 15, y - 15, str(k), color="cyan", fontsize=11, fontweight="bold", zorder=6)

    plt.gca().invert_yaxis()
    plt.axis("equal")
    plt.title(title)
    plt.legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    plt.show()


def visualize_local_corner_lines(
    img,
    curve,
    corner_idx,
    approx_corners,
    local_fits,
    title="Local corner refinement: 2 lines per corner (8 total)",
    line_len=90.0,
):
    """
    Plot:
    - contour
    - for each corner: two short local PCA lines (left/right) around the intersection
    - intersection points (approx_corners)
    - projected corner points on the contour (corner_idx)
    """
    C = ensure_ccw(curve)

    plt.figure(figsize=(8, 8))
    if img.ndim == 2:
        plt.imshow(img, cmap="gray")
    else:
        plt.imshow(cv.cvtColor(img, cv.COLOR_BGR2RGB))

    # Draw contour (thin)
    plt.plot(C[:, 0], C[:, 1], lw=1.2, color="lime", alpha=0.8, zorder=2, label="contour")

    # Draw projected corner points on contour (these are discrete indices)
    cx = C[corner_idx, 0]
    cy = C[corner_idx, 1]
    plt.scatter(
        cx,
        cy,
        s=120,
        c="yellow",
        edgecolors="black",
        linewidths=1.5,
        zorder=6,
        label="projected corners (on contour)",
    )

    # Draw geometric intersections (may not be on contour)
    plt.scatter(
        approx_corners[:, 0],
        approx_corners[:, 1],
        s=120,
        c="cyan",
        edgecolors="black",
        linewidths=1.5,
        zorder=7,
        label="line intersections",
    )

    # Draw 2 short line segments per corner
    for k, item in enumerate(local_fits):
        (pL, dL) = item["left"]
        (pR, dR) = item["right"]

        # Use intersection as the center to draw a *local* segment (cleaner than centroid)
        x0 = item["x_int"]

        ts = np.array([-line_len, line_len], dtype=np.float64)

        # left line segment
        l1 = x0[None, :] + ts[:, None] * dL[None, :]
        plt.plot(l1[:, 0], l1[:, 1], "--", lw=2.0, color="tab:red", alpha=0.9, zorder=4)

        # right line segment
        l2 = x0[None, :] + ts[:, None] * dR[None, :]
        plt.plot(l2[:, 0], l2[:, 1], "--", lw=2.0, color="tab:orange", alpha=0.9, zorder=4)

        # label corner id near the projected point
        px, py = C[item["proj_idx"]]
        plt.text(px + 12, py - 12, str(k), color="yellow", fontsize=12, fontweight="bold", zorder=8)

    plt.gca().invert_yaxis()
    plt.axis("equal")
    plt.title(title)
    plt.legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    plt.show()

# ---------------------------------------------------------------------------
# 12. Visualization: segmented edges and corner markers
# ---------------------------------------------------------------------------
def visualize_edges(img, curve, corner_idx, edges, title="Puzzle Piece: 4 edges"):
    """
    Plot 2:
    - four contour segments in distinct colors
    - yellow corner markers at split points
    """
    EDGE_COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
    EDGE_LABELS = [
        "Edge 0 (top?)",
        "Edge 1 (right?)",
        "Edge 2 (bottom?)",
        "Edge 3 (left?)",
    ]

    C = ensure_ccw(curve)

    plt.figure(figsize=(8, 8))
    if img.ndim == 2:
        plt.imshow(img, cmap="gray")
    else:
        plt.imshow(cv.cvtColor(img, cv.COLOR_BGR2RGB))

    for i, seg in enumerate(edges):
        plt.plot(seg[:, 0], seg[:, 1], lw=2.5, color=EDGE_COLORS[i % 4], label=EDGE_LABELS[i])

    # Corner markers at the split-point indices.
    cx = C[corner_idx, 0]
    cy = C[corner_idx, 1]
    plt.scatter(cx, cy, s=120, c="yellow", edgecolors="black", linewidths=1.5, zorder=5, label="corners")
    for k, (x, y) in enumerate(zip(cx, cy)):
        plt.text(x + 15, y - 15, str(k), color="yellow", fontsize=11, fontweight="bold", zorder=6)

    plt.gca().invert_yaxis()
    plt.axis("equal")
    plt.title(title)
    plt.legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    plt.show()


def visualize_corner_debug(
    img,
    curve,
    coarse_idx,
    boundary_centers,
    corner_idx,
    title="Debug: coarse vs boundary vs final corners",
):
    """
    Debug plot that overlays:
      - coarse corner candidates (cyan)
      - boundary centers from segmentation (magenta)
      - final corner indices (yellow)
    """
    C = ensure_ccw(curve)
    plt.figure(figsize=(8, 8))
    if img.ndim == 2:
        plt.imshow(img, cmap="gray")
    else:
        plt.imshow(cv.cvtColor(img, cv.COLOR_BGR2RGB))

    # Full contour as context.
    plt.plot(C[:, 0], C[:, 1], lw=1.2, color="lime", alpha=0.8, zorder=2, label="contour")

    if len(boundary_centers) > 0:
        b = np.asarray(boundary_centers, dtype=np.int32) % len(C)
        plt.scatter(
            C[b, 0],
            C[b, 1],
            s=120,
            c="magenta",
            edgecolors="black",
            linewidths=1.3,
            zorder=5,
            label="boundary centers",
        )
    if len(coarse_idx) > 0:
        q = np.asarray(coarse_idx, dtype=np.int32) % len(C)
        plt.scatter(
            C[q, 0],
            C[q, 1],
            s=130,
            c="cyan",
            edgecolors="black",
            linewidths=1.3,
            zorder=6,
            label="coarse candidates",
        )
    if len(corner_idx) > 0:
        k = np.asarray(corner_idx, dtype=np.int32) % len(C)
        plt.scatter(
            C[k, 0],
            C[k, 1],
            s=150,
            c="yellow",
            edgecolors="black",
            linewidths=1.6,
            zorder=7,
            label="final corners",
        )
        for i, idx in enumerate(k.tolist()):
            x, y = C[idx]
            plt.text(x + 12, y - 12, str(i), color="yellow", fontsize=11, fontweight="bold", zorder=8)

    plt.gca().invert_yaxis()
    plt.axis("equal")
    plt.title(title)
    plt.legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    plt.show()


def visualize_flattened_contour(
    img,
    curve_original,
    curve_flattened,
    title="Debug: contour before/after tab-notch flatten",
):
    """
    Overlay original contour and flattened contour used for coarse-corner search.
    """
    C0 = ensure_ccw(curve_original)
    Cf = ensure_ccw(curve_flattened)

    plt.figure(figsize=(8, 8))
    if img.ndim == 2:
        plt.imshow(img, cmap="gray")
    else:
        plt.imshow(cv.cvtColor(img, cv.COLOR_BGR2RGB))

    plt.plot(C0[:, 0], C0[:, 1], lw=1.4, color="lime", alpha=0.85, zorder=2, label="original contour")
    plt.plot(Cf[:, 0], Cf[:, 1], lw=1.8, color="magenta", alpha=0.78, zorder=3, label="flattened-for-coarse")

    plt.gca().invert_yaxis()
    plt.axis("equal")
    plt.title(title)
    plt.legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    plt.show()


def visualize_eight_lines_and_intersections(
    img,
    curve,
    local_fits,
    title="Debug: 8 local lines and intersections",
    line_len=120.0,
):
    """
    Show 2 local lines per corner (total 8) and their intersections.
    """
    C = ensure_ccw(curve)
    plt.figure(figsize=(8, 8))
    if img.ndim == 2:
        plt.imshow(img, cmap="gray")
    else:
        plt.imshow(cv.cvtColor(img, cv.COLOR_BGR2RGB))

    plt.plot(C[:, 0], C[:, 1], lw=1.2, color="lime", alpha=0.7, zorder=2, label="contour")
    for k, item in enumerate(local_fits):
        pL, dL = item["left"]
        pR, dR = item["right"]
        x0 = item["x_int"]
        ts = np.array([-line_len, line_len], dtype=np.float64)
        l1 = x0[None, :] + ts[:, None] * dL[None, :]
        l2 = x0[None, :] + ts[:, None] * dR[None, :]
        plt.plot(l1[:, 0], l1[:, 1], "--", lw=1.8, color="tab:red", alpha=0.85, zorder=4)
        plt.plot(l2[:, 0], l2[:, 1], "--", lw=1.8, color="tab:orange", alpha=0.85, zorder=4)

    if len(local_fits) > 0:
        xint = np.array([item["x_int"] for item in local_fits], dtype=np.float64)
        plt.scatter(
            xint[:, 0], xint[:, 1], s=130, c="cyan", edgecolors="black", linewidths=1.4, zorder=6, label="intersections"
        )
        for i, (x, y) in enumerate(xint):
            plt.text(x + 10, y - 10, str(i), color="cyan", fontsize=11, fontweight="bold", zorder=7)

    plt.gca().invert_yaxis()
    plt.axis("equal")
    plt.title(title)
    plt.legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    plt.show()


def visualize_intersections_and_corners(
    img,
    curve,
    intersections,
    corner_idx,
    title="Debug: intersections and final corners",
):
    """
    Show local-line intersections and final contour-corner points together.
    """
    C = ensure_ccw(curve)
    plt.figure(figsize=(8, 8))
    if img.ndim == 2:
        plt.imshow(img, cmap="gray")
    else:
        plt.imshow(cv.cvtColor(img, cv.COLOR_BGR2RGB))

    plt.plot(C[:, 0], C[:, 1], lw=1.2, color="lime", alpha=0.7, zorder=2, label="contour")
    if intersections is not None and len(intersections) > 0:
        xint = np.asarray(intersections, dtype=np.float64)
        plt.scatter(
            xint[:, 0], xint[:, 1], s=120, c="cyan", edgecolors="black", linewidths=1.3, zorder=5, label="intersections"
        )
    if corner_idx is not None and len(corner_idx) > 0:
        k = np.asarray(corner_idx, dtype=np.int32) % len(C)
        plt.scatter(
            C[k, 0], C[k, 1], s=140, c="yellow", edgecolors="black", linewidths=1.5, zorder=6, label="final corners"
        )
        for i, idx in enumerate(k.tolist()):
            x, y = C[idx]
            plt.text(x + 10, y - 10, str(i), color="yellow", fontsize=11, fontweight="bold", zorder=7)

    plt.gca().invert_yaxis()
    plt.axis("equal")
    plt.title(title)
    plt.legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    plt.show()
def visualize_debug_2x2(
    img,
    curve,
    piece_id,
    coarse_curve,
    flatten_run_centers,
    sparse_K,
    sparse_gap,
    tab_notch_points_ref,
    coarse_idx,
    boundary_centers,
    corner_idx,
    local_fits,
    intersections,
    line_len=120.0,
):
    """
    Show all debug views in one 2x2 figure.
    """
    C = ensure_ccw(curve)

    fig, axes = plt.subplots(2, 2, figsize=(14, 14))
    axes = axes.ravel()

    def _draw_bg(ax):
        if img.ndim == 2:
            ax.imshow(img, cmap="gray")
        else:
            ax.imshow(cv.cvtColor(img, cv.COLOR_BGR2RGB))
        ax.plot(C[:, 0], C[:, 1], lw=1.2, color="lime", alpha=0.75, zorder=2, label="contour")
        ax.invert_yaxis()
        ax.axis("equal")

    # (1) Flatten-run centers with dual local lines (left/right fitted separately).
    ax = axes[0]
    _draw_bg(ax)
    N = len(C)
    pts_ref = max(4, int(tab_notch_points_ref))
    gap = int(sparse_gap) if int(sparse_gap) > 0 else max(2, int(round(float(pts_ref) / 8.0)))
    K = int(sparse_K) if int(sparse_K) >= 2 else 7
    max_off = max(8, int(round(0.12 * N)))
    while K * gap > max_off and gap > 1:
        gap -= 1
    if K * gap > max_off:
        K = max(2, int(max_off // max(1, gap)))
    offs = gap * np.arange(1, K + 1, dtype=np.int32)

    if flatten_run_centers is not None and len(flatten_run_centers) > 0:
        ts = np.array([-line_len, line_len], dtype=np.float64)
        k = np.asarray(flatten_run_centers, dtype=np.int32) % N
        drew_left_pts = False
        drew_right_pts = False
        for ci in k.tolist():
            lid = (ci - offs) % N
            rid = (ci + offs) % N
            pL, dL = _fit_seg_line(C[lid])
            pR, dR = _fit_seg_line(C[rid])
            ax.scatter(
                C[lid, 0],
                C[lid, 1],
                s=18,
                c="red",
                alpha=0.75,
                zorder=5,
                label=("left fit points" if not drew_left_pts else None),
            )
            ax.scatter(
                C[rid, 0],
                C[rid, 1],
                s=18,
                c="orange",
                alpha=0.75,
                zorder=5,
                label=("right fit points" if not drew_right_pts else None),
            )
            drew_left_pts = True
            drew_right_pts = True
            x0 = C[int(ci) % N]
            l1 = x0[None, :] + ts[:, None] * dL[None, :]
            l2 = x0[None, :] + ts[:, None] * dR[None, :]
            ax.plot(l1[:, 0], l1[:, 1], "--", lw=1.5, color="tab:red", alpha=0.9, zorder=4)
            ax.plot(l2[:, 0], l2[:, 1], "--", lw=1.5, color="tab:orange", alpha=0.9, zorder=4)
        ax.scatter(C[k, 0], C[k, 1], s=95, c="magenta", edgecolors="black", linewidths=1.2, zorder=6, label="flatten run centers")
    else:
        ax.text(0.03, 0.95, "no flatten runs", transform=ax.transAxes, va="top", color="magenta", fontsize=10)
    ax.set_title(f"Flatten runs dual-lines ({piece_id})")
    ax.legend(loc="upper right", fontsize=8)

    # (2) Flatten result (original panel #1 moved here).
    ax = axes[1]
    _draw_bg(ax)
    if coarse_curve is not None and len(coarse_curve) > 0:
        Cf = ensure_ccw(coarse_curve)
        ax.plot(Cf[:, 0], Cf[:, 1], lw=1.8, color="magenta", alpha=0.78, zorder=3, label="flattened-for-coarse")
    else:
        ax.text(0.03, 0.95, "no coarse_curve", transform=ax.transAxes, va="top", color="magenta", fontsize=10)
    ax.set_title(f"Flatten ({piece_id})")
    ax.legend(loc="upper right", fontsize=8)

    # (3) 8 local lines + intersections
    ax = axes[2]
    _draw_bg(ax)
    if local_fits is not None:
        for item in local_fits:
            pL, dL = item["left"]
            pR, dR = item["right"]
            x0 = item["x_int"]
            ts = np.array([-line_len, line_len], dtype=np.float64)
            l1 = x0[None, :] + ts[:, None] * dL[None, :]
            l2 = x0[None, :] + ts[:, None] * dR[None, :]
            ax.plot(l1[:, 0], l1[:, 1], "--", lw=1.6, color="tab:red", alpha=0.85, zorder=4)
            ax.plot(l2[:, 0], l2[:, 1], "--", lw=1.6, color="tab:orange", alpha=0.85, zorder=4)
    if local_fits is not None and len(local_fits) > 0:
        xint = np.array([item["x_int"] for item in local_fits], dtype=np.float64)
        ax.scatter(xint[:, 0], xint[:, 1], s=95, c="cyan", edgecolors="black", linewidths=1.2, zorder=6, label="intersections")
        for i, (x, y) in enumerate(xint):
            ax.text(x + 10, y - 10, str(i), color="cyan", fontsize=10, fontweight="bold", zorder=7)
    ax.set_title(f"8 lines + intersections ({piece_id})")
    ax.legend(loc="upper right", fontsize=8)

    # (4) Intersections + final corners
    ax = axes[3]
    _draw_bg(ax)
    if intersections is not None and len(intersections) > 0:
        xint = np.asarray(intersections, dtype=np.float64)
        ax.scatter(xint[:, 0], xint[:, 1], s=95, c="cyan", edgecolors="black", linewidths=1.2, zorder=5, label="intersections")
    if corner_idx is not None and len(corner_idx) > 0:
        k = np.asarray(corner_idx, dtype=np.int32) % len(C)
        ax.scatter(C[k, 0], C[k, 1], s=115, c="yellow", edgecolors="black", linewidths=1.3, zorder=6, label="final corners")
        for i, idx in enumerate(k.tolist()):
            x, y = C[idx]
            ax.text(x + 10, y - 10, str(i), color="yellow", fontsize=10, fontweight="bold", zorder=7)
    ax.set_title(f"Intersections + final ({piece_id})")
    ax.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.show()


def visualize_start_points_2x2(
    img,
    curve,
    gate1_start_idx,
    gate2_start_idx,
    candidate_start_idx,
    final_start_idx,
    piece_id,
    title1="Debug: after gate1",
    title2="Debug: after gate2",
    title3="Debug: candidates",
    title4="Debug: final starts",
):
    C = ensure_ccw(curve)
    fig, axes = plt.subplots(2, 2, figsize=(14, 14))
    axes = axes.ravel()

    def _draw_base(ax):
        if img.ndim == 2:
            ax.imshow(img, cmap="gray")
        else:
            ax.imshow(cv.cvtColor(img, cv.COLOR_BGR2RGB))
        ax.plot(C[:, 0], C[:, 1], lw=1.2, color="lime", alpha=0.75, zorder=2, label="contour")
        ax.invert_yaxis()
        ax.axis("equal")

    def _draw_points(ax, idx, color, label, empty_text, size):
        _draw_base(ax)
        if idx is not None and len(idx) > 0:
            k = np.asarray(idx, dtype=np.int32) % len(C)
            ax.scatter(
                C[k, 0],
                C[k, 1],
                s=size,
                c=color,
                edgecolors="black",
                linewidths=0.6,
                zorder=5,
                label=label,
            )
        else:
            ax.text(0.03, 0.95, empty_text, transform=ax.transAxes, va="top", color=color, fontsize=10)
        ax.legend(loc="upper right", fontsize=8)

    _draw_points(axes[0], gate1_start_idx, "cyan", "gate1 starts", "no gate1 starts", 14)
    axes[0].set_title(f"{title1} ({piece_id})")

    _draw_points(axes[1], gate2_start_idx, "orange", "gate2 starts", "no gate2 starts", 16)
    axes[1].set_title(f"{title2} ({piece_id})")

    _draw_points(axes[2], candidate_start_idx, "deepskyblue", "candidate starts", "no candidate starts", 16)
    axes[2].set_title(f"{title3} ({piece_id})")

    _draw_points(axes[3], final_start_idx, "yellow", "final starts", "no final starts", 22)
    axes[3].set_title(f"{title4} ({piece_id})")

    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# 13. Edge export for matching (post-corner detection)
# ---------------------------------------------------------------------------
def _open_polyline_arclength(pts):
    """Return arc length of an open polyline."""
    if len(pts) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def _resample_open_polyline(pts, n_samples=200):
    """
    Equal-arc-length resampling for an open polyline.
    Returns an array with shape (n_samples, 2).
    """
    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")
    if len(pts) == 0:
        raise ValueError("Cannot resample an empty edge segment.")
    if len(pts) == 1:
        return np.repeat(pts.astype(np.float64), n_samples, axis=0)

    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    L = float(s[-1])
    if L <= 1e-12:
        return np.repeat(pts[:1].astype(np.float64), n_samples, axis=0)

    si = np.linspace(0.0, L, n_samples, endpoint=True)
    x = np.interp(si, s, pts[:, 0])
    y = np.interp(si, s, pts[:, 1])
    return np.stack([x, y], axis=1)


def _edge_indices_excluding_corners(start_idx, end_idx, n_pts, corner_set):
    """
    Return contour indices from (start_idx+1) ... (end_idx-1) with circular wrap.
    If no interior point exists, return a small fallback containing non-corner points.
    """
    ids = []
    i = (int(start_idx) + 1) % n_pts
    end_idx = int(end_idx) % n_pts
    while i != end_idx:
        if i not in corner_set:
            ids.append(i)
        i = (i + 1) % n_pts

    if ids:
        return ids

    # Fallback for adjacent corners: choose nearest non-corner points around both ends.
    left = (int(start_idx) + 1) % n_pts
    for _ in range(n_pts):
        if left not in corner_set:
            break
        left = (left + 1) % n_pts

    right = (int(end_idx) - 1) % n_pts
    for _ in range(n_pts):
        if right not in corner_set:
            break
        right = (right - 1) % n_pts

    if left == right:
        return [left]
    return [left, right]


def export_piece_edge_data_json(C_ccw, corner_idx, piece_id, out_json_path, M=200):
    """
    Export corner-sorted, corner-excluded, arc-length-resampled edge data for one piece.

    Output JSON fields:
      - piece_id, N_contour, M_resampled
      - corner_idx_sorted
      - edges[k]: start_corner_idx, end_corner_idx, raw_edge_len, pts, pts_rev
    """
    C = np.asarray(C_ccw, dtype=np.float64)
    if C.ndim != 2 or C.shape[1] != 2:
        raise ValueError("C_ccw must have shape (N, 2).")
    N = C.shape[0]
    if N < 4:
        raise ValueError("C_ccw is too short.")

    idx_sorted = sorted({int(i) % N for i in corner_idx})
    if len(idx_sorted) != 4:
        raise ValueError("corner_idx must contain exactly 4 unique corner indices.")

    corner_set = set(idx_sorted)
    pairs = [
        (idx_sorted[0], idx_sorted[1]),
        (idx_sorted[1], idx_sorted[2]),
        (idx_sorted[2], idx_sorted[3]),
        (idx_sorted[3], idx_sorted[0]),
    ]

    edge_items = []
    for start_i, end_i in pairs:
        ids = _edge_indices_excluding_corners(start_i, end_i, N, corner_set)
        raw_pts = C[np.array(ids, dtype=np.int32)]
        raw_len = _open_polyline_arclength(raw_pts)
        pts = _resample_open_polyline(raw_pts, n_samples=M)
        pts_rev = pts[::-1]

        edge_items.append(
            {
                "start_corner_idx": int(start_i),
                "end_corner_idx": int(end_i),
                "raw_edge_len": float(raw_len),
                "pts": pts.astype(float).tolist(),
                "pts_rev": pts_rev.astype(float).tolist(),
            }
        )

    payload = {
        "piece_id": piece_id,
        "N_contour": int(N),
        "M_resampled": int(M),
        "corner_idx_sorted": [int(i) for i in idx_sorted],
        "edges": edge_items,
    }

    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def export_contour_points_json(
    C_ccw,
    piece_id,
    out_json_path,
    origin_mode="image_top_left",
):
    """
    Export contour point coordinates (e.g., 500 resampled points) with explicit
    coordinate-origin definition.

    origin_mode:
      - "image_top_left": origin = (0, 0), x right, y down (image coordinates)
      - "centroid"      : origin = contour centroid
      - "first_point"   : origin = C_ccw[0]
    """
    C = np.asarray(C_ccw, dtype=np.float64)
    if C.ndim != 2 or C.shape[1] != 2:
        raise ValueError("C_ccw must have shape (N, 2).")

    if origin_mode == "image_top_left":
        origin = np.array([0.0, 0.0], dtype=np.float64)
        desc = "Image pixel coordinates with top-left origin; x right, y down."
    elif origin_mode == "centroid":
        origin = np.mean(C, axis=0)
        desc = "Coordinates relative to contour centroid; x right, y down."
    elif origin_mode == "first_point":
        origin = C[0].astype(np.float64)
        desc = "Coordinates relative to first contour point C_ccw[0]; x right, y down."
    else:
        raise ValueError("origin_mode must be one of: image_top_left, centroid, first_point")

    rel = C - origin[None, :]
    payload = {
        "piece_id": piece_id,
        "N_contour": int(len(C)),
        "origin_mode": origin_mode,
        "origin_xy": [float(origin[0]), float(origin[1])],
        "coordinate_note": desc,
        "points_xy": [[float(x), float(y)] for x, y in C],
        "points_xy_relative_to_origin": [[float(x), float(y)] for x, y in rel],
    }
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


# ---------------------------------------------------------------------------
# Auto tuning helpers
# ---------------------------------------------------------------------------
def _preprocess_piece_from_image(
    img_bgr,
    epsilon=2.5,
    n_resample=500,
    K=9,
):
    """
    Preprocess one piece image to a smoothed CCW contour once.
    """
    gray = to_gray(img_bgr)
    mask = otsu_mask(gray)
    cnt = largest_contour(mask)
    if cnt is None:
        raise RuntimeError("No contour found in piece image.")
    contour_rs = resample_contour(cnt, n_samples=n_resample, closed=True)
    _, nrm = estimate_tangent_normals(contour_rs)
    contour_sm = tube_shortest_path_smoothing(contour_rs, nrm, epsilon=epsilon, K=K)
    C_ccw = ensure_ccw(contour_sm)
    return gray, C_ccw


def _score_corner_solution(C_ccw, corner_idx, approx_corners, edges, debug_info):
    """
    Lower score is better.
    The objective balances:
      - corner/intersection consistency
      - corner turning strength
      - edge straightness
      - tab/notch run count prior (prefer 2..4 for typical border/interior cases)
      - corner spacing regularity
    """
    C = np.asarray(C_ccw, dtype=np.float64)
    N = len(C)
    if N < 8 or len(corner_idx) != 4:
        return 1e9

    bbox_diag = float(np.linalg.norm(C.max(axis=0) - C.min(axis=0))) + 1e-9

    # 1) Corner to virtual-intersection proximity (order-agnostic nearest match).
    dists = []
    for i in corner_idx:
        p = C[int(i) % N]
        d2 = np.sum((approx_corners - p[None, :]) ** 2, axis=1)
        dists.append(float(np.sqrt(np.min(d2))))
    dist_mean = float(np.mean(dists)) / bbox_diag

    # 2) Corner turning strength (higher is better -> convert to penalty).
    turn = _turning_angle_wide(C, w=15)
    turn_corner = np.clip(turn[np.asarray(corner_idx, dtype=np.int32) % N], 0.0, np.pi)
    turn_penalty = 1.0 - float(np.mean(turn_corner) / np.pi)

    # 3) Edge straightness by RMS line residual.
    edge_rms = []
    for seg in edges:
        if len(seg) < 3:
            continue
        p, d = _fit_seg_line(seg)
        d2 = _point_line_distance_sq(seg, p, d)
        edge_rms.append(float(np.sqrt(np.mean(d2))))
    if len(edge_rms) == 0:
        return 1e9
    edge_penalty = float(np.mean(edge_rms)) / (0.015 * bbox_diag + 1e-9)

    # 4) Run-count prior (soft): prefer 2..4, allow others with penalty.
    run_total = int(debug_info.get("run_total", 0))
    if run_total < 2:
        run_penalty = 0.6 * float(2 - run_total)
    elif run_total > 4:
        run_penalty = 0.4 * float(run_total - 4)
    else:
        run_penalty = 0.0

    # 5) Corner spacing regularity.
    idx = np.sort(np.asarray(corner_idx, dtype=np.int32) % N)
    cyc = np.array(
        [
            (idx[1] - idx[0]) % N,
            (idx[2] - idx[1]) % N,
            (idx[3] - idx[2]) % N,
            (idx[0] + N - idx[3]) % N,
        ],
        dtype=np.float64,
    )
    cyc_mean = float(np.mean(cyc)) + 1e-9
    spacing_penalty = float(np.std(cyc) / cyc_mean)

    # Weighted loss.
    loss = (
        2.4 * dist_mean
        + 1.5 * turn_penalty
        + 1.0 * edge_penalty
        + 0.8 * run_penalty
        + 0.9 * spacing_penalty
    )
    return float(loss)


def _run_corner_detector_with_mode(C_ccw, params, use_hybrid=True):
    if bool(use_hybrid):
        return find_corners_hybrid(C_ccw, return_debug=True, **params)
    return find_corners_by_dominant_edges(C_ccw, return_debug=True, **params)


def _sample_tuning_params(rng):
    """
    Random sampler for dominant-edge corner detector parameters.
    """
    return {
        "enable_tab_notch_flatten": True,
        "tab_notch_strength": float(rng.uniform(0.88, 1.0)),
        "tab_notch_dev_quantile": float(rng.uniform(0.52, 0.78)),
        "tab_notch_endpoint_guard_ratio": float(rng.uniform(0.08, 0.24)),
        "tab_notch_expand_ratio": float(rng.uniform(0.10, 0.34)),
        "tab_notch_max_runs_per_seg": int(rng.integers(1, 3)),
        "local_refine_w": int(rng.integers(18, 44)),
        "local_refine_proj_w": int(rng.integers(22, 76)),
        "coarse_turn_w": int(rng.integers(14, 38)),
        "smooth_sigma": float(rng.uniform(3.0, 6.8)),
        "proj_w": int(rng.integers(50, 100)),
        "ransac_distance_threshold": float(rng.uniform(2.2, 4.2)),
        "ransac_min_inlier_ratio": float(rng.uniform(0.45, 0.72)),
    }


def auto_tune_piece_parameters(
    image_path,
    n_trials=500,
    epsilon=2.5,
    n_resample=500,
    K=9,
    seed=42,
    output_json_path="auto_tune_best_params.json",
    use_hybrid=True,
):
    """
    Fully automatic random-search tuning for one puzzle piece.
    Runs n_trials and saves best parameter set to JSON.
    """
    img = cv.imread(image_path, cv.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {image_path}")

    gray, C_ccw = _preprocess_piece_from_image(
        img,
        epsilon=epsilon,
        n_resample=n_resample,
        K=K,
    )

    rng = np.random.default_rng(int(seed))
    best = {
        "score": 1e18,
        "params": None,
        "corner_idx": None,
        "run_total": None,
    }
    history = []
    t0 = time.time()

    for t in range(int(n_trials)):
        params = _sample_tuning_params(rng)
        try:
            corner_idx, approx_corners, lines, edges, labels, debug_info = _run_corner_detector_with_mode(
                C_ccw,
                params=params,
                use_hybrid=use_hybrid,
            )
            score = _score_corner_solution(C_ccw, corner_idx, approx_corners, edges, debug_info)
        except Exception:
            score = 1e12
            debug_info = {}
            corner_idx = []

        item = {
            "trial": int(t + 1),
            "score": float(score),
            "run_total": int(debug_info.get("run_total", -1)),
            "params": params,
            "corner_idx": [int(i) for i in corner_idx],
        }
        history.append(item)

        if score < best["score"]:
            best = {
                "score": float(score),
                "params": params,
                "corner_idx": [int(i) for i in corner_idx],
                "run_total": int(debug_info.get("run_total", -1)),
            }

        if ((t + 1) % 50) == 0 or (t + 1) == int(n_trials):
            elapsed = time.time() - t0
            print(
                f"[auto-tune] {t+1}/{n_trials} "
                f"best_score={best['score']:.6f} "
                f"best_run_total={best['run_total']} "
                f"elapsed={elapsed:.1f}s"
            )

    # Re-run best for final artifacts.
    corner_idx, approx_corners, lines, edges, labels, debug_info = _run_corner_detector_with_mode(
        C_ccw,
        params=best["params"],
        use_hybrid=use_hybrid,
    )

    payload = {
        "image_path": image_path,
        "n_trials": int(n_trials),
        "seed": int(seed),
        "preprocess": {
            "epsilon": float(epsilon),
            "n_resample": int(n_resample),
            "K": int(K),
        },
        "best_score": float(best["score"]),
        "use_hybrid": bool(use_hybrid),
        "best_params": best["params"],
        "best_corner_idx": [int(i) for i in corner_idx],
        "best_run_total": int(debug_info.get("run_total", -1)),
        "top5": sorted(history, key=lambda x: x["score"])[:5],
    }

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return payload, img, gray, C_ccw, corner_idx, approx_corners, lines, edges, labels, debug_info


def adaptive_tune_candidate_params(
    image_path,
    n_trials=500,
    epsilon=2.5,
    n_resample=500,
    K=9,
    seed=42,
    output_json_path="candidate_tune_best_params.json",
    use_hybrid=True,
):
    """
    Adaptive 500-iteration tuning for candidate-start detection.
    Only updates two parameters each iteration:
      - candidate_xy_sim_diag_ratio
      - candidate_similar_run_len
    """
    img = cv.imread(image_path, cv.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {image_path}")

    gray, C_ccw = _preprocess_piece_from_image(
        img,
        epsilon=epsilon,
        n_resample=n_resample,
        K=K,
    )

    rng = np.random.default_rng(int(seed))
    ratio = 0.012
    run_len = 5
    step = 0.003

    best = {
        "trial": -1,
        "candidate_count": -1,
        "run_total": -1,
        "params": {
            "candidate_xy_sim_diag_ratio": float(ratio),
            "candidate_similar_run_len": int(run_len),
        },
    }
    first_found_trial = -1
    history = []
    t0 = time.time()

    for t in range(int(n_trials)):
        params = {
            "candidate_xy_sim_diag_ratio": float(np.clip(ratio, 0.003, 0.080)),
            "candidate_similar_run_len": int(np.clip(int(run_len), 3, 8)),
        }

        try:
            _, _, _, _, _, debug_info = _run_corner_detector_with_mode(
                C_ccw,
                params=params,
                use_hybrid=use_hybrid,
            )
        except Exception:
            debug_info = {}

        cand_idx = debug_info.get("candidate_start_idx_all", [])
        cand_count = int(len(cand_idx)) if cand_idx is not None else 0
        run_total = int(debug_info.get("run_total", -1))
        found = cand_count > 0

        if found and first_found_trial < 0:
            first_found_trial = int(t + 1)

        # Keep best by candidate count first, then prefer lower ratio and reasonable run_total.
        if (cand_count > int(best["candidate_count"])) or (
            cand_count == int(best["candidate_count"])
            and float(params["candidate_xy_sim_diag_ratio"]) < float(best["params"]["candidate_xy_sim_diag_ratio"])
        ):
            best = {
                "trial": int(t + 1),
                "candidate_count": int(cand_count),
                "run_total": int(run_total),
                "params": dict(params),
            }

        history.append(
            {
                "trial": int(t + 1),
                "candidate_count": int(cand_count),
                "run_total": int(run_total),
                "params": dict(params),
            }
        )

        # Adaptive update each iteration.
        if cand_count == 0:
            ratio += step
            if ratio >= 0.075:
                ratio = 0.010
                run_len = max(3, int(run_len) - 1)
        elif cand_count <= 2:
            ratio += 0.0015
        elif cand_count >= 20:
            ratio -= 0.0015
            run_len = min(8, int(run_len) + 1)
        else:
            ratio += float(rng.normal(0.0, max(0.0005, 0.30 * step)))
            if ((t + 1) % 40) == 0:
                run_len = int(np.clip(run_len + int(rng.integers(-1, 2)), 3, 8))

        ratio = float(np.clip(ratio, 0.003, 0.080))
        step = max(0.0006, 0.995 * float(step))

        if ((t + 1) % 50) == 0 or (t + 1) == int(n_trials):
            elapsed = time.time() - t0
            print(
                f"[cand-tune] {t+1}/{n_trials} "
                f"best_candidates={best['candidate_count']} "
                f"best_trial={best['trial']} "
                f"first_found={first_found_trial} "
                f"elapsed={elapsed:.1f}s"
            )

    payload = {
        "image_path": image_path,
        "n_trials": int(n_trials),
        "seed": int(seed),
        "use_hybrid": bool(use_hybrid),
        "best_trial": int(best["trial"]),
        "best_candidate_count": int(best["candidate_count"]),
        "best_run_total": int(best["run_total"]),
        "best_params": dict(best["params"]),
        "first_found_trial": int(first_found_trial),
        "top5_by_candidates": sorted(history, key=lambda x: (x["candidate_count"], -x["trial"]), reverse=True)[:5],
    }

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return payload


# ---------------------------------------------------------------------------
# 14. Image loader and synthetic fallback
# ---------------------------------------------------------------------------
def load_or_synthesize():
    """
    Load IMG_PATH if provided. If IMG_PATH is None, generate a synthetic
    puzzle-like shape on a white background.
    """
    if IMG_PATH is not None:
        img = cv.imread(IMG_PATH, cv.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Failed to read image at IMG_PATH='{IMG_PATH}'.")
        return img

    # Synthetic fallback image.
    H, W = 512, 512
    img = np.full((H, W, 3), 255, np.uint8)
    pts = np.array([[150, 150], [360, 150], [380, 240], [360, 330], [150, 330], [130, 240]], dtype=np.int32)
    cv.fillPoly(img, [pts], (80, 80, 80))
    cv.circle(img, (380, 240), 35, (80, 80, 80), -1)
    noise = np.random.normal(0, 3, (H, W, 1)).astype(np.float32)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    img = cv.GaussianBlur(img, (3, 3), 0.8)
    return img


# ---------------------------------------------------------------------------
# 15. End-to-end preprocessing for a single puzzle piece
# ---------------------------------------------------------------------------
def process_single_piece(
    epsilon=2.5,
    n_resample=500,
    K=9,
    piece_id="piece_000",
    edge_samples=200,
    edge_json_path=None,
    show_debug_plot=True,
    contour_points_json_path=None,
    contour_origin_mode="image_top_left",
    detector_kwargs=None,
    print_tab_notch_count=False,
    use_hybrid=True,
):
    """
    Full pipeline:
    1) image loading
    2) mask and contour extraction
    3) contour resampling and tube smoothing
    4) corner detection and edge segmentation
    5) visualization

    Returns
    -------
    img, gray, contour_rs, contour_sm, corner_idx, edges
    """
    # Stage 1: contour extraction and smoothing.
    img = load_or_synthesize()
    gray = to_gray(img)
    mask = otsu_mask(gray)
    cnt = largest_contour(mask)
    if cnt is None:
        raise RuntimeError("No contour found. Check background or thresholding.")
    contour_rs = resample_contour(cnt, n_samples=n_resample, closed=True)
    _, nrm = estimate_tangent_normals(contour_rs)
    contour_sm = tube_shortest_path_smoothing(contour_rs, nrm, epsilon=epsilon, K=K)
    # Unused for current workflow; keep for later debugging.
    # visualize_results(gray, contour_rs, contour_sm, title_prefix="Single Piece")

    # Stage 2: corner detection and edge segmentation.
    C_ccw = ensure_ccw(contour_sm)
    if bool(use_hybrid):
        corner_idx, approx_corners, lines, edges, labels, debug_info = find_corners_hybrid(
            C_ccw,
            return_debug=True,
            **(detector_kwargs or {}),
        )
    else:
        corner_idx, approx_corners, lines, edges, labels, debug_info = find_corners_by_dominant_edges(
            C_ccw,
            return_debug=True,
            **(detector_kwargs or {}),
        )
    if bool(print_tab_notch_count):
        run_total = int(debug_info.get("run_total", 0))
        run_per_seg = debug_info.get("run_count_per_seg", [])
        piece_type = debug_info.get("piece_type", "unknown")
        cand_n = len(debug_info.get("candidate_start_idx_all", []))
        final_n = len(debug_info.get("final_start_idx_all", []))
        run_for_type = int(debug_info.get("run_total_for_type", -1))
        run_after_type = int(debug_info.get("run_total_after_type", -1))
        target_by_type = int(debug_info.get("target_runs_by_type", -1))
        n_straight = int(debug_info.get("n_straight", -1))
        global_before_type = int(debug_info.get("global_run_total_before_type", -1))
        print(f"[debug] piece_type={piece_type}")
        print(f"[debug] n_straight={n_straight}")
        print(f"[debug] gate1_count={len(debug_info.get('gate1_start_idx_all', []))}")
        print(f"[debug] gate2_count={len(debug_info.get('gate2_start_idx_all', []))}")
        print(f"[debug] candidate_count={cand_n}")
        print(f"[debug] final_start_count={final_n}")
        print(f"[debug] global_run_total_before_type={global_before_type}")
        print(f"[debug] run_total_for_type={run_for_type}")
        print(f"[debug] target_runs_by_type={target_by_type}")
        print(f"[debug] run_total_after_type={run_after_type}")
        print(f"[debug] tab/notch run_total={run_total}")
        print(f"[debug] run_count_per_seg={run_per_seg}")
        if "hybrid_selected" in debug_info:
            print(
                "[debug] hybrid selected="
                f"{debug_info.get('hybrid_selected')} "
                f"(enh={debug_info.get('hybrid_score_enhanced'):.4f}, "
                f"base={debug_info.get('hybrid_score_baseline'):.4f})"
            )

    # Unused for current workflow; keep for later debugging.
    # visualize_line_approximation(gray, C_ccw, lines, approx_corners, labels)

    # Unused for current workflow; keep for later debugging.
    # visualize_edges(gray, C_ccw, corner_idx, edges)

    # Debug plot: show 4 debug views together in one 2x2 figure.
    if show_debug_plot:
        visualize_debug_2x2(
            gray,
            C_ccw,
            piece_id=piece_id,
            coarse_curve=debug_info.get("coarse_curve", None),
            flatten_run_centers=debug_info.get("flatten_run_centers", []),
            sparse_K=debug_info.get("sparse_K", -1),
            sparse_gap=debug_info.get("sparse_gap", -1),
            tab_notch_points_ref=debug_info.get("tab_notch_points_ref", 40),
            coarse_idx=debug_info.get("coarse_idx", []),
            boundary_centers=debug_info.get("boundary_centers", []),
            corner_idx=debug_info.get("corner_idx_final", corner_idx),
            local_fits=debug_info.get("local_fits", []),
            intersections=debug_info.get("intersections", []),
        )
        visualize_start_points_2x2(
            gray,
            C_ccw,
            gate1_start_idx=debug_info.get("gate1_start_idx_all", []),
            gate2_start_idx=debug_info.get("gate2_start_idx_all", []),
            candidate_start_idx=debug_info.get("candidate_start_idx_all", []),
            final_start_idx=debug_info.get("final_start_idx_all", []),
            piece_id=piece_id,
        )

    # Optional: export edge representation for matching.
    if edge_json_path is not None:
        export_piece_edge_data_json(
            C_ccw=C_ccw,
            corner_idx=corner_idx,
            piece_id=piece_id,
            out_json_path=edge_json_path,
            M=edge_samples,
        )
    if contour_points_json_path is not None:
        export_contour_points_json(
            C_ccw=C_ccw,
            piece_id=piece_id,
            out_json_path=contour_points_json_path,
            origin_mode=contour_origin_mode,
        )

    return img, gray, contour_rs, contour_sm, corner_idx, edges


# ---------------------------------------------------------------------------
# Quick test entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    AUTO_TUNE = False
    AUTO_TUNE_TRIALS = 500
    AUTO_TUNE_JSON = "auto_tune_best_params.json"

    if AUTO_TUNE:
        if IMG_PATH is None:
            raise ValueError("AUTO_TUNE=True requires IMG_PATH to point to a real image file.")
        result, *_ = auto_tune_piece_parameters(
            image_path=IMG_PATH,
            n_trials=AUTO_TUNE_TRIALS,
            epsilon=2.5,
            n_resample=500,
            K=9,
            seed=42,
            output_json_path=AUTO_TUNE_JSON,
        )
        print("Auto-tune finished.")
        print("Best score:", result["best_score"])
        print("Best params:", result["best_params"])
        print("Saved:", AUTO_TUNE_JSON)

        img, gray, contour_rs, contour_sm, corner_idx, edges = process_single_piece(
            epsilon=2.5,
            n_resample=500,
            K=9,
            piece_id="piece_000",
            edge_samples=200,
            edge_json_path="piece_000_edges.json",
            show_debug_plot=False,
            detector_kwargs=result["best_params"],
        )
        print("Done. Contour points:", len(contour_sm))
        print("Corner indices:", corner_idx)
        print("Edge lengths:", [len(e) for e in edges])
        print("Edge JSON export: piece_000_edges.json")
    else:
        img, gray, contour_rs, contour_sm, corner_idx, edges = process_single_piece(
            epsilon=2.5,
            n_resample=500,
            K=9,
            piece_id="piece_000",
            edge_samples=200,
            edge_json_path="piece_000_edges.json",
            # Unused for current workflow; keep for later debugging/export.
            # contour_points_json_path="piece_000_contour_points.json",
            # contour_origin_mode="image_top_left",
            print_tab_notch_count=True,
        )
        print("Done. Contour points:", len(contour_sm))
        print("Corner indices:", corner_idx)
        print("Edge lengths:", [len(e) for e in edges])
        print("Edge JSON export: piece_000_edges.json")
