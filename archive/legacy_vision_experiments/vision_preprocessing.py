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
from pathlib import Path

# ---------------------------------------------------------------------------
# Legacy single-image path (used only if process_single_piece(image_path=None))
# Batch entrypoint uses INPUT_PATH in __main__ instead.
# ---------------------------------------------------------------------------
IMG_PATH = None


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
def visualize_results(
    img,
    contour_raw,
    contour_smooth,
    title_prefix="Puzzle Piece",
    save_path=None,
    show=True,
):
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
    _save_or_show_current_figure(save_path=save_path, show=show)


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
    """Fit one segment with PCA/SVD line model. Return (centroid, unit_dir)."""
    c = pts.mean(axis=0)
    _, _, Vt = np.linalg.svd(pts - c, full_matrices=False)
    d = Vt[0]
    return c, d / (np.linalg.norm(d) + 1e-9)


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
    """Least-squares intersection of lines p1+t*d1 and p2+s*d2 in 2D."""
    A = np.stack([d1, -d2], axis=1)
    b = p2 - p1
    try:
        t = np.linalg.lstsq(A, b, rcond=None)[0][0]
    except np.linalg.LinAlgError:
        t = 0.0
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
    smooth_sigma=3.0,
    proj_w=60,
    ransac_distance_threshold=3.0,
    ransac_max_iterations=200,
    ransac_min_inlier_ratio=0.55,
    local_refine_w=25,
    local_refine_proj_w=50,
    merge_residual_weight=0.5,
    corner_straightness_weight=6.0,
    corner_curvature_quantile=0.90,
    corner_min_curvature_ratio=0.20,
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
    kappa_abs = np.abs(_discrete_curvature(C))
    curv_scale = float(np.quantile(kappa_abs, corner_curvature_quantile))
    curv_scale = max(curv_scale, 1e-9)
    curv_floor = float(corner_min_curvature_ratio) * curv_scale

    def _straightness_penalty(ids):
        """
        Penalize very straight locations (low curvature) to avoid corners drifting
        to long straight mid-edge regions.
        """
        kc = kappa_abs[np.asarray(ids, dtype=np.int32)]
        return 1.0 - np.clip(kc / curv_scale, 0.0, 1.0)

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

    # 6) Project intersections back to contour:
    #    use boundary centers as local anchors, and pick corners by
    #    minimizing two-line distance + straightness penalty under
    #    a minimum-curvature candidate gate.
    boundary_centers = [int(segs[(k + 1) % n_corners][0]) for k in range(n_corners)]
    corner_idx = []
    for k in range(n_corners):
        ids = _wrap_window_indices(boundary_centers[k], proj_w, N)
        pts = C[ids]
        d1_sq = _point_line_distance_sq(pts, lines[k][0], lines[k][1])
        d2_sq = _point_line_distance_sq(pts, lines[(k + 1) % n_corners][0], lines[(k + 1) % n_corners][1])
        sp = _straightness_penalty(ids)
        score = d1_sq + d2_sq + float(corner_straightness_weight) * sp
        kc = kappa_abs[np.asarray(ids, dtype=np.int32)]
        valid = kc >= curv_floor
        if np.any(valid):
            idx_valid = np.flatnonzero(valid)
            j = int(idx_valid[np.argmin(score[idx_valid])])
        else:
            j = int(np.argmax(kc))
        corner_idx.append(int(ids[j]))

    # Ensure exactly 4 unique corner indices.
    corner_idx = sorted({int(i) % N for i in corner_idx})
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
        d = np.array(
            [np.min(np.sum((approx_corners - C[i]) ** 2, axis=1)) for i in corner_idx],
            dtype=np.float64,
        )
        keep = np.argsort(d)[:n_corners]
        corner_idx = [corner_idx[i] for i in keep]
    corner_idx = sorted(corner_idx)

    # 7) Global -> local refinement:
    #    around each current corner i0, fit two local lines (left/right),
    #    intersect them, then re-project by minimizing score = d1^2 + d2^2.
    refined_idx = []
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
        _ = _intersect2d(pL, dL, pR, dR)

        cand_ids = _wrap_window_indices(i0, int(local_refine_proj_w), N)
        cand_pts = C[cand_ids]
        d1_sq = _point_line_distance_sq(cand_pts, pL, dL)
        d2_sq = _point_line_distance_sq(cand_pts, pR, dR)
        sp = _straightness_penalty(cand_ids)
        score = d1_sq + d2_sq + float(corner_straightness_weight) * sp
        kc = kappa_abs[np.asarray(cand_ids, dtype=np.int32)]
        valid = kc >= curv_floor
        if np.any(valid):
            idx_valid = np.flatnonzero(valid)
            j = int(idx_valid[np.argmin(score[idx_valid])])
        else:
            j = int(np.argmax(kc))
        refined_idx.append(int(cand_ids[j]))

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
    save_path=None,
    show=True,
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
    _save_or_show_current_figure(save_path=save_path, show=show)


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
def visualize_edges(
    img,
    curve,
    corner_idx,
    edges,
    title="Puzzle Piece: 4 edges",
    save_path=None,
    show=True,
):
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
    _save_or_show_current_figure(save_path=save_path, show=show)


def _save_or_show_current_figure(save_path=None, show=True):
    """Save current Matplotlib figure and optionally show it."""
    if save_path is not None:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(str(p), dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close()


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


# ---------------------------------------------------------------------------
# 14. Image loader and synthetic fallback
# ---------------------------------------------------------------------------
def load_or_synthesize(image_path=None):
    """
    Load image_path (or IMG_PATH) if provided. If both are None, generate a synthetic
    puzzle-like shape on a white background.
    """
    path = image_path if image_path is not None else IMG_PATH
    if path is not None:
        img = cv.imread(str(path), cv.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Failed to read image at path='{path}'.")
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
    image_path=None,
    corner_plot_path=None,
    show_plots=False,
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
    img = load_or_synthesize(image_path=image_path)
    gray = to_gray(img)
    mask = otsu_mask(gray)
    cnt = largest_contour(mask)
    if cnt is None:
        raise RuntimeError("No contour found. Check background or thresholding.")
    contour_rs = resample_contour(cnt, n_samples=n_resample, closed=True)
    _, nrm = estimate_tangent_normals(contour_rs)
    contour_sm = tube_shortest_path_smoothing(contour_rs, nrm, epsilon=epsilon, K=K)
    visualize_results(
        gray,
        contour_rs,
        contour_sm,
        title_prefix=f"Single Piece ({piece_id})",
        save_path=None,
        show=show_plots,
    )

    # Stage 2: corner detection and edge segmentation.
    C_ccw = ensure_ccw(contour_sm)
    corner_idx, approx_corners, lines, edges, labels = find_corners_by_dominant_edges(
        C_ccw
    )

    # Plot 1: fitted lines and virtual corners.
    visualize_line_approximation(
        gray,
        C_ccw,
        lines,
        approx_corners,
        labels,
        title=f"Side approximation ({piece_id})",
        save_path=None,
        show=show_plots,
    )

    # Plot 2: segmented edges and corner markers.
    visualize_edges(
        gray,
        C_ccw,
        corner_idx,
        edges,
        title=f"Puzzle Piece: 4 edges ({piece_id})",
        save_path=corner_plot_path,
        show=show_plots,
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

    return img, gray, contour_rs, contour_sm, corner_idx, edges


def _collect_input_images(input_path):
    """
    Collect input image paths from a single file or directory.
    Supports .jpg/.jpeg (case-insensitive).
    """
    p = Path(input_path)
    if p.is_file():
        return [p]
    if not p.is_dir():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    exts = ["*.jpg", "*.jpeg", "*.JPG", "*.JPEG"]
    images = []
    for ext in exts:
        images.extend(p.glob(ext))
    images = sorted(images)
    if len(images) == 0:
        raise FileNotFoundError(f"No JPG/JPEG images found under: {input_path}")
    return images


def process_piece_images(
    input_path,
    corner_output_dir="corner_images",
    json_output_dir="edge_json",
    epsilon=2.5,
    n_resample=500,
    K=9,
    edge_samples=200,
    show_plots=False,
):
    """
    Process one image or a directory of images.
    Outputs:
      - corner_output_dir: saved final corner/edge plot for each piece
      - json_output_dir  : edge JSON for each piece
    """
    image_paths = _collect_input_images(input_path)
    corner_dir = Path(corner_output_dir)
    json_dir = Path(json_output_dir)
    corner_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for idx, img_path in enumerate(image_paths):
        piece_id = img_path.stem
        corner_plot_path = corner_dir / f"{piece_id}_corners.png"
        json_path = json_dir / f"{piece_id}_edges.json"

        try:
            _, _, _, contour_sm, corner_idx, edges = process_single_piece(
                epsilon=epsilon,
                n_resample=n_resample,
                K=K,
                piece_id=piece_id,
                edge_samples=edge_samples,
                edge_json_path=str(json_path),
                image_path=str(img_path),
                corner_plot_path=str(corner_plot_path),
                show_plots=show_plots,
            )
            results.append(
                {
                    "piece_id": piece_id,
                    "image_path": str(img_path),
                    "corner_plot_path": str(corner_plot_path),
                    "json_path": str(json_path),
                    "n_contour": int(len(contour_sm)),
                    "corner_idx": [int(i) for i in corner_idx],
                    "edge_lengths": [int(len(e)) for e in edges],
                }
            )
            print(f"[{idx + 1}/{len(image_paths)}] OK: {img_path.name}")
        except Exception as e:
            print(f"[{idx + 1}/{len(image_paths)}] FAIL: {img_path.name} -> {e}")

    return results


# ---------------------------------------------------------------------------
# Quick test entry point
# ---------------------------------------------------------------------------
# if __name__ == "__main__":
#     # ----------------------- User Config -----------------------
#     # INPUT_PATH can be either:
#     #   1) a single JPG/JPEG file path
#     #   2) a directory containing multiple JPG/JPEG piece images
#     INPUT_PATH = r"puzzle_pieces_output3"
#     CORNER_OUTPUT_DIR = r"batch_puzzle/output_corner_images"
#     JSON_OUTPUT_DIR = r"batch_puzzle/output_edge_json"
#     # -----------------------------------------------------------

#     run_info = process_piece_images(
#         input_path=INPUT_PATH,
#         corner_output_dir=CORNER_OUTPUT_DIR,
#         json_output_dir=JSON_OUTPUT_DIR,
#         epsilon=2.5,
#         n_resample=500,
#         K=9,
#         edge_samples=200,
#         show_plots=False,  # keep visualization code, do not display during batch runs
#     )
#     print("Done. Processed pieces:", len(run_info))
#     print("Corner images dir:", CORNER_OUTPUT_DIR)
#     print("Edge JSON dir:", JSON_OUTPUT_DIR)

if __name__ == "__main__":
    process_single_piece(
        image_path=r"puzzle_pieces_output3\piece_003.jpg",  # 你的单张图
        piece_id="piece_001",
        edge_json_path=None,      # 不保存json
        corner_plot_path=None,    # 不保存角点图
        show_plots=True,          # 显示三张可视化
    )