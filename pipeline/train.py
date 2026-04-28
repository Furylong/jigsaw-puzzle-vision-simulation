import itertools
import json
from datetime import datetime
from pathlib import Path

import cv2 as cv
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


REPO_ROOT = Path(__file__).resolve().parent.parent


def resolve_repo_path(path: Path | str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def ensure_ccw(contour_xy: np.ndarray) -> np.ndarray:
    c = np.asarray(contour_xy, dtype=np.float64)
    x = c[:, 0]
    y = c[:, 1]
    area2 = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return c if area2 > 0.0 else c[::-1].copy()


def preprocess_to_contour(image_path: Path) -> np.ndarray:
    img = cv.imread(str(image_path), cv.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {image_path}")
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    blur = cv.GaussianBlur(gray, (5, 5), 0)
    _, th = cv.threshold(blur, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    m1 = th
    m2 = cv.bitwise_not(th)
    fg1 = gray[m1 == 255]
    fg2 = gray[m2 == 255]
    mean1 = float(fg1.mean()) if fg1.size else 255.0
    mean2 = float(fg2.mean()) if fg2.size else 255.0
    mask = m2 if mean2 < mean1 else m1
    k = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, k, iterations=1)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, k, iterations=1)
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    if not contours:
        raise RuntimeError(f"No contour found for image: {image_path}")
    c = max(contours, key=cv.contourArea)
    contour = c[:, 0, :].astype(np.float64)
    return ensure_ccw(contour)


def load_contour_from_record(item: dict) -> np.ndarray:
    cache_path = resolve_repo_path(item.get("contour_cache_path", ""))
    if cache_path.exists():
        data = np.load(str(cache_path))
        return ensure_ccw(data["contour"].astype(np.float64))
    image_path = resolve_repo_path(item["image_path"])
    return preprocess_to_contour(image_path)


def nearest_indices_from_points(contour: np.ndarray, points_xy: np.ndarray) -> list[int]:
    out = []
    used = set()
    pts = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    for p in pts:
        d2 = np.sum((contour - p[None, :]) ** 2, axis=1)
        for j in np.argsort(d2):
            jj = int(j)
            if jj not in used:
                out.append(jj)
                used.add(jj)
                break
    return sorted(out)


def cyclic_distance(i: int, j: int, n: int) -> int:
    d = abs(int(i) - int(j))
    return min(d, n - d)


def wide_turning_angle(curve: np.ndarray, w: int) -> np.ndarray:
    prev = np.roll(curve, int(w), axis=0)
    nxt = np.roll(curve, -int(w), axis=0)
    v1 = curve - prev
    v2 = nxt - curve
    cross = np.abs(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0])
    dot = np.sum(v1 * v2, axis=1)
    return np.arctan2(cross, dot)


def signed_curvature(curve: np.ndarray, w: int = 1) -> np.ndarray:
    c = np.asarray(curve, dtype=np.float64)
    p0 = np.roll(c, int(w), axis=0)
    p1 = c
    p2 = np.roll(c, -int(w), axis=0)
    v1 = p1 - p0
    v2 = p2 - p1
    cross = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
    dot = np.sum(v1 * v2, axis=1)
    return np.arctan2(cross, dot)


def unit_tangent(curve: np.ndarray, w: int) -> np.ndarray:
    c = np.asarray(curve, dtype=np.float64)
    v = np.roll(c, -int(w), axis=0) - np.roll(c, int(w), axis=0)
    n = np.linalg.norm(v, axis=1, keepdims=True) + 1e-12
    return v / n


def contour_features(contour: np.ndarray) -> np.ndarray:
    c = ensure_ccw(np.asarray(contour, dtype=np.float64))
    n = len(c)
    if n < 20:
        raise ValueError("Contour too short for feature extraction.")

    mn = np.min(c, axis=0)
    mx = np.max(c, axis=0)
    ctr = 0.5 * (mn + mx)
    diag = float(np.linalg.norm(mx - mn)) + 1e-9
    xy = (c - ctr[None, :]) / diag

    centroid = np.mean(c, axis=0)
    radial = np.linalg.norm(c - centroid[None, :], axis=1) / diag

    t1 = unit_tangent(c, 1)
    t4 = unit_tangent(c, max(2, int(0.01 * n)))

    k1 = signed_curvature(c, 1)
    k4 = signed_curvature(c, max(2, int(0.01 * n)))
    k1_abs = np.abs(k1)
    k4_abs = np.abs(k4)

    turn_w = int(np.clip(0.04 * n, 8, 80))
    turn = wide_turning_angle(c, turn_w)
    turn_norm = turn / (float(np.max(turn)) + 1e-12)

    c32 = c.astype(np.float32).reshape(-1, 1, 2)
    rect = cv.minAreaRect(c32)
    box = cv.boxPoints(rect).astype(np.float64)
    e1 = box[1] - box[0]
    e2 = box[2] - box[1]
    if np.linalg.norm(e1) < 1e-9 or np.linalg.norm(e2) < 1e-9:
        du = np.array([1.0, 0.0], dtype=np.float64)
        dv = np.array([0.0, 1.0], dtype=np.float64)
    else:
        du = e1 / (np.linalg.norm(e1) + 1e-12)
        dv = e2 / (np.linalg.norm(e2) + 1e-12)
    proj = c - np.mean(c, axis=0)[None, :]
    u = (proj @ du) / diag
    v = (proj @ dv) / diag

    feat = np.column_stack(
        [
            xy[:, 0],
            xy[:, 1],
            np.abs(xy[:, 0]),
            np.abs(xy[:, 1]),
            radial,
            t1[:, 0],
            t1[:, 1],
            t4[:, 0],
            t4[:, 1],
            k1,
            k4,
            k1_abs,
            k4_abs,
            turn_norm,
            u,
            v,
            np.abs(u),
            np.abs(v),
        ]
    ).astype(np.float32)
    return feat


def fallback_corners_by_min_area_rect(contour: np.ndarray) -> list[int]:
    c = ensure_ccw(np.asarray(contour, dtype=np.float64))
    rect = cv.minAreaRect(c.astype(np.float32).reshape(-1, 1, 2))
    box = cv.boxPoints(rect).astype(np.float64)
    idx = []
    used = set()
    for b in box:
        d2 = np.sum((c - b[None, :]) ** 2, axis=1)
        for j in np.argsort(d2):
            jj = int(j)
            if jj not in used:
                idx.append(jj)
                used.add(jj)
                break
    return sorted(idx)


def corner_gaps(idx4: list[int], n: int) -> np.ndarray:
    idx = sorted([int(i) % n for i in idx4])
    g = []
    for a, b in zip(idx, idx[1:] + [idx[0] + n]):
        g.append(int(b - a))
    return np.asarray(g, dtype=np.float64)


def local_maxima_1d(scores: np.ndarray, radius: int) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64)
    keep = np.ones(len(s), dtype=bool)
    for r in range(1, int(radius) + 1):
        keep &= s >= np.roll(s, r)
        keep &= s >= np.roll(s, -r)
    return np.where(keep)[0]


def decode_four_corners(contour: np.ndarray, prob: np.ndarray) -> list[int]:
    c = ensure_ccw(np.asarray(contour, dtype=np.float64))
    p = np.asarray(prob, dtype=np.float64).reshape(-1)
    n = len(c)
    if len(p) != n:
        raise ValueError("Probability length must match contour length.")

    turn = wide_turning_angle(c, int(np.clip(0.04 * n, 8, 80)))
    turn_norm = turn / (float(np.max(turn)) + 1e-12)
    score_pt = 0.80 * p + 0.20 * turn_norm

    cand = local_maxima_1d(score_pt, radius=max(6, int(0.012 * n)))
    if len(cand) < 12:
        cand = np.argsort(score_pt)[::-1][: min(40, n)]
    else:
        cand = cand[np.argsort(score_pt[cand])[::-1]]
    cand = cand[: min(32, len(cand))]

    target = float(n) / 4.0
    min_gap = max(8, int(0.08 * n))

    best = None
    best_sc = -1e18
    for comb in itertools.combinations([int(i) for i in cand], 4):
        gaps = corner_gaps(list(comb), n)
        if np.any(gaps < min_gap):
            continue
        gap_dev = float(np.mean(np.abs(gaps - target)) / (target + 1e-9))
        gap_cv = float(np.std(gaps) / (target + 1e-9))
        pp = np.asarray(comb, dtype=np.int32)
        p_sc = float(np.mean(np.log(np.clip(p[pp], 1e-6, 1.0))))
        t_sc = float(np.mean(turn_norm[pp]))
        sc = 2.3 * p_sc + 0.9 * t_sc - 1.4 * gap_dev - 0.8 * gap_cv
        if sc > best_sc:
            best_sc = sc
            best = list(comb)

    if best is None:
        return fallback_corners_by_min_area_rect(c)
    return sorted([int(i) % n for i in best])


def best_corner_match_dists(pred_pts: np.ndarray, gt_pts: np.ndarray) -> np.ndarray:
    p = np.asarray(pred_pts, dtype=np.float64).reshape(4, 2)
    g = np.asarray(gt_pts, dtype=np.float64).reshape(4, 2)
    best = None
    best_mean = float("inf")
    for rev in [False, True]:
        seq = p.copy() if not rev else p[::-1].copy()
        for sh in range(4):
            cand = np.roll(seq, -sh, axis=0)
            d = np.linalg.norm(cand - g, axis=1)
            dm = float(np.mean(d))
            if dm < best_mean:
                best_mean = dm
                best = d
    return best


def build_train_samples(
    items: list[dict],
    pos_radius: int,
    neg_ratio: int,
    rng: np.random.Generator,
):
    X_list = []
    y_list = []
    for item in items:
        contour = load_contour_from_record(item)
        gt_points = np.asarray(item["corner_points_xy_gt"], dtype=np.float64).reshape(4, 2)
        gt_idx = nearest_indices_from_points(contour, gt_points)
        n = len(contour)

        y = np.zeros(n, dtype=np.int32)
        for i in gt_idx:
            for k in range(-int(pos_radius), int(pos_radius) + 1):
                y[(i + k) % n] = 1

        X = contour_features(contour)
        pos = np.where(y == 1)[0]
        neg = np.where(y == 0)[0]
        if len(pos) == 0:
            continue
        n_neg_keep = min(len(neg), int(neg_ratio) * len(pos))
        neg_keep = rng.choice(neg, size=n_neg_keep, replace=False) if n_neg_keep > 0 else np.array([], dtype=np.int32)
        keep = np.concatenate([pos, neg_keep])
        X_list.append(X[keep])
        y_list.append(y[keep])

    if not X_list:
        raise RuntimeError("No valid training samples were built.")
    X_all = np.vstack(X_list).astype(np.float32)
    y_all = np.concatenate(y_list).astype(np.int32)
    return X_all, y_all


def _draw_corner_panel(
    image_bgr: np.ndarray,
    contour: np.ndarray,
    corner_idx: list[int],
    title: str,
    corner_color_bgr=(0, 255, 255),
) -> np.ndarray:
    canvas = image_bgr.copy()
    c_int = np.round(contour).astype(np.int32).reshape(-1, 1, 2)
    cv.polylines(canvas, [c_int], isClosed=True, color=(255, 220, 0), thickness=2, lineType=cv.LINE_AA)
    ids = [int(i) for i in corner_idx]
    pts = contour[np.asarray(ids, dtype=np.int32)]
    for k, (x, y) in enumerate(pts):
        p = (int(round(float(x))), int(round(float(y))))
        cv.circle(canvas, p, 10, corner_color_bgr, -1, lineType=cv.LINE_AA)
        cv.circle(canvas, p, 10, (0, 0, 0), 2, lineType=cv.LINE_AA)
        cv.putText(canvas, str(k), (p[0] + 6, p[1] - 6), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv.LINE_AA)
    cv.putText(canvas, title, (14, 30), cv.FONT_HERSHEY_SIMPLEX, 0.9, (235, 235, 235), 2, cv.LINE_AA)
    return canvas


def _safe_base_name(item: dict, fallback: str) -> str:
    p = item.get("image_path", "")
    try:
        return Path(p).stem if p else fallback
    except Exception:
        return fallback


def evaluate_on_items(model, items: list[dict], compare_out_dir: Path | None = None) -> tuple[dict, list[dict]]:
    mean_dists = []
    max_dists = []
    ok5 = 0
    ok8 = 0
    ok10 = 0
    details = []
    if compare_out_dir is not None:
        compare_out_dir.mkdir(parents=True, exist_ok=True)

    for item in items:
        contour = load_contour_from_record(item)
        gt_points = np.asarray(item["corner_points_xy_gt"], dtype=np.float64).reshape(4, 2)
        gt_idx = nearest_indices_from_points(contour, gt_points)
        gt_pts = contour[np.asarray(gt_idx, dtype=np.int32)]

        X = contour_features(contour)
        prob = model.predict_proba(X)[:, 1]
        pred_idx = decode_four_corners(contour, prob)
        pred_pts = contour[np.asarray(pred_idx, dtype=np.int32)]

        d = best_corner_match_dists(pred_pts, gt_pts)
        d_mean = float(np.mean(d))
        d_max = float(np.max(d))
        mean_dists.append(float(np.mean(d)))
        max_dists.append(float(np.max(d)))
        if np.max(d) <= 5.0:
            ok5 += 1
        if np.max(d) <= 8.0:
            ok8 += 1
        if np.max(d) <= 10.0:
            ok10 += 1
        details.append(
            {
                "image_path": str(item.get("image_path", "")),
                "mean_error_px": d_mean,
                "max_error_px": d_max,
                "gt_indices": [int(x) for x in gt_idx],
                "pred_indices": [int(x) for x in pred_idx],
            }
        )

        if compare_out_dir is not None:
            img_path = resolve_repo_path(item.get("image_path", ""))
            img = cv.imread(str(img_path), cv.IMREAD_COLOR) if img_path.exists() else None
            if img is None:
                mn = np.floor(np.min(contour, axis=0)).astype(np.int32)
                mx = np.ceil(np.max(contour, axis=0)).astype(np.int32)
                h = int(max(80, mx[1] - mn[1] + 40))
                w = int(max(80, mx[0] - mn[0] + 40))
                img = np.full((h, w, 3), 30, dtype=np.uint8)
            left = _draw_corner_panel(img, contour, gt_idx, "GT Annotation", corner_color_bgr=(0, 255, 255))
            right = _draw_corner_panel(img, contour, pred_idx, "Model Prediction", corner_color_bgr=(0, 220, 80))
            line_y = 58
            txt = f"mean_err={d_mean:.2f}px  max_err={d_max:.2f}px"
            cv.putText(right, txt, (14, line_y), cv.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 2, cv.LINE_AA)
            pair = np.hstack([left, right])
            base = _safe_base_name(item, f"sample_{len(mean_dists):04d}")
            out_img = compare_out_dir / f"{base}_gt_vs_pred.png"
            cv.imwrite(str(out_img), pair)

    m = len(items)
    summary = {
        "num_images": m,
        "mean_corner_error_px": float(np.mean(mean_dists)) if m else None,
        "median_corner_error_px": float(np.median(mean_dists)) if m else None,
        "mean_max_corner_error_px": float(np.mean(max_dists)) if m else None,
        "success_all4_at_5px": float(ok5 / m) if m else None,
        "success_all4_at_8px": float(ok8 / m) if m else None,
        "success_all4_at_10px": float(ok10 / m) if m else None,
    }
    return summary, details


def main():
    # ===== Editable config =====
    ANNOTATIONS_JSON = "puzzle_sources/corner_training/annotations_640.json"
    MODEL_OUT = "models/corner_model_640.pkl"
    VAL_COMPARE_DIR = "puzzle_sources/corner_training/val_gt_vs_pred_1x2"
    SAVE_VAL_COMPARE = True
    VAL_RANKING_JSON = "puzzle_sources/corner_training/val_error_ranking.json"
    TOPK_PRINT = 15
    SEED = 42
    VAL_RATIO = 0.2
    POS_RADIUS = 2
    NEG_RATIO = 20
    MAX_ITER = 350
    # ===========================

    ann_path = resolve_repo_path(ANNOTATIONS_JSON)
    if not ann_path.exists():
        raise FileNotFoundError(f"Annotation file not found: {ann_path}")

    with open(ann_path, "r", encoding="utf-8-sig") as f:
        payload = json.load(f)
    items = [it for it in payload.get("items", []) if len(it.get("corner_points_xy_gt", [])) == 4]
    if len(items) < 20:
        raise RuntimeError(f"Too few annotated images for training: {len(items)}")

    rng = np.random.default_rng(int(SEED))
    order = rng.permutation(len(items))
    val_n = max(1, int(round(float(VAL_RATIO) * len(items))))
    val_idx = set(order[:val_n].tolist())
    train_items = [items[i] for i in range(len(items)) if i not in val_idx]
    val_items = [items[i] for i in range(len(items)) if i in val_idx]

    print(f"Training images: {len(train_items)} | Validation images: {len(val_items)}")
    X_train, y_train = build_train_samples(
        train_items,
        pos_radius=int(POS_RADIUS),
        neg_ratio=int(NEG_RATIO),
        rng=rng,
    )
    pos_count = int(np.sum(y_train == 1))
    neg_count = int(np.sum(y_train == 0))
    pos_w = max(1.0, float(neg_count) / max(1.0, float(pos_count)))
    sample_weight = np.where(y_train == 1, pos_w, 1.0).astype(np.float32)

    model = HistGradientBoostingClassifier(
        loss="log_loss",
        learning_rate=0.05,
        max_depth=8,
        max_iter=int(MAX_ITER),
        min_samples_leaf=40,
        l2_regularization=1.0,
        random_state=int(SEED),
        verbose=0,
    )
    model.fit(X_train, y_train, sample_weight=sample_weight)

    compare_dir = resolve_repo_path(VAL_COMPARE_DIR) if SAVE_VAL_COMPARE else None
    metrics, val_details = evaluate_on_items(model, val_items, compare_out_dir=compare_dir)
    print("Validation metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    if compare_dir is not None:
        print(f"Saved 1x2 GT-vs-Pred images: {compare_dir.resolve()}")

    # Save and print validation worst-case ranking.
    val_sorted = sorted(val_details, key=lambda x: float(x.get("max_error_px", 0.0)), reverse=True)
    ranking_path = resolve_repo_path(VAL_RANKING_JSON)
    with open(ranking_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "num_validation_images": len(val_sorted),
                "sorted_by": "max_error_px_desc",
                "items": val_sorted,
            },
            f,
            indent=2,
        )
    print(f"Saved validation ranking: {ranking_path.resolve()}")
    print(f"Top {min(TOPK_PRINT, len(val_sorted))} worst validation images:")
    for i, it in enumerate(val_sorted[: int(max(1, TOPK_PRINT))], start=1):
        name = Path(it.get("image_path", f"item_{i}")).name
        print(
            f"  {i:02d}. {name} | max_err={float(it.get('max_error_px', 0.0)):.3f}px "
            f"| mean_err={float(it.get('mean_error_px', 0.0)):.3f}px"
        )

    bundle = {
        "model_type": "HistGradientBoostingClassifier",
        "model": model,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "train_config": {
            "seed": int(SEED),
            "val_ratio": float(VAL_RATIO),
            "pos_radius": int(POS_RADIUS),
            "neg_ratio": int(NEG_RATIO),
            "max_iter": int(MAX_ITER),
        },
        "feature_config": {
            "version": "v1_contour_point_features",
            "num_features": int(X_train.shape[1]),
        },
        "decode_config": {
            "version": "v1_global_combination",
        },
        "validation_metrics": metrics,
        "validation_compare_dir": str(compare_dir.resolve()) if compare_dir is not None else None,
        "validation_ranking_json": str(ranking_path.resolve()),
    }
    out_path = resolve_repo_path(MODEL_OUT)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, str(out_path))
    print(f"Saved model: {out_path.resolve()}")


if __name__ == "__main__":
    main()
