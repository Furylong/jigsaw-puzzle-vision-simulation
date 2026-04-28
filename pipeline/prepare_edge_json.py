import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent


def resolve_repo_path(path: Path) -> Path:
    if path.is_absolute() or path.exists():
        return path
    candidate = REPO_ROOT / path
    return candidate if candidate.exists() else path


def repo_path(path: Path | str) -> str:
    p = resolve_repo_path(Path(path)).resolve()
    try:
        return p.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(p)


def ensure_ccw(contour_xy: np.ndarray) -> np.ndarray:
    c = np.asarray(contour_xy, dtype=np.float64)
    x = c[:, 0]
    y = c[:, 1]
    area2 = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return c if area2 > 0.0 else c[::-1].copy()


def natural_key(name: str):
    parts = re.split(r"(\d+)", name.lower())
    out = []
    for t in parts:
        out.append(int(t) if t.isdigit() else t)
    return out


def cyclic_indices_inclusive(start_idx: int, end_idx: int, n: int) -> list[int]:
    start = int(start_idx) % n
    end = int(end_idx) % n
    ids = [start]
    i = start
    while i != end:
        i = (i + 1) % n
        ids.append(i)
    return ids


def open_polyline_arclength(pts: np.ndarray) -> float:
    p = np.asarray(pts, dtype=np.float64)
    if len(p) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))


def resample_open_polyline(pts: np.ndarray, n_samples: int = 200) -> np.ndarray:
    p = np.asarray(pts, dtype=np.float64)
    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")
    if len(p) == 0:
        raise ValueError("Cannot resample an empty edge.")
    if len(p) == 1:
        return np.repeat(p, n_samples, axis=0)

    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(s[-1])
    if total <= 1e-12:
        return np.repeat(p[:1], n_samples, axis=0)

    si = np.linspace(0.0, total, int(n_samples), endpoint=True)
    x = np.interp(si, s, p[:, 0])
    y = np.interp(si, s, p[:, 1])
    return np.stack([x, y], axis=1)


def smooth_1d(x: np.ndarray, k: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    if len(arr) < 3:
        return arr.copy()
    kk = int(max(3, k))
    if kk % 2 == 0:
        kk += 1
    kk = min(kk, max(3, len(arr) - (1 - len(arr) % 2)))
    if kk <= 1:
        return arr.copy()
    win = np.hanning(kk)
    win /= float(np.sum(win))
    pad = kk // 2
    arr_pad = np.pad(arr, (pad, pad), mode="edge")
    return np.convolve(arr_pad, win, mode="valid")


def signed_distance_to_line(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    p = np.asarray(points, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64).reshape(2)
    b = np.asarray(b, dtype=np.float64).reshape(2)
    v = b - a
    vn = float(np.linalg.norm(v)) + 1e-12
    rel = p - a[None, :]
    cross = v[0] * rel[:, 1] - v[1] * rel[:, 0]
    return cross / vn


def normalize_edge_points(pts: np.ndarray, line_start: np.ndarray, line_end: np.ndarray) -> np.ndarray:
    p = np.asarray(pts, dtype=np.float64)
    a = np.asarray(line_start, dtype=np.float64).reshape(2)
    b = np.asarray(line_end, dtype=np.float64).reshape(2)
    v = b - a
    chord = float(np.linalg.norm(v))
    if chord <= 1e-9:
        chord = 1.0
    theta = float(np.arctan2(v[1], v[0]))
    ct = float(np.cos(-theta))
    st = float(np.sin(-theta))
    rel = p - a[None, :]
    rx = rel[:, 0] * ct - rel[:, 1] * st
    ry = rel[:, 0] * st + rel[:, 1] * ct
    out = np.stack([rx / chord, ry / chord], axis=1)
    return out


def classify_edge_type(
    contour: np.ndarray,
    edge_pts: np.ndarray,
    start_pt: np.ndarray,
    end_pt: np.ndarray,
    flat_threshold_px: float = 14.0,
    flat_threshold_norm: float = 0.02,
) -> dict:
    c = np.asarray(contour, dtype=np.float64)
    p = np.asarray(edge_pts, dtype=np.float64)
    a = np.asarray(start_pt, dtype=np.float64).reshape(2)
    b = np.asarray(end_pt, dtype=np.float64).reshape(2)
    centroid = np.mean(c, axis=0)

    chord = float(np.linalg.norm(b - a))
    line_dist = signed_distance_to_line(p, a, b)
    smooth_k = max(5, int(round(0.06 * len(p))))
    d = smooth_1d(line_dist, k=smooth_k)
    d_pos = float(np.max(d))
    d_neg = float(np.min(d))
    peak_idx = int(np.argmax(np.abs(d)))
    peak = float(d[peak_idx])
    peak_abs = abs(peak)

    centroid_dist = float(signed_distance_to_line(centroid.reshape(1, 2), a, b)[0])
    if abs(centroid_dist) < 1e-9:
        centroid_sign = 1.0
    else:
        centroid_sign = float(np.sign(centroid_dist))

    flat_thr = max(float(flat_threshold_px), float(flat_threshold_norm) * max(chord, 1.0))
    amp_norm = peak_abs / (max(chord, 1e-9))
    opp_abs = abs(d_neg) if peak >= 0.0 else abs(d_pos)
    dominance = (peak_abs - opp_abs) / (peak_abs + 1e-9)

    if peak_abs < flat_thr:
        edge_type = "flat"
        conf = float(np.clip((flat_thr - peak_abs) / (flat_thr + 1e-9), 0.0, 1.0))
    else:
        if dominance < 0.08:
            edge_type = "unknown"
            conf = float(np.clip(dominance / 0.08, 0.0, 1.0))
        else:
            same_side_as_centroid = (peak * centroid_sign) > 0.0
            edge_type = "blank" if same_side_as_centroid else "tab"
            amp_term = np.clip((peak_abs - flat_thr) / (2.0 * flat_thr + 1e-9), 0.0, 1.0)
            dom_term = np.clip((dominance - 0.08) / 0.42, 0.0, 1.0)
            conf = float(0.5 * amp_term + 0.5 * dom_term)

    return {
        "edge_type": edge_type,
        "edge_type_confidence": float(conf),
        "edge_peak_signed_px": float(peak),
        "edge_peak_abs_px": float(peak_abs),
        "edge_peak_abs_norm": float(amp_norm),
        "edge_flat_threshold_px": float(flat_thr),
        "edge_peak_dominance": float(dominance),
        "centroid_line_signed_px": float(centroid_dist),
    }


def compute_corner_length_quality(contour: np.ndarray, corner_idx: list[int]) -> dict:
    c = ensure_ccw(np.asarray(contour, dtype=np.float64))
    n = len(c)
    ids = sorted([int(i) % n for i in corner_idx])
    if len(set(ids)) != 4:
        return {
            "corner_quality_score": 0.0,
            "corner_quality_tag": "fail",
            "edge_arc_lengths": [],
            "edge_len_ratio_max_min": None,
            "edge_len_cv": None,
            "edge_len_rel_mean_abs_dev_to_quarter": None,
        }

    pairs = [(ids[0], ids[1]), (ids[1], ids[2]), (ids[2], ids[3]), (ids[3], ids[0])]
    lens = []
    for a, b in pairs:
        arc_ids = cyclic_indices_inclusive(a, b, n)
        arc_pts = c[np.asarray(arc_ids, dtype=np.int32)]
        lens.append(open_polyline_arclength(arc_pts))
    lens = np.asarray(lens, dtype=np.float64)
    mean_len = float(np.mean(lens)) + 1e-12
    ratio = float(np.max(lens) / (np.min(lens) + 1e-12))
    cv = float(np.std(lens) / mean_len)
    target = 0.25 * float(np.sum(lens)) + 1e-12
    rel_dev = float(np.mean(np.abs(lens - target) / target))

    p_ratio = np.clip((ratio - 1.45) / 1.25, 0.0, 1.0)
    p_cv = np.clip((cv - 0.12) / 0.35, 0.0, 1.0)
    p_dev = np.clip((rel_dev - 0.10) / 0.25, 0.0, 1.0)
    penalty = float(0.45 * p_ratio + 0.35 * p_cv + 0.20 * p_dev)
    score = float(np.clip(1.0 - penalty, 0.0, 1.0))

    if score >= 0.70:
        tag = "pass"
    elif score >= 0.45:
        tag = "warn"
    else:
        tag = "fail"

    return {
        "corner_quality_score": score,
        "corner_quality_tag": tag,
        "edge_arc_lengths": [float(v) for v in lens.tolist()],
        "edge_len_ratio_max_min": ratio,
        "edge_len_cv": cv,
        "edge_len_rel_mean_abs_dev_to_quarter": rel_dev,
    }


def infer_piece_tags(edge_types: list[str]) -> dict:
    flat_count = sum(1 for t in edge_types if t == "flat")
    unknown_count = sum(1 for t in edge_types if t == "unknown")
    if flat_count >= 1:
        group_tag = "boundary"
    else:
        group_tag = "interior"

    if flat_count == 2:
        piece_type = "corner"
    elif flat_count == 1:
        piece_type = "border"
    elif flat_count == 0:
        piece_type = "interior"
    else:
        piece_type = "irregular"

    confidence_tag = "low" if unknown_count >= 1 else "normal"
    return {
        "piece_group_tag": group_tag,
        "piece_type_tag": piece_type,
        "flat_edge_count": int(flat_count),
        "unknown_edge_count": int(unknown_count),
        "piece_type_confidence_tag": confidence_tag,
    }


def load_piece_list(corner_json_dir: Path) -> list[dict]:
    summary_path = corner_json_dir / "all_pieces_corner_summary.json"
    pieces = []
    if summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
        for it in summary.get("items", []):
            pjson = resolve_repo_path(Path(it.get("piece_json_path", "")))
            if pjson.exists():
                pieces.append(
                    {
                        "piece_order": int(it.get("piece_order", 0)),
                        "image_name": it.get("image_name", pjson.name),
                        "image_path": it.get("image_path", ""),
                        "piece_json_path": pjson,
                    }
                )
    if pieces:
        return sorted(pieces, key=lambda x: int(x.get("piece_order", 0)))

    for p in sorted(corner_json_dir.glob("*_corner.json"), key=lambda q: natural_key(q.name)):
        if p.name == "all_pieces_corner_summary.json":
            continue
        m = re.match(r"^(\d+)_", p.name)
        order = int(m.group(1)) if m else 0
        pieces.append(
            {
                "piece_order": order,
                "image_name": p.name,
                "image_path": "",
                "piece_json_path": p,
            }
        )
    return pieces


def process_one_piece(
    piece_meta: dict,
    trim_ratio_each_end: float,
    edge_samples: int,
) -> dict:
    pjson = Path(piece_meta["piece_json_path"])
    with open(pjson, "r", encoding="utf-8") as f:
        data = json.load(f)

    contour = ensure_ccw(np.asarray(data["contour_points_xy"], dtype=np.float64))
    n = len(contour)
    corner_idx = sorted([int(i) % n for i in data["corner_indices_pred"]])
    if len(set(corner_idx)) != 4:
        raise ValueError(f"corner_indices_pred invalid in {pjson.name}")

    quality = compute_corner_length_quality(contour, corner_idx)
    pairs = [(corner_idx[0], corner_idx[1]), (corner_idx[1], corner_idx[2]), (corner_idx[2], corner_idx[3]), (corner_idx[3], corner_idx[0])]

    edges = []
    edge_types = []
    for side_id, (a, b) in enumerate(pairs):
        ids_full = cyclic_indices_inclusive(a, b, n)
        m = len(ids_full)
        trim_n = int(round(float(trim_ratio_each_end) * m))
        trim_n = max(1, trim_n)
        if 2 * trim_n >= m - 2:
            trim_n = 1
        ids_trim = ids_full[trim_n : m - trim_n]
        if len(ids_trim) < 3:
            ids_trim = ids_full[1:-1] if len(ids_full) > 2 else ids_full[:]
        if len(ids_trim) < 2:
            ids_trim = ids_full[:]

        pts_raw = contour[np.asarray(ids_trim, dtype=np.int32)]
        pts = resample_open_polyline(pts_raw, n_samples=int(edge_samples))
        pts_rev = pts[::-1].copy()

        start_pt = contour[int(a)]
        end_pt = contour[int(b)]
        et = classify_edge_type(contour, pts_raw, start_pt, end_pt)
        edge_types.append(et["edge_type"])

        pts_norm = normalize_edge_points(pts, start_pt, end_pt)
        pts_rev_norm = normalize_edge_points(pts_rev, end_pt, start_pt)
        chord_len = float(np.linalg.norm(end_pt - start_pt))

        edge_item = {
            "side_id": int(side_id),
            "start_corner_idx": int(a),
            "end_corner_idx": int(b),
            "edge_point_count_full_arc": int(len(ids_full)),
            "edge_point_count_trimmed_arc": int(len(ids_trim)),
            "trim_ratio_each_end": float(trim_ratio_each_end),
            "trim_points_each_end": int(trim_n),
            "raw_edge_len": float(open_polyline_arclength(pts_raw)),
            "chord_len": chord_len,
            "edge_type": et["edge_type"],
            "edge_type_confidence": et["edge_type_confidence"],
            "edge_metrics": {
                "edge_peak_signed_px": et["edge_peak_signed_px"],
                "edge_peak_abs_px": et["edge_peak_abs_px"],
                "edge_peak_abs_norm": et["edge_peak_abs_norm"],
                "edge_flat_threshold_px": et["edge_flat_threshold_px"],
                "edge_peak_dominance": et["edge_peak_dominance"],
                "centroid_line_signed_px": et["centroid_line_signed_px"],
            },
            "pts": pts.astype(float).tolist(),
            "pts_rev": pts_rev.astype(float).tolist(),
            "pts_norm": pts_norm.astype(float).tolist(),
            "pts_rev_norm": pts_rev_norm.astype(float).tolist(),
        }
        edges.append(edge_item)

    piece_tags = infer_piece_tags(edge_types)
    out = {
        "piece_order": int(piece_meta.get("piece_order", data.get("piece_order", 0))),
        "piece_id": pjson.stem.replace("_corner", ""),
        "image_name": piece_meta.get("image_name", data.get("image_name", "")),
        "image_path": piece_meta.get("image_path", data.get("image_path", "")),
        "source_corner_json": repo_path(pjson),
        "num_contour_points": int(n),
        "corner_idx_sorted": [int(i) for i in corner_idx],
        "corner_points_xy": [[float(contour[i, 0]), float(contour[i, 1])] for i in corner_idx],
        "corner_quality": quality,
        "piece_tags": piece_tags,
        "edge_samples": int(edge_samples),
        "edges": edges,
    }
    return out


def main():
    # ===== Editable config =====
    CORNER_JSON_DIR = "results/puzzle_cutting/piece_corners_json"
    OUTPUT_DIR = "results/puzzle_cutting/piece_edges_json"
    EDGE_SAMPLES = 200
    TRIM_RATIO_EACH_END = 0.04
    # ===========================

    corner_dir = resolve_repo_path(Path(CORNER_JSON_DIR))
    if not corner_dir.exists():
        raise FileNotFoundError(f"Corner json dir not found: {corner_dir}")
    out_dir = resolve_repo_path(Path(OUTPUT_DIR))
    out_dir.mkdir(parents=True, exist_ok=True)

    pieces = load_piece_list(corner_dir)
    if not pieces:
        raise RuntimeError(f"No piece corner json found in: {corner_dir}")

    results = []
    fail = []
    for i, pm in enumerate(pieces, start=1):
        try:
            rec = process_one_piece(pm, trim_ratio_each_end=float(TRIM_RATIO_EACH_END), edge_samples=int(EDGE_SAMPLES))
            results.append(rec)
            out_name = f"{int(rec['piece_order']):04d}_{Path(rec['image_name']).stem}_edges.json"
            out_path = out_dir / out_name
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(rec, f, indent=2)
            print(f"[{i}/{len(pieces)}] OK   {out_name}")
        except Exception as e:
            fail.append({"piece_json_path": str(pm.get("piece_json_path", "")), "reason": str(e)})
            print(f"[{i}/{len(pieces)}] FAIL {Path(str(pm.get('piece_json_path', ''))).name}  reason={e}")

    boundary_ids = [r["piece_id"] for r in results if r.get("piece_tags", {}).get("piece_group_tag") == "boundary"]
    interior_ids = [r["piece_id"] for r in results if r.get("piece_tags", {}).get("piece_group_tag") == "interior"]
    corner_ids = [r["piece_id"] for r in results if r.get("piece_tags", {}).get("piece_type_tag") == "corner"]
    border_ids = [r["piece_id"] for r in results if r.get("piece_tags", {}).get("piece_type_tag") == "border"]

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "input_corner_json_dir": repo_path(corner_dir),
        "output_edge_json_dir": repo_path(out_dir),
        "num_total": int(len(pieces)),
        "num_success": int(len(results)),
        "num_fail": int(len(fail)),
        "config": {
            "edge_samples": int(EDGE_SAMPLES),
            "trim_ratio_each_end": float(TRIM_RATIO_EACH_END),
        },
        "piece_group_counts": {
            "boundary": int(len(boundary_ids)),
            "interior": int(len(interior_ids)),
        },
        "piece_type_counts": {
            "corner": int(len(corner_ids)),
            "border": int(len(border_ids)),
            "interior": int(len(interior_ids)),
        },
        "boundary_piece_ids": boundary_ids,
        "interior_piece_ids": interior_ids,
        "fail_items": fail,
        "items": [
            {
                "piece_order": int(r["piece_order"]),
                "piece_id": r["piece_id"],
                "image_name": r["image_name"],
                "piece_group_tag": r["piece_tags"]["piece_group_tag"],
                "piece_type_tag": r["piece_tags"]["piece_type_tag"],
                "corner_quality_tag": r["corner_quality"]["corner_quality_tag"],
                "corner_quality_score": float(r["corner_quality"]["corner_quality_score"]),
            }
            for r in results
        ],
    }

    summary_path = out_dir / "all_pieces_edge_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Done.")
    print(f"Output edge json dir: {out_dir.resolve()}")
    print(f"Summary: {summary_path.resolve()}")


if __name__ == "__main__":
    main()
