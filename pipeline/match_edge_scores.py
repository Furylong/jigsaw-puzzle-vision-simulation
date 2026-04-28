import json
from datetime import datetime
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent


def resolve_repo_path(path: Path | str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def repo_path(path: Path | str) -> str:
    p = resolve_repo_path(path).resolve()
    try:
        return p.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(p)


def rmse_1d(x: np.ndarray, y: np.ndarray) -> float:
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    b = np.asarray(y, dtype=np.float64).reshape(-1)
    if len(a) == 0 or len(b) == 0 or len(a) != len(b):
        return float("inf")
    return float(np.sqrt(np.mean((a - b) ** 2)))


def kabsch_rigid_rmse(u: np.ndarray, v: np.ndarray) -> tuple[float, dict]:
    x = np.asarray(u, dtype=np.float64)
    y = np.asarray(v, dtype=np.float64)
    n = len(x)
    if n < 3:
        return float("inf"), {"n_overlap": int(n)}

    mu_x = np.mean(x, axis=0)
    mu_y = np.mean(y, axis=0)
    x0 = x - mu_x[None, :]
    y0 = y - mu_y[None, :]

    m = x0.T @ y0
    u_svd, _, vt = np.linalg.svd(m)
    r = u_svd @ vt
    if np.linalg.det(r) < 0:
        u_svd[:, -1] *= -1.0
        r = u_svd @ vt

    t = mu_y - mu_x @ r
    x_aligned = x @ r + t[None, :]
    d = x_aligned - y
    rmse = float(np.sqrt(np.mean(np.sum(d * d, axis=1))))
    theta = float(np.arctan2(r[1, 0], r[0, 0]))
    info = {
        "n_overlap": int(n),
        "theta_rad": theta,
        "translation_xy": [float(t[0]), float(t[1])],
    }
    return rmse, info


def iter_shift_overlap(u: np.ndarray, v: np.ndarray, max_shift: int, min_overlap: int):
    n = len(u)
    for d in range(-int(max_shift), int(max_shift) + 1):
        if d >= 0:
            us = u[d:]
            vs = v[: n - d]
        else:
            us = u[: n + d]
            vs = v[-d:]
        if len(us) >= int(min_overlap) and len(vs) == len(us):
            yield int(d), us, vs


def local_curve_match_rmse(
    u: np.ndarray,
    v: np.ndarray,
    max_shift: int = 12,
    min_overlap_ratio: float = 0.75,
) -> tuple[float, int, dict]:
    uu = np.asarray(u, dtype=np.float64)
    vv = np.asarray(v, dtype=np.float64)
    if len(uu) < 8 or len(vv) < 8:
        return float("inf"), 0, {"reason": "too_short"}
    if len(uu) != len(vv):
        n = min(len(uu), len(vv))
        uu = uu[:n]
        vv = vv[:n]

    n = len(uu)
    min_overlap = max(20, int(round(float(min_overlap_ratio) * n)))

    best = float("inf")
    best_shift = 0
    best_info = {}
    for d, us, vs in iter_shift_overlap(uu, vv, max_shift=max_shift, min_overlap=min_overlap):
        e, info = kabsch_rigid_rmse(us, vs)
        if e < best:
            best = e
            best_shift = d
            best_info = info
    if not np.isfinite(best):
        return float("inf"), 0, {"reason": "no_valid_overlap"}
    best_info["best_shift"] = int(best_shift)
    return float(best), int(best_shift), best_info


def discrete_turning_curvature(pts: np.ndarray) -> np.ndarray:
    p = np.asarray(pts, dtype=np.float64)
    if len(p) < 3:
        return np.zeros((0,), dtype=np.float64)
    v1 = p[1:-1] - p[:-2]
    v2 = p[2:] - p[1:-1]
    cross = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
    dot = np.sum(v1 * v2, axis=1)
    return np.arctan2(cross, dot)


def shifted_overlap(u: np.ndarray, v: np.ndarray, shift: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(u)
    d = int(shift)
    if d >= 0:
        us = u[d:]
        vs = v[: n - d]
    else:
        us = u[: n + d]
        vs = v[-d:]
    return us, vs


def type_compatibility(t1: str, t2: str, allow_flat_pairs: bool, include_unknown: bool) -> tuple[bool, str]:
    a = str(t1).lower()
    b = str(t2).lower()
    known = {"tab", "blank", "flat"}
    a_known = a in known
    b_known = b in known

    if a == "flat" or b == "flat":
        if allow_flat_pairs and a == "flat" and b == "flat":
            return True, "flat_flat"
        return False, "flat_incompatible"

    if a in {"tab", "blank"} and b in {"tab", "blank"}:
        if a != b:
            return True, "tab_blank"
        return False, "same_shape_incompatible"

    if (not a_known or not b_known or a == "unknown" or b == "unknown") and include_unknown:
        return True, "unknown_soft"
    return False, "unknown_incompatible"


def length_penalty(
    arc_a: float,
    arc_b: float,
    chord_a: float,
    chord_b: float,
    arc_weight: float = 0.8,
) -> float:
    a1 = max(float(arc_a), 1e-9)
    a2 = max(float(arc_b), 1e-9)
    c1 = max(float(chord_a), 1e-9)
    c2 = max(float(chord_b), 1e-9)
    s_arc = abs(np.log(a1 / a2))
    s_chord = abs(np.log(c1 / c2))
    return float(float(arc_weight) * s_arc + (1.0 - float(arc_weight)) * s_chord)


def load_edges(edge_json_dir: Path) -> list[dict]:
    files = sorted([p for p in edge_json_dir.glob("*_edges.json") if p.name != "all_pieces_edge_summary.json"])
    out = []
    for p in files:
        with open(p, "r", encoding="utf-8") as f:
            d = json.load(f)
        piece_id = d.get("piece_id", p.stem.replace("_edges", ""))
        piece_order = int(d.get("piece_order", 0))
        piece_type = str(d.get("piece_tags", {}).get("piece_type_tag", "unknown"))
        piece_group = str(d.get("piece_tags", {}).get("piece_group_tag", "unknown"))
        for e in d.get("edges", []):
            side_id = int(e.get("side_id", -1))
            edge_id = f"{piece_id}:s{side_id}"
            pts_norm = np.asarray(e.get("pts_norm", []), dtype=np.float64)
            pts_rev_norm = np.asarray(e.get("pts_rev_norm", []), dtype=np.float64)
            if len(pts_norm) == 0 or len(pts_rev_norm) == 0:
                pts = np.asarray(e.get("pts", []), dtype=np.float64)
                pts_rev = np.asarray(e.get("pts_rev", []), dtype=np.float64)
                pts_norm = pts if len(pts_norm) == 0 else pts_norm
                pts_rev_norm = pts_rev if len(pts_rev_norm) == 0 else pts_rev_norm
            out.append(
                {
                    "edge_id": edge_id,
                    "piece_id": piece_id,
                    "piece_order": int(piece_order),
                    "piece_type_tag": piece_type,
                    "piece_group_tag": piece_group,
                    "side_id": int(side_id),
                    "edge_type": str(e.get("edge_type", "unknown")).lower(),
                    "edge_type_confidence": float(e.get("edge_type_confidence", 0.0)),
                    "raw_edge_len": float(e.get("raw_edge_len", 0.0)),
                    "chord_len": float(e.get("chord_len", 0.0)),
                    "pts_norm": pts_norm,
                    "pts_rev_norm": pts_rev_norm,
                }
            )
    return out


def compute_pair_score(ea: dict, eb: dict, cfg: dict) -> tuple[bool, dict]:
    if ea["piece_id"] == eb["piece_id"]:
        return False, {"skip_reason": "same_piece"}

    ok_type, type_status = type_compatibility(
        ea["edge_type"],
        eb["edge_type"],
        allow_flat_pairs=bool(cfg["allow_flat_pairs"]),
        include_unknown=bool(cfg["include_unknown"]),
    )
    if not ok_type:
        return False, {"skip_reason": type_status}

    arc_ratio = max(ea["raw_edge_len"], eb["raw_edge_len"]) / (min(ea["raw_edge_len"], eb["raw_edge_len"]) + 1e-9)
    chord_ratio = max(ea["chord_len"], eb["chord_len"]) / (min(ea["chord_len"], eb["chord_len"]) + 1e-9)
    if arc_ratio > float(cfg["arc_ratio_max"]):
        return False, {"skip_reason": "arc_ratio_filter", "arc_ratio": float(arc_ratio)}
    if chord_ratio > float(cfg["chord_ratio_max"]):
        return False, {"skip_reason": "chord_ratio_filter", "chord_ratio": float(chord_ratio)}

    u = ea["pts_norm"]
    v = eb["pts_rev_norm"]
    s_shape, best_shift, shape_info = local_curve_match_rmse(
        u,
        v,
        max_shift=int(cfg["max_shift_points"]),
        min_overlap_ratio=float(cfg["min_overlap_ratio"]),
    )
    if not np.isfinite(s_shape):
        return False, {"skip_reason": "shape_fail"}

    us, vs = shifted_overlap(u, v, best_shift)
    k1 = discrete_turning_curvature(us)
    k2 = discrete_turning_curvature(vs)
    if len(k1) > 0 and len(k2) > 0 and len(k1) == len(k2):
        s_curv = rmse_1d(k1, -k2)
    else:
        s_curv = float(cfg["curv_fallback_penalty"])

    s_len = length_penalty(
        ea["raw_edge_len"],
        eb["raw_edge_len"],
        ea["chord_len"],
        eb["chord_len"],
        arc_weight=float(cfg["len_arc_weight"]),
    )

    if type_status == "unknown_soft":
        mean_conf = 0.5 * (ea["edge_type_confidence"] + eb["edge_type_confidence"])
        s_type = float(cfg["unknown_type_penalty_lambda"]) * (1.0 - float(np.clip(mean_conf, 0.0, 1.0)))
    else:
        s_type = 0.0

    w_shape = float(cfg["w_shape"])
    w_len = float(cfg["w_len"])
    w_curv = float(cfg["w_curv"])
    w_type = float(cfg["w_type"])
    s_total = w_shape * s_shape + w_len * s_len + w_curv * s_curv + w_type * s_type
    sim = float(np.exp(-s_total))

    rec = {
        "edge_a_id": ea["edge_id"],
        "edge_b_id": eb["edge_id"],
        "piece_a": ea["piece_id"],
        "piece_b": eb["piece_id"],
        "side_a": int(ea["side_id"]),
        "side_b": int(eb["side_id"]),
        "edge_type_a": ea["edge_type"],
        "edge_type_b": eb["edge_type"],
        "type_status": type_status,
        "score_total": float(s_total),
        "similarity": sim,
        "score_components": {
            "shape_rmse": float(s_shape),
            "len_penalty": float(s_len),
            "curv_rmse": float(s_curv),
            "type_penalty": float(s_type),
        },
        "shape_match_info": {
            "best_shift": int(best_shift),
            "n_overlap": int(shape_info.get("n_overlap", 0)),
            "theta_rad": float(shape_info.get("theta_rad", 0.0)),
            "translation_xy": [float(x) for x in shape_info.get("translation_xy", [0.0, 0.0])],
        },
        "length_info": {
            "raw_edge_len_a": float(ea["raw_edge_len"]),
            "raw_edge_len_b": float(eb["raw_edge_len"]),
            "chord_len_a": float(ea["chord_len"]),
            "chord_len_b": float(eb["chord_len"]),
            "arc_ratio": float(arc_ratio),
            "chord_ratio": float(chord_ratio),
        },
    }
    return True, rec


def build_topk_by_edge(records: list[dict], topk: int) -> dict:
    mp = {}
    for r in records:
        a = r["edge_a_id"]
        b = r["edge_b_id"]
        pa = {
            "neighbor_edge_id": b,
            "neighbor_piece_id": r["piece_b"],
            "neighbor_side_id": int(r["side_b"]),
            "score_total": float(r["score_total"]),
            "similarity": float(r["similarity"]),
            "type_status": r["type_status"],
            "score_components": r["score_components"],
        }
        pb = {
            "neighbor_edge_id": a,
            "neighbor_piece_id": r["piece_a"],
            "neighbor_side_id": int(r["side_a"]),
            "score_total": float(r["score_total"]),
            "similarity": float(r["similarity"]),
            "type_status": r["type_status"],
            "score_components": r["score_components"],
        }
        mp.setdefault(a, []).append(pa)
        mp.setdefault(b, []).append(pb)

    out = {}
    for eid, cand in mp.items():
        cand_sorted = sorted(cand, key=lambda x: float(x["score_total"]))
        out[eid] = cand_sorted[: int(topk)]
    return out


def main():
    # ===== Editable config =====
    INPUT_EDGE_JSON_DIR = "results/puzzle_cutting/piece_edges_json"
    OUTPUT_DIR = "results/puzzle_cutting/edge_match_scores_json"
    TOPK_PER_EDGE = 30

    # Candidate filtering
    ALLOW_FLAT_PAIRS = False
    INCLUDE_UNKNOWN = True
    ARC_RATIO_MAX = 1.80
    CHORD_RATIO_MAX = 1.80

    # Shape local matching
    MAX_SHIFT_POINTS = 12
    MIN_OVERLAP_RATIO = 0.75

    # Score components
    # S_total = w_shape*S_shape + w_len*S_len + w_curv*S_curv + w_type*S_type
    W_SHAPE = 0.80
    W_LEN = 0.15
    W_CURV = 0.05
    W_TYPE = 0.05

    LEN_ARC_WEIGHT = 0.8
    UNKNOWN_TYPE_PENALTY_LAMBDA = 0.30
    CURV_FALLBACK_PENALTY = 1.0
    # ===========================

    in_dir = resolve_repo_path(INPUT_EDGE_JSON_DIR)
    if not in_dir.exists():
        raise FileNotFoundError(f"Input edge json dir not found: {in_dir}")
    out_dir = resolve_repo_path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    edges = load_edges(in_dir)
    if not edges:
        raise RuntimeError(f"No edge records found under: {in_dir}")

    cfg = {
        "allow_flat_pairs": bool(ALLOW_FLAT_PAIRS),
        "include_unknown": bool(INCLUDE_UNKNOWN),
        "arc_ratio_max": float(ARC_RATIO_MAX),
        "chord_ratio_max": float(CHORD_RATIO_MAX),
        "max_shift_points": int(MAX_SHIFT_POINTS),
        "min_overlap_ratio": float(MIN_OVERLAP_RATIO),
        "w_shape": float(W_SHAPE),
        "w_len": float(W_LEN),
        "w_curv": float(W_CURV),
        "w_type": float(W_TYPE),
        "len_arc_weight": float(LEN_ARC_WEIGHT),
        "unknown_type_penalty_lambda": float(UNKNOWN_TYPE_PENALTY_LAMBDA),
        "curv_fallback_penalty": float(CURV_FALLBACK_PENALTY),
    }

    n = len(edges)
    records = []
    skip_counts = {}
    total_pairs = 0
    scored_pairs = 0
    for i in range(n):
        ea = edges[i]
        for j in range(i + 1, n):
            eb = edges[j]
            total_pairs += 1
            ok, res = compute_pair_score(ea, eb, cfg)
            if ok:
                scored_pairs += 1
                records.append(res)
            else:
                key = str(res.get("skip_reason", "unknown_skip"))
                skip_counts[key] = int(skip_counts.get(key, 0)) + 1
        if (i + 1) % 80 == 0 or (i + 1) == n:
            print(f"[{i+1}/{n}] scanned pairs={total_pairs} scored={scored_pairs}")

    records_sorted = sorted(records, key=lambda x: float(x["score_total"]))
    all_json = out_dir / "edge_match_scores_all.json"
    with open(all_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "input_edge_json_dir": repo_path(in_dir),
                "num_edges": int(n),
                "num_total_pairs_considered": int(total_pairs),
                "num_scored_pairs": int(scored_pairs),
                "skip_counts": skip_counts,
                "config": cfg,
                "items": records_sorted,
            },
            f,
            indent=2,
        )

    topk_map = build_topk_by_edge(records_sorted, topk=int(TOPK_PER_EDGE))
    topk_json = out_dir / "edge_match_scores_topk.json"
    with open(topk_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "input_edge_json_dir": repo_path(in_dir),
                "topk_per_edge": int(TOPK_PER_EDGE),
                "num_edges_with_candidates": int(len(topk_map)),
                "config": cfg,
                "items": topk_map,
            },
            f,
            indent=2,
        )

    summary_json = out_dir / "edge_match_scores_summary.json"
    scores = np.asarray([float(r["score_total"]) for r in records_sorted], dtype=np.float64)
    sim = np.asarray([float(r["similarity"]) for r in records_sorted], dtype=np.float64)
    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "input_edge_json_dir": repo_path(in_dir),
        "output_dir": repo_path(out_dir),
        "num_edges": int(n),
        "num_total_pairs_considered": int(total_pairs),
        "num_scored_pairs": int(scored_pairs),
        "skip_counts": skip_counts,
        "config": cfg,
        "score_stats": {
            "min": float(np.min(scores)) if len(scores) else None,
            "median": float(np.median(scores)) if len(scores) else None,
            "mean": float(np.mean(scores)) if len(scores) else None,
            "p90": float(np.quantile(scores, 0.90)) if len(scores) else None,
            "max": float(np.max(scores)) if len(scores) else None,
        },
        "similarity_stats": {
            "min": float(np.min(sim)) if len(sim) else None,
            "median": float(np.median(sim)) if len(sim) else None,
            "mean": float(np.mean(sim)) if len(sim) else None,
            "p90": float(np.quantile(sim, 0.90)) if len(sim) else None,
            "max": float(np.max(sim)) if len(sim) else None,
        },
        "outputs": {
            "all_scores_json": repo_path(all_json),
            "topk_json": repo_path(topk_json),
            "summary_json": repo_path(summary_json),
        },
    }
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Done.")
    print(f"All scores: {all_json.resolve()}")
    print(f"TopK: {topk_json.resolve()}")
    print(f"Summary: {summary_json.resolve()}")


if __name__ == "__main__":
    main()
