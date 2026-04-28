import json
import os
import time
from pathlib import Path

import cv2 as cv
import numpy as np

import vision_pre as vp


INPUT_DIR = Path("puzzle_pieces_output3")
OUT_DIR = Path("batch_opt_results")
OVERLAY_DIR = OUT_DIR / "corner_overlays"
EDGE_JSON_DIR = OUT_DIR / "edge_json"
SUMMARY_JSON = OUT_DIR / "summary.json"
PER_PIECE_JSON = OUT_DIR / "per_piece_results.json"

# Iteration settings (chosen for 160 pieces: good quality / reasonable runtime)
GLOBAL_TRIALS = 220
LOCAL_TRIALS_BAD_PIECE = 90
SAMPLE_SIZE_FOR_GLOBAL = 24
RNG_SEED = 20260301


def piece_id_from_path(p: Path) -> str:
    return p.stem


def preprocess_piece(img_path: Path):
    img = cv.imread(str(img_path), cv.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(str(img_path))
    gray, C = vp._preprocess_piece_from_image(img, epsilon=2.5, n_resample=500, K=9)
    return img, gray, C


def evaluate_piece(C, params):
    corner_idx, approx_corners, lines, edges, labels, debug_info = vp.find_corners_by_dominant_edges(
        C,
        return_debug=True,
        **params,
    )
    score = vp._score_corner_solution(C, corner_idx, approx_corners, edges, debug_info)
    return float(score), corner_idx, approx_corners, edges, debug_info


def sample_params_near(base, rng):
    p = dict(base)
    p["tab_notch_strength"] = float(np.clip(base["tab_notch_strength"] + rng.normal(0.0, 0.035), 0.86, 1.0))
    p["tab_notch_dev_quantile"] = float(np.clip(base["tab_notch_dev_quantile"] + rng.normal(0.0, 0.05), 0.45, 0.88))
    p["tab_notch_endpoint_guard_ratio"] = float(
        np.clip(base["tab_notch_endpoint_guard_ratio"] + rng.normal(0.0, 0.03), 0.02, 0.30)
    )
    p["tab_notch_expand_ratio"] = float(np.clip(base["tab_notch_expand_ratio"] + rng.normal(0.0, 0.06), 0.06, 0.48))
    p["tab_notch_max_runs_per_seg"] = int(np.clip(base["tab_notch_max_runs_per_seg"] + int(rng.integers(-1, 2)), 1, 2))
    p["local_refine_w"] = int(np.clip(base["local_refine_w"] + int(rng.integers(-8, 9)), 14, 52))
    p["local_refine_proj_w"] = int(np.clip(base["local_refine_proj_w"] + int(rng.integers(-16, 17)), 16, 95))
    p["coarse_turn_w"] = int(np.clip(base["coarse_turn_w"] + int(rng.integers(-8, 9)), 10, 48))
    p["smooth_sigma"] = float(np.clip(base["smooth_sigma"] + rng.normal(0.0, 0.7), 2.0, 8.0))
    p["proj_w"] = int(np.clip(base["proj_w"] + int(rng.integers(-18, 19)), 40, 125))
    p["ransac_distance_threshold"] = float(
        np.clip(base["ransac_distance_threshold"] + rng.normal(0.0, 0.45), 1.7, 5.0)
    )
    p["ransac_min_inlier_ratio"] = float(np.clip(base["ransac_min_inlier_ratio"] + rng.normal(0.0, 0.08), 0.30, 0.80))
    return p


def draw_overlay(img, C, corner_idx, out_path: Path):
    canvas = img.copy()
    pts = np.round(C).astype(np.int32).reshape(-1, 1, 2)
    cv.polylines(canvas, [pts], True, (0, 255, 0), 2, cv.LINE_AA)
    for k, idx in enumerate(corner_idx):
        x, y = np.round(C[int(idx) % len(C)]).astype(np.int32)
        cv.circle(canvas, (int(x), int(y)), 7, (0, 255, 255), -1, cv.LINE_AA)
        cv.circle(canvas, (int(x), int(y)), 9, (0, 0, 0), 2, cv.LINE_AA)
        cv.putText(canvas, str(k), (int(x) + 8, int(y) - 8), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv.LINE_AA)
    cv.imwrite(str(out_path), canvas)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OVERLAY_DIR.mkdir(parents=True, exist_ok=True)
    EDGE_JSON_DIR.mkdir(parents=True, exist_ok=True)

    piece_paths = sorted(INPUT_DIR.glob("piece_*.jpg"))
    if not piece_paths:
        raise RuntimeError(f"No piece_*.jpg found in {INPUT_DIR}")

    rng = np.random.default_rng(RNG_SEED)
    t0 = time.time()

    # Preprocess all pieces once.
    piece_data = []
    for p in piece_paths:
        img, gray, C = preprocess_piece(p)
        piece_data.append({"path": p, "piece_id": piece_id_from_path(p), "img": img, "gray": gray, "C": C})

    # 1) Global tuning on sampled subset.
    sample_idx = np.linspace(0, len(piece_data) - 1, num=min(SAMPLE_SIZE_FOR_GLOBAL, len(piece_data)), dtype=int)
    sample_set = [piece_data[i] for i in sample_idx]
    best_global = {"score": 1e18, "params": None}
    for t in range(GLOBAL_TRIALS):
        params = vp._sample_tuning_params(rng)
        scores = []
        fail = False
        for item in sample_set:
            try:
                sc, _, _, _, _ = evaluate_piece(item["C"], params)
            except Exception:
                fail = True
                sc = 1e12
            scores.append(sc)
            if np.mean(scores) > best_global["score"] * 1.10:
                break
        agg = float(np.mean(scores)) if not fail else 1e12
        if agg < best_global["score"]:
            best_global = {"score": agg, "params": params}
        if (t + 1) % 30 == 0 or (t + 1) == GLOBAL_TRIALS:
            print(f"[global] {t+1}/{GLOBAL_TRIALS} best={best_global['score']:.6f}")

    # 2) Evaluate all pieces with global params.
    per_piece = []
    scores_global = []
    for item in piece_data:
        sc, corners, approx, edges, debug = evaluate_piece(item["C"], best_global["params"])
        scores_global.append(sc)
        per_piece.append(
            {
                "piece_id": item["piece_id"],
                "path": str(item["path"]),
                "score_global": float(sc),
                "score_final": float(sc),
                "params_final": dict(best_global["params"]),
                "corner_idx": [int(i) for i in corners],
                "run_total": int(debug.get("run_total", -1)),
            }
        )

    # 3) Local refinement for bad pieces only.
    g_scores = np.array(scores_global, dtype=np.float64)
    thr = max(float(np.median(g_scores) + 0.28), float(np.quantile(g_scores, 0.78)))
    bad_ids = [i for i, r in enumerate(per_piece) if r["score_global"] >= thr]
    print(f"[local] bad pieces: {len(bad_ids)}/{len(per_piece)} threshold={thr:.6f}")

    for bi, idx in enumerate(bad_ids):
        rec = per_piece[idx]
        C = piece_data[idx]["C"]
        best_local_score = rec["score_global"]
        best_local_params = dict(best_global["params"])
        best_local_corners = rec["corner_idx"]
        for t in range(LOCAL_TRIALS_BAD_PIECE):
            params = sample_params_near(best_global["params"], rng)
            try:
                sc, corners, approx, edges, debug = evaluate_piece(C, params)
            except Exception:
                continue
            if sc < best_local_score:
                best_local_score = sc
                best_local_params = params
                best_local_corners = [int(i) for i in corners]
        rec["score_final"] = float(best_local_score)
        rec["params_final"] = best_local_params
        rec["corner_idx"] = best_local_corners
        if (bi + 1) % 10 == 0 or (bi + 1) == len(bad_ids):
            print(f"[local] {bi+1}/{len(bad_ids)}")

    # 4) Export overlays + edge json with final per-piece params.
    final_scores = []
    for i, rec in enumerate(per_piece):
        item = piece_data[i]
        sc, corners, approx, edges, debug = evaluate_piece(item["C"], rec["params_final"])
        rec["score_final"] = float(sc)
        rec["corner_idx"] = [int(v) for v in corners]
        rec["run_total"] = int(debug.get("run_total", -1))
        final_scores.append(sc)

        draw_overlay(item["img"], item["C"], corners, OVERLAY_DIR / f"{rec['piece_id']}_corners.jpg")
        vp.export_piece_edge_data_json(
            C_ccw=item["C"],
            corner_idx=corners,
            piece_id=rec["piece_id"],
            out_json_path=str(EDGE_JSON_DIR / f"{rec['piece_id']}_edges.json"),
            M=200,
        )

    # 5) Save reports.
    summary = {
        "input_dir": str(INPUT_DIR),
        "n_pieces": len(piece_data),
        "global_trials": GLOBAL_TRIALS,
        "local_trials_bad_piece": LOCAL_TRIALS_BAD_PIECE,
        "sample_size_for_global": len(sample_set),
        "global_best_score_on_sample": float(best_global["score"]),
        "global_best_params": best_global["params"],
        "score_stats_final": {
            "mean": float(np.mean(final_scores)),
            "median": float(np.median(final_scores)),
            "p90": float(np.quantile(final_scores, 0.90)),
            "max": float(np.max(final_scores)),
            "min": float(np.min(final_scores)),
        },
        "n_local_refined": len(bad_ids),
        "elapsed_sec": float(time.time() - t0),
        "outputs": {
            "overlay_dir": str(OVERLAY_DIR),
            "edge_json_dir": str(EDGE_JSON_DIR),
            "per_piece_json": str(PER_PIECE_JSON),
        },
    }

    with open(PER_PIECE_JSON, "w", encoding="utf-8") as f:
        json.dump(per_piece, f, indent=2)
    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Done.")
    print(json.dumps(summary["score_stats_final"], indent=2))
    print(f"summary: {SUMMARY_JSON}")
    print(f"per_piece: {PER_PIECE_JSON}")


if __name__ == "__main__":
    main()
