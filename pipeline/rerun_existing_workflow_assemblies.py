import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np

import batch_svg_full_workflow as batch
import global_assembly


REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_ROOT = REPO_ROOT / "results"

DATASETS = {
    "3x5": {
        "rows": 3,
        "cols": 5,
        "workflow_dir": RESULTS_ROOT / "puzzle_cutting_3x5",
    },
    "5x9": {
        "rows": 5,
        "cols": 9,
        "workflow_dir": RESULTS_ROOT / "puzzle_cutting_5x9",
    },
    "9x16": {
        "rows": 9,
        "cols": 16,
        "workflow_dir": RESULTS_ROOT / "puzzle_cutting_9x16",
    },
    "11x18": {
        "rows": 11,
        "cols": 18,
        "workflow_dir": RESULTS_ROOT / "puzzle_cutting_11x18",
    },
    "17x29": {
        "rows": 17,
        "cols": 29,
        "workflow_dir": RESULTS_ROOT / "puzzle_cutting_17x29",
    },
}


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_run_record_from_dir(out_root: Path, algorithm: str) -> dict | None:
    algo_dir = out_root / algorithm
    layout_path = algo_dir / "global_assembly_layout.json"
    score_path = algo_dir / "global_assembly_score.json"
    debug_path = algo_dir / "global_assembly_debug.json"
    preview_path = algo_dir / "global_assembly_preview.png"
    stitched_preview_path = algo_dir / "global_assembly_stitched_preview.png"
    gt_path = algo_dir / "global_assembly_ground_truth_check.json"
    if not layout_path.exists() or not score_path.exists() or not debug_path.exists():
        return None

    with score_path.open("r", encoding="utf-8") as f:
        score_payload = json.load(f)

    rec = {
        "algorithm": algorithm,
        "runtime_sec": float(score_payload.get("runtime_sec", 0.0)),
        "layout_path": batch.repo_path(layout_path),
        "score_path": batch.repo_path(score_path),
        "debug_path": batch.repo_path(debug_path),
        "preview_path": batch.repo_path(preview_path),
        "stitched_preview_path": batch.repo_path(stitched_preview_path),
        "total_score": float(score_payload.get("total_score", 0.0)),
        "boundary_score": float(score_payload.get("boundary_score", 0.0)),
        "interior_score": float(score_payload.get("interior_score", 0.0)),
    }

    if gt_path.exists():
        with gt_path.open("r", encoding="utf-8") as f:
            gt_payload = json.load(f)
        rec["ground_truth_check_json"] = batch.repo_path(gt_path)
        rec["forced_global_rotation_deg"] = int(gt_payload.get("forced_global_rotation_deg", 90))
        rec["best_global_rotation_deg"] = int(gt_payload.get("best_global_rotation_deg", 90))
        rec["success_rate_after_global_rotation"] = float(gt_payload.get("success_rate", 0.0))
    return rec


def rerun_dataset(name: str, cfg: dict, algorithms: list[str], recompute_matches: bool = False) -> None:
    workflow_dir = Path(cfg["workflow_dir"])
    rows = int(cfg["rows"])
    cols = int(cfg["cols"])
    edge_dir = workflow_dir / "piece_edges_json"
    topk_json = workflow_dir / "edge_match_scores_json" / "edge_match_scores_topk.json"
    all_json = workflow_dir / "edge_match_scores_json" / "edge_match_scores_all.json"
    out_root = workflow_dir / "global_assembly_results"
    piece_lookup_json = workflow_dir / "piece_ground_truth_lookup.json"
    run_summary_path = out_root / "global_assembly_run_summary.json"

    print(f"[dataset] {name} assembly rerun start", flush=True)
    random.seed(42)
    np.random.seed(42)

    match_summary = None
    if recompute_matches:
        topk_per_edge = batch.auto_topk_per_edge(rows, cols)
        print(f"[match] dataset={name} recompute start topk_per_edge={topk_per_edge}", flush=True)
        match_summary = batch.compute_edge_matches(
            workflow_dir,
            topk_per_edge=topk_per_edge,
            write_all_scores=False,
        )
        print(f"[match] dataset={name} recompute done topk_per_edge={topk_per_edge}", flush=True)

    ctx = global_assembly.build_context(
        str(edge_dir),
        str(topk_json),
        rows=rows,
        cols=cols,
        all_scores_json_path=str(all_json),
    )

    existing_runs = {}
    if run_summary_path.exists():
        with run_summary_path.open("r", encoding="utf-8") as f:
            old_summary = json.load(f)
        existing_runs = {r["algorithm"]: batch.normalize_result_paths(r) for r in old_summary.get("runs", [])}
    for algo in global_assembly.ALGORITHM_ORDER:
        if algo in existing_runs:
            continue
        rec = load_run_record_from_dir(out_root, algo)
        if rec is not None:
            existing_runs[algo] = rec

    for algo in algorithms:
        print(f"[assembly] dataset={name} algorithm={algo}", flush=True)
        rec = global_assembly.run_and_save(
            ctx,
            algo,
            str(out_root),
            stitched_row_pitch_scale=None,
            stitched_col_pitch_scale=None,
        )
        rec = batch.normalize_result_paths(rec)
        eval_path = batch.evaluate_layout_against_ground_truth(batch.fs_path(rec["layout_path"]), piece_lookup_json)
        with eval_path.open("r", encoding="utf-8") as f:
            eval_payload = json.load(f)
        rec["ground_truth_check_json"] = batch.repo_path(eval_path)
        rec["forced_global_rotation_deg"] = int(eval_payload.get("forced_global_rotation_deg", 90))
        rec["best_global_rotation_deg"] = int(eval_payload.get("best_global_rotation_deg", 90))
        rec["success_rate_after_global_rotation"] = float(eval_payload.get("success_rate", 0.0))
        existing_runs[algo] = rec
        print(
            f"[assembly] dataset={name} algorithm={algo} time={rec['runtime_sec']:.2f}s "
            f"total={rec['total_score']:.4f} success={rec['success_rate_after_global_rotation']:.6f}",
            flush=True,
        )

    runs = [existing_runs[a] for a in global_assembly.ALGORITHM_ORDER if a in existing_runs]

    run_summary = {
        "created_at": now_iso(),
        "grid_rows": rows,
        "grid_cols": cols,
        "runs": runs,
    }
    write_json(run_summary_path, run_summary)

    dataset_summary_path = workflow_dir / "dataset_process_summary.json"
    if dataset_summary_path.exists():
        with dataset_summary_path.open("r", encoding="utf-8") as f:
            dataset_summary = json.load(f)
    else:
        dataset_summary = {
            "created_at": now_iso(),
            "dataset": name,
            "rows": rows,
            "cols": cols,
            "workflow_dir": batch.repo_path(workflow_dir),
        }

    dataset_summary["created_at"] = now_iso()
    if match_summary is not None:
        dataset_summary["match_summary"] = match_summary
    dataset_summary["assembly_summary"] = {
        "summary_path": batch.repo_path(run_summary_path),
        "runs": runs,
    }
    existing_eval_by_algo = {
        str(it.get("algorithm")): it for it in dataset_summary.get("ground_truth_evaluations", []) if it.get("algorithm")
    }
    merged_evals = []
    for rec in runs:
        algo = str(rec["algorithm"])
        base_eval = existing_eval_by_algo.get(algo, {})
        merged_evals.append(
            {
                "algorithm": algo,
                "ground_truth_check_json": rec.get("ground_truth_check_json", base_eval.get("ground_truth_check_json")),
                "forced_global_rotation_deg": int(
                    rec.get("forced_global_rotation_deg", base_eval.get("forced_global_rotation_deg", 90))
                ),
                "best_global_rotation_deg": int(
                    rec.get("best_global_rotation_deg", base_eval.get("best_global_rotation_deg", 90))
                ),
                "success_rate": float(
                    rec.get("success_rate_after_global_rotation", base_eval.get("success_rate", 0.0))
                ),
            }
        )
    dataset_summary["ground_truth_evaluations"] = merged_evals
    write_json(dataset_summary_path, dataset_summary)
    print(f"[dataset] {name} assembly rerun done", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rerun assembly-only results for existing workflow directories.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["5x9", "9x16", "11x18"],
        choices=sorted(DATASETS.keys()),
        help="Datasets to rerun.",
    )
    parser.add_argument(
        "--algorithms",
        nargs="+",
        default=list(global_assembly.ALGORITHM_ORDER),
        choices=list(global_assembly.ALGORITHM_ORDER),
        help="Algorithms to rerun. Unselected existing runs are preserved in summary if present.",
    )
    parser.add_argument(
        "--recompute-matches",
        action="store_true",
        help="Recompute edge_match_scores_json before rerunning assembly.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for name in args.datasets:
        rerun_dataset(name, DATASETS[name], list(args.algorithms), recompute_matches=bool(args.recompute_matches))


if __name__ == "__main__":
    main()
