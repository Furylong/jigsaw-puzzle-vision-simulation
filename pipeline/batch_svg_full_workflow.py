import argparse
import csv
import json
import os
import random
import re
import subprocess
import sys
import time
import types
from datetime import datetime
from pathlib import Path

import cv2 as cv
import joblib
import numpy as np

import global_assembly
import match_edge_scores
import prepare_edge_json
import run as corner_run


PIPELINE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PIPELINE_ROOT.parent
MODEL_PATH = REPO_ROOT / "models" / "corner_model_640.pkl"
PUZZLE_SOURCE_ROOT = REPO_ROOT / "puzzle_sources"
RAW_SVG_ROOT = PUZZLE_SOURCE_ROOT / "raw_svg"
SHUFFLED_SVG_ROOT = PUZZLE_SOURCE_ROOT / "shuffled_svg"
RASTER_PIECE_ROOT = PUZZLE_SOURCE_ROOT / "raster_pieces"
RESULTS_ROOT = REPO_ROOT / "results"

DATASETS = {
    "3x5": {
        "rows": 3,
        "cols": 5,
        "svg_dir": RAW_SVG_ROOT / "puzzle_300x505_3x5_pieces" / "pieces",
        "shuffled_svg_dir": SHUFFLED_SVG_ROOT / "puzzle_pieces_experimental_set_svg_3x5",
        "jpg_dir": RASTER_PIECE_ROOT / "puzzle_pieces_experimental_set_3x5",
        "workflow_dir": RESULTS_ROOT / "puzzle_cutting_3x5",
    },
    "5x9": {
        "rows": 5,
        "cols": 9,
        "svg_dir": RAW_SVG_ROOT / "puzzle_300x505_5x9_pieces" / "pieces",
        "shuffled_svg_dir": SHUFFLED_SVG_ROOT / "puzzle_pieces_experimental_set_svg_5x9",
        "jpg_dir": RASTER_PIECE_ROOT / "puzzle_pieces_experimental_set_5x9",
        "workflow_dir": RESULTS_ROOT / "puzzle_cutting_5x9",
    },
    "9x16": {
        "rows": 9,
        "cols": 16,
        "svg_dir": RAW_SVG_ROOT / "puzzle_300x505_9x16_pieces" / "pieces",
        "shuffled_svg_dir": SHUFFLED_SVG_ROOT / "puzzle_pieces_experimental_set_svg_9x16",
        "jpg_dir": RASTER_PIECE_ROOT / "puzzle_pieces_experimental_set_9x16",
        "workflow_dir": RESULTS_ROOT / "puzzle_cutting_9x16",
    },
    "11x18": {
        "rows": 11,
        "cols": 18,
        "svg_dir": RAW_SVG_ROOT / "puzzle_300x505_11x18_pieces" / "pieces",
        "shuffled_svg_dir": SHUFFLED_SVG_ROOT / "puzzle_pieces_experimental_set_svg_11x18",
        "jpg_dir": RASTER_PIECE_ROOT / "puzzle_pieces_experimental_set_11x18",
        "workflow_dir": RESULTS_ROOT / "puzzle_cutting_11x18",
    },
    "17x29": {
        "rows": 17,
        "cols": 29,
        "svg_dir": RAW_SVG_ROOT / "puzzle_300x505_17x29_pieces" / "pieces",
        "shuffled_svg_dir": SHUFFLED_SVG_ROOT / "puzzle_pieces_experimental_set_svg_17x29",
        "jpg_dir": RASTER_PIECE_ROOT / "puzzle_pieces_experimental_set_17x29",
        "workflow_dir": RESULTS_ROOT / "puzzle_cutting_17x29",
    },
    "24x41": {
        "rows": 24,
        "cols": 41,
        "svg_dir": RAW_SVG_ROOT / "puzzle_300x505_24x41_pieces" / "pieces",
        "shuffled_svg_dir": SHUFFLED_SVG_ROOT / "puzzle_pieces_experimental_set_svg_24x41",
        "jpg_dir": RASTER_PIECE_ROOT / "puzzle_pieces_experimental_set_24x41",
        "workflow_dir": RESULTS_ROOT / "puzzle_cutting_24x41",
    },
    "6x6": {
        "rows": 6,
        "cols": 6,
        "svg_dir": RAW_SVG_ROOT / "puzzle_pieces_svg_6x6",
        "shuffled_svg_dir": SHUFFLED_SVG_ROOT / "puzzle_pieces_experimental_set_svg_6x6",
        "jpg_dir": RASTER_PIECE_ROOT / "puzzle_pieces_experimental_set_6x6",
        "workflow_dir": RESULTS_ROOT / "puzzle_cutting_6x6",
    },
    "10x10": {
        "rows": 10,
        "cols": 10,
        "svg_dir": RAW_SVG_ROOT / "puzzle_pieces_svg_10x10",
        "shuffled_svg_dir": SHUFFLED_SVG_ROOT / "puzzle_pieces_experimental_set_svg_10x10",
        "jpg_dir": RASTER_PIECE_ROOT / "puzzle_pieces_experimental_set_10x10",
        "workflow_dir": RESULTS_ROOT / "puzzle_cutting_10x10",
    },
    "20x20": {
        "rows": 20,
        "cols": 20,
        "svg_dir": RAW_SVG_ROOT / "puzzle_pieces_svg_20x20",
        "shuffled_svg_dir": SHUFFLED_SVG_ROOT / "puzzle_pieces_experimental_set_svg_20x20",
        "jpg_dir": RASTER_PIECE_ROOT / "puzzle_pieces_experimental_set_20x20",
        "workflow_dir": RESULTS_ROOT / "puzzle_cutting_20x20",
    },
    "30x30": {
        "rows": 30,
        "cols": 30,
        "svg_dir": RAW_SVG_ROOT / "puzzle_pieces_svg_30x30",
        "shuffled_svg_dir": SHUFFLED_SVG_ROOT / "puzzle_pieces_experimental_set_svg_30x30",
        "jpg_dir": RASTER_PIECE_ROOT / "puzzle_pieces_experimental_set_30x30",
        "workflow_dir": RESULTS_ROOT / "puzzle_cutting_30x30",
    },
}

PIECE_POS_RE = re.compile(r"piece_r(\d+)_c(\d+)\.svg$", re.IGNORECASE)
LETTER_POS_RE = re.compile(r"([A-Z]+)(\d+)\.svg$", re.IGNORECASE)


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def repo_path(path: Path | str) -> str:
    p = Path(path)
    if not p.is_absolute():
        p = REPO_ROOT / p
    p = p.resolve()
    try:
        return p.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(p)


def fs_path(path: Path | str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def normalize_result_paths(record: dict) -> dict:
    out = dict(record)
    for key in (
        "layout_path",
        "score_path",
        "debug_path",
        "preview_path",
        "stitched_preview_path",
        "ground_truth_check_json",
    ):
        if out.get(key):
            out[key] = repo_path(out[key])
    return out


def auto_topk_per_edge(rows: int, cols: int) -> int:
    num_pieces = int(rows) * int(cols)
    if num_pieces <= 150:
        return 30
    if num_pieces <= 300:
        return 50
    if num_pieces <= 600:
        return 80
    return 120


def prepare_sklearn_unpickle_env() -> None:
    # Current local wheels for pandas/pyarrow are ABI-incompatible with NumPy 2.x.
    # The saved corner model only needs sklearn classes to unpickle, not these optional deps.
    if "pandas" not in sys.modules:
        pandas_stub = types.ModuleType("pandas")
        pandas_stub.__version__ = "0.0"

        class _StubDataFrame:
            pass

        class _StubSeries:
            pass

        class _StubIndex:
            pass

        class _StubMultiIndex(_StubIndex):
            pass

        pandas_stub.DataFrame = _StubDataFrame
        pandas_stub.Series = _StubSeries
        pandas_stub.Index = _StubIndex
        pandas_stub.MultiIndex = _StubMultiIndex
        sys.modules["pandas"] = pandas_stub

    if "pyarrow" not in sys.modules:
        pyarrow_stub = types.ModuleType("pyarrow")
        pyarrow_stub.__version__ = "0.0"
        sys.modules["pyarrow"] = pyarrow_stub


def run_cmd(args: list[str]) -> None:
    print(f"[CMD] {' '.join(args)}", flush=True)
    subprocess.run(args, cwd=str(REPO_ROOT), check=True)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def parse_piece_position(name: str) -> tuple[int, int]:
    base = Path(name).name
    m = PIECE_POS_RE.fullmatch(base)
    if m:
        return int(m.group(1)), int(m.group(2))

    m = LETTER_POS_RE.fullmatch(base)
    if m:
        letters = m.group(1).upper()
        col = int(m.group(2))
        row = 0
        for ch in letters:
            row = row * 26 + (ord(ch) - ord("A") + 1)
        return int(row), int(col)

    raise ValueError(f"Cannot parse ground-truth row/col from filename: {name}")


def build_jpg_manifest(shuffled_svg_dir: Path, jpg_dir: Path) -> Path:
    svg_files = sorted(shuffled_svg_dir.glob("*.svg"))
    items = []
    for i, svg_path in enumerate(svg_files, start=1):
        jpg_path = jpg_dir / f"piece_{i:03d}.jpg"
        items.append(
            {
                "piece_order": int(i),
                "svg_name": svg_path.name,
                "svg_path": repo_path(svg_path),
                "jpg_name": jpg_path.name,
                "jpg_path": repo_path(jpg_path),
            }
        )
    manifest_path = jpg_dir / "jpg_export_manifest.json"
    write_json(
        manifest_path,
        {
            "created_at": now_iso(),
            "input_svg_dir": repo_path(shuffled_svg_dir),
            "output_jpg_dir": repo_path(jpg_dir),
            "num_items": len(items),
            "items": items,
        },
    )
    return manifest_path


def build_jpg_manifest_from_source_svg(source_svg_dir: Path, jpg_dir: Path) -> Path:
    svg_files = sorted(source_svg_dir.glob("*.svg"))
    items = []
    for i, svg_path in enumerate(svg_files, start=1):
        jpg_path = jpg_dir / f"piece_{i:03d}.jpg"
        items.append(
            {
                "piece_order": int(i),
                "source_svg_name": svg_path.name,
                "source_svg_path": repo_path(svg_path),
                "jpg_name": jpg_path.name,
                "jpg_path": repo_path(jpg_path),
            }
        )
    manifest_path = jpg_dir / "jpg_export_manifest.json"
    write_json(
        manifest_path,
        {
            "created_at": now_iso(),
            "input_svg_dir": repo_path(source_svg_dir),
            "output_jpg_dir": repo_path(jpg_dir),
            "num_items": len(items),
            "items": items,
        },
    )
    return manifest_path


def write_source_ground_truth(source_dir: Path, workflow_dir: Path, rows: int, cols: int) -> Path:
    items = []
    table = [[None for _ in range(int(cols))] for _ in range(int(rows))]
    for svg_path in sorted(source_dir.glob("*.svg")):
        row, col = parse_piece_position(svg_path.name)
        rec = {
            "source_svg_name": svg_path.name,
            "source_svg_path": repo_path(svg_path),
            "ground_truth_row": int(row),
            "ground_truth_col": int(col),
        }
        items.append(rec)
        table[row - 1][col - 1] = svg_path.name

    out_path = workflow_dir / "source_ground_truth_layout.json"
    write_json(
        out_path,
        {
            "created_at": now_iso(),
            "source_svg_dir": repo_path(source_dir),
            "rows": int(rows),
            "cols": int(cols),
            "items": items,
            "table": table,
        },
    )
    return out_path


def build_piece_ground_truth_lookup(
    shuffle_mapping_csv: Path,
    jpg_manifest_json: Path,
    workflow_dir: Path,
) -> Path:
    shuffle_map = {}
    with shuffle_mapping_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            shuffle_map[row["output_filename"]] = row["source_filename"]

    with jpg_manifest_json.open("r", encoding="utf-8") as f:
        jpg_manifest = json.load(f)

    items = []
    for item in jpg_manifest.get("items", []):
        shuffled_svg_name = item["svg_name"]
        source_svg_name = shuffle_map[shuffled_svg_name]
        gt_row, gt_col = parse_piece_position(source_svg_name)
        piece_order = int(item["piece_order"])
        jpg_name = item["jpg_name"]
        piece_id = f"{piece_order:04d}_{Path(jpg_name).stem}"
        items.append(
            {
                "piece_order": piece_order,
                "piece_id": piece_id,
                "jpg_name": jpg_name,
                "jpg_path": item["jpg_path"],
                "shuffled_svg_name": shuffled_svg_name,
                "source_svg_name": source_svg_name,
                "ground_truth_row": int(gt_row),
                "ground_truth_col": int(gt_col),
            }
        )

    out_path = workflow_dir / "piece_ground_truth_lookup.json"
    write_json(
        out_path,
        {
            "created_at": now_iso(),
            "shuffle_mapping_csv": repo_path(shuffle_mapping_csv),
            "jpg_manifest_json": repo_path(jpg_manifest_json),
            "num_items": len(items),
            "items": items,
        },
    )
    return out_path


def build_piece_ground_truth_lookup_from_jpg_shuffle(
    shuffle_mapping_csv: Path,
    source_jpg_manifest_json: Path,
    workflow_dir: Path,
) -> Path:
    shuffle_map = {}
    with shuffle_mapping_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            shuffle_map[row["output_filename"]] = row["source_filename"]

    with source_jpg_manifest_json.open("r", encoding="utf-8") as f:
        jpg_manifest = json.load(f)

    source_jpg_to_svg = {}
    source_jpg_to_path = {}
    for item in jpg_manifest.get("items", []):
        source_jpg_to_svg[item["jpg_name"]] = item["source_svg_name"]
        source_jpg_to_path[item["jpg_name"]] = item["jpg_path"]

    items = []
    for output_jpg_name in sorted(shuffle_map.keys()):
        source_jpg_name = shuffle_map[output_jpg_name]
        source_svg_name = source_jpg_to_svg[source_jpg_name]
        gt_row, gt_col = parse_piece_position(source_svg_name)
        piece_order = int(Path(output_jpg_name).stem.split("_")[-1])
        piece_id = f"{piece_order:04d}_{Path(output_jpg_name).stem}"
        items.append(
            {
                "piece_order": piece_order,
                "piece_id": piece_id,
                "jpg_name": output_jpg_name,
                "jpg_path": repo_path(shuffle_mapping_csv.parent / output_jpg_name),
                "source_jpg_name": source_jpg_name,
                "source_jpg_path": source_jpg_to_path[source_jpg_name],
                "source_svg_name": source_svg_name,
                "ground_truth_row": int(gt_row),
                "ground_truth_col": int(gt_col),
            }
        )

    out_path = workflow_dir / "piece_ground_truth_lookup.json"
    write_json(
        out_path,
        {
            "created_at": now_iso(),
            "shuffle_mapping_csv": repo_path(shuffle_mapping_csv),
            "jpg_manifest_json": repo_path(source_jpg_manifest_json),
            "num_items": len(items),
            "items": items,
        },
    )
    return out_path


def evaluate_layout_against_ground_truth(
    layout_path: Path,
    piece_ground_truth_lookup_json: Path,
) -> Path:
    with layout_path.open("r", encoding="utf-8") as f:
        layout = json.load(f)
    with piece_ground_truth_lookup_json.open("r", encoding="utf-8") as f:
        gt_lookup_payload = json.load(f)

    gt_by_piece = {it["piece_id"]: it for it in gt_lookup_payload.get("items", [])}
    grid = layout.get("grid", [])
    rows = int(layout.get("rows", len(grid)))
    cols = int(layout.get("cols", len(grid[0]) if grid else 0))

    def rotate_position(row: int, col: int, deg: int) -> tuple[int, int]:
        if deg == 0:
            return int(row), int(col)
        if deg == 90:
            return int(col), int(cols + 1 - row)
        if deg == 180:
            return int(rows + 1 - row), int(cols + 1 - col)
        if deg == 270:
            return int(rows + 1 - col), int(row)
        raise ValueError(f"Unsupported rotation: {deg}")

    forced_rotation_deg = 90
    tf_table = []
    detail_table = []
    correct = 0
    total = 0
    for r, row_items in enumerate(grid, start=1):
        tf_row = []
        detail_row = []
        for c, cell in enumerate(row_items, start=1):
            total += 1
            if not cell:
                tf_row.append(False)
                detail_row.append(
                    {
                        "predicted_row": int(r),
                        "predicted_col": int(c),
                        "piece_id": None,
                        "source_svg_name": None,
                        "ground_truth_row": None,
                        "ground_truth_col": None,
                        "rotated_ground_truth_row": None,
                        "rotated_ground_truth_col": None,
                        "match": False,
                    }
                )
                continue

            piece_id = cell["piece_id"]
            gt = gt_by_piece.get(piece_id)
            if gt:
                gt_row = int(gt["ground_truth_row"])
                gt_col = int(gt["ground_truth_col"])
                rot_row, rot_col = rotate_position(gt_row, gt_col, forced_rotation_deg)
                match = bool(rot_row == int(r) and rot_col == int(c))
            else:
                gt_row = None
                gt_col = None
                rot_row = None
                rot_col = None
                match = False

            if match:
                correct += 1
            tf_row.append(match)
            detail_row.append(
                {
                    "predicted_row": int(r),
                    "predicted_col": int(c),
                    "piece_id": piece_id,
                    "source_svg_name": gt["source_svg_name"] if gt else None,
                    "ground_truth_row": gt_row,
                    "ground_truth_col": gt_col,
                    "rotated_ground_truth_row": rot_row,
                    "rotated_ground_truth_col": rot_col,
                    "match": match,
                }
            )
        tf_table.append(tf_row)
        detail_table.append(detail_row)

    success_rate = 0.0 if total == 0 else float(correct) / float(total)
    out_path = layout_path.parent / "global_assembly_ground_truth_check.json"
    write_json(
        out_path,
        {
            "created_at": now_iso(),
            "algorithm": layout.get("algorithm"),
            "rows": rows,
            "cols": cols,
            "layout_path": repo_path(layout_path),
            "ground_truth_lookup_json": repo_path(piece_ground_truth_lookup_json),
            "comparison_mode": "fixed_global_rotation",
            "forced_global_rotation_deg": int(forced_rotation_deg),
            "best_global_rotation_deg": int(forced_rotation_deg),
            "rotation_candidates": [
                {
                    "rotation_deg": int(forced_rotation_deg),
                    "correct_count": int(correct),
                    "total_count": int(total),
                    "success_rate": float(success_rate),
                }
            ],
            "tf_table": tf_table,
            "details": detail_table,
            "correct_count": int(correct),
            "total_count": int(total),
            "success_rate": float(success_rate),
        },
    )
    return out_path


def shuffle_svg_dataset(source_dir: Path, shuffled_dir: Path) -> Path:
    run_cmd(
        [
            sys.executable,
            str(PIPELINE_ROOT / "shuffle_puzzle_svg.py"),
            str(source_dir),
            "--output-dir",
            str(shuffled_dir),
            "--seed",
            "42",
        ]
    )
    return shuffled_dir / "shuffle_mapping.csv"


def convert_svg_dir_to_jpg(shuffled_svg_dir: Path, jpg_dir: Path) -> Path:
    run_cmd(
        [
            sys.executable,
            str(PIPELINE_ROOT / "puzzle_cutting.py"),
            str(shuffled_svg_dir),
            "--output-dir",
            str(jpg_dir),
            "--scale",
            "8",
            "--padding",
            "8",
        ]
    )
    return build_jpg_manifest(shuffled_svg_dir, jpg_dir)


def run_corner_inference(input_dir: Path, output_root: Path) -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    prepare_sklearn_unpickle_env()
    bundle = joblib.load(str(MODEL_PATH))
    model = bundle["model"]
    images = corner_run.list_input_images(input_dir)

    vis_dir = output_root / "piece_visualizations"
    json_dir = output_root / "piece_corners_json"
    output_root.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)

    ordered_summary = []
    ok = 0
    fail = []

    for i, image_path in enumerate(images, start=1):
        try:
            img, contour = corner_run.preprocess_to_contour(image_path)
            X = corner_run.contour_features(contour)
            prob = model.predict_proba(X)[:, 1]
            corner_idx = corner_run.decode_four_corners(contour, prob)
            corner_pts = contour[np.asarray(corner_idx, dtype=np.int32)]

            vis = corner_run.draw_result(img, contour, corner_idx, prob)
            out_img = vis_dir / f"{i:04d}_{image_path.stem}_corner.png"
            if not cv.imwrite(str(out_img), vis):
                raise IOError(f"Failed to save image: {out_img}")

            payload = {
                "piece_order": int(i),
                "image_path": repo_path(image_path),
                "image_name": image_path.name,
                "num_contour_points": int(len(contour)),
                "contour_points_xy": [[float(x), float(y)] for x, y in contour],
                "corner_indices_pred": [int(x) for x in corner_idx],
                "corner_points_xy_pred": [[float(x), float(y)] for x, y in corner_pts],
                "model_path": repo_path(MODEL_PATH),
            }
            out_json = json_dir / f"{i:04d}_{image_path.stem}_corner.json"
            write_json(out_json, payload)

            ordered_summary.append(
                {
                    "piece_order": int(i),
                    "image_name": image_path.name,
                    "image_path": repo_path(image_path),
                    "corner_indices_pred": [int(x) for x in corner_idx],
                    "corner_points_xy_pred": [[float(x), float(y)] for x, y in corner_pts],
                    "piece_json_path": repo_path(out_json),
                    "piece_vis_path": repo_path(out_img),
                }
            )
            ok += 1
            print(f"[corner {i}/{len(images)}] OK  {image_path.name}", flush=True)
        except Exception as e:
            fail.append({"image_path": repo_path(image_path), "reason": str(e)})
            print(f"[corner {i}/{len(images)}] FAIL {image_path.name} reason={e}", flush=True)

    summary_path = json_dir / "all_pieces_corner_summary.json"
    write_json(
        summary_path,
        {
            "created_at": now_iso(),
            "input_path": repo_path(input_dir),
            "output_root": repo_path(output_root),
            "num_total": len(images),
            "num_success": ok,
            "num_fail": len(fail),
            "fail_items": fail,
            "items": ordered_summary,
        },
    )
    return {
        "num_total": len(images),
        "num_success": ok,
        "num_fail": len(fail),
        "summary_path": repo_path(summary_path),
    }


def prepare_edges(workflow_dir: Path) -> dict:
    corner_dir = workflow_dir / "piece_corners_json"
    out_dir = workflow_dir / "piece_edges_json"
    out_dir.mkdir(parents=True, exist_ok=True)

    pieces = prepare_edge_json.load_piece_list(corner_dir)
    results = []
    fail = []
    for i, pm in enumerate(pieces, start=1):
        try:
            rec = prepare_edge_json.process_one_piece(pm, trim_ratio_each_end=0.04, edge_samples=200)
            results.append(rec)
            out_name = f"{int(rec['piece_order']):04d}_{Path(rec['image_name']).stem}_edges.json"
            write_json(out_dir / out_name, rec)
            print(f"[edge {i}/{len(pieces)}] OK  {out_name}", flush=True)
        except Exception as e:
            fail.append({"piece_json_path": str(pm.get("piece_json_path", "")), "reason": str(e)})
            print(f"[edge {i}/{len(pieces)}] FAIL {pm.get('image_name', '')} reason={e}", flush=True)

    boundary_ids = [r["piece_id"] for r in results if r.get("piece_tags", {}).get("piece_group_tag") == "boundary"]
    interior_ids = [r["piece_id"] for r in results if r.get("piece_tags", {}).get("piece_group_tag") == "interior"]
    corner_ids = [r["piece_id"] for r in results if r.get("piece_tags", {}).get("piece_type_tag") == "corner"]
    border_ids = [r["piece_id"] for r in results if r.get("piece_tags", {}).get("piece_type_tag") == "border"]

    summary_path = out_dir / "all_pieces_edge_summary.json"
    write_json(
        summary_path,
        {
            "created_at": now_iso(),
            "input_corner_json_dir": repo_path(corner_dir),
            "output_edge_json_dir": repo_path(out_dir),
            "num_total": int(len(pieces)),
            "num_success": int(len(results)),
            "num_fail": int(len(fail)),
            "config": {
                "edge_samples": 200,
                "trim_ratio_each_end": 0.04,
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
                    "edge_json_path": repo_path(out_dir / f"{int(r['piece_order']):04d}_{Path(r['image_name']).stem}_edges.json"),
                }
                for r in results
            ],
        },
    )
    return {
        "num_total": len(pieces),
        "num_success": len(results),
        "num_fail": len(fail),
        "summary_path": repo_path(summary_path),
    }


def _push_topk_candidate(bucket: dict, src_edge: str, candidate: dict, topk: int) -> None:
    lst = bucket.setdefault(src_edge, [])
    lst.append(candidate)
    lst.sort(key=lambda x: float(x["score_total"]))
    if len(lst) > int(topk):
        del lst[int(topk) :]


def compute_edge_matches(workflow_dir: Path, topk_per_edge: int = 30, write_all_scores: bool = True) -> dict:
    in_dir = workflow_dir / "piece_edges_json"
    out_dir = workflow_dir / "edge_match_scores_json"
    out_dir.mkdir(parents=True, exist_ok=True)

    edges = match_edge_scores.load_edges(in_dir)
    cfg = {
        "allow_flat_pairs": False,
        "include_unknown": True,
        "arc_ratio_max": 1.80,
        "chord_ratio_max": 1.80,
        "max_shift_points": 12,
        "min_overlap_ratio": 0.75,
        "w_shape": 0.80,
        "w_len": 0.15,
        "w_curv": 0.05,
        "w_type": 0.05,
        "len_arc_weight": 0.8,
        "unknown_type_penalty_lambda": 0.30,
        "curv_fallback_penalty": 1.0,
    }

    n = len(edges)
    records = [] if write_all_scores else None
    topk = {}
    skip_counts = {}
    total_pairs = 0
    scored_pairs = 0
    for i in range(n):
        ea = edges[i]
        for j in range(i + 1, n):
            eb = edges[j]
            total_pairs += 1
            ok, res = match_edge_scores.compute_pair_score(ea, eb, cfg)
            if ok:
                scored_pairs += 1
                if records is not None:
                    records.append(res)

                pa = {
                    "neighbor_edge_id": str(res["edge_b_id"]),
                    "neighbor_piece_id": str(res["piece_b"]),
                    "neighbor_side_id": int(res["side_b"]),
                    "score_total": float(res["score_total"]),
                    "similarity": float(res["similarity"]),
                    "type_status": str(res["type_status"]),
                    "score_components": res["score_components"],
                }
                pb = {
                    "neighbor_edge_id": str(res["edge_a_id"]),
                    "neighbor_piece_id": str(res["piece_a"]),
                    "neighbor_side_id": int(res["side_a"]),
                    "score_total": float(res["score_total"]),
                    "similarity": float(res["similarity"]),
                    "type_status": str(res["type_status"]),
                    "score_components": res["score_components"],
                }
                _push_topk_candidate(topk, str(res["edge_a_id"]), pa, int(topk_per_edge))
                _push_topk_candidate(topk, str(res["edge_b_id"]), pb, int(topk_per_edge))
            else:
                key = str(res.get("skip_reason", "unknown_skip"))
                skip_counts[key] = int(skip_counts.get(key, 0)) + 1
        if (i + 1) % 80 == 0 or (i + 1) == n:
            print(f"[match {i + 1}/{n}] scanned={total_pairs} scored={scored_pairs}", flush=True)

    all_json = out_dir / "edge_match_scores_all.json"
    if records is not None:
        records_sorted = sorted(records, key=lambda x: float(x["score_total"]))
        write_json(
            all_json,
            {
                "created_at": now_iso(),
                "input_edge_json_dir": repo_path(in_dir),
                "config": cfg,
                "num_edges": n,
                "num_total_pairs": total_pairs,
                "num_scored_pairs": scored_pairs,
                "skip_counts": skip_counts,
                "items": records_sorted,
            },
        )
    elif all_json.exists():
        all_json.unlink()

    for eid, cand in topk.items():
        cand.sort(key=lambda x: float(x["score_total"]))

    topk_json = out_dir / "edge_match_scores_topk.json"
    write_json(
        topk_json,
        {
            "created_at": now_iso(),
            "input_edge_json_dir": repo_path(in_dir),
            "config": cfg,
            "topk_per_edge": int(topk_per_edge),
            "items": topk,
        },
    )

    summary_json = out_dir / "edge_match_scores_summary.json"
    write_json(
        summary_json,
        {
            "created_at": now_iso(),
            "input_edge_json_dir": repo_path(in_dir),
            "output_dir": repo_path(out_dir),
            "config": cfg,
            "topk_per_edge": int(topk_per_edge),
            "num_edges": n,
            "num_total_pairs": total_pairs,
            "num_scored_pairs": scored_pairs,
            "skip_counts": skip_counts,
            "all_scores_json": repo_path(all_json) if all_json.exists() else None,
            "topk_json": repo_path(topk_json),
        },
    )

    return {
        "num_edges": n,
        "num_total_pairs": total_pairs,
        "num_scored_pairs": scored_pairs,
        "all_scores_json": repo_path(all_json) if all_json.exists() else None,
        "topk_json": repo_path(topk_json),
        "summary_json": repo_path(summary_json),
    }


def run_global_assembly_suite(workflow_dir: Path, rows: int, cols: int) -> dict:
    edge_dir = workflow_dir / "piece_edges_json"
    topk_json = workflow_dir / "edge_match_scores_json" / "edge_match_scores_topk.json"
    all_json = workflow_dir / "edge_match_scores_json" / "edge_match_scores_all.json"
    out_root = workflow_dir / "global_assembly_results"
    out_root.mkdir(parents=True, exist_ok=True)

    random.seed(42)
    np.random.seed(42)
    ctx = global_assembly.build_context(
        str(edge_dir),
        str(topk_json),
        rows=int(rows),
        cols=int(cols),
        all_scores_json_path=str(all_json),
    )
    summary = []
    for mode in global_assembly.ALGORITHM_ORDER:
        print(f"[assembly] algorithm={mode}", flush=True)
        rec = global_assembly.run_and_save(
            ctx,
            mode,
            str(out_root),
            stitched_row_pitch_scale=None,
            stitched_col_pitch_scale=None,
        )
        rec = normalize_result_paths(rec)
        summary.append(rec)
        print(
            f"[assembly] {mode} time={rec['runtime_sec']:.2f}s total={rec['total_score']:.4f}",
            flush=True,
        )

    summary_path = out_root / "global_assembly_run_summary.json"
    write_json(
        summary_path,
        {
            "created_at": now_iso(),
            "grid_rows": int(rows),
            "grid_cols": int(cols),
            "runs": summary,
        },
    )
    return {
        "summary_path": repo_path(summary_path),
        "runs": summary,
    }


def process_dataset(name: str, cfg: dict) -> dict:
    source_dir = Path(cfg["svg_dir"])
    shuffled_svg_dir = Path(cfg["shuffled_svg_dir"])
    jpg_dir = Path(cfg["jpg_dir"])
    workflow_dir = Path(cfg["workflow_dir"])

    print(f"[dataset] {name} start", flush=True)
    t0 = time.time()
    topk_per_edge = auto_topk_per_edge(int(cfg["rows"]), int(cfg["cols"]))
    workflow_dir.mkdir(parents=True, exist_ok=True)
    source_gt_layout = write_source_ground_truth(source_dir, workflow_dir, rows=int(cfg["rows"]), cols=int(cfg["cols"]))
    shuffle_mapping = shuffle_svg_dataset(source_dir, shuffled_svg_dir)
    jpg_manifest = convert_svg_dir_to_jpg(shuffled_svg_dir, jpg_dir)
    piece_gt_lookup = build_piece_ground_truth_lookup(shuffle_mapping, jpg_manifest, workflow_dir)
    corner_summary = run_corner_inference(jpg_dir, workflow_dir)
    edge_summary = prepare_edges(workflow_dir)
    match_summary = compute_edge_matches(workflow_dir, topk_per_edge=topk_per_edge)
    assembly_summary = run_global_assembly_suite(workflow_dir, rows=int(cfg["rows"]), cols=int(cfg["cols"]))
    evaluation_results = []
    for run_rec in assembly_summary["runs"]:
        eval_path = evaluate_layout_against_ground_truth(fs_path(run_rec["layout_path"]), piece_gt_lookup)
        with eval_path.open("r", encoding="utf-8") as f:
            eval_payload = json.load(f)
        run_rec["ground_truth_check_json"] = repo_path(eval_path)
        run_rec["forced_global_rotation_deg"] = int(eval_payload.get("forced_global_rotation_deg", 90))
        run_rec["best_global_rotation_deg"] = int(eval_payload.get("best_global_rotation_deg", 90))
        run_rec["success_rate_after_global_rotation"] = float(eval_payload.get("success_rate", 0.0))
        evaluation_results.append(
            {
                "algorithm": run_rec["algorithm"],
                "ground_truth_check_json": repo_path(eval_path),
                "forced_global_rotation_deg": int(eval_payload.get("forced_global_rotation_deg", 90)),
                "best_global_rotation_deg": int(eval_payload.get("best_global_rotation_deg", 90)),
                "success_rate": float(eval_payload.get("success_rate", 0.0)),
            }
        )
    elapsed = time.time() - t0

    result = {
        "dataset": name,
        "rows": int(cfg["rows"]),
        "cols": int(cfg["cols"]),
        "source_svg_dir": repo_path(source_dir),
        "shuffled_svg_dir": repo_path(shuffled_svg_dir),
        "jpg_dir": repo_path(jpg_dir),
        "workflow_dir": repo_path(workflow_dir),
        "source_ground_truth_layout_json": repo_path(source_gt_layout),
        "shuffle_mapping_csv": repo_path(shuffle_mapping),
        "jpg_manifest_json": repo_path(jpg_manifest),
        "piece_ground_truth_lookup_json": repo_path(piece_gt_lookup),
        "corner_summary": corner_summary,
        "edge_summary": edge_summary,
        "match_summary": match_summary,
        "assembly_summary": assembly_summary,
        "ground_truth_evaluations": evaluation_results,
        "runtime_sec": elapsed,
    }
    write_json(
        workflow_dir / "dataset_process_summary.json",
        {
            "created_at": now_iso(),
            **result,
        },
    )
    print(f"[dataset] {name} done in {elapsed:.2f}s", flush=True)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the full JPG-based puzzle workflow for multiple SVG datasets.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["6x6", "10x10", "20x20", "30x30"],
        choices=sorted(DATASETS.keys()),
        help="Datasets to process.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model file: {MODEL_PATH}")

    all_results = []
    for name in args.datasets:
        all_results.append(process_dataset(name, DATASETS[name]))

    write_json(
        RESULTS_ROOT / "batch_svg_full_workflow_summary.json",
        {
            "created_at": now_iso(),
            "model_path": repo_path(MODEL_PATH),
            "datasets": all_results,
        },
    )


if __name__ == "__main__":
    main()
