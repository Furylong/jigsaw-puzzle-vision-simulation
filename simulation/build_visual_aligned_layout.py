#!/usr/bin/env python3
"""
Build explicit MuJoCo placements from a stitched 2D assembly layout using the
same contour-center reference that the simulation-side vision stack uses.

This keeps target placement centers consistent with:
1. the stitched-preview rendering geometry from `pipeline/global_assembly.py`
2. the MuJoCo mesh origin convention (piece meshes centered at polygon centroid)
3. the camera-side piece detection center derived from segmentation contours
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
PIPELINE_ROOT = REPO_ROOT / "pipeline"
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

import global_assembly as ga  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build visual-center-aligned MuJoCo assembly placements.")
    parser.add_argument(
        "--predicted-layout",
        required=True,
        help="Path to predicted stitched layout JSON (global_assembly_layout.json).",
    )
    parser.add_argument(
        "--piece-lookup",
        required=True,
        help="Path to piece_ground_truth_lookup.json mapping shuffled ids to source SVG ids.",
    )
    parser.add_argument(
        "--edge-json-dir",
        required=True,
        help="Directory with *_edges.json files used by pipeline/global_assembly.py.",
    )
    parser.add_argument(
        "--reference-world-layout",
        required=True,
        help="Explicit placements JSON giving the workspace-scaled ground-truth world centers.",
    )
    parser.add_argument(
        "--run-summary",
        required=True,
        help="global_assembly_run_summary.json or dataset summary containing stitched pitch scales.",
    )
    parser.add_argument(
        "--algorithm",
        default="proposed",
        help="Algorithm key inside the run summary. Default: proposed",
    )
    parser.add_argument(
        "--output-json",
        required=True,
        help="Output explicit placements JSON path.",
    )
    parser.add_argument(
        "--fit-mode",
        choices=("affine", "axis_linear"),
        default="affine",
        help="How to map stitched-preview centers into world coordinates. "
        "'affine' allows shear; 'axis_linear' only fits world_x from preview_y and world_y from preview_x.",
    )
    parser.add_argument(
        "--piece-id-mode",
        choices=("source", "direct"),
        default="source",
        help="Use source piece ids (A1/C5 style) or direct shuffled solver ids in placements.",
    )
    parser.add_argument(
        "--mirror-world-y",
        action="store_true",
        help="Mirror the fitted world Y coordinates about the placement center. "
        "Use this when the stitched preview horizontal axis must match the D435 camera view.",
    )
    parser.add_argument(
        "--mirror-world-x",
        action="store_true",
        help="Mirror the fitted world X coordinates about the placement center. "
        "Use this when the stitched preview vertical axis must match the D435 camera view.",
    )
    parser.add_argument(
        "--world-offset-x",
        type=float,
        default=0.0,
        help="Additional world-space X translation in meters applied after mirroring.",
    )
    parser.add_argument(
        "--world-offset-y",
        type=float,
        default=0.0,
        help="Additional world-space Y translation in meters applied after mirroring.",
    )
    parser.add_argument(
        "--snap-rows-cols",
        action="store_true",
        help="Snap all placements in the same row to a common X and all placements in the same column to a common Y. "
        "Useful when small affine-fit shear causes assembled row/column edges not to be flush.",
    )
    parser.add_argument(
        "--rotation-sign",
        type=int,
        choices=(-1, 1),
        default=-1,
        help="Sign applied to 90-degree rotation steps when exporting yaw_rad.",
    )
    parser.add_argument(
        "--rotation-quarter-turn-offset",
        type=int,
        default=0,
        help="Additional quarter-turn offset applied after rotation_sign * rotation_steps.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def alpha_centroid_rgba(rgba_img) -> np.ndarray:
    alpha = np.asarray(rgba_img.split()[-1], dtype=np.float64)
    ys, xs = np.nonzero(alpha > 0)
    if len(xs) == 0:
        return np.asarray([0.5 * rgba_img.width, 0.5 * rgba_img.height], dtype=np.float64)
    weights = alpha[ys, xs]
    if float(np.sum(weights)) <= 1e-9:
        return np.asarray([float(np.mean(xs)), float(np.mean(ys))], dtype=np.float64)
    cx = float(np.sum(xs * weights) / np.sum(weights))
    cy = float(np.sum(ys * weights) / np.sum(weights))
    return np.asarray([cx, cy], dtype=np.float64)


def build_centroid_lookup_for_grid(
    grid: list[list[dict]],
    pieces: dict[str, ga.PieceInfo],
    row_pitch_scale: float,
    col_pitch_scale: float,
    core_size: int = 120,
    source_max_side: int = 420,
) -> dict[str, dict]:
    margin = int(round(1.25 * float(core_size)))
    row_pitch = float(core_size) * float(row_pitch_scale)
    col_pitch = float(core_size) * float(col_pitch_scale)

    out: dict[str, dict] = {}
    for r, row in enumerate(grid):
        for c, cell in enumerate(row):
            piece_id = str(cell["piece_id"])
            rot = int(cell.get("rotation", 0))
            piece = pieces[piece_id]
            built = ga.build_piece_rgba_for_stitch(piece, rot, source_max_side=source_max_side)
            if built is None:
                raise RuntimeError(f"Failed to build stitched RGBA for piece {piece_id}")
            rgba_piece, corners = built
            if rgba_piece.width < 2 or rgba_piece.height < 2:
                raise RuntimeError(f"Invalid stitched RGBA size for piece {piece_id}")

            scale = None
            tl = None
            if corners is not None and corners.shape == (4, 2):
                ordered = ga.order_quad_corners_tl_tr_br_bl(corners)
                if ordered is not None:
                    tl, tr, br, bl = ordered
                    edge_lens = [
                        float(np.linalg.norm(tr - tl)),
                        float(np.linalg.norm(br - bl)),
                        float(np.linalg.norm(bl - tl)),
                        float(np.linalg.norm(br - tr)),
                    ]
                    core_nom = max(1.0, float(np.mean(edge_lens)))
                    scale = float(core_size) / core_nom

            if scale is None or not np.isfinite(scale) or scale <= 0:
                scale = float(core_size) / max(1.0, float(max(rgba_piece.width, rgba_piece.height)))

            nw = max(1, int(round(rgba_piece.width * scale)))
            nh = max(1, int(round(rgba_piece.height * scale)))
            rgba_piece = rgba_piece.resize((nw, nh), ga.Image.Resampling.BICUBIC)

            if tl is not None:
                tl_scaled = tl * scale
                px = int(round(margin + c * col_pitch - tl_scaled[0]))
                py = int(round(margin + r * row_pitch - tl_scaled[1]))
            else:
                px = int(round(margin + c * col_pitch + 0.5 * core_size - 0.5 * nw))
                py = int(round(margin + r * row_pitch + 0.5 * core_size - 0.5 * nh))

            local_ctr = alpha_centroid_rgba(rgba_piece)
            ctr = np.asarray([px, py], dtype=np.float64) + local_ctr
            out[piece_id] = {
                "piece_id": piece_id,
                "row": r,
                "col": c,
                "rotation": rot,
                "centroid_px": ctr.tolist(),
            }
    return out


def build_ground_truth_shuffled_grid(
    source_ground_truth: dict,
    source_to_shuffled: dict[str, str],
) -> list[list[dict]]:
    rows = int(source_ground_truth["rows"])
    cols = int(source_ground_truth["cols"])
    table = source_ground_truth["table"]
    grid: list[list[dict]] = []
    for r in range(rows):
        row: list[dict] = []
        for c in range(cols):
            source_svg = str(table[r][c])
            source_piece = Path(source_svg).stem
            shuffled_piece = source_to_shuffled[source_piece]
            row.append({"piece_id": shuffled_piece, "rotation": 0})
        grid.append(row)
    return grid


def extract_scales(run_summary: dict, algorithm: str) -> tuple[float, float]:
    runs = run_summary.get("runs")
    if isinstance(runs, list):
        for rec in runs:
            if str(rec.get("algorithm", "")).lower() == algorithm.lower():
                return float(rec["stitched_row_pitch_scale"]), float(rec["stitched_col_pitch_scale"])
    assembly_runs = run_summary.get("assembly_summary", {}).get("runs", [])
    for rec in assembly_runs:
        if str(rec.get("algorithm", "")).lower() == algorithm.lower():
            return float(rec["stitched_row_pitch_scale"]), float(rec["stitched_col_pitch_scale"])
    raise KeyError(f"Could not find algorithm '{algorithm}' in run summary.")


def fit_affine_2d(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    if src_pts.shape != dst_pts.shape or src_pts.shape[1] != 2:
        raise ValueError("Affine fit requires Nx2 source and destination points.")
    ones = np.ones((src_pts.shape[0], 1), dtype=np.float64)
    a = np.hstack([src_pts, ones])
    tx, *_ = np.linalg.lstsq(a, dst_pts[:, 0], rcond=None)
    ty, *_ = np.linalg.lstsq(a, dst_pts[:, 1], rcond=None)
    return np.vstack([tx, ty])


def apply_affine_2d(transform: np.ndarray, pt: np.ndarray) -> np.ndarray:
    vec = np.asarray([pt[0], pt[1], 1.0], dtype=np.float64)
    return transform @ vec


def fit_axis_linear_2d(src_pts: np.ndarray, dst_pts: np.ndarray) -> dict[str, float]:
    if src_pts.shape != dst_pts.shape or src_pts.shape[1] != 2:
        raise ValueError("Axis-linear fit requires Nx2 source and destination points.")
    src_x = src_pts[:, 0]
    src_y = src_pts[:, 1]
    dst_x = dst_pts[:, 0]
    dst_y = dst_pts[:, 1]
    ax, bx = np.linalg.lstsq(np.vstack([src_y, np.ones_like(src_y)]).T, dst_x, rcond=None)[0]
    ay, by = np.linalg.lstsq(np.vstack([src_x, np.ones_like(src_x)]).T, dst_y, rcond=None)[0]
    return {
        "world_x_from_preview_y_scale": float(ax),
        "world_x_bias": float(bx),
        "world_y_from_preview_x_scale": float(ay),
        "world_y_bias": float(by),
    }


def apply_axis_linear_2d(transform: dict[str, float], pt: np.ndarray) -> np.ndarray:
    return np.asarray(
        [
            transform["world_x_from_preview_y_scale"] * float(pt[1]) + transform["world_x_bias"],
            transform["world_y_from_preview_x_scale"] * float(pt[0]) + transform["world_y_bias"],
        ],
        dtype=np.float64,
    )


def main() -> int:
    args = parse_args()
    predicted_layout_path = Path(args.predicted_layout).resolve()
    piece_lookup_path = Path(args.piece_lookup).resolve()
    edge_json_dir = Path(args.edge_json_dir).resolve()
    reference_world_layout_path = Path(args.reference_world_layout).resolve()
    run_summary_path = Path(args.run_summary).resolve()
    output_path = Path(args.output_json).resolve()

    predicted_layout = load_json(predicted_layout_path)
    piece_lookup = load_json(piece_lookup_path)
    reference_world_layout = load_json(reference_world_layout_path)
    run_summary = load_json(run_summary_path)

    row_scale, col_scale = extract_scales(run_summary, args.algorithm)
    pieces = ga.load_pieces(str(edge_json_dir))

    shuffled_to_source = {
        str(item["piece_id"]): Path(str(item["source_svg_name"])).stem
        for item in piece_lookup["items"]
    }
    source_to_shuffled = {source: shuffled for shuffled, source in shuffled_to_source.items()}

    source_ground_truth = load_json(REPO_ROOT / "results" / "puzzle_cutting_3x5" / "source_ground_truth_layout.json")
    gt_grid_shuffled = build_ground_truth_shuffled_grid(source_ground_truth, source_to_shuffled)
    gt_centroids = build_centroid_lookup_for_grid(
        gt_grid_shuffled,
        pieces,
        row_pitch_scale=row_scale,
        col_pitch_scale=col_scale,
    )

    world_reference = {
        str(entry["piece_id"]): np.asarray([float(entry["x"]), float(entry["y"])], dtype=np.float64)
        for entry in reference_world_layout["placements"]
    }

    src_pts = []
    dst_pts = []
    for source_piece, world_xy in world_reference.items():
        shuffled_piece = source_to_shuffled[source_piece]
        src_pts.append(np.asarray(gt_centroids[shuffled_piece]["centroid_px"], dtype=np.float64))
        dst_pts.append(world_xy)
    src_pts_np = np.asarray(src_pts)
    dst_pts_np = np.asarray(dst_pts)
    if args.fit_mode == "axis_linear":
        transform = fit_axis_linear_2d(src_pts_np, dst_pts_np)
    else:
        transform = fit_affine_2d(src_pts_np, dst_pts_np)

    pred_centroids = build_centroid_lookup_for_grid(
        predicted_layout["grid"],
        pieces,
        row_pitch_scale=row_scale,
        col_pitch_scale=col_scale,
    )

    pred_world_xy_raw: dict[str, np.ndarray] = {}
    for row in predicted_layout["grid"]:
        for cell in row:
            shuffled_piece = str(cell["piece_id"])
            preview_ctr = np.asarray(pred_centroids[shuffled_piece]["centroid_px"], dtype=np.float64)
            if args.fit_mode == "axis_linear":
                pred_world_xy_raw[shuffled_piece] = apply_axis_linear_2d(transform, preview_ctr)
            else:
                pred_world_xy_raw[shuffled_piece] = apply_affine_2d(transform, preview_ctr)

    if args.mirror_world_x:
        all_x = [float(v[0]) for v in pred_world_xy_raw.values()]
        center_x = 0.5 * (min(all_x) + max(all_x))
    else:
        center_x = None

    if args.mirror_world_y:
        all_y = [float(v[1]) for v in pred_world_xy_raw.values()]
        center_y = 0.5 * (min(all_y) + max(all_y))
    else:
        center_y = None

    pred_world_xy = {}
    for piece_id, xy in pred_world_xy_raw.items():
        x = float(xy[0])
        y = float(xy[1])
        if center_x is not None:
            x = 2.0 * center_x - x
        if center_y is not None:
            y = 2.0 * center_y - y
        x += float(args.world_offset_x)
        y += float(args.world_offset_y)
        pred_world_xy[piece_id] = np.asarray([x, y], dtype=np.float64)

    if args.snap_rows_cols:
        row_x: dict[int, list[float]] = {}
        col_y: dict[int, list[float]] = {}
        for r, row in enumerate(predicted_layout["grid"]):
            for c, cell in enumerate(row):
                piece_id = str(cell["piece_id"])
                row_x.setdefault(r, []).append(float(pred_world_xy[piece_id][0]))
                col_y.setdefault(c, []).append(float(pred_world_xy[piece_id][1]))
        row_x_mean = {r: float(sum(vals) / len(vals)) for r, vals in row_x.items()}
        col_y_mean = {c: float(sum(vals) / len(vals)) for c, vals in col_y.items()}
        for r, row in enumerate(predicted_layout["grid"]):
            for c, cell in enumerate(row):
                piece_id = str(cell["piece_id"])
                pred_world_xy[piece_id] = np.asarray(
                    [row_x_mean[r], col_y_mean[c]],
                    dtype=np.float64,
                )

    placements = []
    placement_sequence = []
    seq_idx = 0
    for r, row in enumerate(predicted_layout["grid"]):
        for c, cell in enumerate(row):
            shuffled_piece = str(cell["piece_id"])
            source_piece = shuffled_to_source[shuffled_piece]
            world_xy = pred_world_xy[shuffled_piece]
            rotation_steps = int(cell.get("rotation", 0))
            piece_id = shuffled_piece if args.piece_id_mode == "direct" else source_piece
            yaw_quarter_turns = args.rotation_sign * rotation_steps + args.rotation_quarter_turn_offset
            placement_sequence.append(piece_id)
            placements.append(
                {
                    "piece_id": piece_id,
                    "layout_piece_id": shuffled_piece,
                    "row": r,
                    "col": c,
                    "sequence_index": seq_idx,
                    "x": float(world_xy[0]),
                    "y": float(world_xy[1]),
                    "yaw_rad": float(0.5 * math.pi * yaw_quarter_turns),
                    "rotation_steps": rotation_steps,
                    "yaw_quarter_turns": int(yaw_quarter_turns),
                    "placement_reference": "visual_centroid_aligned_mirror_y" if args.mirror_world_y else "visual_centroid_aligned",
                    "source_piece_id": source_piece,
                }
            )
            seq_idx += 1

    # Report the fit quality of the visual->world alignment used for conversion.
    pred_for_reference = []
    for source_piece, world_xy in world_reference.items():
        shuffled_piece = source_to_shuffled[source_piece]
        if args.fit_mode == "axis_linear":
            fitted = apply_axis_linear_2d(transform, np.asarray(gt_centroids[shuffled_piece]["centroid_px"], dtype=np.float64))
        else:
            fitted = apply_affine_2d(transform, np.asarray(gt_centroids[shuffled_piece]["centroid_px"], dtype=np.float64))
        pred_for_reference.append(float(np.linalg.norm(fitted - world_xy)))
    rmse = float(np.sqrt(np.mean(np.square(pred_for_reference))))

    out = {
        "created_at": "2026-03-31T00:00:00",
        "source": "visual-center-aligned placements derived from stitched preview geometry",
        "algorithm": args.algorithm,
        "fit_mode": args.fit_mode,
        "rows": int(predicted_layout["rows"]),
        "cols": int(predicted_layout["cols"]),
        "stitched_row_pitch_scale": float(row_scale),
        "stitched_col_pitch_scale": float(col_scale),
        "visual_to_world_transform": transform if args.fit_mode == "axis_linear" else transform.tolist(),
        "reference_fit_rmse_m": rmse,
        "piece_id_mode": args.piece_id_mode,
        "mirror_world_x": bool(args.mirror_world_x),
        "mirror_world_x_center": center_x,
        "mirror_world_y": bool(args.mirror_world_y),
        "mirror_world_y_center": center_y,
        "world_offset_x": float(args.world_offset_x),
        "world_offset_y": float(args.world_offset_y),
        "snap_rows_cols": bool(args.snap_rows_cols),
        "rotation_sign": int(args.rotation_sign),
        "rotation_quarter_turn_offset": int(args.rotation_quarter_turn_offset),
        "placement_sequence": placement_sequence,
        "placements": placements,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote visual-aligned layout: {output_path}")
    print(f"Reference visual->world fit RMSE: {rmse:.6e} m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
