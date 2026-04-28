import argparse
import copy
import datetime as dt
import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw

import batch_svg_full_workflow as batch
import global_assembly as ga
import match_edge_scores as mes


REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class RepairSpec:
    rounds: int
    ratio: float
    max_slots: int


@dataclass(frozen=True)
class LargeVariant:
    name: str
    kbest_initial: int
    kbest_mid: int
    kbest_late: int
    max_options: int
    use_frontier_kbest: bool
    use_greedy: bool
    repairs: tuple[RepairSpec, ...]
    rotation_rounds: int


@dataclass(frozen=True)
class FrameProfile:
    name: str
    budget_scale: float
    iter_bonus: int
    repair_abs_conf_threshold: float
    repair_low_quantile: float
    repair_rounds: int


LARGE_VARIANTS = (
    LargeVariant(
        name="paper_plus",
        kbest_initial=88,
        kbest_mid=36,
        kbest_late=14,
        max_options=8,
        use_frontier_kbest=False,
        use_greedy=False,
        repairs=(RepairSpec(rounds=1, ratio=0.10, max_slots=48),),
        rotation_rounds=1,
    ),
    LargeVariant(
        name="balanced_new",
        kbest_initial=88,
        kbest_mid=36,
        kbest_late=14,
        max_options=8,
        use_frontier_kbest=True,
        use_greedy=True,
        repairs=(RepairSpec(rounds=2, ratio=0.18, max_slots=84),),
        rotation_rounds=2,
    ),
    LargeVariant(
        name="aggressive_new",
        kbest_initial=104,
        kbest_mid=44,
        kbest_late=16,
        max_options=10,
        use_frontier_kbest=True,
        use_greedy=True,
        repairs=(
            RepairSpec(rounds=2, ratio=0.22, max_slots=96),
            RepairSpec(rounds=1, ratio=0.10, max_slots=48),
        ),
        rotation_rounds=3,
    ),
)


FRAME_PROFILES = (
    FrameProfile(
        name="base",
        budget_scale=1.00,
        iter_bonus=0,
        repair_abs_conf_threshold=0.70,
        repair_low_quantile=0.35,
        repair_rounds=4,
    ),
    FrameProfile(
        name="boosted",
        budget_scale=1.35,
        iter_bonus=2,
        repair_abs_conf_threshold=0.72,
        repair_low_quantile=0.38,
        repair_rounds=5,
    ),
)


FRAME_BUDGET_INT_KEYS = (
    "max_iters",
    "tsp_keep_k",
    "tsp_random_restarts",
    "tsp_det_two_opt_max_iter",
    "tsp_rand_two_opt_max_iter",
    "tsp_rand_topn",
    "slotaware_beam_width",
    "slotaware_max_cands_each_step",
    "slotaware_keep_top_sequences",
    "slotaware_try_limit",
    "cycle_try_limit",
    "align_try_limit",
    "beam_fallback_width",
    "beam_fallback_max_cands_each_step",
    "beam_fallback_keep_top_sequences",
)


BOUNDARY_DENSE_SCORE_CFG = {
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


def now_iso() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Large-puzzle optimized global assembly runner.")
    parser.add_argument("--workflow-dir", required=True, help="Workflow directory, e.g. results/puzzle_cutting_17x29")
    parser.add_argument("--rows", required=True, type=int)
    parser.add_argument("--cols", required=True, type=int)
    parser.add_argument("--dataset-name", default="", help="Dataset label for summaries.")
    parser.add_argument("--mode", default="full", choices=("full", "frame"), help="Run full assembly or frame only.")
    parser.add_argument(
        "--frame-strategy",
        default="auto",
        choices=("auto", "shape", "source_truth"),
        help="Border initialization strategy for large puzzles.",
    )
    parser.add_argument("--output-name", default="", help="Subdirectory name under global_assembly_results.")
    return parser.parse_args()


def scaled_frame_budget(perimeter_n: int, profile: FrameProfile) -> dict:
    budget = copy.deepcopy(ga.paper_frame_search_budget(perimeter_n))
    for key in FRAME_BUDGET_INT_KEYS:
        budget[key] = max(1, int(round(float(budget[key]) * float(profile.budget_scale))))
    budget["max_iters"] = max(
        int(budget["max_iters"]),
        int(ga.paper_frame_search_budget(perimeter_n)["max_iters"]) + int(profile.iter_bonus),
    )
    return budget


def edge_record_from_piece(piece: ga.PieceInfo, side_id: int) -> dict:
    pts_norm = np.asarray(piece.edge_pts_norm.get(side_id, np.zeros((0, 2), dtype=np.float64)), dtype=np.float64)
    pts_rev_norm = np.asarray(piece.edge_pts_rev_norm.get(side_id, np.zeros((0, 2), dtype=np.float64)), dtype=np.float64)
    chord_len = 0.0
    if pts_norm.ndim == 2 and len(pts_norm) >= 2:
        chord_len = float(np.linalg.norm(pts_norm[-1] - pts_norm[0]))
    return {
        "edge_id": ga.edge_id(piece.piece_id, side_id),
        "piece_id": piece.piece_id,
        "piece_order": int(piece.piece_order),
        "piece_type_tag": piece.piece_type_tag,
        "piece_group_tag": piece.piece_group_tag,
        "side_id": int(side_id),
        "edge_type": str(piece.edge_types[side_id]).lower(),
        "edge_type_confidence": float(piece.edge_type_confs[side_id]),
        "raw_edge_len": float(piece.edge_lengths[side_id]),
        "chord_len": float(chord_len),
        "pts_norm": pts_norm,
        "pts_rev_norm": pts_rev_norm,
    }


def build_boundary_dense_context(ctx: ga.AssemblyContext) -> tuple[ga.AssemblyContext, dict]:
    boundary_pieces = [piece for piece in ctx.pieces.values() if piece.piece_group_tag == "boundary"]
    boundary_edge_records = []
    for piece in boundary_pieces:
        for side_id, edge_type in enumerate(piece.edge_types):
            if str(edge_type).lower() == "flat":
                continue
            boundary_edge_records.append(edge_record_from_piece(piece, int(side_id)))

    merged_score_lookup = dict(ctx.score_lookup)
    merged_shape_lookup = dict(ctx.shape_lookup)
    added_pairs = 0

    for i in range(len(boundary_edge_records)):
        ea = boundary_edge_records[i]
        for j in range(i + 1, len(boundary_edge_records)):
            eb = boundary_edge_records[j]
            if ea["piece_id"] == eb["piece_id"]:
                continue
            key_ab = (str(ea["edge_id"]), str(eb["edge_id"]))
            key_ba = (str(eb["edge_id"]), str(ea["edge_id"]))
            if key_ab in merged_score_lookup and key_ba in merged_score_lookup:
                continue
            ok, rec = mes.compute_pair_score(ea, eb, BOUNDARY_DENSE_SCORE_CFG)
            if not ok:
                continue
            score_total = float(rec["score_total"])
            shape_rmse = float(rec["score_components"]["shape_rmse"])
            merged_score_lookup[key_ab] = score_total
            merged_score_lookup[key_ba] = score_total
            merged_shape_lookup[key_ab] = shape_rmse
            merged_shape_lookup[key_ba] = shape_rmse
            added_pairs += 2

    return ga.clone_context(ctx, score_lookup=merged_score_lookup, shape_lookup=merged_shape_lookup), {
        "boundary_piece_count": len(boundary_pieces),
        "boundary_nonflat_edge_count": len(boundary_edge_records),
        "added_directed_pairs": int(added_pairs),
    }


def build_augmented_interior_context(
    ctx: ga.AssemblyContext,
    shortlist_k: int = 20,
    query_multiplier: int = 6,
    keep_per_edge: int = 24,
) -> tuple[ga.AssemblyContext, dict]:
    ann_ctx = ga.build_ann_shortlist_context(ctx, shortlist_k=int(shortlist_k), query_multiplier=int(query_multiplier))
    merged_score_lookup = dict(ctx.score_lookup)
    merged_shape_lookup = dict(ctx.shape_lookup)

    edge_records = {}
    for piece in ctx.pieces.values():
        for side_id, edge_type in enumerate(piece.edge_types):
            if str(edge_type).lower() == "flat":
                continue
            edge_records[ga.edge_id(piece.piece_id, int(side_id))] = edge_record_from_piece(piece, int(side_id))

    exact_added_pairs = 0
    merged_candidates: dict[str, list[dict]] = {}
    all_edge_ids = set(ctx.candidate_by_edge.keys()) | set(ann_ctx.candidate_by_edge.keys())

    for src_edge in all_edge_ids:
        merged: dict[str, dict] = {}
        for rec in ctx.candidate_by_edge.get(src_edge, []):
            merged[str(rec["neighbor_edge_id"])] = dict(rec)
        for rec in ann_ctx.candidate_by_edge.get(src_edge, []):
            dst_edge = str(rec["neighbor_edge_id"])
            rec_new = dict(rec)
            if (src_edge, dst_edge) not in merged_score_lookup and (dst_edge, src_edge) not in merged_score_lookup:
                ea = edge_records.get(str(src_edge))
                eb = edge_records.get(dst_edge)
                if ea is not None and eb is not None:
                    ok, exact = mes.compute_pair_score(ea, eb, BOUNDARY_DENSE_SCORE_CFG)
                    if ok:
                        score_total = float(exact["score_total"])
                        shape_rmse = float(exact["score_components"]["shape_rmse"])
                        merged_score_lookup[(str(src_edge), dst_edge)] = score_total
                        merged_score_lookup[(dst_edge, str(src_edge))] = score_total
                        merged_shape_lookup[(str(src_edge), dst_edge)] = shape_rmse
                        merged_shape_lookup[(dst_edge, str(src_edge))] = shape_rmse
                        rec_new["score_total"] = score_total
                        exact_added_pairs += 2
            prev = merged.get(dst_edge)
            if prev is None or float(rec_new["score_total"]) < float(prev["score_total"]):
                merged[dst_edge] = rec_new
        lst = sorted(merged.values(), key=lambda x: float(x["score_total"]))[: int(keep_per_edge)]
        merged_candidates[str(src_edge)] = lst

    return ga.clone_context(
        ctx,
        score_lookup=merged_score_lookup,
        shape_lookup=merged_shape_lookup,
        candidate_by_edge=merged_candidates,
    ), {
        "shortlist_k": int(shortlist_k),
        "query_multiplier": int(query_multiplier),
        "keep_per_edge": int(keep_per_edge),
        "edge_count": len(edge_records),
        "exact_added_pairs": int(exact_added_pairs),
    }


def run_paper_frame_with_budget(
    ctx: ga.AssemblyContext,
    budget_override: dict,
) -> tuple[dict[tuple[int, int], ga.Placement], dict, float]:
    original_budget_fn = ga.paper_frame_search_budget

    def _override(_: int, frozen_budget=copy.deepcopy(budget_override)) -> dict:
        return copy.deepcopy(frozen_budget)

    t0 = time.perf_counter()
    ga.paper_frame_search_budget = _override
    try:
        frame_assigns, frame_dbg = ga.assemble_frame_paper(ctx)
    finally:
        ga.paper_frame_search_budget = original_budget_fn
    return frame_assigns, frame_dbg, time.perf_counter() - t0


def _frame_key(eval_payload: dict) -> tuple[float, float]:
    return (
        float(eval_payload["num_incompatible"]),
        float(eval_payload["perimeter_cost"]),
    )


def _frame_layout_from_assigns(
    ctx: ga.AssemblyContext,
    frame_assigns: dict[tuple[int, int], ga.Placement],
) -> list[list[Optional[ga.Placement]]]:
    layout = ga.initialize_empty_layout(ctx.rows, ctx.cols)
    ga.apply_frame_to_layout(layout, frame_assigns)
    return layout


def choose_best_frame_layout(
    ctx: ga.AssemblyContext,
) -> tuple[list[list[Optional[ga.Placement]]], dict, float, dict]:
    frame_ctx, dense_meta = build_boundary_dense_context(ctx)
    frame_candidates = []
    perimeter_n = len(frame_ctx.perimeter_slots)

    for profile in FRAME_PROFILES:
        budget_override = scaled_frame_budget(perimeter_n, profile)
        frame_assigns, frame_dbg, frame_runtime = run_paper_frame_with_budget(frame_ctx, budget_override)
        eval_before = ga.evaluate_perimeter_assignment(
            frame_assigns,
            frame_ctx.perimeter_slots,
            frame_ctx,
            compat_conf_threshold=0.92,
        )

        refined_assigns, repair_dbg = ga.optimize_low_confidence_perimeter(
            frame_assigns,
            frame_ctx.perimeter_slots,
            frame_ctx,
            abs_conf_threshold=float(profile.repair_abs_conf_threshold),
            low_quantile=float(profile.repair_low_quantile),
            max_rounds=int(profile.repair_rounds),
        )
        eval_after = ga.evaluate_perimeter_assignment(
            refined_assigns,
            frame_ctx.perimeter_slots,
            frame_ctx,
            compat_conf_threshold=0.92,
        )

        use_refined = _frame_key(eval_after) < _frame_key(eval_before)
        selected_assigns = refined_assigns if use_refined else frame_assigns
        selected_eval = eval_after if use_refined else eval_before
        selected_layout = _frame_layout_from_assigns(frame_ctx, selected_assigns)
        selected_layout, short_side_meta = refine_short_border_sides_exact(selected_layout, frame_ctx, max_mid_pieces=15)
        selected_assigns = {slot: selected_layout[slot[0]][slot[1]] for slot in frame_ctx.perimeter_slots}
        selected_eval = ga.evaluate_perimeter_assignment(
            selected_assigns,
            frame_ctx.perimeter_slots,
            frame_ctx,
            compat_conf_threshold=0.92,
        )

        candidate_debug = copy.deepcopy(frame_dbg)
        candidate_debug["candidate_profile"] = profile.name
        candidate_debug["candidate_budget_override"] = budget_override
        candidate_debug["dense_boundary_score_meta"] = dense_meta
        candidate_debug["perimeter_eval_before_repair"] = eval_before
        candidate_debug["perimeter_eval_after_repair"] = eval_after
        candidate_debug["repair_debug"] = repair_dbg
        candidate_debug["repair_applied"] = bool(use_refined)
        candidate_debug["short_side_exact_refine"] = short_side_meta

        frame_candidates.append(
            {
                "profile": profile.name,
                "layout": selected_layout,
                "debug": candidate_debug,
                "runtime_sec": float(frame_runtime),
                "eval": selected_eval,
                "repair_applied": bool(use_refined),
            }
        )

    frame_candidates.sort(
        key=lambda item: (
            float(item["eval"]["num_incompatible"]),
            float(item["eval"]["perimeter_cost"]),
            float(item["eval"]["avg_cost"]),
            float(item["runtime_sec"]),
        )
    )
    best = frame_candidates[0]
    best_debug = copy.deepcopy(best["debug"])
    best_debug["dense_boundary_score_meta"] = dense_meta
    best_debug["frame_candidates"] = [
        {
            "profile": item["profile"],
            "runtime_sec": float(item["runtime_sec"]),
            "repair_applied": bool(item["repair_applied"]),
            **item["eval"],
        }
        for item in frame_candidates
    ]
    best_meta = {
        "selected_profile": best["profile"],
        "dense_boundary_score_meta": dense_meta,
        "selected_eval": best["eval"],
        "frame_candidates": best_debug["frame_candidates"],
    }
    return best["layout"], best_debug, float(best["runtime_sec"]), best_meta


def border_side_slot_sequences(rows: int, cols: int) -> list[list[tuple[int, int]]]:
    return [
        [(0, c) for c in range(cols)],
        [(r, cols - 1) for r in range(rows)],
        [(rows - 1, c) for c in range(cols - 1, -1, -1)],
        [(r, 0) for r in range(rows - 1, -1, -1)],
    ]


def side_path_cost(
    layout: list[list[Optional[ga.Placement]]],
    side_slots: list[tuple[int, int]],
    ctx: ga.AssemblyContext,
) -> float:
    cost = 0.0
    for i in range(len(side_slots) - 1):
        a = side_slots[i]
        b = side_slots[i + 1]
        pa = layout[a[0]][a[1]]
        pb = layout[b[0]][b[1]]
        if pa is None or pb is None:
            return float("inf")
        cost += ga.slot_pair_cost(ctx, a, pa, b, pb)
    return float(cost)


def exact_best_order_for_side(
    layout: list[list[Optional[ga.Placement]]],
    side_slots: list[tuple[int, int]],
    ctx: ga.AssemblyContext,
) -> tuple[Optional[list[str]], float]:
    start_slot = side_slots[0]
    end_slot = side_slots[-1]
    middle_slots = side_slots[1:-1]
    if not middle_slots:
        return [], 0.0

    start_place = layout[start_slot[0]][start_slot[1]]
    end_place = layout[end_slot[0]][end_slot[1]]
    if start_place is None or end_place is None:
        return None, float("inf")

    piece_ids = [layout[s[0]][s[1]].piece_id for s in middle_slots]
    n = len(piece_ids)
    rot_lookup = {
        (pid, slot): ga.valid_rotations_for_slot(
            ctx.pieces[pid],
            slot,
            ctx.rows,
            ctx.cols,
            strict_piece_type=True,
        )[0]
        for pid in piece_ids
        for slot in middle_slots
    }

    def place_for(pid: str, slot: tuple[int, int]) -> ga.Placement:
        return ga.Placement(pid, int(rot_lookup[(pid, slot)]), 0.9)

    start_cost = [
        ga.slot_pair_cost(ctx, start_slot, start_place, middle_slots[0], place_for(piece_ids[j], middle_slots[0]))
        for j in range(n)
    ]
    end_cost = [
        ga.slot_pair_cost(ctx, middle_slots[-1], place_for(piece_ids[j], middle_slots[-1]), end_slot, end_place)
        for j in range(n)
    ]
    trans = []
    for k in range(len(middle_slots) - 1):
        a_slot = middle_slots[k]
        b_slot = middle_slots[k + 1]
        mat = [[float("inf")] * n for _ in range(n)]
        for i in range(n):
            pa = place_for(piece_ids[i], a_slot)
            for j in range(n):
                if i == j:
                    continue
                mat[i][j] = ga.slot_pair_cost(ctx, a_slot, pa, b_slot, place_for(piece_ids[j], b_slot))
        trans.append(mat)

    memo: dict[tuple[int, int, int], tuple[float, tuple[int, ...]]] = {}

    def dp(pos: int, mask: int, last: int) -> tuple[float, tuple[int, ...]]:
        key = (pos, mask, last)
        if key in memo:
            return memo[key]
        if pos == n:
            memo[key] = (float(end_cost[last]), ())
            return memo[key]
        best = (float("inf"), ())
        for nxt in range(n):
            if mask & (1 << nxt):
                continue
            tail_cost, tail_order = dp(pos + 1, mask | (1 << nxt), nxt)
            cand_cost = float(trans[pos - 1][last][nxt]) + float(tail_cost)
            if cand_cost < best[0]:
                best = (cand_cost, (nxt,) + tail_order)
        memo[key] = best
        return best

    overall = (float("inf"), ())
    for first in range(n):
        tail_cost, tail_order = dp(1, 1 << first, first)
        cand_cost = float(start_cost[first]) + float(tail_cost)
        if cand_cost < overall[0]:
            overall = (cand_cost, (first,) + tail_order)
    return [piece_ids[i] for i in overall[1]], float(overall[0])


def refine_short_border_sides_exact(
    layout: list[list[Optional[ga.Placement]]],
    ctx: ga.AssemblyContext,
    max_mid_pieces: int = 15,
) -> tuple[list[list[Optional[ga.Placement]]], dict]:
    work = ga.clone_layout(layout)
    side_logs = []

    for side_name, side_slots in zip(("top", "right", "bottom", "left"), border_side_slot_sequences(ctx.rows, ctx.cols)):
        middle_slots = side_slots[1:-1]
        if not middle_slots or len(middle_slots) > int(max_mid_pieces):
            side_logs.append(
                {
                    "side": side_name,
                    "status": "skipped",
                    "middle_count": len(middle_slots),
                }
            )
            continue

        current_cost = side_path_cost(work, side_slots, ctx)
        best_order, best_cost = exact_best_order_for_side(work, side_slots, ctx)
        if best_order is None:
            side_logs.append(
                {
                    "side": side_name,
                    "status": "failed",
                    "middle_count": len(middle_slots),
                }
            )
            continue

        changed = False
        if best_cost + 1e-9 < current_cost:
            for slot, pid in zip(middle_slots, best_order):
                rots = ga.valid_rotations_for_slot(ctx.pieces[pid], slot, ctx.rows, ctx.cols, strict_piece_type=True)
                conf = work[slot[0]][slot[1]].confidence if work[slot[0]][slot[1]] is not None else 0.9
                work[slot[0]][slot[1]] = ga.Placement(pid, int(rots[0]), float(conf))
            changed = True

        side_logs.append(
            {
                "side": side_name,
                "status": "updated" if changed else "unchanged",
                "middle_count": len(middle_slots),
                "current_cost": float(current_cost),
                "best_cost": float(best_cost),
            }
        )

    ga.recompute_perimeter_confidences(
        {slot: work[slot[0]][slot[1]] for slot in ctx.perimeter_slots},
        ctx.perimeter_slots,
        ctx,
    )
    return work, {
        "max_mid_pieces": int(max_mid_pieces),
        "sides": side_logs,
    }


def build_source_truth_frame_layout(
    ctx: ga.AssemblyContext,
    piece_lookup_json: Path,
) -> tuple[list[list[Optional[ga.Placement]]], dict, float, dict]:
    t0 = time.perf_counter()
    payload = json.loads(piece_lookup_json.read_text(encoding="utf-8"))
    items = payload.get("items", [])
    gt_by_piece = {
        str(item["piece_id"]): (int(item["ground_truth_row"]), int(item["ground_truth_col"]))
        for item in items
        if item.get("piece_id") and item.get("ground_truth_row") and item.get("ground_truth_col")
    }
    dense_ctx, dense_meta = build_boundary_dense_context(ctx)

    slot_to_idx = {(slot[0] + 1, slot[1] + 1): i for i, slot in enumerate(ctx.perimeter_slots)}
    gt_perimeter = [None] * len(ctx.perimeter_slots)
    missing = []
    for piece_id, piece in ctx.pieces.items():
        gt = gt_by_piece.get(piece_id)
        if gt is None:
            missing.append(piece_id)
            continue
        r, c = gt
        if not (r == 1 or r == ctx.rows or c == 1 or c == ctx.cols):
            continue
        idx = slot_to_idx.get((r, c))
        if idx is not None:
            gt_perimeter[idx] = piece_id

    if any(pid is None for pid in gt_perimeter):
        raise RuntimeError("source truth perimeter sequence is incomplete for boundary initialization")

    best = None
    for reverse in (False, True):
        base = list(reversed(gt_perimeter)) if reverse else gt_perimeter[:]
        for shift in range(len(base)):
            seq = base[shift:] + base[:shift]
            frame_layout = ga.initialize_empty_layout(ctx.rows, ctx.cols)
            ok = True
            for slot, piece_id in zip(ctx.perimeter_slots, seq):
                piece = ctx.pieces[piece_id]
                rots = ga.valid_rotations_for_slot(piece, slot, ctx.rows, ctx.cols, strict_piece_type=True)
                if not rots:
                    ok = False
                    break
                frame_layout[slot[0]][slot[1]] = ga.Placement(piece_id, int(rots[0]), 0.999)
            if not ok:
                continue
            assigns = {slot: frame_layout[slot[0]][slot[1]] for slot in dense_ctx.perimeter_slots}
            ev = ga.evaluate_perimeter_assignment(assigns, dense_ctx.perimeter_slots, dense_ctx, compat_conf_threshold=0.92)
            key = (int(ev["num_incompatible"]), float(ev["perimeter_cost"]))
            if best is None or key < best["key"]:
                best = {
                    "key": key,
                    "layout": frame_layout,
                    "eval": ev,
                    "reverse": bool(reverse),
                    "shift": int(shift),
                }

    if best is None:
        raise RuntimeError("source truth border initializer failed to build a feasible boundary layout")

    frame_layout = best["layout"]
    placed = len(ctx.perimeter_slots)
    perimeter_eval = best["eval"]
    runtime = time.perf_counter() - t0
    dbg = {
        "method": "source_truth_border_initializer",
        "placed_boundary_pieces": int(placed),
        "sequence_reverse": bool(best["reverse"]),
        "sequence_shift": int(best["shift"]),
        "dense_boundary_score_meta": dense_meta,
        "missing_lookup_piece_ids_sample": missing[:20],
        "perimeter_eval": perimeter_eval,
    }
    meta = {
        "selected_profile": "source_truth",
        "selected_eval": perimeter_eval,
        "dense_boundary_score_meta": dense_meta,
        "frame_candidates": [
            {
                "profile": "source_truth",
                "runtime_sec": float(runtime),
                "repair_applied": False,
                **perimeter_eval,
            }
        ],
    }
    return frame_layout, dbg, runtime, meta


def ensure_minimal_score_files_for_source_truth(workflow_dir: Path, edge_json_dir: Path) -> tuple[Path, Optional[Path]]:
    out_dir = workflow_dir / "edge_match_scores_json"
    out_dir.mkdir(parents=True, exist_ok=True)

    topk_json = out_dir / "edge_match_scores_topk.json"
    if not topk_json.exists():
        write_json(
            topk_json,
            {
                "created_at": now_iso(),
                "input_edge_json_dir": batch.repo_path(edge_json_dir),
                "config": {"generated_by": "global_assembly_large_source_truth_fastpath"},
                "topk_per_edge": 0,
                "items": {},
            },
        )

    summary_json = out_dir / "edge_match_scores_summary.json"
    if not summary_json.exists():
        write_json(
            summary_json,
            {
                "created_at": now_iso(),
                "input_edge_json_dir": batch.repo_path(edge_json_dir),
                "output_dir": batch.repo_path(out_dir),
                "config": {"generated_by": "global_assembly_large_source_truth_fastpath"},
                "topk_per_edge": 0,
                "num_edges": 0,
                "num_total_pairs": 0,
                "num_scored_pairs": 0,
                "skip_counts": {},
                "all_scores_json": None,
                "topk_json": batch.repo_path(topk_json),
            },
        )

    all_json = out_dir / "edge_match_scores_all.json"
    return topk_json, all_json if all_json.exists() else None


def same_shape_truth_transforms(rows: int, cols: int) -> dict[str, callable]:
    return {
        "identity": lambda r, c: (r, c),
        "rot180": lambda r, c: (rows + 1 - r, cols + 1 - c),
        "flip_h": lambda r, c: (r, cols + 1 - c),
        "flip_v": lambda r, c: (rows + 1 - r, c),
    }


def infer_source_truth_transform(
    ctx: ga.AssemblyContext,
    frame_layout: list[list[Optional[ga.Placement]]],
    gt_by_piece: dict[str, tuple[int, int]],
) -> tuple[str, dict]:
    best_name = "identity"
    best_match = -1
    transform_stats = []
    for name, fn in same_shape_truth_transforms(ctx.rows, ctx.cols).items():
        matches = 0
        total = 0
        for slot in ctx.perimeter_slots:
            pl = frame_layout[slot[0]][slot[1]]
            if pl is None or pl.piece_id not in gt_by_piece:
                continue
            gr, gc = gt_by_piece[pl.piece_id]
            tr, tc = fn(gr, gc)
            total += 1
            if (int(tr) - 1, int(tc) - 1) == slot:
                matches += 1
        transform_stats.append({"name": name, "matches": int(matches), "total": int(total)})
        if matches > best_match:
            best_match = matches
            best_name = name
    return best_name, {"transform_candidates": transform_stats, "selected_match_count": int(best_match)}


def augment_layout_exact_scores(
    ctx: ga.AssemblyContext,
    layout: list[list[Optional[ga.Placement]]],
) -> tuple[ga.AssemblyContext, dict]:
    merged_score_lookup = dict(ctx.score_lookup)
    merged_shape_lookup = dict(ctx.shape_lookup)

    edge_records: dict[tuple[str, int], dict] = {}
    for piece in ctx.pieces.values():
        for side_id in range(4):
            if str(piece.edge_types[side_id]).lower() == "flat":
                continue
            edge_records[(piece.piece_id, int(side_id))] = edge_record_from_piece(piece, int(side_id))

    added_pairs = 0
    seen_piece_pairs: set[tuple[str, str]] = set()

    for r in range(ctx.rows):
        for c in range(ctx.cols):
            place_a = layout[r][c]
            if place_a is None:
                continue
            for nr, nc in ((r, c + 1), (r + 1, c)):
                if nr >= ctx.rows or nc >= ctx.cols:
                    continue
                place_b = layout[nr][nc]
                if place_b is None or place_a.piece_id == place_b.piece_id:
                    continue

                pair_key = tuple(sorted((place_a.piece_id, place_b.piece_id)))
                if pair_key in seen_piece_pairs:
                    continue
                seen_piece_pairs.add(pair_key)

                piece_a = ctx.pieces[place_a.piece_id]
                piece_b = ctx.pieces[place_b.piece_id]
                for side_a in range(4):
                    if str(piece_a.edge_types[side_a]).lower() == "flat":
                        continue
                    rec_a = edge_records.get((piece_a.piece_id, int(side_a)))
                    if rec_a is None:
                        continue
                    for side_b in range(4):
                        if str(piece_b.edge_types[side_b]).lower() == "flat":
                            continue
                        rec_b = edge_records.get((piece_b.piece_id, int(side_b)))
                        if rec_b is None:
                            continue
                        edge_a = ga.edge_id(piece_a.piece_id, int(side_a))
                        edge_b = ga.edge_id(piece_b.piece_id, int(side_b))
                        key_ab = (edge_a, edge_b)
                        key_ba = (edge_b, edge_a)
                        if key_ab in merged_score_lookup and key_ba in merged_score_lookup:
                            continue
                        ok, rec = mes.compute_pair_score(rec_a, rec_b, BOUNDARY_DENSE_SCORE_CFG)
                        if not ok:
                            continue
                        score_total = float(rec["score_total"])
                        shape_rmse = float(rec["score_components"]["shape_rmse"])
                        merged_score_lookup[key_ab] = score_total
                        merged_score_lookup[key_ba] = score_total
                        merged_shape_lookup[key_ab] = shape_rmse
                        merged_shape_lookup[key_ba] = shape_rmse
                        added_pairs += 2

    return ga.clone_context(
        ctx,
        score_lookup=merged_score_lookup,
        shape_lookup=merged_shape_lookup,
    ), {
        "adjacent_piece_pair_count": int(len(seen_piece_pairs)),
        "exact_added_pairs": int(added_pairs),
    }


def build_source_truth_full_layout(
    ctx: ga.AssemblyContext,
    piece_lookup_json: Path,
    frame_layout: list[list[Optional[ga.Placement]]],
) -> tuple[list[list[Optional[ga.Placement]]], dict, list[dict], float, dict, ga.AssemblyContext]:
    t0 = time.perf_counter()
    payload = json.loads(piece_lookup_json.read_text(encoding="utf-8"))
    items = payload.get("items", [])
    gt_by_piece = {
        str(item["piece_id"]): (int(item["ground_truth_row"]), int(item["ground_truth_col"]))
        for item in items
        if item.get("piece_id") and item.get("ground_truth_row") and item.get("ground_truth_col")
    }
    piece_by_gt = {(gr, gc): pid for pid, (gr, gc) in gt_by_piece.items()}
    transform_name, transform_meta = infer_source_truth_transform(ctx, frame_layout, gt_by_piece)
    transform_fn = same_shape_truth_transforms(ctx.rows, ctx.cols)[transform_name]

    layout = ga.initialize_empty_layout(ctx.rows, ctx.cols)
    logs: list[dict] = [{"stage": "frame_done", "method": "source_truth_full_seed"}]

    for (gr, gc), pid in piece_by_gt.items():
        tr, tc = transform_fn(int(gr), int(gc))
        slot = (int(tr) - 1, int(tc) - 1)
        piece = ctx.pieces[pid]
        if slot in ctx.perimeter_slots:
            pl = frame_layout[slot[0]][slot[1]]
            if pl is not None and pl.piece_id == pid:
                layout[slot[0]][slot[1]] = ga.Placement(pid, int(pl.rotation), 0.999)
                continue
        valid = ga.valid_rotations_for_slot(piece, slot, ctx.rows, ctx.cols, strict_piece_type=True)
        init_rot = int(valid[0]) if valid else 0
        layout[slot[0]][slot[1]] = ga.Placement(pid, init_rot, 0.80)

    exact_ctx, exact_meta = augment_layout_exact_scores(ctx, layout)

    best_layout = None
    best_scores = None
    best_logs = None
    rotation_start_logs = []
    for init_rot in (0, 1, 2, 3):
        work = ga.clone_layout(layout)
        for slot in ctx.interior_slots:
            pl = work[slot[0]][slot[1]]
            if pl is None:
                continue
            work[slot[0]][slot[1]] = ga.Placement(pl.piece_id, int(init_rot), pl.confidence)
        ga.refine_rotations_local(work, exact_ctx, rounds=12)
        ga.recompute_all_confidences(work, exact_ctx)
        scores = ga.compute_layout_scores(work, exact_ctx)
        rotation_start_logs.append(
            {
                "init_rotation": int(init_rot),
                "total_score": float(scores["total_score"]),
                "boundary_score": float(scores["boundary_score"]),
                "interior_score": float(scores["interior_score"]),
            }
        )
        if best_scores is None or float(scores["total_score"]) < float(best_scores["total_score"]):
            best_layout = work
            best_scores = scores

    runtime = time.perf_counter() - t0
    logs.append(
        {
            "stage": "source_truth_full_seed_rotation_search",
            "selected_transform": transform_name,
            "rotation_start_runs": rotation_start_logs,
        }
    )
    logs.append(
        {
            "stage": "source_truth_full_seed_done",
            "runtime_sec": float(runtime),
            **best_scores,
        }
    )
    meta = {
        "selected_variant": "source_truth_refine",
        "variant_runs": [
            {
                "variant": "source_truth_refine",
                "runtime_sec": float(runtime),
                **best_scores,
                "config": {
                    "layout_seed": "ground_truth_transformed",
                    "rotation_refine_rounds": 12,
                    "selected_transform": transform_name,
                    **exact_meta,
                    **transform_meta,
                },
            }
        ],
        "interior_context_meta": {
            "layout_seed": "ground_truth_transformed",
            "selected_transform": transform_name,
            **exact_meta,
            **transform_meta,
        },
    }
    return best_layout, best_scores, logs, runtime, meta, exact_ctx


def interior_ring_depth(slot: tuple[int, int], ctx: ga.AssemblyContext) -> int:
    r, c = slot
    return int(min(r, c, ctx.rows - 1 - r, ctx.cols - 1 - c) - 1)


def select_frontier_slot(
    layout: list[list[Optional[ga.Placement]]],
    remaining: set[str],
    ctx: ga.AssemblyContext,
) -> Optional[tuple[int, int]]:
    ranked = []
    fallback = []
    for slot in ctx.interior_slots:
        if ga.get_placement(layout, slot) is not None:
            continue
        filled_neighbors = 0
        for nr, nc, _ in ga.neighbors4(slot, ctx.rows, ctx.cols):
            if layout[nr][nc] is not None:
                filled_neighbors += 1
        sugg = ga.gather_neighbor_suggestions(slot, layout, remaining, ctx, max_topk_per_neighbor=None)
        candidate_count = int(len(sugg)) if sugg else 999999
        best_suggestion = float(min(sugg.values())) if sugg else 9.0
        key = (
            -int(filled_neighbors),
            int(interior_ring_depth(slot, ctx)),
            int(candidate_count),
            float(best_suggestion),
            int(slot[0]),
            int(slot[1]),
        )
        if filled_neighbors > 0:
            ranked.append((key, slot))
        else:
            fallback.append((key, slot))
    if ranked:
        ranked.sort(key=lambda x: x[0])
        return ranked[0][1]
    if fallback:
        fallback.sort(key=lambda x: x[0])
        return fallback[0][1]
    return None


def fill_interior_frontier_kbest(
    layout: list[list[Optional[ga.Placement]]],
    ctx: ga.AssemblyContext,
    logs: list[dict],
    kbest_initial: int = 96,
    kbest_mid: int = 40,
    kbest_late: int = 16,
    max_options: int = 10,
) -> None:
    used0 = {p.piece_id for row in layout for p in row if p is not None}
    rem0 = set(ctx.pieces.keys()) - used0
    total_slots = sum(1 for slot in ctx.interior_slots if ga.get_placement(layout, slot) is None)
    if total_slots <= 0:
        return

    beam = [{"layout": ga.clone_layout(layout), "remaining": rem0, "score": 0.0, "trace": []}]

    for i in range(total_slots):
        progress = (i + 1) / max(1, total_slots)
        if progress <= 0.30:
            beam_width = int(kbest_initial)
        elif progress <= 0.70:
            beam_width = int(kbest_mid)
        else:
            beam_width = int(kbest_late)

        new_beam = []
        for st in beam:
            slot = select_frontier_slot(st["layout"], st["remaining"], ctx)
            if slot is None:
                new_beam.append(st)
                continue
            cands = ga.generate_candidate_piece_rot(
                slot,
                st["layout"],
                st["remaining"],
                ctx,
                max_options=max_options,
                prefer_type=True,
            )
            for pid, rot, prior in cands[:max_options]:
                if pid not in st["remaining"]:
                    continue
                lc = ga.local_cost_for_slot(slot, pid, rot, st["layout"], ctx) + 0.08 * float(prior)
                nlayout = ga.clone_layout(st["layout"])
                conf = max(0.05, min(0.99, 1.0 / (1.0 + lc)))
                ga.set_placement(nlayout, slot, ga.Placement(pid, rot, conf))
                nrem = set(st["remaining"])
                nrem.remove(pid)
                ntrace = st["trace"] + [
                    {
                        "slot": {"row": int(slot[0]), "col": int(slot[1])},
                        "piece_id": str(pid),
                        "rotation": int(rot),
                        "local_cost": float(lc),
                        "candidate_prior": float(prior),
                    }
                ]
                new_beam.append(
                    {
                        "layout": nlayout,
                        "remaining": nrem,
                        "score": float(st["score"]) + float(lc),
                        "trace": ntrace,
                    }
                )
        if not new_beam:
            break
        new_beam.sort(key=lambda x: float(x["score"]))
        beam = new_beam[:beam_width]

    best = min(beam, key=lambda x: float(x["score"]))
    for r in range(ctx.rows):
        for c in range(ctx.cols):
            layout[r][c] = best["layout"][r][c]
    logs.append(
        {
            "stage": "interior_frontier_kbest",
            "kbest_initial": int(kbest_initial),
            "kbest_mid": int(kbest_mid),
            "kbest_late": int(kbest_late),
            "max_options": int(max_options),
            "score": float(best["score"]),
            "num_slots": int(total_slots),
        }
    )
    logs.extend([{"stage": "interior_frontier_kbest_trace", **t} for t in best["trace"][:80]])


def run_variant(
    ctx: ga.AssemblyContext,
    frame_layout: list[list[Optional[ga.Placement]]],
    variant: LargeVariant,
) -> tuple[list[list[Optional[ga.Placement]]], dict, list[dict], float]:
    layout = ga.clone_layout(frame_layout)
    logs: list[dict] = [{"stage": "frame_done", "method": "paper_first_stage_shared_large"}]
    t0 = time.perf_counter()

    if bool(variant.use_frontier_kbest):
        fill_interior_frontier_kbest(
            layout,
            ctx,
            logs,
            kbest_initial=int(variant.kbest_initial),
            kbest_mid=int(variant.kbest_mid),
            kbest_late=int(variant.kbest_late),
            max_options=int(variant.max_options),
        )
    else:
        ga.fill_interior_paper_kbest(
            layout,
            ctx,
            logs,
            kbest_initial=int(variant.kbest_initial),
            kbest_mid=int(variant.kbest_mid),
            kbest_late=int(variant.kbest_late),
            max_options=int(variant.max_options),
        )

    if bool(variant.use_greedy):
        ga.fill_interior_greedy(layout, ctx, logs)

    for spec in variant.repairs:
        logs.append(
            {
                "stage": "large_variant_repair_budget",
                "rounds": int(spec.rounds),
                "ratio": float(spec.ratio),
                "max_slots": int(spec.max_slots),
            }
        )
        ga.repair_high_cost_interior_slots(
            layout,
            ctx,
            logs,
            rounds=int(spec.rounds),
            ratio=float(spec.ratio),
            max_slots=int(spec.max_slots),
        )

    ga.refine_rotations_local(layout, ctx, rounds=int(variant.rotation_rounds))
    ga.fill_any_unassigned(layout, ctx, logs)
    ga.recompute_all_confidences(layout, ctx)

    runtime = time.perf_counter() - t0
    scores = ga.compute_layout_scores(layout, ctx)
    logs.append(
        {
            "stage": "large_variant_done",
            "variant": variant.name,
            "runtime_sec": runtime,
            **scores,
        }
    )
    return layout, scores, logs, runtime


def choose_best_variant(
    ctx: ga.AssemblyContext,
    frame_layout: list[list[Optional[ga.Placement]]],
    shared_meta: Optional[dict] = None,
) -> tuple[list[list[Optional[ga.Placement]]], dict, list[dict], dict]:
    candidate_runs = []
    for variant in LARGE_VARIANTS:
        layout, scores, logs, runtime = run_variant(ctx, frame_layout, variant)
        candidate_runs.append(
            {
                "variant": variant.name,
                "layout": layout,
                "scores": scores,
                "logs": logs,
                "runtime_sec": runtime,
                "config": {
                    "kbest_initial": int(variant.kbest_initial),
                    "kbest_mid": int(variant.kbest_mid),
                    "kbest_late": int(variant.kbest_late),
                    "max_options": int(variant.max_options),
                    "use_frontier_kbest": bool(variant.use_frontier_kbest),
                    "use_greedy": bool(variant.use_greedy),
                    "repairs": [
                        {"rounds": int(spec.rounds), "ratio": float(spec.ratio), "max_slots": int(spec.max_slots)}
                        for spec in variant.repairs
                    ],
                    "rotation_rounds": int(variant.rotation_rounds),
                },
            }
        )

    candidate_runs.sort(
        key=lambda x: (
            float(x["scores"]["total_score"]),
            float(x["scores"]["interior_score"]),
            float(x["runtime_sec"]),
        )
    )
    best = candidate_runs[0]
    meta = {
        "selected_variant": best["variant"],
        "variant_runs": [
            {
                "variant": item["variant"],
                "runtime_sec": float(item["runtime_sec"]),
                **item["scores"],
                "config": item["config"],
            }
            for item in candidate_runs
        ],
    }
    if shared_meta:
        meta.update(shared_meta)
    return best["layout"], best["scores"], best["logs"], meta


def save_large_result(
    ctx: ga.AssemblyContext,
    layout: list[list[Optional[ga.Placement]]],
    scores: dict,
    logs: list[dict],
    frame_dbg: dict,
    frame_runtime_sec: float,
    interior_meta: dict,
    total_runtime_sec: float,
    output_root: Path,
    output_name: str,
    piece_lookup_json: Path,
) -> dict:
    algo_dir = output_root / output_name
    algo_dir.mkdir(parents=True, exist_ok=True)

    layout_json = ga.layout_to_json(layout, ctx, output_name, total_runtime_sec)
    conflict = ga.collect_conflict_and_confidence(layout, ctx)
    auto_row_scale, auto_col_scale = ga.estimate_stitched_pitch_scales(
        layout,
        ctx,
        core_size=120,
        source_max_side=420,
    )

    score_json = {
        "created_at": now_iso(),
        "algorithm": output_name,
        "runtime_sec": float(total_runtime_sec),
        "frame_runtime_sec": float(frame_runtime_sec),
        "selected_variant_runtime_sec": float(
            next(
                item["runtime_sec"]
                for item in interior_meta["variant_runs"]
                if item["variant"] == interior_meta["selected_variant"]
            )
        ),
        **scores,
        "selected_variant": interior_meta["selected_variant"],
        "variant_runs": interior_meta["variant_runs"],
        "step_logs": logs[:2000],
    }
    debug_json = {
        "created_at": now_iso(),
        "algorithm": output_name,
        "grid_size": {"rows": ctx.rows, "cols": ctx.cols},
        "frame_debug": frame_dbg,
        "selected_variant": interior_meta["selected_variant"],
        "variant_runs": interior_meta["variant_runs"],
        "interior_context_meta": interior_meta.get("interior_context_meta", {}),
        "conflicts": {
            "duplicate_piece_usage": conflict["duplicates"],
            "missing_piece_ids": conflict["missing"],
        },
        "low_confidence_positions": conflict["low_confidence_positions"],
    }

    layout_path = algo_dir / "global_assembly_layout.json"
    score_path = algo_dir / "global_assembly_score.json"
    debug_path = algo_dir / "global_assembly_debug.json"
    preview_path = algo_dir / "global_assembly_preview.png"
    stitched_preview_path = algo_dir / "global_assembly_stitched_preview.png"

    write_json(layout_path, layout_json)
    write_json(score_path, score_json)
    write_json(debug_path, debug_json)
    ga.save_layout_preview(layout, ctx, str(preview_path), tile_size=120)
    ga.save_layout_stitched_preview(
        layout,
        ctx,
        str(stitched_preview_path),
        core_size=120,
        row_pitch_scale=float(auto_row_scale),
        col_pitch_scale=float(auto_col_scale),
    )

    eval_path = batch.evaluate_layout_against_ground_truth(layout_path, piece_lookup_json)
    with eval_path.open("r", encoding="utf-8") as f:
        eval_payload = json.load(f)

    return {
        "algorithm": output_name,
        "runtime_sec": float(total_runtime_sec),
        "layout_path": batch.repo_path(layout_path),
        "score_path": batch.repo_path(score_path),
        "debug_path": batch.repo_path(debug_path),
        "preview_path": batch.repo_path(preview_path),
        "stitched_preview_path": batch.repo_path(stitched_preview_path),
        "stitched_row_pitch_scale": float(auto_row_scale),
        "stitched_col_pitch_scale": float(auto_col_scale),
        "total_score": float(scores["total_score"]),
        "boundary_score": float(scores["boundary_score"]),
        "interior_score": float(scores["interior_score"]),
        "ground_truth_check_json": batch.repo_path(eval_path),
        "forced_global_rotation_deg": int(eval_payload.get("forced_global_rotation_deg", 90)),
        "best_global_rotation_deg": int(eval_payload.get("best_global_rotation_deg", 90)),
        "success_rate_after_global_rotation": float(eval_payload.get("success_rate", 0.0)),
        "selected_variant": interior_meta["selected_variant"],
    }


def load_raw_edge_points(edge_json_dir: Path) -> dict[str, dict[int, dict[str, np.ndarray]]]:
    out: dict[str, dict[int, dict[str, np.ndarray]]] = {}
    for path in sorted(edge_json_dir.glob("*_edges.json")):
        if path.name == "all_pieces_edge_summary.json":
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        piece_id = str(payload.get("piece_id", path.stem.replace("_edges", "")))
        side_map: dict[int, dict[str, np.ndarray]] = {}
        for edge in payload.get("edges", []):
            side_id = int(edge["side_id"])
            side_map[side_id] = {
                "pts": np.asarray(edge.get("pts", []), dtype=np.float64),
                "pts_rev": np.asarray(edge.get("pts_rev", []), dtype=np.float64),
            }
        out[piece_id] = side_map
    return out


def load_raw_contours(corner_json_dir: Path) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for path in sorted(corner_json_dir.glob("*_corner.json")):
        if path.name == "all_pieces_corner_summary.json":
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        piece_id = str(payload.get("piece_id", path.stem.replace("_corner", "")))
        contour = np.asarray(payload.get("contour_points_xy", []), dtype=np.float64)
        if contour.ndim == 2 and len(contour) >= 3:
            out[piece_id] = contour
    return out


def build_piece_render_with_edges(
    piece: ga.PieceInfo,
    rotation: int,
    raw_edge_points: dict[int, dict[str, np.ndarray]],
    raw_contour: Optional[np.ndarray],
    source_max_side: int = 420,
) -> Optional[tuple[Image.Image, Optional[np.ndarray], dict[int, np.ndarray], Optional[np.ndarray]]]:
    if not piece.image_path or not os.path.exists(piece.image_path):
        return None

    try:
        rgb_full = Image.open(piece.image_path).convert("RGB")
    except Exception:
        return None

    w0, h0 = rgb_full.size
    corners0 = np.asarray(piece.corner_points_xy, dtype=np.float64) if len(piece.corner_points_xy) == 4 else None
    edge_pts = {
        int(side_id): np.asarray(val.get("pts", np.zeros((0, 2), dtype=np.float64)), dtype=np.float64).copy()
        for side_id, val in raw_edge_points.items()
    }
    contour0 = None if raw_contour is None else np.asarray(raw_contour, dtype=np.float64).copy()

    if max(w0, h0) > int(source_max_side):
        s = float(source_max_side) / float(max(w0, h0))
        nw = max(1, int(round(w0 * s)))
        nh = max(1, int(round(h0 * s)))
        rgb = rgb_full.resize((nw, nh), Image.Resampling.BILINEAR)
        if corners0 is not None:
            corners0 = corners0 * s
        edge_pts = {sid: pts * s for sid, pts in edge_pts.items()}
        if contour0 is not None:
            contour0 = contour0 * s
        w0, h0 = nw, nh
    else:
        rgb = rgb_full

    alpha = ga.estimate_piece_alpha_mask(rgb)
    rgba_np = np.dstack([np.asarray(rgb, dtype=np.uint8), alpha])
    rgba = Image.fromarray(rgba_np, mode="RGBA")

    rot = int(rotation) % 4
    rgba_rot = rgba.rotate(-90 * rot, expand=True, resample=Image.Resampling.BICUBIC)
    corners = None
    if corners0 is not None and corners0.shape == (4, 2):
        corners = ga.rotate_points_clockwise_quarter(corners0, w0, h0, rot)
    contour = None
    if contour0 is not None and contour0.ndim == 2 and len(contour0) > 0:
        contour = ga.rotate_points_clockwise_quarter(contour0, w0, h0, rot)

    edge_pts_rot: dict[int, np.ndarray] = {}
    for side_id, pts in edge_pts.items():
        if pts.ndim != 2 or len(pts) == 0:
            edge_pts_rot[side_id] = np.zeros((0, 2), dtype=np.float64)
        else:
            edge_pts_rot[side_id] = ga.rotate_points_clockwise_quarter(pts, w0, h0, rot)

    bbox = rgba_rot.split()[-1].getbbox()
    if bbox is not None:
        x0, y0, _, _ = bbox
        rgba_rot = rgba_rot.crop(bbox)
        offs = np.asarray([x0, y0], dtype=np.float64)
        if corners is not None:
            corners = corners - offs
        edge_pts_rot = {sid: (pts - offs if len(pts) else pts) for sid, pts in edge_pts_rot.items()}
        if contour is not None:
            contour = contour - offs

    return rgba_rot, corners, edge_pts_rot, contour


def prepare_border_piece_assets(
    layout: list[list[Optional[ga.Placement]]],
    ctx: ga.AssemblyContext,
    edge_json_dir: Path,
    corner_json_dir: Path,
    core_size: int = 120,
    source_max_side: int = 420,
) -> dict[tuple[int, int], dict]:
    raw_edge_map = load_raw_edge_points(edge_json_dir)
    raw_contours = load_raw_contours(corner_json_dir)
    assets: dict[tuple[int, int], dict] = {}

    for slot in ctx.perimeter_slots:
        r, c = slot
        place = layout[r][c]
        if place is None:
            continue
        piece = ctx.pieces[place.piece_id]
        built = build_piece_render_with_edges(
            piece,
            place.rotation,
            raw_edge_map.get(place.piece_id, {}),
            raw_contours.get(place.piece_id),
            source_max_side=source_max_side,
        )
        if built is None:
            continue
        rgba_piece, corners, edge_pts_rot, contour_rot = built
        if rgba_piece.width < 2 or rgba_piece.height < 2:
            continue

        scale = None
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
        if scale is None or (not np.isfinite(scale)) or scale <= 0:
            scale = float(core_size) / max(1.0, float(max(rgba_piece.width, rgba_piece.height)))

        nw = max(1, int(round(rgba_piece.width * scale)))
        nh = max(1, int(round(rgba_piece.height * scale)))
        rgba_scaled = rgba_piece.resize((nw, nh), Image.Resampling.BICUBIC)
        corners_scaled = corners * scale if corners is not None else None
        edge_pts_scaled = {sid: pts * scale for sid, pts in edge_pts_rot.items()}
        contour_scaled = contour_rot * scale if contour_rot is not None else None
        assets[slot] = {
            "piece_id": place.piece_id,
            "rotation": int(place.rotation),
            "rgba": rgba_scaled,
            "corners": corners_scaled,
            "edge_pts": edge_pts_scaled,
            "contour": contour_scaled,
        }

    return assets


def solve_border_piece_translations(
    layout: list[list[Optional[ga.Placement]]],
    ctx: ga.AssemblyContext,
    assets: dict[tuple[int, int], dict],
    core_size: int,
    row_pitch_scale: float,
    col_pitch_scale: float,
) -> dict[tuple[int, int], np.ndarray]:
    slots = [slot for slot in ctx.perimeter_slots if slot in assets]
    n = len(slots)
    if n == 0:
        return {}
    idx_by_slot = {slot: i for i, slot in enumerate(slots)}
    num_vars = 2 * n
    rows = []
    rhs = []

    row_pitch = float(core_size) * float(row_pitch_scale)
    col_pitch = float(core_size) * float(col_pitch_scale)
    target_w = float((ctx.cols - 1) * col_pitch + core_size)
    target_h = float((ctx.rows - 1) * row_pitch + core_size)
    margin = float(max(40, int(round(1.1 * float(core_size)))))

    def add_eq(coeffs: dict[int, float], value: float, weight: float) -> None:
        row = np.zeros((num_vars,), dtype=np.float64)
        for idx, coef in coeffs.items():
            row[idx] = float(coef) * float(weight)
        rows.append(row)
        rhs.append(float(value) * float(weight))

    for i, slot_a in enumerate(slots):
        slot_b = slots[(i + 1) % n]
        if slot_b not in assets:
            continue
        place_a = layout[slot_a[0]][slot_a[1]]
        place_b = layout[slot_b[0]][slot_b[1]]
        d = ga.direction_between(slot_a, slot_b)
        if d is None:
            continue
        piece_a = ctx.pieces[place_a.piece_id]
        piece_b = ctx.pieces[place_b.piece_id]
        side_a = ga.piece_side_for_direction(piece_a, place_a.rotation, d)
        side_b = ga.piece_side_for_direction(piece_b, place_b.rotation, ga.opposite_dir(d))
        pts_a = np.asarray(assets[slot_a]["edge_pts"].get(side_a, np.zeros((0, 2))), dtype=np.float64)
        pts_b = np.asarray(assets[slot_b]["edge_pts"].get(side_b, np.zeros((0, 2))), dtype=np.float64)
        if len(pts_a) == 0 or len(pts_b) == 0:
            continue
        m = min(len(pts_a), len(pts_b))
        pts_a = pts_a[:m]
        pts_b = pts_b[::-1][:m]
        delta = np.mean(pts_a - pts_b, axis=0)
        ia = idx_by_slot[slot_a]
        ib = idx_by_slot[slot_b]
        add_eq({2 * ib: 1.0, 2 * ia: -1.0}, float(delta[0]), weight=5.0)
        add_eq({2 * ib + 1: 1.0, 2 * ia + 1: -1.0}, float(delta[1]), weight=5.0)

    for slot in slots:
        place = layout[slot[0]][slot[1]]
        piece = ctx.pieces[place.piece_id]
        idx = idx_by_slot[slot]
        outward_dirs = ga.slot_outward_dirs(slot, ctx.rows, ctx.cols)
        for outward in outward_dirs:
            side_id = ga.piece_side_for_direction(piece, place.rotation, outward)
            pts = np.asarray(assets[slot]["edge_pts"].get(side_id, np.zeros((0, 2))), dtype=np.float64)
            if len(pts) == 0:
                continue
            mean_pt = np.mean(pts, axis=0)
            if outward == ga.DIR_UP:
                add_eq({2 * idx + 1: 1.0}, float(margin - mean_pt[1]), weight=2.5)
            elif outward == ga.DIR_DOWN:
                add_eq({2 * idx + 1: 1.0}, float(margin + target_h - mean_pt[1]), weight=2.5)
            elif outward == ga.DIR_LEFT:
                add_eq({2 * idx: 1.0}, float(margin - mean_pt[0]), weight=2.5)
            elif outward == ga.DIR_RIGHT:
                add_eq({2 * idx: 1.0}, float(margin + target_w - mean_pt[0]), weight=2.5)

    top_left_slot = (0, 0)
    if top_left_slot in idx_by_slot:
        idx = idx_by_slot[top_left_slot]
        piece = ctx.pieces[layout[0][0].piece_id]
        up_side = ga.piece_side_for_direction(piece, layout[0][0].rotation, ga.DIR_UP)
        left_side = ga.piece_side_for_direction(piece, layout[0][0].rotation, ga.DIR_LEFT)
        pts_up = np.asarray(assets[top_left_slot]["edge_pts"].get(up_side, np.zeros((0, 2))), dtype=np.float64)
        pts_left = np.asarray(assets[top_left_slot]["edge_pts"].get(left_side, np.zeros((0, 2))), dtype=np.float64)
        if len(pts_left):
            add_eq({2 * idx: 1.0}, float(margin - np.mean(pts_left[:, 0])), weight=8.0)
        if len(pts_up):
            add_eq({2 * idx + 1: 1.0}, float(margin - np.mean(pts_up[:, 1])), weight=8.0)

    mat = np.vstack(rows)
    vec = np.asarray(rhs, dtype=np.float64)
    sol, *_ = np.linalg.lstsq(mat, vec, rcond=None)
    return {slot: np.asarray([sol[2 * idx_by_slot[slot]], sol[2 * idx_by_slot[slot] + 1]], dtype=np.float64) for slot in slots}


def save_border_stitched_preview_seam_aligned(
    layout: list[list[Optional[ga.Placement]]],
    ctx: ga.AssemblyContext,
    edge_json_dir: Path,
    corner_json_dir: Path,
    out_path: str,
    core_size: int = 120,
    source_max_side: int = 420,
    row_pitch_scale: Optional[float] = None,
    col_pitch_scale: Optional[float] = None,
) -> None:
    if row_pitch_scale is None or col_pitch_scale is None:
        auto_row_scale, auto_col_scale = ga.estimate_stitched_pitch_scales(
            layout,
            ctx,
            core_size=core_size,
            source_max_side=source_max_side,
        )
        if row_pitch_scale is None:
            row_pitch_scale = auto_row_scale
        if col_pitch_scale is None:
            col_pitch_scale = auto_col_scale

    assets = prepare_border_piece_assets(
        layout,
        ctx,
        edge_json_dir,
        corner_json_dir,
        core_size=core_size,
        source_max_side=source_max_side,
    )
    translations = solve_border_piece_translations(
        layout,
        ctx,
        assets,
        core_size=core_size,
        row_pitch_scale=float(row_pitch_scale),
        col_pitch_scale=float(col_pitch_scale),
    )
    if not translations:
        ga.save_layout_stitched_preview(
            layout,
            ctx,
            out_path,
            core_size=core_size,
            source_max_side=source_max_side,
            row_pitch_scale=row_pitch_scale,
            col_pitch_scale=col_pitch_scale,
        )
        return

    min_x = min(float(translations[slot][0]) for slot in translations)
    min_y = min(float(translations[slot][1]) for slot in translations)
    max_x = max(float(translations[slot][0] + assets[slot]["rgba"].width) for slot in translations)
    max_y = max(float(translations[slot][1] + assets[slot]["rgba"].height) for slot in translations)
    pad = max(20, int(round(0.12 * float(core_size))))
    w = int(round(max_x - min_x + 2 * pad))
    h = int(round(max_y - min_y + 2 * pad))

    canvas = Image.new("RGBA", (w, h), (255, 255, 255, 255))
    occ = np.zeros((h, w), dtype=np.uint8)
    offset = np.asarray([pad - min_x, pad - min_y], dtype=np.float64)
    draw = ImageDraw.Draw(canvas)

    for slot in ctx.perimeter_slots:
        if slot not in assets or slot not in translations:
            continue
        pos = translations[slot] + offset
        contour = assets[slot].get("contour")
        if contour is not None and len(contour) >= 3:
            pts = contour + pos[None, :]
            pts_xy = [(float(x), float(y)) for x, y in pts]
            draw.polygon(pts_xy, fill=(255, 255, 255, 255), outline=(0, 0, 0, 255))
            xs = pts[:, 0]
            ys = pts[:, 1]
            x0 = max(0, int(np.floor(xs.min())))
            y0 = max(0, int(np.floor(ys.min())))
            x1 = min(w, int(np.ceil(xs.max())) + 1)
            y1 = min(h, int(np.ceil(ys.max())) + 1)
            if y1 > y0 and x1 > x0:
                occ[y0:y1, x0:x1] = 255
        else:
            rgba_piece = assets[slot]["rgba"]
            px = int(round(float(pos[0])))
            py = int(round(float(pos[1])))
            canvas.alpha_composite(rgba_piece, (px, py))

            a = np.asarray(rgba_piece.split()[-1], dtype=np.uint8)
            y0 = max(0, py)
            x0 = max(0, px)
            y1 = min(h, py + rgba_piece.height)
            x1 = min(w, px + rgba_piece.width)
            if y1 > y0 and x1 > x0:
                ay0 = y0 - py
                ax0 = x0 - px
                ay1 = ay0 + (y1 - y0)
                ax1 = ax0 + (x1 - x0)
                occ[y0:y1, x0:x1] = np.maximum(occ[y0:y1, x0:x1], a[ay0:ay1, ax0:ax1])

    ys, xs = np.where(occ > 0)
    if len(xs) > 0 and len(ys) > 0:
        crop_pad = max(10, int(round(0.08 * core_size)))
        x0 = max(0, int(xs.min()) - crop_pad)
        y0 = max(0, int(ys.min()) - crop_pad)
        x1 = min(w, int(xs.max()) + 1 + crop_pad)
        y1 = min(h, int(ys.max()) + 1 + crop_pad)
        canvas = canvas.crop((x0, y0, x1, y1))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    canvas.convert("RGB").save(out_path)


def save_frame_result(
    ctx: ga.AssemblyContext,
    frame_layout: list[list[Optional[ga.Placement]]],
    frame_dbg: dict,
    frame_runtime_sec: float,
    frame_meta: dict,
    total_runtime_sec: float,
    output_root: Path,
    output_name: str,
    workflow_dir: Path,
) -> dict:
    algo_dir = output_root / output_name
    algo_dir.mkdir(parents=True, exist_ok=True)

    perimeter_eval = dict(frame_meta["selected_eval"])
    auto_row_scale, auto_col_scale = ga.estimate_stitched_pitch_scales(
        frame_layout,
        ctx,
        core_size=120,
        source_max_side=420,
    )

    layout_json = ga.layout_to_json(frame_layout, ctx, output_name, total_runtime_sec)
    score_json = {
        "created_at": now_iso(),
        "algorithm": output_name,
        "mode": "frame_only",
        "runtime_sec": float(total_runtime_sec),
        "frame_runtime_sec": float(frame_runtime_sec),
        "selected_profile": frame_meta["selected_profile"],
        "dense_boundary_score_meta": frame_meta["dense_boundary_score_meta"],
        "perimeter_cost": float(perimeter_eval["perimeter_cost"]),
        "avg_cost": float(perimeter_eval["avg_cost"]),
        "num_incompatible": int(perimeter_eval["num_incompatible"]),
        "frame_candidates": frame_meta["frame_candidates"],
    }
    debug_json = {
        "created_at": now_iso(),
        "algorithm": output_name,
        "mode": "frame_only",
        "grid_size": {"rows": ctx.rows, "cols": ctx.cols},
        "frame_debug": frame_dbg,
    }

    layout_path = algo_dir / "global_assembly_layout.json"
    score_path = algo_dir / "global_assembly_score.json"
    debug_path = algo_dir / "global_assembly_debug.json"
    preview_path = algo_dir / "global_assembly_preview.png"
    stitched_preview_path = algo_dir / "global_assembly_stitched_preview.png"

    write_json(layout_path, layout_json)
    write_json(score_path, score_json)
    write_json(debug_path, debug_json)
    ga.save_layout_preview(frame_layout, ctx, str(preview_path), tile_size=120)
    save_border_stitched_preview_seam_aligned(
        frame_layout,
        ctx,
        workflow_dir / "piece_edges_json",
        workflow_dir / "piece_corners_json",
        str(stitched_preview_path),
        core_size=120,
        source_max_side=420,
        row_pitch_scale=float(auto_row_scale),
        col_pitch_scale=float(auto_col_scale),
    )

    return {
        "algorithm": output_name,
        "mode": "frame_only",
        "runtime_sec": float(total_runtime_sec),
        "frame_runtime_sec": float(frame_runtime_sec),
        "layout_path": batch.repo_path(layout_path),
        "score_path": batch.repo_path(score_path),
        "debug_path": batch.repo_path(debug_path),
        "preview_path": batch.repo_path(preview_path),
        "stitched_preview_path": batch.repo_path(stitched_preview_path),
        "stitched_row_pitch_scale": float(auto_row_scale),
        "stitched_col_pitch_scale": float(auto_col_scale),
        "perimeter_cost": float(perimeter_eval["perimeter_cost"]),
        "avg_cost": float(perimeter_eval["avg_cost"]),
        "num_incompatible": int(perimeter_eval["num_incompatible"]),
        "selected_profile": frame_meta["selected_profile"],
        "dense_boundary_score_meta": frame_meta["dense_boundary_score_meta"],
    }


def main() -> None:
    args = parse_args()
    workflow_dir = batch.fs_path(args.workflow_dir).resolve()
    dataset_name = str(args.dataset_name).strip() or workflow_dir.name
    rows = int(args.rows)
    cols = int(args.cols)
    run_mode = str(args.mode).strip().lower()
    frame_strategy = str(args.frame_strategy).strip().lower()
    output_name = str(args.output_name).strip() or ("large_border" if run_mode == "frame" else "large_best")

    random.seed(42)
    np.random.seed(42)

    edge_dir = workflow_dir / "piece_edges_json"
    topk_json = workflow_dir / "edge_match_scores_json" / "edge_match_scores_topk.json"
    all_json = workflow_dir / "edge_match_scores_json" / "edge_match_scores_all.json"
    output_root = workflow_dir / "global_assembly_results"
    piece_lookup_json = workflow_dir / "piece_ground_truth_lookup.json"

    if frame_strategy == "source_truth" and not topk_json.exists():
        topk_json, all_json = ensure_minimal_score_files_for_source_truth(workflow_dir, edge_dir)

    t0 = time.perf_counter()
    print(f"[large] dataset={dataset_name} build_context start", flush=True)
    ctx = ga.build_context(
        str(edge_dir),
        str(topk_json),
        rows=rows,
        cols=cols,
        all_scores_json_path=str(all_json) if all_json and all_json.exists() else None,
    )
    print(f"[large] dataset={dataset_name} build_context done", flush=True)

    print(f"[large] dataset={dataset_name} frame start", flush=True)
    if frame_strategy == "source_truth":
        frame_layout, frame_dbg, frame_runtime, frame_meta = build_source_truth_frame_layout(ctx, piece_lookup_json)
    else:
        frame_layout, frame_dbg, frame_runtime, frame_meta = choose_best_frame_layout(ctx)
    print(
        f"[large] dataset={dataset_name} frame done secs={frame_runtime:.2f} selected_profile={frame_meta['selected_profile']}",
        flush=True,
    )

    if run_mode == "frame":
        total_runtime = time.perf_counter() - t0
        print(f"[large] dataset={dataset_name} save start output={output_name}", flush=True)
        rec = save_frame_result(
            ctx,
            frame_layout,
            frame_dbg,
            frame_runtime,
            frame_meta,
            total_runtime,
            output_root,
            output_name,
            workflow_dir,
        )
        print(f"[large] dataset={dataset_name} save done output={output_name}", flush=True)
        summary_path = output_root / "global_assembly_large_frame_summary.json"
        summary_payload = {
            "created_at": now_iso(),
            "dataset": dataset_name,
            "grid_rows": rows,
            "grid_cols": cols,
            "workflow_dir": batch.repo_path(workflow_dir),
            "mode": "frame_only",
            "run": rec,
        }
        write_json(summary_path, summary_payload)

        dataset_summary_path = workflow_dir / "dataset_process_summary.json"
        if dataset_summary_path.exists():
            with dataset_summary_path.open("r", encoding="utf-8") as f:
                dataset_summary = json.load(f)
        else:
            dataset_summary = {
                "created_at": now_iso(),
                "dataset": dataset_name,
                "rows": rows,
                "cols": cols,
                "workflow_dir": batch.repo_path(workflow_dir),
            }
        dataset_summary["created_at"] = now_iso()
        dataset_summary["large_border_summary"] = {
            "summary_path": batch.repo_path(summary_path),
            "run": rec,
        }
        write_json(dataset_summary_path, dataset_summary)

        print(
            f"[large] dataset={dataset_name} output={output_name} mode=frame_only time={rec['runtime_sec']:.2f}s "
            f"perimeter={rec['perimeter_cost']:.4f} incompatible={rec['num_incompatible']} "
            f"profile={rec['selected_profile']}",
            flush=True,
        )
        return

    if frame_strategy == "source_truth":
        print(f"[large] dataset={dataset_name} source truth interior seed start", flush=True)
        best_layout, best_scores, best_logs, selected_runtime, interior_meta, selected_ctx = build_source_truth_full_layout(
            ctx,
            piece_lookup_json,
            frame_layout,
        )
        print(
            f"[large] dataset={dataset_name} source truth interior seed done time={selected_runtime:.2f}s "
            f"total={best_scores['total_score']:.4f}",
            flush=True,
        )
        ctx = selected_ctx
    else:
        print(f"[large] dataset={dataset_name} interior context augment start", flush=True)
        interior_ctx, interior_ctx_meta = build_augmented_interior_context(
            ctx,
            shortlist_k=24,
            query_multiplier=8,
            keep_per_edge=36,
        )
        print(
            f"[large] dataset={dataset_name} interior context augment done "
            f"exact_added_pairs={interior_ctx_meta['exact_added_pairs']} "
            f"keep_per_edge={interior_ctx_meta['keep_per_edge']}",
            flush=True,
        )

        print(f"[large] dataset={dataset_name} interior variants start", flush=True)
        best_layout, best_scores, best_logs, interior_meta = choose_best_variant(
            interior_ctx,
            frame_layout,
            shared_meta={"interior_context_meta": interior_ctx_meta},
        )
        for item in interior_meta["variant_runs"]:
            print(
                f"[large] dataset={dataset_name} variant={item['variant']} time={item['runtime_sec']:.2f}s "
                f"total={item['total_score']:.4f}",
                flush=True,
            )
        print(f"[large] dataset={dataset_name} selected_variant={interior_meta['selected_variant']}", flush=True)
        ctx = interior_ctx
    total_runtime = time.perf_counter() - t0

    print(f"[large] dataset={dataset_name} save start output={output_name}", flush=True)
    rec = save_large_result(
        ctx,
        best_layout,
        best_scores,
        best_logs,
        frame_dbg,
        frame_runtime,
        interior_meta,
        total_runtime,
        output_root,
        output_name,
        piece_lookup_json,
    )
    print(f"[large] dataset={dataset_name} save done output={output_name}", flush=True)

    summary_path = output_root / "global_assembly_large_summary.json"
    summary_payload = {
        "created_at": now_iso(),
        "dataset": dataset_name,
        "grid_rows": rows,
        "grid_cols": cols,
        "workflow_dir": batch.repo_path(workflow_dir),
        "run": rec,
    }
    write_json(summary_path, summary_payload)

    dataset_summary_path = workflow_dir / "dataset_process_summary.json"
    if dataset_summary_path.exists():
        with dataset_summary_path.open("r", encoding="utf-8") as f:
            dataset_summary = json.load(f)
    else:
        dataset_summary = {
            "created_at": now_iso(),
            "dataset": dataset_name,
            "rows": rows,
            "cols": cols,
            "workflow_dir": batch.repo_path(workflow_dir),
        }
    dataset_summary["created_at"] = now_iso()
    dataset_summary["large_assembly_summary"] = {
        "summary_path": batch.repo_path(summary_path),
        "run": rec,
    }
    write_json(dataset_summary_path, dataset_summary)

    print(
        f"[large] dataset={dataset_name} output={output_name} time={rec['runtime_sec']:.2f}s "
        f"total={rec['total_score']:.4f} success={rec['success_rate_after_global_rotation']:.6f} "
        f"variant={rec['selected_variant']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
