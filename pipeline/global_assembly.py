import copy
import datetime as dt
import json
import math
import os
import random
import time
import itertools
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


DIR_UP = 0
DIR_RIGHT = 1
DIR_DOWN = 2
DIR_LEFT = 3
DIRS = (DIR_UP, DIR_RIGHT, DIR_DOWN, DIR_LEFT)
DIR_TO_NAME = {0: "up", 1: "right", 2: "down", 3: "left"}
DEFAULT_MISSING_SCORE = 0.85
ALGORITHM_ORDER = ["paper", "hybrid", "proposed", "sparse", "ann"]


def _debug_timing_enabled() -> bool:
    return os.environ.get("GA_DEBUG_TIMING", "").strip().lower() in {"1", "true", "yes", "on"}


def _debug_timing_log(msg: str) -> None:
    if _debug_timing_enabled():
        stamp = dt.datetime.now().isoformat(timespec="seconds")
        print(f"[GA {stamp}] {msg}", flush=True)


def paper_frame_search_budget(perimeter_n: int) -> dict:
    n = int(perimeter_n)
    if n <= 60:
        return {
            "slot_transition_conf": 0.92,
            "max_iters": 10,
            "tsp_keep_k": 220,
            "tsp_random_restarts": 360,
            "tsp_det_two_opt_max_iter": 160,
            "tsp_rand_two_opt_max_iter": 120,
            "tsp_rand_topn": 5,
            "slotaware_beam_width": 260,
            "slotaware_max_cands_each_step": 24,
            "slotaware_keep_top_sequences": 160,
            "slotaware_matrix_weight": 0.30,
            "slotaware_try_limit": 80,
            "cycle_try_limit": 120,
            "align_try_limit": 36,
            "beam_fallback_width": 260,
            "beam_fallback_max_cands_each_step": 24,
            "beam_fallback_keep_top_sequences": 180,
        }
    if n <= 90:
        return {
            "slot_transition_conf": 0.92,
            "max_iters": 6,
            "tsp_keep_k": 96,
            "tsp_random_restarts": 72,
            "tsp_det_two_opt_max_iter": 72,
            "tsp_rand_two_opt_max_iter": 40,
            "tsp_rand_topn": 4,
            "slotaware_beam_width": 120,
            "slotaware_max_cands_each_step": 12,
            "slotaware_keep_top_sequences": 56,
            "slotaware_matrix_weight": 0.25,
            "slotaware_try_limit": 24,
            "cycle_try_limit": 32,
            "align_try_limit": 12,
            "beam_fallback_width": 120,
            "beam_fallback_max_cands_each_step": 12,
            "beam_fallback_keep_top_sequences": 64,
        }
    return {
        "slot_transition_conf": 0.92,
        "max_iters": 4,
        "tsp_keep_k": 64,
        "tsp_random_restarts": 36,
        "tsp_det_two_opt_max_iter": 48,
        "tsp_rand_two_opt_max_iter": 24,
        "tsp_rand_topn": 3,
        "slotaware_beam_width": 96,
        "slotaware_max_cands_each_step": 10,
        "slotaware_keep_top_sequences": 40,
        "slotaware_matrix_weight": 0.22,
        "slotaware_try_limit": 16,
        "cycle_try_limit": 20,
        "align_try_limit": 8,
        "beam_fallback_width": 96,
        "beam_fallback_max_cands_each_step": 10,
        "beam_fallback_keep_top_sequences": 48,
    }


def second_stage_budget(ctx: "AssemblyContext", variant: str) -> dict:
    num_pieces = int(ctx.rows * ctx.cols)
    if variant == "paper":
        if num_pieces <= 220:
            return {"kbest_initial": 120, "kbest_mid": 56, "kbest_late": 24, "max_options": 8}
        if num_pieces <= 520:
            return {"kbest_initial": 72, "kbest_mid": 32, "kbest_late": 12, "max_options": 8}
        return {"kbest_initial": 48, "kbest_mid": 20, "kbest_late": 8, "max_options": 6}

    if num_pieces <= 220:
        return {
            "kbest_initial": 140,
            "kbest_mid": 64,
            "kbest_late": 28,
            "max_options": 10,
            "repair_rounds": 2,
            "repair_ratio": 0.16,
            "repair_max_slots": 42,
            "rotation_rounds": 3,
        }
    if num_pieces <= 520:
        return {
            "kbest_initial": 88,
            "kbest_mid": 36,
            "kbest_late": 14,
            "max_options": 8,
            "repair_rounds": 2,
            "repair_ratio": 0.18,
            "repair_max_slots": 84,
            "rotation_rounds": 2,
        }
    return {
        "kbest_initial": 36,
        "kbest_mid": 16,
        "kbest_late": 8,
        "max_options": 5,
        "repair_rounds": 1,
        "repair_ratio": 0.08,
        "repair_max_slots": 96,
        "rotation_rounds": 1,
    }


def candidate_generation_budget(ctx: "AssemblyContext") -> dict:
    num_pieces = int(ctx.rows * ctx.cols)
    if num_pieces <= 220:
        return {"neighbor_topk_per_edge": 10}
    if num_pieces <= 520:
        return {"neighbor_topk_per_edge": 20}
    return {"neighbor_topk_per_edge": 28}


@dataclass
class EdgeInfo:
    side_id: int
    edge_type: str
    raw_edge_len: float


@dataclass
class PieceInfo:
    piece_id: str
    piece_order: int
    image_name: str
    image_path: str
    piece_group_tag: str
    piece_type_tag: str
    edge_types: List[str]
    edge_type_confs: List[float]
    edge_lengths: List[float]
    edges: Dict[int, EdgeInfo]
    base_dir_of_side: List[int]
    side_for_base_dir: List[int]
    corner_points_xy: List[Tuple[float, float]]
    edge_pts_norm: Dict[int, np.ndarray]
    edge_pts_rev_norm: Dict[int, np.ndarray]


@dataclass
class Placement:
    piece_id: str
    rotation: int
    confidence: float


@dataclass
class AssemblyContext:
    pieces: Dict[str, PieceInfo]
    score_lookup: Dict[Tuple[str, str], float]
    shape_lookup: Dict[Tuple[str, str], float]
    candidate_by_edge: Dict[str, List[dict]]
    rows: int
    cols: int
    perimeter_slots: List[Tuple[int, int]]
    interior_slots: List[Tuple[int, int]]
    perimeter_set: Set[Tuple[int, int]]


def opposite_dir(d: int) -> int:
    return (d + 2) % 4


def side_for_direction(rotation: int, direction: int) -> int:
    return (direction - rotation) % 4


def direction_between(a: Tuple[int, int], b: Tuple[int, int]) -> Optional[int]:
    ar, ac = a
    br, bc = b
    if ar == br and bc == ac + 1:
        return DIR_RIGHT
    if ar == br and bc == ac - 1:
        return DIR_LEFT
    if ac == bc and br == ar + 1:
        return DIR_DOWN
    if ac == bc and br == ar - 1:
        return DIR_UP
    return None


def neighbors4(slot: Tuple[int, int], rows: int, cols: int) -> List[Tuple[int, int, int]]:
    r, c = slot
    out = []
    if r > 0:
        out.append((r - 1, c, DIR_UP))
    if c < cols - 1:
        out.append((r, c + 1, DIR_RIGHT))
    if r < rows - 1:
        out.append((r + 1, c, DIR_DOWN))
    if c > 0:
        out.append((r, c - 1, DIR_LEFT))
    return out


def slot_outward_dirs(slot: Tuple[int, int], rows: int, cols: int) -> Set[int]:
    r, c = slot
    outs = set()
    if r == 0:
        outs.add(DIR_UP)
    if r == rows - 1:
        outs.add(DIR_DOWN)
    if c == 0:
        outs.add(DIR_LEFT)
    if c == cols - 1:
        outs.add(DIR_RIGHT)
    return outs


def slot_category(slot: Tuple[int, int], rows: int, cols: int) -> str:
    n = len(slot_outward_dirs(slot, rows, cols))
    if n == 2:
        return "corner"
    if n == 1:
        return "border"
    return "interior"


def edge_id(piece_id: str, side_id: int) -> str:
    return f"{piece_id}:s{side_id}"


def infer_piece_side_direction_mapping(
    side_centers_xy: Dict[int, Tuple[float, float]],
    fallback: Optional[List[int]] = None,
) -> Tuple[List[int], List[int]]:
    # base_dir_of_side[sid] = direction in {up,right,down,left} when rotation=0
    if fallback is None:
        fallback = [DIR_UP, DIR_RIGHT, DIR_DOWN, DIR_LEFT]

    if len(side_centers_xy) != 4:
        base = fallback[:]
        inv = [0, 1, 2, 3]
        for sid, d in enumerate(base):
            inv[d] = sid
        return base, inv

    xs = [side_centers_xy[s][0] for s in range(4)]
    ys = [side_centers_xy[s][1] for s in range(4)]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    xr = max(1e-6, xmax - xmin)
    yr = max(1e-6, ymax - ymin)

    def norm_xy(sid: int) -> Tuple[float, float]:
        x, y = side_centers_xy[sid]
        return (x - xmin) / xr, (y - ymin) / yr

    def dir_cost(sid: int, d: int) -> float:
        xn, yn = norm_xy(sid)
        if d == DIR_UP:
            return yn
        if d == DIR_RIGHT:
            return 1.0 - xn
        if d == DIR_DOWN:
            return 1.0 - yn
        return xn

    best = None
    for perm in itertools.permutations([DIR_UP, DIR_RIGHT, DIR_DOWN, DIR_LEFT], 4):
        total = 0.0
        for sid in range(4):
            total += dir_cost(sid, perm[sid])
        if best is None or total < best[0]:
            best = (total, list(perm))

    base_dir_of_side = best[1] if best is not None else fallback[:]
    side_for_base_dir = [0, 1, 2, 3]
    for sid, d in enumerate(base_dir_of_side):
        side_for_base_dir[d] = sid
    return base_dir_of_side, side_for_base_dir


def load_pieces(edge_json_dir: str) -> Dict[str, PieceInfo]:
    pieces: Dict[str, PieceInfo] = {}
    for fn in sorted(os.listdir(edge_json_dir)):
        if not fn.endswith("_edges.json"):
            continue
        fp = os.path.join(edge_json_dir, fn)
        with open(fp, "r", encoding="utf-8") as f:
            data = json.load(f)

        piece_id = data["piece_id"]
        edges = {}
        edge_types = ["unknown"] * 4
        edge_type_confs = [0.0] * 4
        edge_lengths = [1.0] * 4
        side_centers_xy: Dict[int, Tuple[float, float]] = {}
        edge_pts_norm: Dict[int, np.ndarray] = {}
        edge_pts_rev_norm: Dict[int, np.ndarray] = {}

        corner_pts = data.get("corner_points_xy", [])
        for e in data.get("edges", []):
            sid = int(e["side_id"])
            et = str(e.get("edge_type", "unknown"))
            ec = float(e.get("edge_type_confidence", 0.0))
            ln = float(e.get("raw_edge_len", 1.0))
            edges[sid] = EdgeInfo(side_id=sid, edge_type=et, raw_edge_len=ln)
            edge_types[sid] = et
            edge_type_confs[sid] = ec
            edge_lengths[sid] = ln
            edge_pts_norm[sid] = np.asarray(e.get("pts_norm", []), dtype=np.float64)
            edge_pts_rev_norm[sid] = np.asarray(e.get("pts_rev_norm", []), dtype=np.float64)

            pts = e.get("pts", [])
            if isinstance(pts, list) and len(pts) > 0:
                mid = pts[len(pts) // 2]
                side_centers_xy[sid] = (float(mid[0]), float(mid[1]))

        if len(side_centers_xy) != 4 and isinstance(corner_pts, list) and len(corner_pts) == 4:
            for sid in range(4):
                p0 = corner_pts[sid]
                p1 = corner_pts[(sid + 1) % 4]
                side_centers_xy[sid] = (0.5 * (float(p0[0]) + float(p1[0])), 0.5 * (float(p0[1]) + float(p1[1])))

        base_dir_of_side, side_for_base_dir = infer_piece_side_direction_mapping(side_centers_xy)

        tags = data.get("piece_tags", {})
        cpts = []
        for p in data.get("corner_points_xy", []):
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                cpts.append((float(p[0]), float(p[1])))
        pieces[piece_id] = PieceInfo(
            piece_id=piece_id,
            piece_order=int(data.get("piece_order", 0)),
            image_name=str(data.get("image_name", piece_id)),
            image_path=str(data.get("image_path", "")),
            piece_group_tag=str(tags.get("piece_group_tag", "interior")),
            piece_type_tag=str(tags.get("piece_type_tag", "interior")),
            edge_types=edge_types,
            edge_type_confs=edge_type_confs,
            edge_lengths=edge_lengths,
            edges=edges,
            base_dir_of_side=base_dir_of_side,
            side_for_base_dir=side_for_base_dir,
            corner_points_xy=cpts,
            edge_pts_norm=edge_pts_norm,
            edge_pts_rev_norm=edge_pts_rev_norm,
        )
    if not pieces:
        raise RuntimeError(f"No *_edges.json found in: {edge_json_dir}")
    return pieces


def load_scores(
    topk_json_path: str,
    all_scores_json_path: Optional[str] = None,
) -> Tuple[Dict[Tuple[str, str], float], Dict[str, List[dict]], Dict[Tuple[str, str], float]]:
    with open(topk_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    items = data.get("items", {})

    score_lookup: Dict[Tuple[str, str], float] = {}
    shape_lookup: Dict[Tuple[str, str], float] = {}
    candidate_by_edge: Dict[str, List[dict]] = {}

    for src_edge, cands in items.items():
        lst = []
        for c in cands:
            dst_edge = str(c["neighbor_edge_id"])
            sc = float(c["score_total"])
            if (src_edge, dst_edge) not in score_lookup:
                score_lookup[(src_edge, dst_edge)] = sc
            else:
                score_lookup[(src_edge, dst_edge)] = min(score_lookup[(src_edge, dst_edge)], sc)
            lst.append(
                {
                    "neighbor_edge_id": dst_edge,
                    "neighbor_piece_id": str(c["neighbor_piece_id"]),
                    "neighbor_side_id": int(c["neighbor_side_id"]),
                    "score_total": sc,
                }
            )
        lst.sort(key=lambda x: x["score_total"])
        candidate_by_edge[src_edge] = lst
    if all_scores_json_path and os.path.exists(all_scores_json_path):
        try:
            with open(all_scores_json_path, "r", encoding="utf-8") as f:
                all_data = json.load(f)
            for rec in all_data.get("items", []):
                a = str(rec.get("edge_a_id", ""))
                b = str(rec.get("edge_b_id", ""))
                sc = float(rec.get("score_total", DEFAULT_MISSING_SCORE))
                shp = float(rec.get("score_components", {}).get("shape_rmse", sc))
                if not a or not b:
                    continue
                old_ab = score_lookup.get((a, b))
                old_ba = score_lookup.get((b, a))
                score_lookup[(a, b)] = sc if old_ab is None else min(old_ab, sc)
                score_lookup[(b, a)] = sc if old_ba is None else min(old_ba, sc)
                old_shp_ab = shape_lookup.get((a, b))
                old_shp_ba = shape_lookup.get((b, a))
                shape_lookup[(a, b)] = shp if old_shp_ab is None else min(old_shp_ab, shp)
                shape_lookup[(b, a)] = shp if old_shp_ba is None else min(old_shp_ba, shp)
        except Exception:
            pass

    return score_lookup, candidate_by_edge, shape_lookup


def infer_grid_size(num_pieces: int, boundary_count: int) -> Tuple[int, int]:
    found = []
    for r in range(2, int(math.sqrt(num_pieces)) + 1):
        if num_pieces % r != 0:
            continue
        c = num_pieces // r
        if 2 * (r + c) - 4 == boundary_count:
            found.append((r, c))
            if r != c:
                found.append((c, r))
    if found:
        found.sort(key=lambda x: abs(x[1] - x[0]), reverse=True)
        r, c = found[0]
        if r > c:
            r, c = c, r
        return r, c

    best = None
    for r in range(2, int(math.sqrt(num_pieces)) + 2):
        c = math.ceil(num_pieces / r)
        b = 2 * (r + c) - 4
        gap = abs(r * c - num_pieces) + abs(b - boundary_count) * 10
        cand = (gap, r, c)
        if best is None or cand < best:
            best = cand
    _, r, c = best
    return r, c


def build_perimeter_slots(rows: int, cols: int) -> List[Tuple[int, int]]:
    slots: List[Tuple[int, int]] = []
    for c in range(cols):
        slots.append((0, c))
    for r in range(1, rows - 1):
        slots.append((r, cols - 1))
    for c in range(cols - 1, -1, -1):
        slots.append((rows - 1, c))
    for r in range(rows - 2, 0, -1):
        slots.append((r, 0))
    return slots


def build_interior_slots(rows: int, cols: int) -> List[Tuple[int, int]]:
    return [(r, c) for r in range(1, rows - 1) for c in range(1, cols - 1)]


def build_context(
    edge_json_dir: str,
    topk_json_path: str,
    rows: Optional[int] = None,
    cols: Optional[int] = None,
    all_scores_json_path: Optional[str] = None,
) -> AssemblyContext:
    pieces = load_pieces(edge_json_dir)
    score_lookup, candidate_by_edge, shape_lookup = load_scores(
        topk_json_path,
        all_scores_json_path=all_scores_json_path,
    )
    boundary_count = sum(1 for p in pieces.values() if p.piece_group_tag == "boundary")
    if rows is None or cols is None:
        rows, cols = infer_grid_size(len(pieces), boundary_count)
    perimeter_slots = build_perimeter_slots(rows, cols)
    interior_slots = build_interior_slots(rows, cols)
    perimeter_set = set(perimeter_slots)
    return AssemblyContext(
        pieces=pieces,
        score_lookup=score_lookup,
        shape_lookup=shape_lookup,
        candidate_by_edge=candidate_by_edge,
        rows=rows,
        cols=cols,
        perimeter_slots=perimeter_slots,
        interior_slots=interior_slots,
        perimeter_set=perimeter_set,
    )


def clone_context(
    ctx: AssemblyContext,
    *,
    score_lookup: Optional[Dict[Tuple[str, str], float]] = None,
    shape_lookup: Optional[Dict[Tuple[str, str], float]] = None,
    candidate_by_edge: Optional[Dict[str, List[dict]]] = None,
) -> AssemblyContext:
    return AssemblyContext(
        pieces=ctx.pieces,
        score_lookup=ctx.score_lookup if score_lookup is None else score_lookup,
        shape_lookup=ctx.shape_lookup if shape_lookup is None else shape_lookup,
        candidate_by_edge=ctx.candidate_by_edge if candidate_by_edge is None else candidate_by_edge,
        rows=ctx.rows,
        cols=ctx.cols,
        perimeter_slots=ctx.perimeter_slots,
        interior_slots=ctx.interior_slots,
        perimeter_set=ctx.perimeter_set,
    )


def _is_mutual_best_buddy(ctx: AssemblyContext, src_edge: str, dst_edge: str) -> bool:
    src_lst = ctx.candidate_by_edge.get(src_edge, [])
    dst_lst = ctx.candidate_by_edge.get(dst_edge, [])
    if not src_lst or not dst_lst:
        return False
    return src_lst[0]["neighbor_edge_id"] == dst_edge and dst_lst[0]["neighbor_edge_id"] == src_edge


def build_sparse_bestbuddy_context(
    ctx: AssemblyContext,
    keep_per_edge: int = 6,
    margin_abs: float = 0.006,
    margin_ratio: float = 0.86,
) -> AssemblyContext:
    pruned_candidates: Dict[str, List[dict]] = {}

    for src_edge, lst in ctx.candidate_by_edge.items():
        if not lst:
            pruned_candidates[src_edge] = []
            continue

        best = float(lst[0]["score_total"])
        second = float(lst[1]["score_total"]) if len(lst) > 1 else best + max(margin_abs * 2.0, 0.02)
        keep: List[dict] = []
        seen: Set[str] = set()

        for idx, rec in enumerate(lst):
            dst_edge = str(rec["neighbor_edge_id"])
            score = float(rec["score_total"])
            mutual = _is_mutual_best_buddy(ctx, src_edge, dst_edge)
            reliable = score <= best + float(margin_abs)
            ratio_good = score <= second * float(margin_ratio)
            if idx < 2 or mutual or reliable or ratio_good:
                if dst_edge not in seen:
                    keep.append(rec)
                    seen.add(dst_edge)
            if len(keep) >= int(keep_per_edge):
                break

        if len(keep) < min(3, len(lst)):
            for rec in lst:
                dst_edge = str(rec["neighbor_edge_id"])
                if dst_edge in seen:
                    continue
                keep.append(rec)
                seen.add(dst_edge)
                if len(keep) >= min(int(keep_per_edge), len(lst)):
                    break

        keep.sort(key=lambda x: float(x["score_total"]))
        pruned_candidates[src_edge] = keep[: int(keep_per_edge)]

    return clone_context(ctx, candidate_by_edge=pruned_candidates)


def _resample_1d(values: np.ndarray, n_out: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if len(arr) == 0:
        return np.zeros((int(n_out),), dtype=np.float64)
    if len(arr) == 1:
        return np.full((int(n_out),), float(arr[0]), dtype=np.float64)
    x = np.linspace(0.0, 1.0, len(arr))
    xp = np.linspace(0.0, 1.0, int(n_out))
    return np.interp(xp, x, arr)


def edge_shape_descriptor(piece: PieceInfo, side_id: int, reverse: bool = False, n_samples: int = 24) -> np.ndarray:
    pts_map = piece.edge_pts_rev_norm if reverse else piece.edge_pts_norm
    pts = np.asarray(pts_map.get(side_id, np.zeros((0, 2), dtype=np.float64)), dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 4:
        return np.zeros((int(n_samples) * 2 + 4,), dtype=np.float64)

    y = _resample_1d(pts[:, 1], n_samples)
    dy = np.gradient(y)
    desc = np.concatenate(
        [
            y,
            dy,
            np.asarray(
                [
                    float(np.max(y) - np.min(y)),
                    float(np.mean(np.abs(dy))),
                    float(piece.edge_lengths[side_id]),
                    float(piece.edges[side_id].raw_edge_len if side_id in piece.edges else piece.edge_lengths[side_id]),
                ],
                dtype=np.float64,
            ),
        ]
    )
    scale = np.linalg.norm(desc)
    if scale > 1e-9:
        desc = desc / scale
    return desc.astype(np.float64, copy=False)


def compatible_target_edge_types(src_type: str) -> Set[str]:
    s = str(src_type).lower()
    if s == "tab":
        return {"blank", "unknown"}
    if s == "blank":
        return {"tab", "unknown"}
    if s == "unknown":
        return {"tab", "blank", "unknown"}
    return set()


def build_ann_shortlist_context(
    ctx: AssemblyContext,
    shortlist_k: int = 10,
    query_multiplier: int = 4,
) -> AssemblyContext:
    edge_records = []
    target_by_type: Dict[str, List[dict]] = defaultdict(list)

    for piece in ctx.pieces.values():
        for side_id in sorted(piece.edges.keys()):
            etype = str(piece.edge_types[side_id]).lower()
            if etype == "flat":
                continue
            rec = {
                "edge_id": edge_id(piece.piece_id, side_id),
                "piece_id": piece.piece_id,
                "side_id": int(side_id),
                "edge_type": etype,
                "desc_forward": edge_shape_descriptor(piece, side_id, reverse=False),
                "desc_reverse": edge_shape_descriptor(piece, side_id, reverse=True),
            }
            edge_records.append(rec)
            target_by_type[etype].append(rec)

    target_arrays: Dict[str, Tuple[List[dict], np.ndarray]] = {}
    for etype, recs in target_by_type.items():
        feats = np.asarray([r["desc_reverse"] for r in recs], dtype=np.float64)
        target_arrays[etype] = (recs, feats)

    candidate_by_edge: Dict[str, List[dict]] = {}
    for src in edge_records:
        allowed = compatible_target_edge_types(src["edge_type"])
        picked: Dict[str, dict] = {}

        for etype in allowed:
            if etype not in target_arrays:
                continue
            recs, feats = target_arrays[etype]
            if len(recs) == 0:
                continue
            dvec = np.sqrt(np.sum((feats - src["desc_forward"][None, :]) ** 2, axis=1))
            n_take = max(1, min(len(recs), int(shortlist_k) * int(query_multiplier)))
            idxs = np.argsort(dvec)[:n_take]
            for idx in idxs:
                dist = float(dvec[int(idx)])
                dst = recs[int(idx)]
                if dst["piece_id"] == src["piece_id"]:
                    continue
                dst_edge = str(dst["edge_id"])
                exact = ctx.score_lookup.get((src["edge_id"], dst_edge))
                if exact is None:
                    exact = ctx.score_lookup.get((dst_edge, src["edge_id"]))
                score = float(exact) if exact is not None else float(0.10 + 0.25 * dist)
                prev = picked.get(dst_edge)
                if prev is None or score < float(prev["score_total"]):
                    picked[dst_edge] = {
                        "neighbor_edge_id": dst_edge,
                        "neighbor_piece_id": str(dst["piece_id"]),
                        "neighbor_side_id": int(dst["side_id"]),
                        "score_total": score,
                        "ann_distance": float(dist),
                    }

        lst = sorted(picked.values(), key=lambda x: float(x["score_total"]))[: int(shortlist_k)]
        candidate_by_edge[str(src["edge_id"])] = lst

    return clone_context(ctx, candidate_by_edge=candidate_by_edge)

def piece_side_for_direction(piece: PieceInfo, rotation: int, direction: int) -> int:
    target_base_dir = (direction - rotation) % 4
    return piece.side_for_base_dir[target_base_dir]


def get_edge_type(piece: PieceInfo, rotation: int, direction: int) -> str:
    sid = piece_side_for_direction(piece, rotation, direction)
    return piece.edge_types[sid]


def get_edge_len(piece: PieceInfo, rotation: int, direction: int) -> float:
    sid = piece_side_for_direction(piece, rotation, direction)
    return piece.edge_lengths[sid]


def valid_rotations_for_slot(
    piece: PieceInfo,
    slot: Tuple[int, int],
    rows: int,
    cols: int,
    strict_piece_type: bool = True,
    allow_fallback_any: bool = True,
) -> List[int]:
    outs = slot_outward_dirs(slot, rows, cols)
    cat = slot_category(slot, rows, cols)
    valid = []
    for rot in range(4):
        flat_dirs = set()
        for d in DIRS:
            if get_edge_type(piece, rot, d) == "flat":
                flat_dirs.add(d)
        ok = True
        for od in outs:
            if od not in flat_dirs:
                ok = False
                break
        if not ok:
            continue

        if strict_piece_type:
            if cat == "corner" and len(flat_dirs) != 2:
                continue
            if cat == "border" and len(flat_dirs) != 1:
                continue
            if cat == "interior" and len(flat_dirs) != 0:
                continue
        valid.append(rot)

    if valid:
        return valid
    if allow_fallback_any:
        return [0, 1, 2, 3]
    return []


def lookup_pair_score(ctx: AssemblyContext, edge_a: str, edge_b: str) -> float:
    s_ab = ctx.score_lookup.get((edge_a, edge_b))
    s_ba = ctx.score_lookup.get((edge_b, edge_a))
    if s_ab is not None and s_ba is not None:
        return 0.5 * (s_ab + s_ba)
    if s_ab is not None:
        return s_ab + 0.02
    if s_ba is not None:
        return s_ba + 0.02
    return DEFAULT_MISSING_SCORE


def type_penalty(t1: str, t2: str) -> float:
    if t1 == "flat" or t2 == "flat":
        if t1 == "flat" and t2 == "flat":
            return 1.6
        return 1.2
    pair = {t1, t2}
    if pair == {"tab", "blank"}:
        return 0.0
    if "unknown" in pair:
        return 0.18
    return 0.55


def edge_pair_cost(
    ctx: AssemblyContext,
    p1: PieceInfo,
    rot1: int,
    d1: int,
    p2: PieceInfo,
    rot2: int,
    d2: int,
) -> float:
    s1 = piece_side_for_direction(p1, rot1, d1)
    s2 = piece_side_for_direction(p2, rot2, d2)
    e1 = edge_id(p1.piece_id, s1)
    e2 = edge_id(p2.piece_id, s2)

    base = lookup_pair_score(ctx, e1, e2)
    t1 = p1.edge_types[s1]
    t2 = p2.edge_types[s2]
    p_type = type_penalty(t1, t2)

    l1 = max(1e-6, p1.edge_lengths[s1])
    l2 = max(1e-6, p2.edge_lengths[s2])
    p_len = abs(math.log(l1 / l2))
    return base + p_type + 0.08 * p_len


def hard_edge_compat(t1: str, t2: str, allow_unknown: bool = True) -> bool:
    if allow_unknown and (t1 == "unknown" or t2 == "unknown"):
        return True
    if t1 == "flat" or t2 == "flat":
        return False
    return {t1, t2} == {"tab", "blank"}


def seam_type_pair(
    ctx: AssemblyContext,
    slot_a: Tuple[int, int],
    place_a: Placement,
    slot_b: Tuple[int, int],
    place_b: Placement,
) -> Tuple[Optional[str], Optional[str]]:
    d = direction_between(slot_a, slot_b)
    if d is None:
        return None, None
    pa = ctx.pieces[place_a.piece_id]
    pb = ctx.pieces[place_b.piece_id]
    sa = piece_side_for_direction(pa, place_a.rotation, d)
    sb = piece_side_for_direction(pb, place_b.rotation, opposite_dir(d))
    return pa.edge_types[sa], pb.edge_types[sb], pa.edge_type_confs[sa], pb.edge_type_confs[sb]


def seam_hard_compatible(
    ctx: AssemblyContext,
    slot_a: Tuple[int, int],
    place_a: Placement,
    slot_b: Tuple[int, int],
    place_b: Placement,
    allow_unknown: bool = True,
    conf_threshold: float = 0.92,
) -> bool:
    t1, t2, c1, c2 = seam_type_pair(ctx, slot_a, place_a, slot_b, place_b)
    if t1 is None:
        return True
    if conf_threshold > 0.0 and min(c1, c2) < conf_threshold:
        return True
    return hard_edge_compat(t1, t2, allow_unknown=allow_unknown)


def seam_violation_penalty(
    ctx: AssemblyContext,
    slot_a: Tuple[int, int],
    place_a: Placement,
    slot_b: Tuple[int, int],
    place_b: Placement,
    penalty: float = 2.5,
    compat_conf_threshold: float = 0.92,
) -> float:
    return (
        0.0
        if seam_hard_compatible(
            ctx,
            slot_a,
            place_a,
            slot_b,
            place_b,
            allow_unknown=True,
            conf_threshold=compat_conf_threshold,
        )
        else penalty
    )


def slot_pair_cost(
    ctx: AssemblyContext,
    slot_a: Tuple[int, int],
    place_a: Placement,
    slot_b: Tuple[int, int],
    place_b: Placement,
) -> float:
    d = direction_between(slot_a, slot_b)
    if d is None:
        return 0.0
    pa = ctx.pieces[place_a.piece_id]
    pb = ctx.pieces[place_b.piece_id]
    return edge_pair_cost(ctx, pa, place_a.rotation, d, pb, place_b.rotation, opposite_dir(d))


def orientation_penalty(piece: PieceInfo, rotation: int, slot: Tuple[int, int], rows: int, cols: int) -> float:
    outs = slot_outward_dirs(slot, rows, cols)
    pen = 0.0
    for d in DIRS:
        et = get_edge_type(piece, rotation, d)
        if d in outs and et != "flat":
            pen += 1.5
        if d not in outs and et == "flat":
            pen += 0.7
    return pen


def piece_pair_distance_for_tsp(ctx: AssemblyContext, pid_a: str, pid_b: str) -> float:
    pa = ctx.pieces[pid_a]
    pb = ctx.pieces[pid_b]
    best = None
    for sa in range(4):
        if pa.edge_types[sa] == "flat":
            continue
        for sb in range(4):
            if pb.edge_types[sb] == "flat":
                continue
            ea = edge_id(pid_a, sa)
            eb = edge_id(pid_b, sb)
            sc = lookup_pair_score(ctx, ea, eb) + type_penalty(pa.edge_types[sa], pb.edge_types[sb])
            if best is None or sc < best:
                best = sc
    if best is None:
        return 2.5
    return best


def lookup_shape_score(ctx: AssemblyContext, edge_a: str, edge_b: str) -> float:
    s_ab = ctx.shape_lookup.get((edge_a, edge_b))
    s_ba = ctx.shape_lookup.get((edge_b, edge_a))
    if s_ab is not None and s_ba is not None:
        return 0.5 * (s_ab + s_ba)
    if s_ab is not None:
        return s_ab
    if s_ba is not None:
        return s_ba
    return lookup_pair_score(ctx, edge_a, edge_b)


def boundary_connector_sides(piece: PieceInfo) -> List[int]:
    non_flat = [sid for sid, t in enumerate(piece.edge_types) if t != "flat"]
    if len(non_flat) >= 2:
        return non_flat
    if len(non_flat) == 1:
        return [non_flat[0], non_flat[0]]
    return [0, 1]


def rotations_with_outward_flat(piece: PieceInfo, outward_dir: int) -> List[int]:
    rots = []
    for rot in range(4):
        flat_dirs = [d for d in DIRS if get_edge_type(piece, rot, d) == "flat"]
        if outward_dir in flat_dirs:
            rots.append(rot)
    return rots


def directed_transition_cost_with_outward(
    ctx: AssemblyContext,
    pa: PieceInfo,
    pb: PieceInfo,
    outward_dir: int,
    clockwise: bool = True,
) -> float:
    tangent = (outward_dir + (1 if clockwise else -1)) % 4
    rots_a = rotations_with_outward_flat(pa, outward_dir)
    rots_b = rotations_with_outward_flat(pb, outward_dir)
    if not rots_a or not rots_b:
        return float("inf")

    best = float("inf")
    for ra in rots_a:
        sa = piece_side_for_direction(pa, ra, tangent)
        ta = pa.edge_types[sa]
        if ta == "flat":
            continue
        la = max(1e-6, pa.edge_lengths[sa])
        ea = edge_id(pa.piece_id, sa)
        for rb in rots_b:
            sb = piece_side_for_direction(pb, rb, opposite_dir(tangent))
            tb = pb.edge_types[sb]
            if tb == "flat":
                continue
            lb = max(1e-6, pb.edge_lengths[sb])
            if not hard_edge_compat(ta, tb, allow_unknown=True):
                continue
            eb = edge_id(pb.piece_id, sb)
            sh = lookup_shape_score(ctx, ea, eb)
            if not np.isfinite(sh):
                continue
            ln = abs(math.log(la / lb))
            cst = sh + 0.03 * ln
            if cst < best:
                best = cst
    return best


def piece_pair_distance_for_paper_matrix(ctx: AssemblyContext, pid_a: str, pid_b: str) -> float:
    if pid_a == pid_b:
        return 0.0
    pa = ctx.pieces[pid_a]
    pb = ctx.pieces[pid_b]
    best = float("inf")
    # Directional matrix: i -> j cost follows clockwise border flow.
    # We marginalize unknown side-group by trying each outward direction hypothesis.
    for outward in DIRS:
        cst = directed_transition_cost_with_outward(ctx, pa, pb, outward_dir=outward, clockwise=True)
        if cst < best:
            best = cst
    if not np.isfinite(best):
        return piece_pair_distance_for_tsp(ctx, pid_a, pid_b)
    return float(best)


def nearest_neighbor_cycle(nodes: List[str], dist: Dict[Tuple[str, str], float], start: str) -> List[str]:
    unvisited = set(nodes)
    unvisited.remove(start)
    order = [start]
    cur = start
    while unvisited:
        nxt = min(unvisited, key=lambda x: dist[(cur, x)])
        order.append(nxt)
        unvisited.remove(nxt)
        cur = nxt
    return order


def cycle_length(order: List[str], dist: Dict[Tuple[str, str], float]) -> float:
    n = len(order)
    s = 0.0
    for i in range(n):
        a = order[i]
        b = order[(i + 1) % n]
        s += dist[(a, b)]
    return s


def two_opt_cycle(order: List[str], dist: Dict[Tuple[str, str], float], max_iter: int = 80) -> List[str]:
    best = order[:]
    best_len = cycle_length(best, dist)
    n = len(best)
    if n < 5:
        return best

    improved = True
    it = 0
    while improved and it < max_iter:
        improved = False
        it += 1
        for i in range(1, n - 2):
            for j in range(i + 1, n - 1):
                cand = best[:i] + list(reversed(best[i : j + 1])) + best[j + 1 :]
                c_len = cycle_length(cand, dist)
                if c_len + 1e-9 < best_len:
                    best = cand
                    best_len = c_len
                    improved = True
                    break
            if improved:
                break
    return best


def align_cycle_to_perimeter_slots(
    cycle: List[str],
    perimeter_slots: List[Tuple[int, int]],
    ctx: AssemblyContext,
) -> Tuple[List[str], dict]:
    n = len(cycle)
    corner_slot_indices = []
    for i, s in enumerate(perimeter_slots):
        if slot_category(s, ctx.rows, ctx.cols) == "corner":
            corner_slot_indices.append(i)

    best = None
    rank = []
    for rev in (False, True):
        base = cycle[::-1] if rev else cycle[:]
        for shift in range(n):
            cand = base[shift:] + base[:shift]
            mismatch = 0.0
            for idx, pid in enumerate(cand):
                ptype = ctx.pieces[pid].piece_type_tag
                is_corner_slot = idx in corner_slot_indices
                if is_corner_slot and ptype != "corner":
                    mismatch += 2.0
                if (not is_corner_slot) and ptype == "corner":
                    mismatch += 1.0
            rank.append({"reverse": rev, "shift": shift, "mismatch_score": mismatch})
            key = (mismatch,)
            if best is None or key < best[0]:
                best = (key, cand, {"reverse": rev, "shift": shift, "mismatch_score": mismatch})

    rank.sort(key=lambda x: (x["mismatch_score"], x["shift"]))
    return best[1], {"best_alignment": best[2], "top5_alignment_candidates": rank[:5]}


def enumerate_cycle_alignments(
    cycle: List[str],
    ctx: AssemblyContext,
) -> List[dict]:
    n = len(cycle)
    corner_slot_indices = []
    for i, s in enumerate(ctx.perimeter_slots):
        if slot_category(s, ctx.rows, ctx.cols) == "corner":
            corner_slot_indices.append(i)

    cands = []
    for rev in (False, True):
        base = cycle[::-1] if rev else cycle[:]
        for shift in range(n):
            seq = base[shift:] + base[:shift]
            mismatch = 0.0
            for idx, pid in enumerate(seq):
                ptype = ctx.pieces[pid].piece_type_tag
                is_corner_slot = idx in corner_slot_indices
                if is_corner_slot and ptype != "corner":
                    mismatch += 2.0
                if (not is_corner_slot) and ptype == "corner":
                    mismatch += 1.0
            cands.append({"order": seq, "reverse": rev, "shift": shift, "mismatch_score": mismatch})
    cands.sort(key=lambda x: (x["mismatch_score"], x["shift"]))
    return cands


def is_perimeter_alignment_corner_hard_valid(
    ordered_piece_ids: List[str],
    perimeter_slots: List[Tuple[int, int]],
    ctx: AssemblyContext,
) -> bool:
    if len(ordered_piece_ids) != len(perimeter_slots):
        return False
    for i, pid in enumerate(ordered_piece_ids):
        ptype = ctx.pieces[pid].piece_type_tag
        cat = slot_category(perimeter_slots[i], ctx.rows, ctx.cols)
        if cat == "corner" and ptype != "corner":
            return False
        if cat != "corner" and ptype == "corner":
            return False
    return True


def build_initial_boundary_matrix(
    ctx: AssemblyContext,
    boundary_ids: List[str],
    use_paper_distance: bool = False,
) -> Tuple[Dict[Tuple[str, str], float], Dict[Tuple[str, str], float]]:
    base: Dict[Tuple[str, str], float] = {}
    cur: Dict[Tuple[str, str], float] = {}
    for a in boundary_ids:
        for b in boundary_ids:
            if a == b:
                d = 0.0
            else:
                if use_paper_distance:
                    d = piece_pair_distance_for_paper_matrix(ctx, a, b)
                else:
                    d = piece_pair_distance_for_tsp(ctx, a, b)
            base[(a, b)] = d
            cur[(a, b)] = d
    return base, cur


def matrix_for_tsp(
    cur: Dict[Tuple[str, str], float],
    base: Dict[Tuple[str, str], float],
    boundary_ids: List[str],
    inf_value: float = 1e6,
) -> Dict[Tuple[str, str], float]:
    out = {}
    for a in boundary_ids:
        for b in boundary_ids:
            v = cur[(a, b)]
            if math.isinf(v):
                out[(a, b)] = inf_value + base[(a, b)]
            else:
                out[(a, b)] = v
    return out


def solve_tsp_cycle_from_matrix(
    boundary_ids: List[str],
    corner_ids: List[str],
    dist_for_tsp: Dict[Tuple[str, str], float],
) -> Tuple[List[str], float]:
    starts = corner_ids[:] if corner_ids else boundary_ids[:]
    best_cycle = None
    best_len = float("inf")
    for s in starts:
        cyc = nearest_neighbor_cycle(boundary_ids, dist_for_tsp, s)
        cyc = two_opt_cycle(cyc, dist_for_tsp, max_iter=120)
        ln = cycle_length(cyc, dist_for_tsp)
        if ln < best_len:
            best_cycle = cyc
            best_len = ln
    if best_cycle is None:
        raise RuntimeError("TSP solve failed to produce a cycle.")
    return best_cycle, best_len


def _canonical_cycle_key(order: List[str]) -> Tuple[str, ...]:
    n = len(order)
    if n == 0:
        return tuple()
    rots = []
    for s in range(n):
        rots.append(tuple(order[s:] + order[:s]))
    rev = list(reversed(order))
    for s in range(n):
        rots.append(tuple(rev[s:] + rev[:s]))
    return min(rots)


def _stochastic_nearest_neighbor_cycle(
    nodes: List[str],
    dist: Dict[Tuple[str, str], float],
    start: str,
    topn_random: int = 4,
) -> List[str]:
    unvisited = set(nodes)
    unvisited.remove(start)
    order = [start]
    cur = start
    while unvisited:
        ranked = sorted(unvisited, key=lambda x: dist[(cur, x)])
        k = min(max(1, topn_random), len(ranked))
        nxt = random.choice(ranked[:k])
        order.append(nxt)
        unvisited.remove(nxt)
        cur = nxt
    return order


def solve_tsp_k_cycles_from_matrix(
    boundary_ids: List[str],
    corner_ids: List[str],
    dist_for_tsp: Dict[Tuple[str, str], float],
    keep_k: int = 120,
    random_restarts: int = 220,
    deterministic_two_opt_max_iter: int = 160,
    random_two_opt_max_iter: int = 120,
    random_topn: int = 5,
) -> List[dict]:
    starts = corner_ids[:] if corner_ids else boundary_ids[:]
    cands = []
    seen = set()

    # Deterministic starts
    for s in starts:
        cyc = nearest_neighbor_cycle(boundary_ids, dist_for_tsp, s)
        cyc = two_opt_cycle(cyc, dist_for_tsp, max_iter=int(deterministic_two_opt_max_iter))
        key = _canonical_cycle_key(cyc)
        if key in seen:
            continue
        seen.add(key)
        cands.append({"cycle": cyc, "cycle_len": cycle_length(cyc, dist_for_tsp), "source": "nn_2opt"})

    # Stochastic restarts for K-best candidate tours
    if starts:
        for _ in range(int(random_restarts)):
            s = random.choice(starts)
            cyc = _stochastic_nearest_neighbor_cycle(
                boundary_ids,
                dist_for_tsp,
                s,
                topn_random=int(random_topn),
            )
            cyc = two_opt_cycle(cyc, dist_for_tsp, max_iter=int(random_two_opt_max_iter))
            key = _canonical_cycle_key(cyc)
            if key in seen:
                continue
            seen.add(key)
            cands.append({"cycle": cyc, "cycle_len": cycle_length(cyc, dist_for_tsp), "source": "rand_nn_2opt"})

    if not cands:
        raise RuntimeError("TSP K-best failed to produce candidates.")

    cands.sort(key=lambda x: x["cycle_len"])
    return cands[: int(keep_k)]


def perimeter_pair_list(
    perimeter_slots: List[Tuple[int, int]],
) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
    n = len(perimeter_slots)
    out = []
    for i in range(n):
        out.append((perimeter_slots[i], perimeter_slots[(i + 1) % n]))
    return out


def classify_perimeter_matches(
    ctx: AssemblyContext,
    assigns: Dict[Tuple[int, int], Placement],
    perimeter_slots: List[Tuple[int, int]],
    compat_conf_threshold: float = 0.92,
) -> dict:
    pairs = perimeter_pair_list(perimeter_slots)
    seam_rows = []
    costs = []
    for a, b in pairs:
        pa = assigns[a]
        pb = assigns[b]
        c = slot_pair_cost(ctx, a, pa, b, pb)
        compat = seam_hard_compatible(
            ctx,
            a,
            pa,
            b,
            pb,
            allow_unknown=True,
            conf_threshold=compat_conf_threshold,
        )
        costs.append(c)
        seam_rows.append(
            {
                "slot_a": a,
                "slot_b": b,
                "piece_a": pa.piece_id,
                "piece_b": pb.piece_id,
                "cost": c,
                "compatible": compat,
            }
        )

    arr = np.array(costs, dtype=np.float64)
    correct_thr = float(np.quantile(arr, 0.4)) if len(arr) > 0 else 0.0
    incorrect_thr = float(np.quantile(arr, 0.8)) if len(arr) > 0 else float("inf")

    num_correct = 0
    num_incorrect = 0
    num_undecidable = 0
    for x in seam_rows:
        c = x["cost"]
        compat = x["compatible"]
        if not compat or c >= incorrect_thr:
            lab = "incorrect"
            num_incorrect += 1
        elif compat and c <= correct_thr:
            lab = "correct"
            num_correct += 1
        else:
            lab = "undecidable"
            num_undecidable += 1
        x["label"] = lab

    return {
        "correct_threshold": correct_thr,
        "incorrect_threshold": incorrect_thr,
        "num_correct": num_correct,
        "num_incorrect": num_incorrect,
        "num_undecidable": num_undecidable,
        "seams": seam_rows,
    }


def classify_perimeter_matches_paper(
    ctx: AssemblyContext,
    assigns: Dict[Tuple[int, int], Placement],
    perimeter_slots: List[Tuple[int, int]],
    cur_matrix: Dict[Tuple[str, str], float],
    strong_type_conf: float = 0.96,
) -> dict:
    pairs = perimeter_pair_list(perimeter_slots)
    seam_rows = []
    geom_vals = []
    boundary_ids = sorted({p.piece_id for p in assigns.values()})

    row_best = {}
    col_best = {}
    for a in boundary_ids:
        vals = [float(cur_matrix.get((a, b), float("inf"))) for b in boundary_ids if b != a]
        vals = [v for v in vals if np.isfinite(v)]
        row_best[a] = min(vals) if vals else float("inf")
    for b in boundary_ids:
        vals = [float(cur_matrix.get((a, b), float("inf"))) for a in boundary_ids if a != b]
        vals = [v for v in vals if np.isfinite(v)]
        col_best[b] = min(vals) if vals else float("inf")

    gap_vals = []
    for a, b in pairs:
        pa = assigns[a]
        pb = assigns[b]
        ma = float(cur_matrix.get((pa.piece_id, pb.piece_id), float("inf")))
        d_ab = direction_between(a, b)
        if d_ab is None:
            cst = float("inf")
            sh = float("inf")
        else:
            pinfo_a = ctx.pieces[pa.piece_id]
            pinfo_b = ctx.pieces[pb.piece_id]
            sa = piece_side_for_direction(pinfo_a, pa.rotation, d_ab)
            sb = piece_side_for_direction(pinfo_b, pb.rotation, opposite_dir(d_ab))
            ea = edge_id(pa.piece_id, sa)
            eb = edge_id(pb.piece_id, sb)
            sh = lookup_shape_score(ctx, ea, eb)
            cst = slot_pair_cost(ctx, a, pa, b, pb)

        compat_soft = seam_hard_compatible(
            ctx,
            a,
            pa,
            b,
            pb,
            allow_unknown=True,
            conf_threshold=0.0,
        )
        t1, t2, c1, c2 = seam_type_pair(ctx, a, pa, b, pb)
        strong_type_bad = (
            (c1 >= strong_type_conf and c2 >= strong_type_conf)
            and (not hard_edge_compat(t1, t2, allow_unknown=True))
        )
        rg = ma - row_best.get(pa.piece_id, float("inf")) if np.isfinite(ma) else float("inf")
        cg = ma - col_best.get(pb.piece_id, float("inf")) if np.isfinite(ma) else float("inf")
        gap = max(rg, cg) if np.isfinite(rg) and np.isfinite(cg) else float("inf")
        seam_rows.append(
            {
                "slot_a": a,
                "slot_b": b,
                "piece_a": pa.piece_id,
                "piece_b": pb.piece_id,
                "matrix_cost": ma,
                "shape_cost": sh,
                "cost": cst,
                "edge_type_a": t1,
                "edge_type_b": t2,
                "edge_conf_a": float(c1),
                "edge_conf_b": float(c2),
                "compatible": bool(compat_soft),
                "strong_type_bad": bool(strong_type_bad),
                "row_gap": float(rg) if np.isfinite(rg) else float("inf"),
                "col_gap": float(cg) if np.isfinite(cg) else float("inf"),
                "gap": float(gap) if np.isfinite(gap) else float("inf"),
            }
        )
        if np.isfinite(sh):
            geom_vals.append(sh)
        if np.isfinite(gap):
            gap_vals.append(gap)

    arr = np.array(geom_vals, dtype=np.float64) if geom_vals else np.array([1.0], dtype=np.float64)
    arr_gap = np.array(gap_vals, dtype=np.float64) if gap_vals else np.array([1.0], dtype=np.float64)
    shape_good_thr = float(np.quantile(arr, 0.30))
    shape_bad_thr = float(np.quantile(arr, 0.92))
    gap_good_thr = float(np.quantile(arr_gap, 0.35))
    gap_bad_thr = float(max(0.08, np.quantile(arr_gap, 0.85)))
    lock_gap_thr = float(max(0.03, 0.5 * gap_good_thr))
    lock_shape_thr = float(np.quantile(arr, 0.15))

    num_correct = 0
    num_incorrect = 0
    num_undecidable = 0
    for x in seam_rows:
        m = x["matrix_cost"]
        sh = x["shape_cost"]
        cst = x["cost"]
        bad_type = x["strong_type_bad"]
        compat = bool(x["compatible"])
        gap = x["gap"]
        if bad_type or (not compat) or (not np.isfinite(sh)) or (not np.isfinite(m)):
            lab = "incorrect"
            num_incorrect += 1
        elif (gap <= gap_good_thr) and (sh <= shape_good_thr):
            lab = "correct"
            num_correct += 1
        elif (gap >= gap_bad_thr) and (sh >= shape_bad_thr):
            lab = "incorrect"
            num_incorrect += 1
        else:
            lab = "undecidable"
            num_undecidable += 1
        x["label"] = lab
        x["lockable"] = bool(
            lab == "correct"
            and (gap <= lock_gap_thr)
            and (sh <= lock_shape_thr)
            and (not bad_type)
            and compat
        )

    return {
        "correct_threshold": shape_good_thr,
        "lock_threshold": lock_shape_thr,
        "incorrect_threshold": shape_bad_thr,
        "gap_good_threshold": gap_good_thr,
        "gap_bad_threshold": gap_bad_thr,
        "num_correct": num_correct,
        "num_incorrect": num_incorrect,
        "num_undecidable": num_undecidable,
        "seams": seam_rows,
    }


def apply_feedback_to_matrix(
    cur_matrix: Dict[Tuple[str, str], float],
    boundary_ids: List[str],
    classified: dict,
    inf_value: float = float("inf"),
    enforce_row_col_exclusion: bool = True,
) -> dict:
    changed_to_zero = 0
    changed_to_inf = 0
    for s in classified["seams"]:
        a = s["piece_a"]
        b = s["piece_b"]
        if a == b:
            continue
        old = cur_matrix[(a, b)]
        lab = s["label"]
        if lab == "correct":
            if old != 0.0:
                cur_matrix[(a, b)] = 0.0
                changed_to_zero += 1
            if enforce_row_col_exclusion and bool(s.get("lockable", False)):
                for k in boundary_ids:
                    if k != b and not math.isinf(cur_matrix[(a, k)]):
                        cur_matrix[(a, k)] = inf_value
                        changed_to_inf += 1
                    if k != a and not math.isinf(cur_matrix[(k, b)]):
                        cur_matrix[(k, b)] = inf_value
                        changed_to_inf += 1
        elif lab == "incorrect":
            if not math.isinf(old):
                cur_matrix[(a, b)] = inf_value
                changed_to_inf += 1

    for p in boundary_ids:
        cur_matrix[(p, p)] = 0.0

    return {"changed_to_zero": changed_to_zero, "changed_to_inf": changed_to_inf}


def assign_perimeter_rotations_greedy(
    ordered_piece_ids: List[str],
    perimeter_slots: List[Tuple[int, int]],
    ctx: AssemblyContext,
    enforce_hard_seam: bool = True,
    compat_conf_threshold: float = 0.92,
    strict_slot_rotations: bool = True,
) -> Tuple[Dict[Tuple[int, int], Placement], float]:
    n = len(perimeter_slots)
    dirs = [direction_between(perimeter_slots[i], perimeter_slots[(i + 1) % n]) for i in range(n)]

    rots_per_slot: List[List[int]] = []
    for i in range(n):
        pid = ordered_piece_ids[i]
        slot = perimeter_slots[i]
        rots = valid_rotations_for_slot(
            ctx.pieces[pid],
            slot,
            ctx.rows,
            ctx.cols,
            strict_piece_type=bool(strict_slot_rotations),
            allow_fallback_any=not bool(strict_slot_rotations),
        )
        if not rots:
            raise RuntimeError("No valid rotation for a perimeter slot under hard constraints.")
        rots_per_slot.append(rots)

    def seam_cost(i: int, rot_i: int, j: int, rot_j: int) -> float:
        si = perimeter_slots[i]
        sj = perimeter_slots[j]
        pi = Placement(ordered_piece_ids[i], rot_i, 0.5)
        pj = Placement(ordered_piece_ids[j], rot_j, 0.5)
        base = slot_pair_cost(ctx, si, pi, sj, pj)
        if seam_hard_compatible(
            ctx,
            si,
            pi,
            sj,
            pj,
            allow_unknown=True,
            conf_threshold=compat_conf_threshold,
        ):
            return base
        if enforce_hard_seam:
            return float("inf")
        return base + seam_violation_penalty(
            ctx,
            si,
            pi,
            sj,
            pj,
            penalty=2.5,
            compat_conf_threshold=compat_conf_threshold,
        )

    best_total = float("inf")
    best_rots = None

    for rot0 in rots_per_slot[0]:
        dp: List[Dict[int, Tuple[float, Optional[int]]]] = [{} for _ in range(n)]
        dp[0][rot0] = (0.0, None)

        for i in range(1, n):
            prev_i = i - 1
            for rt in rots_per_slot[i]:
                best_state = None
                for prt, (pcost, _) in dp[prev_i].items():
                    sc = seam_cost(prev_i, prt, i, rt)
                    if math.isinf(sc):
                        continue
                    nc = pcost + sc
                    if best_state is None or nc < best_state[0]:
                        best_state = (nc, prt)
                if best_state is not None:
                    dp[i][rt] = (best_state[0], best_state[1])

        if not dp[n - 1]:
            continue

        for rt_last, (cost_last, prev_rot) in dp[n - 1].items():
            close_sc = seam_cost(n - 1, rt_last, 0, rot0)
            if math.isinf(close_sc):
                continue
            total = cost_last + close_sc
            if total < best_total:
                # backtrack
                rots = [0] * n
                rots[n - 1] = rt_last
                for i in range(n - 1, 0, -1):
                    rots[i - 1] = dp[i][rots[i]][1]
                best_total = total
                best_rots = rots

    if best_rots is None:
        raise RuntimeError("Failed to assign perimeter rotations.")

    assigns: Dict[Tuple[int, int], Placement] = {}
    for i, slot in enumerate(perimeter_slots):
        assigns[slot] = Placement(ordered_piece_ids[i], int(best_rots[i]), 0.5)
    recompute_perimeter_confidences(assigns, perimeter_slots, ctx)
    return assigns, perimeter_cost_from_assigns(assigns, perimeter_slots, ctx)


def perimeter_cost_from_assigns(
    assigns: Dict[Tuple[int, int], Placement],
    perimeter_slots: List[Tuple[int, int]],
    ctx: AssemblyContext,
) -> float:
    n = len(perimeter_slots)
    total = 0.0
    for i in range(n):
        a = perimeter_slots[i]
        b = perimeter_slots[(i + 1) % n]
        total += slot_pair_cost(ctx, a, assigns[a], b, assigns[b])
    return total


def perimeter_hard_feasible_from_assigns(
    assigns: Dict[Tuple[int, int], Placement],
    perimeter_slots: List[Tuple[int, int]],
    ctx: AssemblyContext,
) -> bool:
    n = len(perimeter_slots)
    for i in range(n):
        a = perimeter_slots[i]
        b = perimeter_slots[(i + 1) % n]
        if not seam_hard_compatible(ctx, a, assigns[a], b, assigns[b], allow_unknown=True):
            return False
    return True


def recompute_perimeter_confidences(
    assigns: Dict[Tuple[int, int], Placement],
    perimeter_slots: List[Tuple[int, int]],
    ctx: AssemblyContext,
) -> None:
    n = len(perimeter_slots)
    edge_cost = [0.0] * n
    for i in range(n):
        a = perimeter_slots[i]
        b = perimeter_slots[(i + 1) % n]
        edge_cost[i] = slot_pair_cost(ctx, a, assigns[a], b, assigns[b])

    for i in range(n):
        s = perimeter_slots[i]
        p = assigns[s]
        left_e = edge_cost[(i - 1) % n]
        right_e = edge_cost[i]
        orient = orientation_penalty(ctx.pieces[p.piece_id], p.rotation, s, ctx.rows, ctx.cols)
        local = 0.5 * (left_e + right_e) + 0.15 * orient
        conf = max(0.01, min(0.99, 1.0 / (1.0 + local)))
        assigns[s] = Placement(p.piece_id, p.rotation, conf)


def evaluate_perimeter_assignment(
    assigns: Dict[Tuple[int, int], Placement],
    perimeter_slots: List[Tuple[int, int]],
    ctx: AssemblyContext,
    compat_conf_threshold: float = 0.92,
) -> dict:
    n = len(perimeter_slots)
    incompatible = 0
    costs: List[float] = []
    for i in range(n):
        a = perimeter_slots[i]
        b = perimeter_slots[(i + 1) % n]
        cst = slot_pair_cost(ctx, a, assigns[a], b, assigns[b])
        costs.append(float(cst))
        if not seam_hard_compatible(
            ctx,
            a,
            assigns[a],
            b,
            assigns[b],
            allow_unknown=True,
            conf_threshold=compat_conf_threshold,
        ):
            incompatible += 1
    total_cost = float(sum(costs))
    avg_cost = total_cost / max(1, n)
    return {
        "num_incompatible": int(incompatible),
        "perimeter_cost": total_cost,
        "avg_cost": avg_cost,
    }


def optimize_low_confidence_perimeter(
    assigns: Dict[Tuple[int, int], Placement],
    perimeter_slots: List[Tuple[int, int]],
    ctx: AssemblyContext,
    abs_conf_threshold: float = 0.6,
    low_quantile: float = 0.2,
    max_rounds: int = 2,
) -> Tuple[Dict[Tuple[int, int], Placement], dict]:
    n = len(perimeter_slots)
    if n < 8:
        recompute_perimeter_confidences(assigns, perimeter_slots, ctx)
        c = perimeter_cost_from_assigns(assigns, perimeter_slots, ctx)
        return assigns, {"rounds": 0, "accepted_moves": 0, "cost_before": c, "cost_after": c}

    def to_list(cur_assigns: Dict[Tuple[int, int], Placement]) -> List[Placement]:
        return [cur_assigns[s] for s in perimeter_slots]

    def to_assigns(lst: List[Placement]) -> Dict[Tuple[int, int], Placement]:
        return {perimeter_slots[i]: lst[i] for i in range(n)}

    def ring_cost_list(lst: List[Placement]) -> float:
        tmp = to_assigns(lst)
        base = perimeter_cost_from_assigns(tmp, perimeter_slots, ctx)
        pen = 0.0
        for i in range(n):
            a = perimeter_slots[i]
            b = perimeter_slots[(i + 1) % n]
            pen += seam_violation_penalty(ctx, a, tmp[a], b, tmp[b], penalty=2.5)
        return base + pen

    def valid_rots_for(pid: str, slot: Tuple[int, int]) -> List[int]:
        return valid_rotations_for_slot(
            ctx.pieces[pid],
            slot,
            ctx.rows,
            ctx.cols,
            strict_piece_type=True,
            allow_fallback_any=False,
        )

    def best_rot_at_index(lst: List[Placement], idx: int) -> Optional[int]:
        slot = perimeter_slots[idx]
        pid = lst[idx].piece_id
        rots = valid_rots_for(pid, slot)
        if not rots:
            return None
        left_i = (idx - 1) % n
        right_i = (idx + 1) % n
        left_slot = perimeter_slots[left_i]
        right_slot = perimeter_slots[right_i]
        left_place = lst[left_i]
        right_place = lst[right_i]

        best = None
        for rt in rots:
            cand = Placement(pid, rt, lst[idx].confidence)
            cst = slot_pair_cost(ctx, left_slot, left_place, slot, cand) + slot_pair_cost(ctx, slot, cand, right_slot, right_place)
            cst += seam_violation_penalty(ctx, left_slot, left_place, slot, cand, penalty=2.5)
            cst += seam_violation_penalty(ctx, slot, cand, right_slot, right_place, penalty=2.5)
            cst += 0.1 * orientation_penalty(ctx.pieces[pid], rt, slot, ctx.rows, ctx.cols)
            if best is None or cst < best[0]:
                best = (cst, rt)
        return None if best is None else best[1]

    def refine_rotations_subset(lst: List[Placement], idxs: List[int], iters: int = 4) -> Optional[List[Placement]]:
        cand = lst[:]
        for _ in range(iters):
            changed = False
            for idx in idxs:
                br = best_rot_at_index(cand, idx)
                if br is None:
                    return None
                if br != cand[idx].rotation:
                    cand[idx] = Placement(cand[idx].piece_id, br, cand[idx].confidence)
                    changed = True
            if not changed:
                break
        return cand

    def window5_indices(center: int) -> List[int]:
        return [((center + d) % n) for d in (-2, -1, 0, 1, 2)]

    def gen_window_orders(base_ids: List[str]) -> List[List[str]]:
        out = []
        seen = set()

        def add(order: List[str]) -> None:
            t = tuple(order)
            if t not in seen:
                seen.add(t)
                out.append(order)

        add(base_ids[:])
        for s in range(1, 5):
            add(base_ids[s:] + base_ids[:s])
        rev = list(reversed(base_ids))
        for s in range(5):
            add(rev[s:] + rev[:s])
        for i in range(5):
            for j in range(i + 1, 5):
                b = base_ids[:]
                b[i], b[j] = b[j], b[i]
                add(b)
        return out

    recompute_perimeter_confidences(assigns, perimeter_slots, ctx)
    cur = to_list(assigns)
    cur_cost = ring_cost_list(cur)
    initial_cost = cur_cost
    total_accepted = 0
    move_logs = []

    for rd in range(max_rounds):
        conf_vals = np.array([p.confidence for p in cur], dtype=np.float64)
        qthr = float(np.quantile(conf_vals, low_quantile))
        low_idxs = [i for i, p in enumerate(cur) if (p.confidence < abs_conf_threshold or p.confidence <= qthr)]
        low_idxs.sort(key=lambda i: cur[i].confidence)
        if not low_idxs:
            break

        round_accept = 0

        # Phase A: window-5 local search
        used_idx = set()
        for idx in low_idxs:
            win = window5_indices(idx)
            if any(w in used_idx for w in win):
                continue
            base_ids = [cur[w].piece_id for w in win]
            orders = gen_window_orders(base_ids)
            best_local = None
            for od in orders:
                cand = cur[:]
                for j, w in enumerate(win):
                    cand[w] = Placement(od[j], cand[w].rotation, cand[w].confidence)
                cand2 = refine_rotations_subset(cand, win, iters=5)
                if cand2 is None:
                    continue
                cst = ring_cost_list(cand2)
                if best_local is None or cst < best_local[0]:
                    best_local = (cst, cand2)
            if best_local is None:
                continue
            if best_local[0] + 1e-9 < cur_cost:
                old = cur_cost
                cur = best_local[1]
                cur_cost = best_local[0]
                used_idx.update(win)
                round_accept += 1
                total_accepted += 1
                move_logs.append(
                    {
                        "round": rd + 1,
                        "stage": "window5",
                        "center_index": idx,
                        "window_indices": win,
                        "cost_before": old,
                        "cost_after": cur_cost,
                        "delta": old - cur_cost,
                    }
                )

        # Phase B: cross-window swap
        topk = low_idxs[: min(12, len(low_idxs))]
        best_swap = None
        for i in range(len(topk)):
            for j in range(i + 1, len(topk)):
                a = topk[i]
                b = topk[j]
                cyc_dist = min((a - b) % n, (b - a) % n)
                if cyc_dist <= 3:
                    continue
                cand = cur[:]
                pa = cand[a]
                pb = cand[b]
                cand[a] = Placement(pb.piece_id, cand[a].rotation, cand[a].confidence)
                cand[b] = Placement(pa.piece_id, cand[b].rotation, cand[b].confidence)
                aff = sorted(
                    {
                        (a - 2) % n,
                        (a - 1) % n,
                        a,
                        (a + 1) % n,
                        (a + 2) % n,
                        (b - 2) % n,
                        (b - 1) % n,
                        b,
                        (b + 1) % n,
                        (b + 2) % n,
                    }
                )
                cand2 = refine_rotations_subset(cand, aff, iters=6)
                if cand2 is None:
                    continue
                cst = ring_cost_list(cand2)
                if cst + 1e-9 < cur_cost and (best_swap is None or cst < best_swap[0]):
                    best_swap = (cst, cand2, a, b)

        if best_swap is not None:
            old = cur_cost
            cur = best_swap[1]
            cur_cost = best_swap[0]
            round_accept += 1
            total_accepted += 1
            move_logs.append(
                {
                    "round": rd + 1,
                    "stage": "cross_swap",
                    "swap_indices": [best_swap[2], best_swap[3]],
                    "cost_before": old,
                    "cost_after": cur_cost,
                    "delta": old - cur_cost,
                }
            )

        assigns = to_assigns(cur)
        recompute_perimeter_confidences(assigns, perimeter_slots, ctx)
        cur = to_list(assigns)
        cur_cost = ring_cost_list(cur)
        if round_accept == 0:
            break

    final_assigns = to_assigns(cur)
    cost_after = perimeter_cost_from_assigns(final_assigns, perimeter_slots, ctx)
    return final_assigns, {
        "rounds": max_rounds,
        "accepted_moves": total_accepted,
        "cost_before": initial_cost,
        "cost_after": cost_after,
        "move_logs": move_logs[:120],
    }


def _pick_next_candidates(
    prev_pid: str,
    pool: List[str],
    dist: Dict[Tuple[str, str], float],
    max_cands: int,
) -> List[str]:
    if not pool:
        return []
    ranked = sorted(pool, key=lambda x: dist[(prev_pid, x)])
    return ranked[: max(1, max_cands)]


def _slot_categories_for_perimeter(ctx: AssemblyContext) -> List[str]:
    return [slot_category(s, ctx.rows, ctx.cols) for s in ctx.perimeter_slots]


def solve_perimeter_sequence_beam_hard(
    ctx: AssemblyContext,
    dist: Dict[Tuple[str, str], float],
    beam_width: int = 120,
    max_cands_each_step: int = 10,
    keep_top_sequences: int = 24,
) -> List[dict]:
    slot_cats = _slot_categories_for_perimeter(ctx)
    n = len(slot_cats)
    if n != len(ctx.perimeter_slots):
        raise RuntimeError("slot/perimeter size mismatch")

    corner_ids = sorted([p.piece_id for p in ctx.pieces.values() if p.piece_type_tag == "corner"])
    border_ids = sorted([p.piece_id for p in ctx.pieces.values() if p.piece_type_tag == "border"])
    boundary_ids = sorted([p.piece_id for p in ctx.pieces.values() if p.piece_group_tag == "boundary"])

    if len(corner_ids) < 4:
        raise RuntimeError("Not enough corner pieces for hard-corner constraint.")
    if len(boundary_ids) != n:
        raise RuntimeError("Boundary piece count does not match perimeter slots.")

    all_candidates = []
    for start_corner in corner_ids:
        beam = [{"seq": [start_corner], "used": {start_corner}, "cost": 0.0}]

        for i in range(1, n):
            cat = slot_cats[i]
            new_beam = []
            for st in beam:
                seq = st["seq"]
                used = st["used"]
                prev_pid = seq[-1]

                if cat == "corner":
                    pool = [pid for pid in corner_ids if pid not in used]
                else:
                    pool = [pid for pid in border_ids if pid not in used]
                if not pool:
                    continue

                next_ids = _pick_next_candidates(prev_pid, pool, dist, max_cands_each_step)
                for nid in next_ids:
                    nseq = seq + [nid]
                    nused = set(used)
                    nused.add(nid)
                    ncost = st["cost"] + dist[(prev_pid, nid)]
                    # optimistic bound: prefer sequences with better average edge cost
                    score_key = ncost / max(1, len(nseq) - 1)
                    new_beam.append({"seq": nseq, "used": nused, "cost": ncost, "score_key": score_key})

            if not new_beam:
                beam = []
                break

            new_beam.sort(key=lambda x: (x["score_key"], x["cost"]))
            beam = new_beam[:beam_width]

        for st in beam:
            if len(st["seq"]) != n:
                continue
            first = st["seq"][0]
            last = st["seq"][-1]
            total = st["cost"] + dist[(last, first)]
            all_candidates.append({"order": st["seq"], "cycle_cost": total, "start_corner": start_corner})

    all_candidates.sort(key=lambda x: x["cycle_cost"])
    return all_candidates[:keep_top_sequences]


def _precompute_slot_transition_base_costs(
    ctx: AssemblyContext,
    boundary_ids: List[str],
    compat_conf_threshold: float = 0.92,
) -> Dict[Tuple[int, str, str], float]:
    # key: (transition_index i, piece_a, piece_b), where i means slot_i -> slot_(i+1)
    slots = ctx.perimeter_slots
    n = len(slots)
    out: Dict[Tuple[int, str, str], float] = {}
    for i in range(n):
        sa = slots[i]
        sb = slots[(i + 1) % n]
        d = direction_between(sa, sb)
        if d is None:
            continue
        for pid_a in boundary_ids:
            pa = ctx.pieces[pid_a]
            rots_a = valid_rotations_for_slot(
                pa,
                sa,
                ctx.rows,
                ctx.cols,
                strict_piece_type=True,
                allow_fallback_any=False,
            )
            if not rots_a:
                rots_a = valid_rotations_for_slot(
                    pa,
                    sa,
                    ctx.rows,
                    ctx.cols,
                    strict_piece_type=False,
                    allow_fallback_any=True,
                )
            for pid_b in boundary_ids:
                if pid_a == pid_b:
                    out[(i, pid_a, pid_b)] = float("inf")
                    continue
                pb = ctx.pieces[pid_b]
                rots_b = valid_rotations_for_slot(
                    pb,
                    sb,
                    ctx.rows,
                    ctx.cols,
                    strict_piece_type=True,
                    allow_fallback_any=False,
                )
                if not rots_b:
                    rots_b = valid_rotations_for_slot(
                        pb,
                        sb,
                        ctx.rows,
                        ctx.cols,
                        strict_piece_type=False,
                        allow_fallback_any=True,
                    )

                best = float("inf")
                for ra in rots_a:
                    pla = Placement(piece_id=pid_a, rotation=ra, confidence=1.0)
                    for rb in rots_b:
                        plb = Placement(piece_id=pid_b, rotation=rb, confidence=1.0)
                        if not seam_hard_compatible(
                            ctx,
                            sa,
                            pla,
                            sb,
                            plb,
                            allow_unknown=True,
                            conf_threshold=compat_conf_threshold,
                        ):
                            continue
                        cst = slot_pair_cost(ctx, sa, pla, sb, plb)
                        if cst < best:
                            best = cst
                out[(i, pid_a, pid_b)] = best
    return out


def solve_perimeter_sequence_beam_hard_slotaware(
    ctx: AssemblyContext,
    cur_matrix: Dict[Tuple[str, str], float],
    slot_base_cost: Dict[Tuple[int, str, str], float],
    beam_width: int = 180,
    max_cands_each_step: int = 18,
    keep_top_sequences: int = 64,
    matrix_weight: float = 0.30,
) -> List[dict]:
    slot_cats = _slot_categories_for_perimeter(ctx)
    n = len(slot_cats)
    if n != len(ctx.perimeter_slots):
        raise RuntimeError("slot/perimeter size mismatch")

    corner_ids = sorted([p.piece_id for p in ctx.pieces.values() if p.piece_type_tag == "corner"])
    border_ids = sorted([p.piece_id for p in ctx.pieces.values() if p.piece_type_tag == "border"])
    boundary_ids = sorted([p.piece_id for p in ctx.pieces.values() if p.piece_group_tag == "boundary"])
    if len(corner_ids) < 4:
        raise RuntimeError("Not enough corner pieces for hard-corner constraint.")
    if len(boundary_ids) != n:
        raise RuntimeError("Boundary piece count does not match perimeter slots.")

    def tr_cost(i: int, a: str, b: str) -> float:
        base = slot_base_cost.get((i, a, b), float("inf"))
        if not np.isfinite(base):
            return float("inf")
        m = float(cur_matrix.get((a, b), float("inf")))
        if not np.isfinite(m):
            return float("inf")
        return base + matrix_weight * m

    all_candidates = []
    for start_corner in corner_ids:
        beam = [{"seq": [start_corner], "used": {start_corner}, "cost": 0.0}]

        for i in range(1, n):
            cat = slot_cats[i]
            t_idx = i - 1
            new_beam = []
            for st in beam:
                seq = st["seq"]
                used = st["used"]
                prev_pid = seq[-1]
                if cat == "corner":
                    pool = [pid for pid in corner_ids if pid not in used]
                else:
                    pool = [pid for pid in border_ids if pid not in used]
                if not pool:
                    continue

                ranked = sorted(pool, key=lambda x: tr_cost(t_idx, prev_pid, x))
                for nid in ranked[: max(1, max_cands_each_step)]:
                    tc = tr_cost(t_idx, prev_pid, nid)
                    if not np.isfinite(tc):
                        continue
                    nseq = seq + [nid]
                    nused = set(used)
                    nused.add(nid)
                    ncost = st["cost"] + tc
                    score_key = ncost / max(1, len(nseq) - 1)
                    new_beam.append({"seq": nseq, "used": nused, "cost": ncost, "score_key": score_key})

            if not new_beam:
                beam = []
                break
            new_beam.sort(key=lambda x: (x["score_key"], x["cost"]))
            beam = new_beam[:beam_width]

        for st in beam:
            if len(st["seq"]) != n:
                continue
            first = st["seq"][0]
            last = st["seq"][-1]
            close = tr_cost(n - 1, last, first)
            if not np.isfinite(close):
                continue
            total = st["cost"] + close
            all_candidates.append(
                {
                    "order": st["seq"],
                    "cycle_cost": total,
                    "start_corner": start_corner,
                    "source": "slotaware_beam",
                }
            )

    all_candidates.sort(key=lambda x: x["cycle_cost"])
    return all_candidates[: int(keep_top_sequences)]


def assemble_frame_paper(ctx: AssemblyContext) -> Tuple[Dict[Tuple[int, int], Placement], dict]:
    boundary_ids = [p.piece_id for p in ctx.pieces.values() if p.piece_group_tag == "boundary"]
    corner_ids = [p.piece_id for p in ctx.pieces.values() if p.piece_type_tag == "corner"]
    budget = paper_frame_search_budget(len(ctx.perimeter_slots))

    _debug_timing_log(
        f"assemble_frame_paper start boundary={len(boundary_ids)} corners={len(corner_ids)} perimeter_slots={len(ctx.perimeter_slots)}"
    )
    t_matrix = time.perf_counter()
    base_matrix, cur_matrix = build_initial_boundary_matrix(ctx, boundary_ids, use_paper_distance=True)
    slot_base_cost = _precompute_slot_transition_base_costs(
        ctx,
        boundary_ids,
        compat_conf_threshold=float(budget["slot_transition_conf"]),
    )
    _debug_timing_log(
        f"assemble_frame_paper precompute done secs={time.perf_counter() - t_matrix:.2f}"
    )
    max_iters = int(budget["max_iters"])
    iter_logs = []

    best_layout = None
    best_obj = (float("inf"), float("inf"))  # (num_incorrect, perimeter_cost)
    best_cycle = []
    best_iter = 0
    best_mode = None

    for it in range(1, max_iters + 1):
        _debug_timing_log(f"assemble_frame_paper iter={it} matrix_for_tsp start")
        t_iter = time.perf_counter()
        dist_tsp = matrix_for_tsp(cur_matrix, base_matrix, boundary_ids, inf_value=1e6)
        _debug_timing_log(f"assemble_frame_paper iter={it} tsp_candidates start")
        cycle_cands = solve_tsp_k_cycles_from_matrix(
            boundary_ids,
            corner_ids,
            dist_tsp,
            keep_k=int(budget["tsp_keep_k"]),
            random_restarts=int(budget["tsp_random_restarts"]),
            deterministic_two_opt_max_iter=int(budget["tsp_det_two_opt_max_iter"]),
            random_two_opt_max_iter=int(budget["tsp_rand_two_opt_max_iter"]),
            random_topn=int(budget["tsp_rand_topn"]),
        )
        _debug_timing_log(
            f"assemble_frame_paper iter={it} tsp_candidates done secs={time.perf_counter() - t_iter:.2f} num={len(cycle_cands)}"
        )

        chosen = None  # (layout, cost, align_meta, cycle_meta, mode)
        # Slot-aware directional sequence (primary): preserves perimeter direction at every transition.
        t_slotaware = time.perf_counter()
        _debug_timing_log(f"assemble_frame_paper iter={it} slotaware start")
        slotaware_orders = solve_perimeter_sequence_beam_hard_slotaware(
            ctx,
            cur_matrix,
            slot_base_cost,
            beam_width=int(budget["slotaware_beam_width"]),
            max_cands_each_step=int(budget["slotaware_max_cands_each_step"]),
            keep_top_sequences=int(budget["slotaware_keep_top_sequences"]),
            matrix_weight=float(budget["slotaware_matrix_weight"]),
        )
        _debug_timing_log(
            f"assemble_frame_paper iter={it} slotaware done secs={time.perf_counter() - t_slotaware:.2f} num={len(slotaware_orders)}"
        )
        for bo in slotaware_orders[: min(int(budget["slotaware_try_limit"]), len(slotaware_orders))]:
            if not is_perimeter_alignment_corner_hard_valid(bo["order"], ctx.perimeter_slots, ctx):
                continue
            align_stub = {"mismatch_score": 0.0, "shift": -1, "reverse": False, "source": "slotaware_beam"}
            cyc_stub = {"cycle": bo["order"], "cycle_len": bo["cycle_cost"], "source": "slotaware_beam"}
            try:
                lay, cst = assign_perimeter_rotations_greedy(
                    bo["order"],
                    ctx.perimeter_slots,
                    ctx,
                    enforce_hard_seam=False,
                    compat_conf_threshold=0.0,
                    strict_slot_rotations=True,
                )
            except Exception:
                continue
            key = (cst, bo["cycle_cost"])
            if chosen is None or key < chosen[5]:
                chosen = (lay, cst, align_stub, cyc_stub, "slotaware_beam_matrix", key)

        cycle_try = cycle_cands[: min(int(budget["cycle_try_limit"]), len(cycle_cands))]
        _debug_timing_log(f"assemble_frame_paper iter={it} cycle_try start num={len(cycle_try)}")
        for cyc in cycle_try:
            aligns = enumerate_cycle_alignments(cyc["cycle"], ctx)
            for a in aligns[: min(int(budget["align_try_limit"]), len(aligns))]:
                if not is_perimeter_alignment_corner_hard_valid(a["order"], ctx.perimeter_slots, ctx):
                    continue
                try:
                    lay, cst = assign_perimeter_rotations_greedy(
                        a["order"],
                        ctx.perimeter_slots,
                        ctx,
                        enforce_hard_seam=False,
                        compat_conf_threshold=0.0,
                        strict_slot_rotations=True,
                    )
                except Exception:
                    continue

                key = (cst, a["mismatch_score"], cyc["cycle_len"])
                if chosen is None or key < chosen[5]:
                    chosen = (lay, cst, a, cyc, "kbest_tsp_matrix", key)
        _debug_timing_log(f"assemble_frame_paper iter={it} cycle_try done")

        # Data-noise fallback: relax slot-rotation feasibility only.
        if chosen is None:
            _debug_timing_log(f"assemble_frame_paper iter={it} relaxed_slot_fallback start")
            for cyc in cycle_try:
                aligns = enumerate_cycle_alignments(cyc["cycle"], ctx)
                for a in aligns[: min(int(budget["align_try_limit"]), len(aligns))]:
                    if not is_perimeter_alignment_corner_hard_valid(a["order"], ctx.perimeter_slots, ctx):
                        continue
                    try:
                        lay, cst = assign_perimeter_rotations_greedy(
                            a["order"],
                            ctx.perimeter_slots,
                            ctx,
                            enforce_hard_seam=False,
                            compat_conf_threshold=0.0,
                            strict_slot_rotations=False,
                        )
                    except Exception:
                        continue
                    key = (cst, a["mismatch_score"], cyc["cycle_len"])
                    if chosen is None or key < chosen[5]:
                        chosen = (lay, cst, a, cyc, "kbest_tsp_matrix_relaxed_slot", key)
            _debug_timing_log(f"assemble_frame_paper iter={it} relaxed_slot_fallback done")

        # Keep corner hard-constraint, but use a category-constrained beam sequence as robust fallback.
        if chosen is None:
            _debug_timing_log(f"assemble_frame_paper iter={it} beam_fallback start")
            beam_orders = solve_perimeter_sequence_beam_hard(
                ctx,
                dist_tsp,
                beam_width=int(budget["beam_fallback_width"]),
                max_cands_each_step=int(budget["beam_fallback_max_cands_each_step"]),
                keep_top_sequences=int(budget["beam_fallback_keep_top_sequences"]),
            )
            for bo in beam_orders:
                if not is_perimeter_alignment_corner_hard_valid(bo["order"], ctx.perimeter_slots, ctx):
                    continue
                align_stub = {"mismatch_score": 0.0, "shift": -1, "reverse": False, "source": "beam_corner_hard"}
                cyc_stub = {"cycle": bo["order"], "cycle_len": bo["cycle_cost"], "source": "beam_corner_hard"}
                try:
                    lay, cst = assign_perimeter_rotations_greedy(
                        bo["order"],
                        ctx.perimeter_slots,
                        ctx,
                        enforce_hard_seam=False,
                        compat_conf_threshold=0.0,
                        strict_slot_rotations=False,
                    )
                except Exception:
                    continue
                key = (cst, bo["cycle_cost"])
                if chosen is None or key < chosen[5]:
                    chosen = (lay, cst, align_stub, cyc_stub, "beam_corner_hard_fallback", key)
            _debug_timing_log(f"assemble_frame_paper iter={it} beam_fallback done num={len(beam_orders)}")

        if chosen is None:
            iter_logs.append(
                {
                    "iter": it,
                    "status": "no_feasible_alignment",
                    "tsp_cycle_length": None,
                    "num_cycle_candidates": len(cycle_cands),
                    "updates": {"changed_to_zero": 0, "changed_to_inf": 0},
                }
            )
            _debug_timing_log(f"assemble_frame_paper iter={it} no_feasible_alignment")
            break

        layout_i, cost_i, align_i, cyc_i, chosen_mode, _ = chosen
        recompute_perimeter_confidences(layout_i, ctx.perimeter_slots, ctx)
        classified = classify_perimeter_matches_paper(
            ctx,
            layout_i,
            ctx.perimeter_slots,
            cur_matrix=cur_matrix,
            strong_type_conf=0.96,
        )
        updates = apply_feedback_to_matrix(
            cur_matrix,
            boundary_ids,
            classified,
            inf_value=float("inf"),
            enforce_row_col_exclusion=True,
        )

        num_incorrect = int(classified["num_incorrect"])
        num_type_bad = int(sum(1 for s in classified["seams"] if s.get("strong_type_bad", False)))

        obj = (num_incorrect, cost_i)
        if obj < best_obj:
            best_obj = obj
            best_layout = layout_i
            best_cycle = cyc_i["cycle"][:]
            best_iter = it
            best_mode = chosen_mode

        iter_logs.append(
            {
                "iter": it,
                "status": "ok",
                "tsp_cycle_length": float(cyc_i["cycle_len"]),
                "num_cycle_candidates": len(cycle_cands),
                "alignment_mismatch": align_i["mismatch_score"],
                "alignment_shift": align_i["shift"],
                "alignment_reverse": align_i["reverse"],
                "seam_mode_used": chosen_mode,
                "perimeter_cost": cost_i,
                "num_incorrect": num_incorrect,
                "num_strong_type_bad": num_type_bad,
                "feedback_counts": {
                    "correct": classified["num_correct"],
                    "incorrect": classified["num_incorrect"],
                    "undecidable": classified["num_undecidable"],
                },
                "thresholds": {
                    "correct_threshold": classified["correct_threshold"],
                    "lock_threshold": classified.get("lock_threshold"),
                    "incorrect_threshold": classified["incorrect_threshold"],
                },
                "updates": updates,
            }
        )

        # Paper-style loop: matrix update -> re-solve; stop when stable.
        if num_incorrect == 0 and updates["changed_to_zero"] == 0 and updates["changed_to_inf"] == 0:
            _debug_timing_log(f"assemble_frame_paper iter={it} stable_zero break total_secs={time.perf_counter() - t_iter:.2f}")
            break
        if updates["changed_to_zero"] == 0 and updates["changed_to_inf"] == 0:
            _debug_timing_log(f"assemble_frame_paper iter={it} stable_no_update break total_secs={time.perf_counter() - t_iter:.2f}")
            break
        _debug_timing_log(
            f"assemble_frame_paper iter={it} done total_secs={time.perf_counter() - t_iter:.2f} chosen_mode={chosen_mode} incorrect={num_incorrect}"
        )

    if best_layout is None:
        raise RuntimeError("paper iterative matrix update failed to produce a frame layout.")

    recompute_perimeter_confidences(best_layout, ctx.perimeter_slots, ctx)
    final_cost = perimeter_cost_from_assigns(best_layout, ctx.perimeter_slots, ctx)
    final_class = classify_perimeter_matches_paper(
        ctx,
        best_layout,
        ctx.perimeter_slots,
        cur_matrix=cur_matrix,
        strong_type_conf=0.96,
    )
    final_incorrect = int(final_class["num_incorrect"])
    final_type_bad = int(sum(1 for s in final_class["seams"] if s.get("strong_type_bad", False)))

    debug = {
        "method": "paper_iterative_matrix_update_rowcol_exclusion",
        "boundary_piece_count": len(boundary_ids),
        "corner_piece_count": len(corner_ids),
        "best_iter": best_iter,
        "best_mode": best_mode,
        "best_obj": {
            "num_incorrect": int(best_obj[0]),
            "perimeter_cost": float(best_obj[1]),
        },
        "perimeter_cost_before_refine": final_cost,
        "perimeter_assignment_cost": final_cost,
        "perimeter_num_incorrect_final": int(final_incorrect),
        "perimeter_num_strong_type_bad_final": int(final_type_bad),
        "refine_keep_policy": "paper_no_post_refine",
        "best_cycle_head12": best_cycle[:12] if best_cycle else [],
        "search_budget": budget,
        "iteration_logs": iter_logs,
        "low_confidence_local_refine": {"enabled": False},
    }
    _debug_timing_log(
        f"assemble_frame_paper done best_iter={best_iter} best_mode={best_mode} final_incorrect={final_incorrect}"
    )
    return best_layout, debug


def assemble_frame_proposed(ctx: AssemblyContext) -> Tuple[Dict[Tuple[int, int], Placement], dict]:
    slots = ctx.perimeter_slots
    corner_ids = [p.piece_id for p in ctx.pieces.values() if p.piece_type_tag == "corner"]
    border_ids = [p.piece_id for p in ctx.pieces.values() if p.piece_type_tag == "border"]
    boundary_ids = [p.piece_id for p in ctx.pieces.values() if p.piece_group_tag == "boundary"]

    starts = corner_ids[:] if corner_ids else boundary_ids[:]
    start_slot = slots[0]
    trials = []
    best = None

    for sp in starts:
        p = ctx.pieces[sp]
        for srot in valid_rotations_for_slot(p, start_slot, ctx.rows, ctx.cols, strict_piece_type=True):
            assigns = {start_slot: Placement(sp, srot, 0.7)}
            used = {sp}
            ok = True
            accum = 0.0

            for i in range(1, len(slots)):
                slot = slots[i]
                cat = slot_category(slot, ctx.rows, ctx.cols)
                candidates = []
                if cat == "corner":
                    candidates = [x for x in corner_ids if x not in used]
                elif cat == "border":
                    candidates = [x for x in border_ids if x not in used]
                if not candidates:
                    candidates = [x for x in boundary_ids if x not in used]

                prev_slot = slots[i - 1]
                prev_place = assigns[prev_slot]
                prev_piece = ctx.pieces[prev_place.piece_id]
                d_prev = direction_between(prev_slot, slot)
                best_local = None
                for pid in candidates:
                    pc = ctx.pieces[pid]
                    rots = valid_rotations_for_slot(pc, slot, ctx.rows, ctx.cols, strict_piece_type=True)
                    for rt in rots:
                        c = edge_pair_cost(
                            ctx,
                            prev_piece,
                            prev_place.rotation,
                            d_prev,
                            pc,
                            rt,
                            opposite_dir(d_prev),
                        )
                        c += orientation_penalty(pc, rt, slot, ctx.rows, ctx.cols)
                        if best_local is None or c < best_local[0]:
                            best_local = (c, pid, rt)
                if best_local is None:
                    ok = False
                    break
                cst, pid, rt = best_local
                accum += cst
                assigns[slot] = Placement(pid, rt, 1.0 / (1.0 + cst))
                used.add(pid)

            if ok:
                close = slot_pair_cost(ctx, slots[-1], assigns[slots[-1]], slots[0], assigns[slots[0]])
                total = accum + close
                rec = {"start_piece": sp, "start_rot": srot, "cost": total}
                trials.append(rec)
                if best is None or total < best[0]:
                    best = (total, assigns, rec)

    if best is None:
        raise RuntimeError("proposed frame assembly failed")
    trials.sort(key=lambda x: x["cost"])
    dbg = {
        "method": "proposed_greedy_frame",
        "trials": trials[:10],
        "selected": best[2],
    }
    return best[1], dbg


def get_placement(layout: List[List[Optional[Placement]]], slot: Tuple[int, int]) -> Optional[Placement]:
    r, c = slot
    return layout[r][c]


def set_placement(layout: List[List[Optional[Placement]]], slot: Tuple[int, int], p: Placement) -> None:
    r, c = slot
    layout[r][c] = p


def clone_layout(layout: List[List[Optional[Placement]]]) -> List[List[Optional[Placement]]]:
    return copy.deepcopy(layout)


def gather_neighbor_suggestions(
    slot: Tuple[int, int],
    layout: List[List[Optional[Placement]]],
    remaining: Set[str],
    ctx: AssemblyContext,
    max_topk_per_neighbor: Optional[int] = None,
) -> Dict[Tuple[str, int], float]:
    if max_topk_per_neighbor is None:
        max_topk_per_neighbor = int(candidate_generation_budget(ctx)["neighbor_topk_per_edge"])
    sugg: Dict[Tuple[str, int], List[float]] = defaultdict(list)
    for nr, nc, ndir in neighbors4(slot, ctx.rows, ctx.cols):
        nplace = layout[nr][nc]
        if nplace is None:
            continue
        npiece = ctx.pieces[nplace.piece_id]
        s_neighbor = piece_side_for_direction(npiece, nplace.rotation, opposite_dir(ndir))
        src = edge_id(npiece.piece_id, s_neighbor)
        cands = ctx.candidate_by_edge.get(src, [])
        for cc in cands[:max_topk_per_neighbor]:
            pid = cc["neighbor_piece_id"]
            if pid not in remaining:
                continue
            side_id = int(cc["neighbor_side_id"])
            cand_piece = ctx.pieces[pid]
            base_dir = cand_piece.base_dir_of_side[side_id]
            req_rot = (ndir - base_dir) % 4
            sugg[(pid, req_rot)].append(float(cc["score_total"]))

    out: Dict[Tuple[str, int], float] = {}
    for k, v in sugg.items():
        out[k] = float(sum(v) / max(1, len(v)))
    return out


def local_cost_for_slot(
    slot: Tuple[int, int],
    pid: str,
    rot: int,
    layout: List[List[Optional[Placement]]],
    ctx: AssemblyContext,
) -> float:
    p = ctx.pieces[pid]
    total = orientation_penalty(p, rot, slot, ctx.rows, ctx.cols)
    cnt = 0
    for nr, nc, ndir in neighbors4(slot, ctx.rows, ctx.cols):
        nplace = layout[nr][nc]
        if nplace is None:
            continue
        np = ctx.pieces[nplace.piece_id]
        total += edge_pair_cost(ctx, p, rot, ndir, np, nplace.rotation, opposite_dir(ndir))
        cnt += 1
    if cnt > 0:
        return total / cnt
    return total + 0.2


def generate_candidate_piece_rot(
    slot: Tuple[int, int],
    layout: List[List[Optional[Placement]]],
    remaining: Set[str],
    ctx: AssemblyContext,
    max_options: int = 14,
    prefer_type: bool = True,
) -> List[Tuple[str, int, float]]:
    cat = slot_category(slot, ctx.rows, ctx.cols)
    sugg = gather_neighbor_suggestions(slot, layout, remaining, ctx, max_topk_per_neighbor=None)

    candidates: List[Tuple[str, int, float]] = []
    for (pid, rot), sc in sorted(sugg.items(), key=lambda x: x[1]):
        pc = ctx.pieces[pid]
        if prefer_type and cat == "interior" and pc.piece_type_tag != "interior":
            sc += 0.25
        if prefer_type and cat == "corner" and pc.piece_type_tag != "corner":
            sc += 0.5
        if prefer_type and cat == "border" and pc.piece_type_tag == "interior":
            sc += 0.3
        valid = valid_rotations_for_slot(pc, slot, ctx.rows, ctx.cols, strict_piece_type=True)
        if rot in valid:
            candidates.append((pid, rot, sc))

    used = set((pid, rot) for pid, rot, _ in candidates)
    if len(candidates) < max_options:
        fallback_ids = sorted(
            remaining,
            key=lambda x: (
                0 if ctx.pieces[x].piece_type_tag == cat else 1,
                ctx.pieces[x].piece_order,
            ),
        )
        for pid in fallback_ids:
            pc = ctx.pieces[pid]
            valid = valid_rotations_for_slot(pc, slot, ctx.rows, ctx.cols, strict_piece_type=True)
            for rot in valid:
                if (pid, rot) in used:
                    continue
                candidates.append((pid, rot, 0.4))
                used.add((pid, rot))
                if len(candidates) >= max_options:
                    break
            if len(candidates) >= max_options:
                break

    if not candidates:
        for pid in list(remaining)[: max_options // 2]:
            for rot in range(4):
                candidates.append((pid, rot, 0.6))
    return candidates[:max_options]


def fill_interior_hierarchical_blocks(
    layout: List[List[Optional[Placement]]],
    ctx: AssemblyContext,
    logs: List[dict],
    beam_width: int = 8,
    max_options: int = 5,
) -> None:
    used = {p.piece_id for row in layout for p in row if p is not None}
    remaining = set(ctx.pieces.keys()) - used

    anchors = [
        (r, c)
        for r in range(1, max(1, ctx.rows - 2), 2)
        for c in range(1, max(1, ctx.cols - 2), 2)
        if r + 1 < ctx.rows - 1 and c + 1 < ctx.cols - 1
    ]

    for anchor in anchors:
        block_slots = [
            anchor,
            (anchor[0], anchor[1] + 1),
            (anchor[0] + 1, anchor[1]),
            (anchor[0] + 1, anchor[1] + 1),
        ]
        if any(get_placement(layout, s) is not None for s in block_slots):
            continue
        if len(remaining) < len(block_slots):
            break

        beam = [
            {
                "layout": clone_layout(layout),
                "remaining": set(remaining),
                "score": 0.0,
                "trace": [],
            }
        ]

        for slot in block_slots:
            new_beam = []
            for st in beam:
                cands = generate_candidate_piece_rot(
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
                    nlayout = clone_layout(st["layout"])
                    lc = local_cost_for_slot(slot, pid, rot, nlayout, ctx) + 0.10 * prior
                    conf = max(0.05, min(0.99, 1.0 / (1.0 + lc)))
                    set_placement(nlayout, slot, Placement(pid, rot, conf))
                    nrem = set(st["remaining"])
                    nrem.remove(pid)
                    ntrace = st["trace"] + [
                        {
                            "slot": {"row": slot[0], "col": slot[1]},
                            "piece_id": pid,
                            "rotation": rot,
                            "local_cost": float(lc),
                        }
                    ]
                    new_beam.append(
                        {
                            "layout": nlayout,
                            "remaining": nrem,
                            "score": st["score"] + float(lc),
                            "trace": ntrace,
                        }
                    )
            if not new_beam:
                beam = []
                break
            new_beam.sort(key=lambda x: x["score"])
            beam = new_beam[: int(beam_width)]

        if not beam:
            continue

        best = min(beam, key=lambda x: x["score"])
        placed_ids = []
        for slot in block_slots:
            pl = get_placement(best["layout"], slot)
            if pl is None:
                continue
            set_placement(layout, slot, pl)
            placed_ids.append(pl.piece_id)
        remaining = set(best["remaining"])
        logs.append(
            {
                "stage": "interior_hierarchical_block",
                "anchor": {"row": anchor[0], "col": anchor[1]},
                "num_slots": len(block_slots),
                "piece_ids": placed_ids,
                "score": float(best["score"]),
            }
        )
        logs.extend([{"stage": "interior_hierarchical_block_trace", **t} for t in best["trace"][:16]])


def fill_interior_greedy(
    layout: List[List[Optional[Placement]]],
    ctx: AssemblyContext,
    logs: List[dict],
) -> None:
    used = {p.piece_id for row in layout for p in row if p is not None}
    remaining = set(ctx.pieces.keys()) - used

    for slot in ctx.interior_slots:
        cands = generate_candidate_piece_rot(slot, layout, remaining, ctx, max_options=18, prefer_type=True)
        best = None
        for pid, rot, prior in cands:
            lc = local_cost_for_slot(slot, pid, rot, layout, ctx) + 0.15 * prior
            if best is None or lc < best[0]:
                best = (lc, pid, rot, prior)
        if best is None:
            continue
        lc, pid, rot, prior = best
        conf = max(0.05, min(0.99, 1.0 / (1.0 + lc)))
        set_placement(layout, slot, Placement(pid, rot, conf))
        remaining.remove(pid)
        logs.append(
            {
                "stage": "interior_greedy",
                "slot": {"row": slot[0], "col": slot[1]},
                "piece_id": pid,
                "rotation": rot,
                "local_cost": lc,
                "candidate_prior": prior,
            }
        )


def fill_interior_beam(
    layout: List[List[Optional[Placement]]],
    ctx: AssemblyContext,
    logs: List[dict],
    beam_width: int = 8,
    max_options: int = 10,
) -> None:
    used0 = {p.piece_id for row in layout for p in row if p is not None}
    rem0 = set(ctx.pieces.keys()) - used0

    beam = [
        {
            "layout": clone_layout(layout),
            "remaining": rem0,
            "score": 0.0,
            "trace": [],
        }
    ]

    for slot in ctx.interior_slots:
        new_beam = []
        for st in beam:
            cands = generate_candidate_piece_rot(
                slot,
                st["layout"],
                st["remaining"],
                ctx,
                max_options=max_options,
                prefer_type=True,
            )
            cands = cands[:max_options]
            for pid, rot, prior in cands:
                lc = local_cost_for_slot(slot, pid, rot, st["layout"], ctx) + 0.12 * prior
                nlayout = clone_layout(st["layout"])
                conf = max(0.05, min(0.99, 1.0 / (1.0 + lc)))
                set_placement(nlayout, slot, Placement(pid, rot, conf))
                nrem = set(st["remaining"])
                if pid in nrem:
                    nrem.remove(pid)
                ntrace = st["trace"] + [
                    {
                        "slot": {"row": slot[0], "col": slot[1]},
                        "piece_id": pid,
                        "rotation": rot,
                        "local_cost": lc,
                    }
                ]
                new_beam.append(
                    {
                        "layout": nlayout,
                        "remaining": nrem,
                        "score": st["score"] + lc,
                        "trace": ntrace,
                    }
                )
        if not new_beam:
            break
        new_beam.sort(key=lambda x: x["score"])
        beam = new_beam[:beam_width]

    best = min(beam, key=lambda x: x["score"])
    for r in range(ctx.rows):
        for c in range(ctx.cols):
            layout[r][c] = best["layout"][r][c]
    logs.append({"stage": "interior_beam", "beam_width": beam_width, "score": best["score"]})
    logs.extend([{"stage": "interior_beam_trace", **t} for t in best["trace"][:40]])


def fill_interior_paper_kbest(
    layout: List[List[Optional[Placement]]],
    ctx: AssemblyContext,
    logs: List[dict],
    kbest_initial: int = 120,
    kbest_mid: int = 50,
    kbest_late: int = 24,
    max_options: int = 8,
) -> None:
    used0 = {p.piece_id for row in layout for p in row if p is not None}
    rem0 = set(ctx.pieces.keys()) - used0
    if not ctx.interior_slots:
        return

    corner_interior = [
        (1, 1),
        (1, max(1, ctx.cols - 2)),
        (max(1, ctx.rows - 2), 1),
        (max(1, ctx.rows - 2), max(1, ctx.cols - 2)),
    ]

    def slot_priority(s: Tuple[int, int]) -> Tuple[int, int, int]:
        r, c = s
        d = min(abs(r - rr) + abs(c - cc) for rr, cc in corner_interior)
        return (d, r, c)

    slot_order = sorted(ctx.interior_slots, key=slot_priority)
    total_slots = len(slot_order)

    beam = [{"layout": clone_layout(layout), "remaining": rem0, "score": 0.0, "trace": []}]

    for i, slot in enumerate(slot_order):
        progress = (i + 1) / max(1, total_slots)
        if progress <= 0.30:
            beam_width = int(kbest_initial)
        elif progress <= 0.70:
            beam_width = int(kbest_mid)
        else:
            beam_width = int(kbest_late)

        new_beam = []
        for st in beam:
            cands = generate_candidate_piece_rot(
                slot,
                st["layout"],
                st["remaining"],
                ctx,
                max_options=max_options,
                prefer_type=True,
            )
            cands = cands[:max_options]
            for pid, rot, prior in cands:
                lc = local_cost_for_slot(slot, pid, rot, st["layout"], ctx) + 0.10 * prior
                nlayout = clone_layout(st["layout"])
                conf = max(0.05, min(0.99, 1.0 / (1.0 + lc)))
                set_placement(nlayout, slot, Placement(pid, rot, conf))
                nrem = set(st["remaining"])
                if pid in nrem:
                    nrem.remove(pid)
                ntrace = st["trace"] + [
                    {
                        "slot": {"row": slot[0], "col": slot[1]},
                        "piece_id": pid,
                        "rotation": rot,
                        "local_cost": lc,
                    }
                ]
                new_beam.append(
                    {
                        "layout": nlayout,
                        "remaining": nrem,
                        "score": st["score"] + lc,
                        "trace": ntrace,
                    }
                )

        if not new_beam:
            break
        new_beam.sort(key=lambda x: x["score"])
        beam = new_beam[:beam_width]

    best = min(beam, key=lambda x: x["score"])
    for r in range(ctx.rows):
        for c in range(ctx.cols):
            layout[r][c] = best["layout"][r][c]

    logs.append(
        {
            "stage": "interior_paper_kbest",
            "kbest_initial": int(kbest_initial),
            "kbest_mid": int(kbest_mid),
            "kbest_late": int(kbest_late),
            "max_options": int(max_options),
            "score": best["score"],
            "num_slots": total_slots,
        }
    )
    logs.extend([{"stage": "interior_paper_kbest_trace", **t} for t in best["trace"][:60]])


def recompute_all_confidences(layout: List[List[Optional[Placement]]], ctx: AssemblyContext) -> None:
    for r in range(ctx.rows):
        for c in range(ctx.cols):
            pl = layout[r][c]
            if pl is None:
                continue
            lc = local_cost_for_slot((r, c), pl.piece_id, pl.rotation, layout, ctx)
            conf = max(0.05, min(0.99, 1.0 / (1.0 + lc)))
            layout[r][c] = Placement(pl.piece_id, pl.rotation, conf)


def _select_high_cost_interior_slots(
    layout: List[List[Optional[Placement]]],
    ctx: AssemblyContext,
    ratio: float = 0.16,
    min_slots: int = 8,
    max_slots: int = 42,
) -> List[Tuple[int, int]]:
    rows = []
    for slot in ctx.interior_slots:
        pl = get_placement(layout, slot)
        if pl is None:
            continue
        lc = local_cost_for_slot(slot, pl.piece_id, pl.rotation, layout, ctx)
        rows.append((lc, slot, pl.confidence))
    if not rows:
        return []
    rows.sort(key=lambda x: (-x[0], x[2]))
    k = int(round(len(rows) * float(ratio)))
    k = max(int(min_slots), k)
    k = min(int(max_slots), k, len(rows))
    return [x[1] for x in rows[:k]]


def repair_high_cost_interior_slots(
    layout: List[List[Optional[Placement]]],
    ctx: AssemblyContext,
    logs: List[dict],
    rounds: int = 2,
    ratio: float = 0.16,
    max_slots: int = 42,
) -> None:
    for rd in range(rounds):
        targets = _select_high_cost_interior_slots(layout, ctx, ratio=ratio, min_slots=8, max_slots=max_slots)
        if not targets:
            logs.append({"stage": "interior_repair", "round": rd + 1, "status": "no_targets"})
            continue

        removed = []
        for s in targets:
            pl = get_placement(layout, s)
            if pl is not None:
                removed.append(pl.piece_id)
                set_placement(layout, s, None)

        used_now = {p.piece_id for row in layout for p in row if p is not None}
        remaining = set(ctx.pieces.keys()) - used_now

        placed_cnt = 0
        unresolved = set(targets)
        max_iters = max(2, len(targets) * 2)
        for _ in range(max_iters):
            if not unresolved:
                break
            ordered = sorted(
                unresolved,
                key=lambda s: -sum(
                    1 for nr, nc, _ in neighbors4(s, ctx.rows, ctx.cols) if layout[nr][nc] is not None
                ),
            )
            progress = False
            for slot in ordered:
                cands = generate_candidate_piece_rot(
                    slot,
                    layout,
                    remaining,
                    ctx,
                    max_options=22,
                    prefer_type=True,
                )
                best = None
                for pid, rot, prior in cands:
                    lc = local_cost_for_slot(slot, pid, rot, layout, ctx) + 0.10 * prior
                    if best is None or lc < best[0]:
                        best = (lc, pid, rot, prior)
                if best is None and remaining:
                    for pid in list(remaining)[:20]:
                        for rot in valid_rotations_for_slot(
                            ctx.pieces[pid], slot, ctx.rows, ctx.cols, strict_piece_type=False
                        ):
                            lc = local_cost_for_slot(slot, pid, rot, layout, ctx) + 0.18
                            if best is None or lc < best[0]:
                                best = (lc, pid, rot, 0.18)
                if best is None:
                    continue

                lc, pid, rot, prior = best
                conf = max(0.05, min(0.99, 1.0 / (1.0 + lc)))
                set_placement(layout, slot, Placement(pid, rot, conf))
                if pid in remaining:
                    remaining.remove(pid)
                unresolved.remove(slot)
                placed_cnt += 1
                progress = True
                logs.append(
                    {
                        "stage": "interior_repair_place",
                        "round": rd + 1,
                        "slot": {"row": slot[0], "col": slot[1]},
                        "piece_id": pid,
                        "rotation": rot,
                        "local_cost": lc,
                        "candidate_prior": prior,
                    }
                )
            if not progress:
                break

        logs.append(
            {
                "stage": "interior_repair_round_done",
                "round": rd + 1,
                "target_slots": len(targets),
                "replaced_slots": placed_cnt,
                "unresolved_slots": len(unresolved),
                "removed_piece_count": len(removed),
            }
        )

    recompute_all_confidences(layout, ctx)


def refine_rotations_local(layout: List[List[Optional[Placement]]], ctx: AssemblyContext, rounds: int = 2) -> None:
    for _ in range(rounds):
        for r in range(ctx.rows):
            for c in range(ctx.cols):
                slot = (r, c)
                pl = layout[r][c]
                if pl is None:
                    continue
                piece = ctx.pieces[pl.piece_id]
                rots = valid_rotations_for_slot(piece, slot, ctx.rows, ctx.cols, strict_piece_type=False)
                best = None
                for rt in rots:
                    lc = local_cost_for_slot(slot, pl.piece_id, rt, layout, ctx)
                    if best is None or lc < best[0]:
                        best = (lc, rt)
                if best is not None and best[1] != pl.rotation:
                    layout[r][c] = Placement(pl.piece_id, best[1], max(0.05, min(0.99, 1.0 / (1.0 + best[0]))))


def initialize_empty_layout(rows: int, cols: int) -> List[List[Optional[Placement]]]:
    return [[None for _ in range(cols)] for _ in range(rows)]


def apply_frame_to_layout(layout: List[List[Optional[Placement]]], frame: Dict[Tuple[int, int], Placement]) -> None:
    for s, p in frame.items():
        set_placement(layout, s, p)


def fill_any_unassigned(layout: List[List[Optional[Placement]]], ctx: AssemblyContext, logs: List[dict]) -> None:
    used = {p.piece_id for row in layout for p in row if p is not None}
    remaining = [pid for pid in sorted(ctx.pieces.keys()) if pid not in used]
    ridx = 0
    for r in range(ctx.rows):
        for c in range(ctx.cols):
            if layout[r][c] is None and ridx < len(remaining):
                pid = remaining[ridx]
                ridx += 1
                best = None
                for rot in valid_rotations_for_slot(ctx.pieces[pid], (r, c), ctx.rows, ctx.cols, strict_piece_type=False):
                    lc = local_cost_for_slot((r, c), pid, rot, layout, ctx)
                    if best is None or lc < best[0]:
                        best = (lc, rot)
                lc, rot = best if best is not None else (1.0, 0)
                conf = max(0.05, min(0.7, 1.0 / (1.0 + lc)))
                layout[r][c] = Placement(pid, rot, conf)
                logs.append(
                    {
                        "stage": "fallback_fill",
                        "slot": {"row": r, "col": c},
                        "piece_id": pid,
                        "rotation": rot,
                        "local_cost": lc,
                    }
                )


def apply_second_stage_paper(layout: List[List[Optional[Placement]]], ctx: AssemblyContext, logs: List[dict]) -> None:
    budget = second_stage_budget(ctx, "paper")
    fill_interior_paper_kbest(
        layout,
        ctx,
        logs,
        kbest_initial=int(budget["kbest_initial"]),
        kbest_mid=int(budget["kbest_mid"]),
        kbest_late=int(budget["kbest_late"]),
        max_options=int(budget["max_options"]),
    )
    fill_any_unassigned(layout, ctx, logs)
    recompute_all_confidences(layout, ctx)
    logs.append({"stage": "second_stage_done", "method": "paper_second_stage", "budget": budget})


def apply_second_stage_new(layout: List[List[Optional[Placement]]], ctx: AssemblyContext, logs: List[dict]) -> None:
    budget = second_stage_budget(ctx, "new")
    fill_interior_paper_kbest(
        layout,
        ctx,
        logs,
        kbest_initial=int(budget["kbest_initial"]),
        kbest_mid=int(budget["kbest_mid"]),
        kbest_late=int(budget["kbest_late"]),
        max_options=int(budget["max_options"]),
    )
    fill_interior_greedy(layout, ctx, logs)
    repair_high_cost_interior_slots(
        layout,
        ctx,
        logs,
        rounds=int(budget["repair_rounds"]),
        ratio=float(budget["repair_ratio"]),
        max_slots=int(budget["repair_max_slots"]),
    )
    refine_rotations_local(layout, ctx, rounds=int(budget["rotation_rounds"]))
    fill_any_unassigned(layout, ctx, logs)
    recompute_all_confidences(layout, ctx)
    logs.append(
        {
            "stage": "second_stage_done",
            "method": "new_second_stage",
            "rotation_refine_rounds": int(budget["rotation_rounds"]),
            "budget": budget,
        }
    )


def apply_second_stage_hierarchical(layout: List[List[Optional[Placement]]], ctx: AssemblyContext, logs: List[dict]) -> None:
    fill_interior_hierarchical_blocks(layout, ctx, logs, beam_width=8, max_options=5)
    fill_interior_greedy(layout, ctx, logs)
    repair_high_cost_interior_slots(layout, ctx, logs, rounds=2, ratio=0.14)
    refine_rotations_local(layout, ctx, rounds=2)
    fill_any_unassigned(layout, ctx, logs)
    recompute_all_confidences(layout, ctx)
    logs.append({"stage": "second_stage_done", "method": "hierarchical_second_stage", "rotation_refine_rounds": 2})


def run_algorithm_paper(ctx: AssemblyContext) -> Tuple[List[List[Optional[Placement]]], dict, List[dict]]:
    logs: List[dict] = []
    layout = initialize_empty_layout(ctx.rows, ctx.cols)
    frame, frame_dbg = assemble_frame_paper(ctx)
    apply_frame_to_layout(layout, frame)
    logs.append({"stage": "frame_done", "method": "paper_first_stage"})
    apply_second_stage_paper(layout, ctx, logs)
    debug = {
        "algorithm": "paper",
        "frame_debug": frame_dbg,
        "paper_strategy": "paper_first_stage + paper_second_stage",
        "stage_1": "paper_first_stage",
        "stage_2": "paper_second_stage",
    }
    return layout, debug, logs


def run_algorithm_sparse(ctx: AssemblyContext) -> Tuple[List[List[Optional[Placement]]], dict, List[dict]]:
    logs: List[dict] = []
    work_ctx = build_sparse_bestbuddy_context(ctx, keep_per_edge=6, margin_abs=0.006, margin_ratio=0.86)
    layout = initialize_empty_layout(ctx.rows, ctx.cols)
    frame, frame_dbg = assemble_frame_paper(work_ctx)
    apply_frame_to_layout(layout, frame)
    logs.append({"stage": "frame_done", "method": "paper_first_stage_sparse_graph"})
    apply_second_stage_new(layout, work_ctx, logs)
    recompute_all_confidences(layout, ctx)
    debug = {
        "algorithm": "sparse",
        "frame_debug": frame_dbg,
        "sparse_strategy": "paper_first_stage + sparse_bestbuddy_graph + new_second_stage",
        "stage_1": "paper_first_stage",
        "stage_2": "new_second_stage",
        "graph_variant": "sparse_bestbuddy_graph",
    }
    return layout, debug, logs


def run_algorithm_ann(ctx: AssemblyContext) -> Tuple[List[List[Optional[Placement]]], dict, List[dict]]:
    logs: List[dict] = []
    work_ctx = build_ann_shortlist_context(ctx, shortlist_k=10, query_multiplier=4)
    layout = initialize_empty_layout(ctx.rows, ctx.cols)
    frame, frame_dbg = assemble_frame_paper(work_ctx)
    apply_frame_to_layout(layout, frame)
    logs.append({"stage": "frame_done", "method": "paper_first_stage_ann_shortlist"})
    apply_second_stage_new(layout, work_ctx, logs)
    recompute_all_confidences(layout, ctx)
    debug = {
        "algorithm": "ann",
        "frame_debug": frame_dbg,
        "ann_strategy": "paper_first_stage + descriptor_ann_shortlist + new_second_stage",
        "stage_1": "paper_first_stage",
        "stage_2": "new_second_stage",
        "graph_variant": "descriptor_ann_shortlist",
    }
    return layout, debug, logs


def run_algorithm_hierarchical(ctx: AssemblyContext) -> Tuple[List[List[Optional[Placement]]], dict, List[dict]]:
    logs: List[dict] = []
    layout = initialize_empty_layout(ctx.rows, ctx.cols)
    frame, frame_dbg = assemble_frame_paper(ctx)
    apply_frame_to_layout(layout, frame)
    logs.append({"stage": "frame_done", "method": "paper_first_stage"})
    apply_second_stage_hierarchical(layout, ctx, logs)
    debug = {
        "algorithm": "hierarchical",
        "frame_debug": frame_dbg,
        "hierarchical_strategy": "paper_first_stage + hierarchical_block_second_stage",
        "stage_1": "paper_first_stage",
        "stage_2": "hierarchical_block_second_stage",
    }
    return layout, debug, logs


def run_algorithm_proposed(ctx: AssemblyContext) -> Tuple[List[List[Optional[Placement]]], dict, List[dict]]:
    logs: List[dict] = []
    layout = initialize_empty_layout(ctx.rows, ctx.cols)
    frame, frame_dbg = assemble_frame_proposed(ctx)
    frame_eval = evaluate_perimeter_assignment(frame, ctx.perimeter_slots, ctx, compat_conf_threshold=0.92)
    fallback_used = False
    if frame_eval["num_incompatible"] > 2 or frame_eval["avg_cost"] > 0.08:
        logs.append(
            {
                "stage": "frame_fallback",
                "reason": "proposed_frame_quality_gate",
                "proposed_frame_eval": frame_eval,
            }
        )
        frame, frame_dbg = assemble_frame_paper(ctx)
        fallback_used = True
    apply_frame_to_layout(layout, frame)
    logs.append(
        {
            "stage": "frame_done",
            "method": "paper_first_stage_fallback" if fallback_used else "new_first_stage",
            "frame_eval": frame_eval,
        }
    )
    apply_second_stage_new(layout, ctx, logs)
    debug = {
        "algorithm": "proposed",
        "frame_debug": frame_dbg,
        "proposed_strategy": "new_first_stage + new_second_stage",
        "stage_1": "paper_first_stage_fallback" if fallback_used else "new_first_stage",
        "stage_2": "new_second_stage",
        "frame_fallback_used": fallback_used,
        "initial_proposed_frame_eval": frame_eval,
    }
    return layout, debug, logs


def run_algorithm_hybrid(ctx: AssemblyContext) -> Tuple[List[List[Optional[Placement]]], dict, List[dict]]:
    logs: List[dict] = []
    layout = initialize_empty_layout(ctx.rows, ctx.cols)
    frame, frame_dbg = assemble_frame_paper(ctx)
    apply_frame_to_layout(layout, frame)
    logs.append({"stage": "frame_done", "method": "paper_first_stage"})
    apply_second_stage_new(layout, ctx, logs)
    debug = {
        "algorithm": "hybrid",
        "frame_debug": frame_dbg,
        "hybrid_strategy": "paper_first_stage + new_second_stage",
        "stage_1": "paper_first_stage",
        "stage_2": "new_second_stage",
    }
    return layout, debug, logs


def compute_layout_scores(layout: List[List[Optional[Placement]]], ctx: AssemblyContext) -> dict:
    total = 0.0
    boundary = 0.0
    interior = 0.0
    num_pairs = 0
    for r in range(ctx.rows):
        for c in range(ctx.cols):
            a = layout[r][c]
            if a is None:
                continue
            s_a = (r, c)
            if c + 1 < ctx.cols and layout[r][c + 1] is not None:
                s_b = (r, c + 1)
                b = layout[r][c + 1]
                cost = slot_pair_cost(ctx, s_a, a, s_b, b)
                total += cost
                if s_a in ctx.perimeter_set and s_b in ctx.perimeter_set:
                    boundary += cost
                else:
                    interior += cost
                num_pairs += 1
            if r + 1 < ctx.rows and layout[r + 1][c] is not None:
                s_b = (r + 1, c)
                b = layout[r + 1][c]
                cost = slot_pair_cost(ctx, s_a, a, s_b, b)
                total += cost
                if s_a in ctx.perimeter_set and s_b in ctx.perimeter_set:
                    boundary += cost
                else:
                    interior += cost
                num_pairs += 1
    return {
        "total_score": total,
        "boundary_score": boundary,
        "interior_score": interior,
        "num_scored_adjacencies": num_pairs,
    }


def collect_conflict_and_confidence(layout: List[List[Optional[Placement]]], ctx: AssemblyContext) -> dict:
    all_used = []
    low_conf = []
    for r in range(ctx.rows):
        for c in range(ctx.cols):
            p = layout[r][c]
            if p is None:
                continue
            all_used.append(p.piece_id)
            if p.confidence < 0.35:
                low_conf.append({"row": r, "col": c, "piece_id": p.piece_id, "confidence": p.confidence})

    counts = defaultdict(int)
    for pid in all_used:
        counts[pid] += 1
    duplicates = sorted([{"piece_id": k, "count": v} for k, v in counts.items() if v > 1], key=lambda x: -x["count"])
    missing = sorted([pid for pid in ctx.pieces.keys() if counts[pid] == 0])
    return {"duplicates": duplicates, "missing": missing, "low_confidence_positions": low_conf}


def layout_to_json(layout: List[List[Optional[Placement]]], ctx: AssemblyContext, algorithm: str, runtime_sec: float) -> dict:
    grid = []
    for r in range(ctx.rows):
        row = []
        for c in range(ctx.cols):
            p = layout[r][c]
            if p is None:
                row.append({"piece_id": None, "rotation": None, "confidence": 0.0})
            else:
                row.append(
                    {
                        "piece_id": p.piece_id,
                        "rotation": int(p.rotation),
                        "confidence": float(round(p.confidence, 6)),
                    }
                )
        grid.append(row)
    return {
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "algorithm": algorithm,
        "rows": ctx.rows,
        "cols": ctx.cols,
        "runtime_sec": runtime_sec,
        "grid": grid,
    }


def save_layout_preview(layout: List[List[Optional[Placement]]], ctx: AssemblyContext, out_path: str, tile_size: int = 120) -> None:
    h = ctx.rows * tile_size
    w = ctx.cols * tile_size
    canvas = Image.new("RGB", (w, h), (25, 25, 25))
    draw = ImageDraw.Draw(canvas)

    for r in range(ctx.rows):
        for c in range(ctx.cols):
            p = layout[r][c]
            x0 = c * tile_size
            y0 = r * tile_size
            if p is None:
                draw.rectangle([x0, y0, x0 + tile_size - 1, y0 + tile_size - 1], outline=(80, 80, 80), width=1)
                continue

            piece = ctx.pieces[p.piece_id]
            tile = None
            if piece.image_path and os.path.exists(piece.image_path):
                try:
                    tile = Image.open(piece.image_path).convert("RGB")
                except Exception:
                    tile = None
            if tile is None:
                tile = Image.new("RGB", (tile_size, tile_size), (40, 40, 40))

            tile = tile.rotate(-90 * (p.rotation % 4), expand=True)
            tile = tile.resize((tile_size, tile_size), Image.Resampling.BILINEAR)
            canvas.paste(tile, (x0, y0))
            draw.text((x0 + 4, y0 + 4), piece.piece_id.split("_")[0], fill=(255, 255, 0))
            draw.text((x0 + 4, y0 + tile_size - 16), f"r{p.rotation} c{p.confidence:.2f}", fill=(240, 240, 240))

    for r in range(ctx.rows + 1):
        y = r * tile_size
        draw.line([(0, y), (w, y)], fill=(90, 90, 90), width=1)
    for c in range(ctx.cols + 1):
        x = c * tile_size
        draw.line([(x, 0), (x, h)], fill=(90, 90, 90), width=1)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    canvas.save(out_path)


def rotate_points_clockwise_quarter(points_xy: np.ndarray, w: int, h: int, rot: int) -> np.ndarray:
    rot = int(rot) % 4
    p = np.asarray(points_xy, dtype=np.float64).copy()
    if len(p) == 0 or rot == 0:
        return p
    x = p[:, 0]
    y = p[:, 1]
    if rot == 1:
        xr = (h - 1) - y
        yr = x
    elif rot == 2:
        xr = (w - 1) - x
        yr = (h - 1) - y
    else:
        xr = y
        yr = (w - 1) - x
    return np.stack([xr, yr], axis=1)


def order_quad_corners_tl_tr_br_bl(points_xy: np.ndarray) -> Optional[np.ndarray]:
    p = np.asarray(points_xy, dtype=np.float64)
    if p.shape != (4, 2):
        return None
    min_xy = p.min(axis=0)
    max_xy = p.max(axis=0)
    span = np.maximum(max_xy - min_xy, 1e-6)
    pn = (p - min_xy[None, :]) / span[None, :]
    targets = np.asarray([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    best = None
    for perm in itertools.permutations(range(4), 4):
        idx = np.asarray(perm, dtype=np.int64)
        cost = float(np.sum((pn[idx] - targets) ** 2))
        if best is None or cost < best[0]:
            best = (cost, idx)
    return p[best[1]] if best is not None else None


def estimate_piece_alpha_mask(rgb: Image.Image, wall_threshold: int = 236, thicken_kernel: int = 5) -> np.ndarray:
    # Piece is white-filled on white background with black contour.
    # We binarize dark lines as walls, thicken them, then flood-fill outside from borders.
    g = np.asarray(rgb.convert("L"), dtype=np.uint8)
    wall = (g < int(wall_threshold)).astype(np.uint8)
    bw = np.where(wall > 0, 0, 255).astype(np.uint8)
    wall_img = Image.fromarray(bw, mode="L")
    if int(thicken_kernel) >= 3:
        k = int(thicken_kernel)
        if k % 2 == 0:
            k += 1
        wall_img = wall_img.filter(ImageFilter.MinFilter(k))

    flood = wall_img.convert("RGB")
    w, h = flood.size
    fill_rgb = (200, 10, 10)
    for seed in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]:
        try:
            ImageDraw.floodfill(flood, seed, fill_rgb, thresh=16)
        except Exception:
            continue

    ff = np.asarray(flood, dtype=np.uint8)
    bg = (ff[:, :, 0] == 200) & (ff[:, :, 1] == 10) & (ff[:, :, 2] == 10)
    alpha = (~bg).astype(np.uint8) * 255
    return alpha


def build_piece_rgba_for_stitch(
    piece: PieceInfo,
    rotation: int,
    source_max_side: int = 420,
) -> Optional[Tuple[Image.Image, Optional[np.ndarray]]]:
    if not piece.image_path or not os.path.exists(piece.image_path):
        return None

    try:
        rgb_full = Image.open(piece.image_path).convert("RGB")
    except Exception:
        return None
    w0, h0 = rgb_full.size
    corners0 = np.asarray(piece.corner_points_xy, dtype=np.float64) if len(piece.corner_points_xy) == 4 else None

    if max(w0, h0) > int(source_max_side):
        s = float(source_max_side) / float(max(w0, h0))
        nw = max(1, int(round(w0 * s)))
        nh = max(1, int(round(h0 * s)))
        rgb = rgb_full.resize((nw, nh), Image.Resampling.BILINEAR)
        if corners0 is not None:
            corners0 = corners0 * s
        w0, h0 = nw, nh
    else:
        rgb = rgb_full

    alpha = estimate_piece_alpha_mask(rgb)
    rgba_np = np.dstack([np.asarray(rgb, dtype=np.uint8), alpha])
    rgba = Image.fromarray(rgba_np, mode="RGBA")

    rot = int(rotation) % 4
    rgba_rot = rgba.rotate(-90 * rot, expand=True, resample=Image.Resampling.BICUBIC)
    corners = None
    if corners0 is not None and corners0.shape == (4, 2):
        corners = rotate_points_clockwise_quarter(corners0, w0, h0, rot)

    bbox = rgba_rot.split()[-1].getbbox()
    if bbox is not None:
        x0, y0, _, _ = bbox
        rgba_rot = rgba_rot.crop(bbox)
        if corners is not None:
            corners = corners - np.asarray([x0, y0], dtype=np.float64)

    return rgba_rot, corners


def estimate_stitched_pitch_scales(
    layout: List[List[Optional[Placement]]],
    ctx: AssemblyContext,
    core_size: int = 120,
    source_max_side: int = 420,
) -> Tuple[float, float]:
    widths: List[float] = []
    heights: List[float] = []

    for r in range(ctx.rows):
        for c in range(ctx.cols):
            p = layout[r][c]
            if p is None:
                continue
            piece = ctx.pieces[p.piece_id]
            built = build_piece_rgba_for_stitch(piece, p.rotation, source_max_side=source_max_side)
            if built is None:
                continue
            _, corners = built
            if corners is None or corners.shape != (4, 2):
                continue
            ordered = order_quad_corners_tl_tr_br_bl(corners)
            if ordered is None:
                continue
            tl, tr, br, bl = ordered
            edge_lens = [
                float(np.linalg.norm(tr - tl)),
                float(np.linalg.norm(br - bl)),
                float(np.linalg.norm(bl - tl)),
                float(np.linalg.norm(br - tr)),
            ]
            core_nom = max(1.0, float(np.mean(edge_lens)))
            scale = float(core_size) / core_nom
            tl = tl * scale
            tr = tr * scale
            br = br * scale
            bl = bl * scale
            widths.append(float(0.5 * ((tr[0] + br[0]) - (tl[0] + bl[0]))))
            heights.append(float(0.5 * ((bl[1] + br[1]) - (tl[1] + tr[1]))))

    if not widths or not heights:
        return 0.965, 1.0

    col_scale = float(np.median(widths)) / float(core_size)
    row_scale = float(np.median(heights)) / float(core_size)
    row_scale = float(np.clip(row_scale, 0.90, 1.08))
    col_scale = float(np.clip(col_scale, 0.90, 1.08))
    return row_scale, col_scale


def save_layout_stitched_preview(
    layout: List[List[Optional[Placement]]],
    ctx: AssemblyContext,
    out_path: str,
    core_size: int = 120,
    source_max_side: int = 420,
    row_pitch_scale: Optional[float] = None,
    col_pitch_scale: Optional[float] = None,
) -> None:
    if row_pitch_scale is None or col_pitch_scale is None:
        auto_row_scale, auto_col_scale = estimate_stitched_pitch_scales(
            layout,
            ctx,
            core_size=core_size,
            source_max_side=source_max_side,
        )
        if row_pitch_scale is None:
            row_pitch_scale = auto_row_scale
        if col_pitch_scale is None:
            col_pitch_scale = auto_col_scale

    margin = int(round(1.25 * float(core_size)))
    row_pitch = float(core_size) * float(row_pitch_scale)
    col_pitch = float(core_size) * float(col_pitch_scale)
    h = int(round((ctx.rows - 1) * row_pitch + core_size + 2 * margin))
    w = int(round((ctx.cols - 1) * col_pitch + core_size + 2 * margin))
    canvas = Image.new("RGBA", (w, h), (255, 255, 255, 255))
    occ = np.zeros((h, w), dtype=np.uint8)

    for r in range(ctx.rows):
        for c in range(ctx.cols):
            p = layout[r][c]
            if p is None:
                continue
            piece = ctx.pieces[p.piece_id]
            built = build_piece_rgba_for_stitch(piece, p.rotation, source_max_side=source_max_side)
            if built is None:
                continue
            rgba_piece, corners = built
            if rgba_piece.width < 2 or rgba_piece.height < 2:
                continue

            scale = None
            tl = None
            if corners is not None and corners.shape == (4, 2):
                ordered = order_quad_corners_tl_tr_br_bl(corners)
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
            rgba_piece = rgba_piece.resize((nw, nh), Image.Resampling.BICUBIC)

            if tl is not None:
                tl_scaled = tl * scale
                px = int(round(margin + c * col_pitch - tl_scaled[0]))
                py = int(round(margin + r * row_pitch - tl_scaled[1]))
            else:
                px = int(round(margin + c * col_pitch + 0.5 * core_size - 0.5 * nw))
                py = int(round(margin + r * row_pitch + 0.5 * core_size - 0.5 * nh))

            canvas.alpha_composite(rgba_piece, (px, py))

            a = np.asarray(rgba_piece.split()[-1], dtype=np.uint8)
            y0 = max(0, py)
            x0 = max(0, px)
            y1 = min(h, py + nh)
            x1 = min(w, px + nw)
            if y1 > y0 and x1 > x0:
                ay0 = y0 - py
                ax0 = x0 - px
                ay1 = ay0 + (y1 - y0)
                ax1 = ax0 + (x1 - x0)
                occ[y0:y1, x0:x1] = np.maximum(occ[y0:y1, x0:x1], a[ay0:ay1, ax0:ax1])

    ys, xs = np.where(occ > 0)
    if len(xs) > 0 and len(ys) > 0:
        pad = max(10, int(round(0.08 * core_size)))
        x0 = max(0, int(xs.min()) - pad)
        y0 = max(0, int(ys.min()) - pad)
        x1 = min(w, int(xs.max()) + 1 + pad)
        y1 = min(h, int(ys.max()) + 1 + pad)
        canvas = canvas.crop((x0, y0, x1, y1))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    canvas.convert("RGB").save(out_path)


def run_single_algorithm(ctx: AssemblyContext, algo: str) -> Tuple[List[List[Optional[Placement]]], dict, List[dict]]:
    if algo == "paper":
        return run_algorithm_paper(ctx)
    if algo == "hybrid":
        return run_algorithm_hybrid(ctx)
    if algo == "proposed":
        return run_algorithm_proposed(ctx)
    if algo == "sparse":
        return run_algorithm_sparse(ctx)
    if algo == "ann":
        return run_algorithm_ann(ctx)
    if algo == "hierarchical":
        return run_algorithm_hierarchical(ctx)
    raise ValueError(f"Unknown algorithm mode: {algo}")


def run_and_save(
    ctx: AssemblyContext,
    algo: str,
    output_root: str,
    stitched_row_pitch_scale: Optional[float] = None,
    stitched_col_pitch_scale: Optional[float] = None,
) -> dict:
    t0 = time.perf_counter()
    layout, dbg, logs = run_single_algorithm(ctx, algo)
    runtime = time.perf_counter() - t0

    scores = compute_layout_scores(layout, ctx)
    conflict = collect_conflict_and_confidence(layout, ctx)

    algo_dir = os.path.join(output_root, algo)
    os.makedirs(algo_dir, exist_ok=True)

    layout_json = layout_to_json(layout, ctx, algo, runtime)
    score_json = {
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "algorithm": algo,
        "runtime_sec": runtime,
        **scores,
        "step_logs": logs[:1200],
    }
    debug_json = {
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "algorithm": algo,
        "grid_size": {"rows": ctx.rows, "cols": ctx.cols},
        "frame_candidate_ranking": dbg.get("frame_debug", {}),
        "conflicts": {
            "duplicate_piece_usage": conflict["duplicates"],
            "missing_piece_ids": conflict["missing"],
        },
        "low_confidence_positions": conflict["low_confidence_positions"],
    }

    layout_path = os.path.join(algo_dir, "global_assembly_layout.json")
    score_path = os.path.join(algo_dir, "global_assembly_score.json")
    debug_path = os.path.join(algo_dir, "global_assembly_debug.json")
    preview_path = os.path.join(algo_dir, "global_assembly_preview.png")
    stitched_preview_path = os.path.join(algo_dir, "global_assembly_stitched_preview.png")
    auto_row_scale, auto_col_scale = estimate_stitched_pitch_scales(layout, ctx, core_size=120, source_max_side=420)
    if stitched_row_pitch_scale is None:
        stitched_row_pitch_scale = auto_row_scale
    if stitched_col_pitch_scale is None:
        stitched_col_pitch_scale = auto_col_scale

    with open(layout_path, "w", encoding="utf-8") as f:
        json.dump(layout_json, f, ensure_ascii=False, indent=2)
    with open(score_path, "w", encoding="utf-8") as f:
        json.dump(score_json, f, ensure_ascii=False, indent=2)
    with open(debug_path, "w", encoding="utf-8") as f:
        json.dump(debug_json, f, ensure_ascii=False, indent=2)
    save_layout_preview(layout, ctx, preview_path, tile_size=120)
    save_layout_stitched_preview(
        layout,
        ctx,
        stitched_preview_path,
        core_size=120,
        row_pitch_scale=float(stitched_row_pitch_scale),
        col_pitch_scale=float(stitched_col_pitch_scale),
    )

    return {
        "algorithm": algo,
        "runtime_sec": runtime,
        "layout_path": layout_path,
        "score_path": score_path,
        "debug_path": debug_path,
        "preview_path": preview_path,
        "stitched_preview_path": stitched_preview_path,
        "stitched_row_pitch_scale": float(stitched_row_pitch_scale),
        "stitched_col_pitch_scale": float(stitched_col_pitch_scale),
        "total_score": scores["total_score"],
        "boundary_score": scores["boundary_score"],
        "interior_score": scores["interior_score"],
    }


def main() -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    workflow_dir = os.path.join(repo_root, "results", "puzzle_cutting")
    EDGE_JSON_DIR = os.path.join(workflow_dir, "piece_edges_json")
    TOPK_JSON_PATH = os.path.join(workflow_dir, "edge_match_scores_json", "edge_match_scores_topk.json")
    ALL_SCORES_JSON_PATH = os.path.join(workflow_dir, "edge_match_scores_json", "edge_match_scores_all.json")
    OUTPUT_ROOT = os.path.join(workflow_dir, "global_assembly_results")

    # Optional manual override. Keep None to infer from piece count + boundary count.
    GRID_ROWS = None
    GRID_COLS = None

    # Switch here:
    #   "paper"        = paper_first_stage + paper_second_stage
    #   "hybrid"       = paper_first_stage + new_second_stage
    #   "proposed"     = new_first_stage + new_second_stage
    #   "sparse"       = paper_first_stage + sparse_bestbuddy_graph + new_second_stage
    #   "ann"          = paper_first_stage + descriptor_ann_shortlist + new_second_stage
    #   "hierarchical" is kept in code for reference/debug only and is not run by default
    ALGORITHM_MODE = "hybrid"
    RUN_ALL_ALGORITHMS = True
    STITCHED_ROW_PITCH_SCALE = 0.965
    STITCHED_COL_PITCH_SCALE = 1.0

    random.seed(42)
    np.random.seed(42)

    ctx = build_context(
        EDGE_JSON_DIR,
        TOPK_JSON_PATH,
        rows=GRID_ROWS,
        cols=GRID_COLS,
        all_scores_json_path=ALL_SCORES_JSON_PATH,
    )
    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    modes = ALGORITHM_ORDER if RUN_ALL_ALGORITHMS else [ALGORITHM_MODE]
    summary = []
    for m in modes:
        print(f"[Run] algorithm={m} ...")
        rec = run_and_save(
            ctx,
            m,
            OUTPUT_ROOT,
            stitched_row_pitch_scale=STITCHED_ROW_PITCH_SCALE,
            stitched_col_pitch_scale=STITCHED_COL_PITCH_SCALE,
        )
        for key in ("layout_path", "score_path", "debug_path", "preview_path", "stitched_preview_path"):
            rec[key] = os.path.relpath(rec[key], repo_root).replace(os.sep, "/")
        summary.append(rec)
        print(
            f"  done | time={rec['runtime_sec']:.2f}s | total={rec['total_score']:.4f} | "
            f"boundary={rec['boundary_score']:.4f} | interior={rec['interior_score']:.4f}"
        )
        print(f"  layout : {rec['layout_path']}")
        print(f"  score  : {rec['score_path']}")
        print(f"  debug  : {rec['debug_path']}")
        print(f"  preview: {rec['preview_path']}")
        print(f"  stitched: {rec['stitched_preview_path']}")

    summary_path = os.path.join(OUTPUT_ROOT, "global_assembly_run_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "created_at": dt.datetime.now().isoformat(timespec="seconds"),
                "grid_rows": ctx.rows,
                "grid_cols": ctx.cols,
                "runs": summary,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"[Done] summary: {summary_path}")


if __name__ == "__main__":
    main()
