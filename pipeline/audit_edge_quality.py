import csv
import datetime as dt
import json
import math
import os
from pathlib import Path
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

from global_assembly import (
    AssemblyContext,
    Placement,
    build_context,
    edge_id,
    piece_side_for_direction,
    slot_outward_dirs,
    seam_type_pair,
    slot_category,
)


def load_piece_edges(edge_json_dir: str) -> Dict[str, dict]:
    out = {}
    for fn in sorted(os.listdir(edge_json_dir)):
        if not fn.endswith("_edges.json"):
            continue
        fp = os.path.join(edge_json_dir, fn)
        with open(fp, "r", encoding="utf-8") as f:
            d = json.load(f)
        out[d["piece_id"]] = d
    return out


def load_layout(layout_json_path: str) -> dict:
    with open(layout_json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_placement_map(layout_json: dict) -> Dict[Tuple[int, int], Placement]:
    grid = layout_json["grid"]
    placements = {}
    for r, row in enumerate(grid):
        for c, cell in enumerate(row):
            pid = cell.get("piece_id")
            if pid is None:
                continue
            placements[(r, c)] = Placement(
                piece_id=pid,
                rotation=int(cell.get("rotation", 0)),
                confidence=float(cell.get("confidence", 0.0)),
            )
    return placements


def edge_conf(ctx: AssemblyContext, pid: str, sid: int) -> float:
    return float(ctx.pieces[pid].edge_type_confs[sid])


def edge_type(ctx: AssemblyContext, pid: str, sid: int) -> str:
    return str(ctx.pieces[pid].edge_types[sid])


def write_edge_table_csv(ctx: AssemblyContext, out_csv: str) -> None:
    rows = []
    for pid, p in sorted(ctx.pieces.items(), key=lambda x: x[1].piece_order):
        for sid in range(4):
            rows.append(
                {
                    "piece_id": pid,
                    "piece_order": p.piece_order,
                    "piece_group_tag": p.piece_group_tag,
                    "piece_type_tag": p.piece_type_tag,
                    "side_id": sid,
                    "edge_type": p.edge_types[sid],
                    "edge_type_confidence": p.edge_type_confs[sid],
                    "raw_edge_len": p.edge_lengths[sid],
                }
            )
    rows.sort(key=lambda x: (x["edge_type_confidence"], x["piece_order"], x["side_id"]))

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "piece_id",
                "piece_order",
                "piece_group_tag",
                "piece_type_tag",
                "side_id",
                "edge_type",
                "edge_type_confidence",
                "raw_edge_len",
            ],
        )
        w.writeheader()
        for r in rows:
            w.writerow(r)


def compute_piece_consistency(ctx: AssemblyContext) -> dict:
    suspicious = []
    stats = {
        "num_pieces": len(ctx.pieces),
        "bad_corner_tag_count": 0,
        "bad_border_tag_count": 0,
        "bad_interior_tag_count": 0,
    }

    for pid, p in sorted(ctx.pieces.items(), key=lambda x: x[1].piece_order):
        flat_cnt = sum(1 for t in p.edge_types if t == "flat")
        unknown_cnt = sum(1 for t in p.edge_types if t == "unknown")
        reasons = []
        if p.piece_type_tag == "corner" and flat_cnt != 2:
            reasons.append(f"piece_type_tag=corner but flat_count={flat_cnt}")
            stats["bad_corner_tag_count"] += 1
        if p.piece_type_tag == "border" and flat_cnt != 1:
            reasons.append(f"piece_type_tag=border but flat_count={flat_cnt}")
            stats["bad_border_tag_count"] += 1
        if p.piece_type_tag == "interior" and flat_cnt != 0:
            reasons.append(f"piece_type_tag=interior but flat_count={flat_cnt}")
            stats["bad_interior_tag_count"] += 1
        if unknown_cnt >= 2:
            reasons.append(f"unknown_count={unknown_cnt}")

        min_conf = float(min(p.edge_type_confs))
        mean_conf = float(sum(p.edge_type_confs) / 4.0)
        if min_conf < 0.55:
            reasons.append(f"min_edge_type_conf={min_conf:.3f}")

        if reasons:
            suspicious.append(
                {
                    "piece_id": pid,
                    "piece_order": p.piece_order,
                    "piece_group_tag": p.piece_group_tag,
                    "piece_type_tag": p.piece_type_tag,
                    "edge_types": p.edge_types,
                    "edge_type_confs": [round(x, 6) for x in p.edge_type_confs],
                    "reasons": reasons,
                    "mean_edge_type_conf": round(mean_conf, 6),
                    "min_edge_type_conf": round(min_conf, 6),
                }
            )

    suspicious.sort(key=lambda x: (x["min_edge_type_conf"], x["piece_order"]))
    return {"summary": stats, "suspicious_pieces": suspicious}


def conf_bucket(v: float) -> str:
    if v < 0.6:
        return "<0.6"
    if v < 0.8:
        return "0.6-0.8"
    if v < 0.9:
        return "0.8-0.9"
    return ">=0.9"


def compute_confidence_bucket_stats(ctx: AssemblyContext) -> dict:
    bucket_rows = defaultdict(lambda: {"count": 0, "type_counter": Counter(), "mean_conf": 0.0})
    all_confs = []
    for p in ctx.pieces.values():
        for sid in range(4):
            c = float(p.edge_type_confs[sid])
            t = str(p.edge_types[sid])
            b = conf_bucket(c)
            bucket_rows[b]["count"] += 1
            bucket_rows[b]["type_counter"][t] += 1
            bucket_rows[b]["mean_conf"] += c
            all_confs.append(c)

    out_rows = []
    for b in ["<0.6", "0.6-0.8", "0.8-0.9", ">=0.9"]:
        r = bucket_rows[b]
        cnt = r["count"]
        mean_conf = (r["mean_conf"] / cnt) if cnt > 0 else 0.0
        out_rows.append(
            {
                "bucket": b,
                "count": cnt,
                "mean_conf": round(mean_conf, 6),
                "type_distribution": dict(r["type_counter"]),
            }
        )
    return {
        "rows": out_rows,
        "global_conf_stats": {
            "min": float(np.min(all_confs)) if all_confs else 0.0,
            "max": float(np.max(all_confs)) if all_confs else 0.0,
            "mean": float(np.mean(all_confs)) if all_confs else 0.0,
            "median": float(np.median(all_confs)) if all_confs else 0.0,
        },
    }


def get_neighbor_slot(slot: Tuple[int, int], direction: int, rows: int, cols: int) -> Optional[Tuple[int, int]]:
    r, c = slot
    if direction == 0 and r > 0:
        return (r - 1, c)
    if direction == 1 and c < cols - 1:
        return (r, c + 1)
    if direction == 2 and r < rows - 1:
        return (r + 1, c)
    if direction == 3 and c > 0:
        return (r, c - 1)
    return None


def match_score_lookup(ctx: AssemblyContext, pid1: str, sid1: int, pid2: str, sid2: int) -> Optional[float]:
    e1 = edge_id(pid1, sid1)
    e2 = edge_id(pid2, sid2)
    s1 = ctx.score_lookup.get((e1, e2))
    s2 = ctx.score_lookup.get((e2, e1))
    if s1 is not None and s2 is not None:
        return 0.5 * (float(s1) + float(s2))
    if s1 is not None:
        return float(s1)
    if s2 is not None:
        return float(s2)
    return None


def seam_conflict_rank(
    ctx: AssemblyContext,
    layout_json: dict,
    max_rows: int = 200,
) -> dict:
    placements = build_placement_map(layout_json)
    rows = int(layout_json["rows"])
    cols = int(layout_json["cols"])
    seams = []
    seen = set()

    for slot, pa in placements.items():
        r, c = slot
        for d in [1, 2]:  # right/down only to avoid duplicates
            nb = get_neighbor_slot(slot, d, rows, cols)
            if nb is None or nb not in placements:
                continue
            key = tuple(sorted([slot, nb]))
            if key in seen:
                continue
            seen.add(key)
            pb = placements[nb]

            t1, t2, c1, c2 = seam_type_pair(ctx, slot, pa, nb, pb)
            sid1 = piece_side_for_direction(ctx.pieces[pa.piece_id], pa.rotation, d)
            sid2 = piece_side_for_direction(ctx.pieces[pb.piece_id], pb.rotation, (d + 2) % 4)
            s = match_score_lookup(ctx, pa.piece_id, sid1, pb.piece_id, sid2)

            if t1 == "flat" or t2 == "flat":
                compat = False
            elif "unknown" in (t1, t2):
                compat = True
            else:
                compat = ({t1, t2} == {"tab", "blank"})

            severity = 0.0
            if not compat:
                severity += 2.0
            severity += max(0.0, 0.9 - min(c1, c2))
            if s is not None:
                severity += min(1.2, max(0.0, s))

            seams.append(
                {
                    "slot_a": {"row": r, "col": c},
                    "slot_b": {"row": nb[0], "col": nb[1]},
                    "piece_a": pa.piece_id,
                    "piece_b": pb.piece_id,
                    "rotation_a": pa.rotation,
                    "rotation_b": pb.rotation,
                    "side_a": sid1,
                    "side_b": sid2,
                    "type_a": t1,
                    "type_b": t2,
                    "conf_a": round(float(c1), 6),
                    "conf_b": round(float(c2), 6),
                    "is_type_compatible": bool(compat),
                    "match_score_total": None if s is None else round(float(s), 6),
                    "severity": round(float(severity), 6),
                }
            )

    seams.sort(key=lambda x: x["severity"], reverse=True)
    top = seams[:max_rows]
    return {
        "num_seams": len(seams),
        "num_incompatible_type_seams": sum(1 for x in seams if not x["is_type_compatible"]),
        "top_conflicts": top,
    }


def dump_json(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    workflow_dir = repo_root / "results" / "puzzle_cutting"
    EDGE_JSON_DIR = str(workflow_dir / "piece_edges_json")
    TOPK_JSON_PATH = str(workflow_dir / "edge_match_scores_json" / "edge_match_scores_topk.json")
    LAYOUT_JSON_PATH = str(workflow_dir / "global_assembly_results" / "paper" / "global_assembly_layout.json")
    OUTPUT_DIR = str(workflow_dir / "edge_quality_audit")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    ctx = build_context(EDGE_JSON_DIR, TOPK_JSON_PATH)
    layout_json = load_layout(LAYOUT_JSON_PATH)

    edge_table_csv = os.path.join(OUTPUT_DIR, "edge_table_sorted_by_conf.csv")
    suspicious_json = os.path.join(OUTPUT_DIR, "suspicious_pieces.json")
    bucket_json = os.path.join(OUTPUT_DIR, "edge_confidence_bucket_stats.json")
    seam_json = os.path.join(OUTPUT_DIR, "layout_seam_conflict_ranking.json")
    summary_json = os.path.join(OUTPUT_DIR, "audit_summary.json")

    write_edge_table_csv(ctx, edge_table_csv)
    suspicious = compute_piece_consistency(ctx)
    buckets = compute_confidence_bucket_stats(ctx)
    seam_rank = seam_conflict_rank(ctx, layout_json, max_rows=250)

    dump_json(suspicious_json, suspicious)
    dump_json(bucket_json, buckets)
    dump_json(seam_json, seam_rank)

    summary = {
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "input": {
            "edge_json_dir": EDGE_JSON_DIR,
            "topk_json_path": TOPK_JSON_PATH,
            "layout_json_path": LAYOUT_JSON_PATH,
        },
        "output": {
            "edge_table_csv": edge_table_csv,
            "suspicious_pieces_json": suspicious_json,
            "confidence_bucket_stats_json": bucket_json,
            "layout_seam_conflict_json": seam_json,
        },
        "quick_stats": {
            "num_pieces": len(ctx.pieces),
            "num_edges": len(ctx.pieces) * 4,
            "num_suspicious_pieces": len(suspicious["suspicious_pieces"]),
            "num_layout_seams": seam_rank["num_seams"],
            "num_incompatible_type_seams": seam_rank["num_incompatible_type_seams"],
        },
    }
    dump_json(summary_json, summary)

    print("Done.")
    print(f"CSV: {edge_table_csv}")
    print(f"Suspicious: {suspicious_json}")
    print(f"Buckets: {bucket_json}")
    print(f"Seam conflicts: {seam_json}")
    print(f"Summary: {summary_json}")


if __name__ == "__main__":
    main()
