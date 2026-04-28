import datetime as dt
import json
import os
import time
from typing import Dict, Tuple

from global_assembly import (
    apply_frame_to_layout,
    assemble_frame_paper,
    build_context,
    initialize_empty_layout,
    save_layout_preview,
)


def export_frame_layout_json(
    frame_layout: Dict[Tuple[int, int], object],
    rows: int,
    cols: int,
    runtime_sec: float,
    out_path: str,
) -> None:
    grid = []
    for r in range(rows):
        row = []
        for c in range(cols):
            p = frame_layout.get((r, c))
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

    payload = {
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "algorithm": "paper_frame_only",
        "runtime_sec": runtime_sec,
        "rows": rows,
        "cols": cols,
        "grid": grid,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def main() -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    workflow_dir = os.path.join(repo_root, "results", "puzzle_cutting")
    EDGE_JSON_DIR = os.path.join(workflow_dir, "piece_edges_json")
    TOPK_JSON_PATH = os.path.join(workflow_dir, "edge_match_scores_json", "edge_match_scores_topk.json")
    ALL_SCORES_JSON_PATH = os.path.join(workflow_dir, "edge_match_scores_json", "edge_match_scores_all.json")
    OUTPUT_DIR = os.path.join(workflow_dir, "global_assembly_results", "paper_frame_test")

    # Optional manual override. Keep None to infer automatically.
    GRID_ROWS = None
    GRID_COLS = None

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    ctx = build_context(
        EDGE_JSON_DIR,
        TOPK_JSON_PATH,
        rows=GRID_ROWS,
        cols=GRID_COLS,
        all_scores_json_path=ALL_SCORES_JSON_PATH,
    )

    t0 = time.perf_counter()
    frame_layout, frame_debug = assemble_frame_paper(ctx)
    runtime = time.perf_counter() - t0

    frame_only_grid = initialize_empty_layout(ctx.rows, ctx.cols)
    apply_frame_to_layout(frame_only_grid, frame_layout)

    preview_path = os.path.join(OUTPUT_DIR, "paper_frame_only_preview.png")
    layout_path = os.path.join(OUTPUT_DIR, "paper_frame_layout.json")
    debug_path = os.path.join(OUTPUT_DIR, "paper_frame_debug.json")

    save_layout_preview(frame_only_grid, ctx, preview_path, tile_size=120)
    export_frame_layout_json(frame_layout, ctx.rows, ctx.cols, runtime, layout_path)

    debug_payload = {
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "algorithm": "paper_frame_only",
        "runtime_sec": runtime,
        "rows": ctx.rows,
        "cols": ctx.cols,
        "frame_piece_count": len(frame_layout),
        "frame_debug": frame_debug,
    }
    with open(debug_path, "w", encoding="utf-8") as f:
        json.dump(debug_payload, f, ensure_ascii=False, indent=2)

    print("Done.")
    print(f"runtime_sec: {runtime:.3f}")
    print(f"frame_count: {len(frame_layout)}")
    print(f"preview: {preview_path}")
    print(f"layout : {layout_path}")
    print(f"debug  : {debug_path}")


if __name__ == "__main__":
    main()
