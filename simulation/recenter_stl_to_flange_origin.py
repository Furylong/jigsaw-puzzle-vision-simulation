#!/usr/bin/env python3
"""
Recenter STL meshes so the flange mounting point becomes the origin.

Non-destructive by default: writes new *_flange_origin.STL files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh


def recenter_one(src: Path, origin_xyz: np.ndarray, out_path: Path) -> dict:
    mesh = trimesh.load_mesh(str(src), process=False)
    mesh.vertices = mesh.vertices - origin_xyz[None, :]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(out_path))

    chk = trimesh.load_mesh(str(out_path), process=True)
    return {
        "source": str(src.resolve()),
        "output": str(out_path.resolve()),
        "faces": int(len(chk.faces)),
        "vertices": int(len(chk.vertices)),
        "is_watertight": bool(chk.is_watertight),
        "is_winding_consistent": bool(chk.is_winding_consistent),
        "bounds_min": [float(x) for x in chk.bounds[0].tolist()],
        "bounds_max": [float(x) for x in chk.bounds[1].tolist()],
        "extents": [float(x) for x in chk.extents.tolist()],
        "center_of_bounds": [float(x) for x in chk.bounds.mean(axis=0).tolist()],
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Recenter suction STL meshes to flange origin.")
    p.add_argument(
        "--model-dir",
        default=r".\assets\robot_model\meshes",
        help="Directory containing suction_tool_visual.STL and suction_tool_collision.STL",
    )
    p.add_argument(
        "--origin",
        nargs=3,
        type=float,
        default=[559.052, 689.698, 641.471],
        help="Flange origin in current STL coordinates (same units as STL, likely mm).",
    )
    p.add_argument(
        "--visual-name",
        default="suction_tool_visual.STL",
    )
    p.add_argument(
        "--collision-name",
        default="suction_tool_collision.STL",
    )
    p.add_argument(
        "--suffix",
        default="_flange_origin",
        help="Suffix for output filenames.",
    )
    args = p.parse_args()

    model_dir = Path(args.model_dir).resolve()
    v_src = model_dir / args.visual_name
    c_src = model_dir / args.collision_name
    if not v_src.exists():
        raise FileNotFoundError(f"Missing visual STL: {v_src}")
    if not c_src.exists():
        raise FileNotFoundError(f"Missing collision STL: {c_src}")

    origin = np.asarray(args.origin, dtype=np.float64)
    v_out = model_dir / f"{v_src.stem}{args.suffix}{v_src.suffix}"
    c_out = model_dir / f"{c_src.stem}{args.suffix}{c_src.suffix}"

    v_rec = recenter_one(v_src, origin, v_out)
    c_rec = recenter_one(c_src, origin, c_out)

    report = {
        "origin_used": [float(x) for x in origin.tolist()],
        "items": [v_rec, c_rec],
    }
    rep_path = model_dir / "recenter_report.json"
    with rep_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"visual_out   : {v_out}")
    print(f"collision_out: {c_out}")
    print(f"report       : {rep_path}")
    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
