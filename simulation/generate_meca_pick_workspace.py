#!/usr/bin/env python3
"""
Generate a table-plane pickup workspace for the current Meca500 + suction tool.

The script samples XY points on the table and keeps only those poses for which
the suction TCP can reach both:
- a hover pose above the point
- a near-contact pick pose at the point

The output is a JSON file that can be reused by downstream demo scripts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from test_mujoco_meca_suction import build_mjcf_from_urdf
from test_mujoco_pick_and_place_demo import (
    PIECE_THICKNESS,
    TABLE_Z,
    get_robot_joint_info,
    site_rotmat,
    solve_pose_ik,
)


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent


def repo_path(path: Path) -> str:
    p = path.resolve()
    try:
        return p.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(p)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate table-plane pickup workspace for Meca500 + suction.")
    parser.add_argument(
        "--urdf",
        default=str(SCRIPT_DIR / "assets" / "robot_model" / "meca_suction_mujoco_visual.urdf"),
        help="Robot URDF path.",
    )
    parser.add_argument(
        "--mesh-source",
        choices=("visual", "collision"),
        default="visual",
        help="Prefer which URDF mesh source to render/load.",
    )
    parser.add_argument("--x-min", type=float, default=-0.12, help="Minimum table x.")
    parser.add_argument("--x-max", type=float, default=0.04, help="Maximum table x.")
    parser.add_argument("--x-step", type=float, default=0.02, help="X sampling step.")
    parser.add_argument("--y-min", type=float, default=-0.20, help="Minimum table y.")
    parser.add_argument("--y-max", type=float, default=0.20, help="Maximum table y.")
    parser.add_argument("--y-step", type=float, default=0.02, help="Y sampling step.")
    parser.add_argument(
        "--save-json",
        default=str(SCRIPT_DIR / "assets" / "robot_model" / "meca_pick_workspace.json"),
        help="Output JSON path.",
    )
    return parser.parse_args()


def frange(start: float, stop: float, step: float) -> list[float]:
    vals: list[float] = []
    x = start
    while x <= stop + 1e-9:
        vals.append(round(x, 6))
        x += step
    return vals


def main() -> int:
    args = parse_args()
    urdf_path = Path(args.urdf).resolve()
    if not urdf_path.exists():
        raise FileNotFoundError(f"URDF not found: {urdf_path}")

    xml = build_mjcf_from_urdf(urdf_path, mesh_source=args.mesh_source)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    joint_infos = get_robot_joint_info(model)
    if len(joint_infos) != 6:
        raise RuntimeError(f"Expected 6 robot joints, found {len(joint_infos)}")

    tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "suction_tcp")
    if tcp_id < 0:
        raise RuntimeError("Could not find suction_tcp site.")

    home_q = np.zeros(len(joint_infos), dtype=np.float64)
    for i, info in enumerate(joint_infos):
        data.qpos[int(info["qadr"])] = home_q[i]
    mujoco.mj_forward(model, data)
    desired_rot = site_rotmat(data, tcp_id)

    xs = frange(args.x_min, args.x_max, args.x_step)
    ys = frange(args.y_min, args.y_max, args.y_step)

    reachable: list[dict] = []
    for x in xs:
        for y in ys:
            piece_pos = np.asarray([x, y, TABLE_Z + 0.5 * PIECE_THICKNESS], dtype=np.float64)
            hover_target = piece_pos + np.asarray([0.0, 0.0, 0.085], dtype=np.float64)
            pick_target = piece_pos + np.asarray([0.0, 0.0, 0.003], dtype=np.float64)
            try:
                hover_sol = solve_pose_ik(model, data, joint_infos, tcp_id, home_q, hover_target, desired_rot)
                pick_sol = solve_pose_ik(model, data, joint_infos, tcp_id, hover_sol.q, pick_target, desired_rot)
                reachable.append(
                    {
                        "x": x,
                        "y": y,
                        "hover_pos_err": hover_sol.pos_err,
                        "hover_rot_err": hover_sol.rot_err,
                        "pick_pos_err": pick_sol.pos_err,
                        "pick_rot_err": pick_sol.rot_err,
                    }
                )
            except RuntimeError:
                continue

    out = {
        "urdf": repo_path(urdf_path),
        "mesh_source": args.mesh_source,
        "table_z": TABLE_Z,
        "piece_thickness": PIECE_THICKNESS,
        "x_range": [args.x_min, args.x_max, args.x_step],
        "y_range": [args.y_min, args.y_max, args.y_step],
        "num_reachable": len(reachable),
        "reachable_points": reachable,
    }

    out_path = Path(args.save_json).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"Saved workspace: {out_path}")
    print(f"Reachable pickup points: {len(reachable)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
