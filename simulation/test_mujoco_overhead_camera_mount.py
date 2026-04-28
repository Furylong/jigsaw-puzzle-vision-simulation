#!/usr/bin/env python3
"""
Visualize a recommended overhead RGB-D camera mount in the current dual-arm scene.

The camera is shown as:
- a compact housing body
- a downward-facing optical axis
- a projected RGB footprint on the work plane
- frustum edge markers
- a raised secondary rectangular frame mounted on the main top bars
"""

from __future__ import annotations

import argparse
import math
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from d435i_camera_utils import (
    append_d435i_visual,
    make_d435i_overview_camera,
)
from d435i_pose_config import (
    DEFAULT_D435I_POSE_CONFIG_PATH,
    camera_append_kwargs_from_config,
    color_mode_from_config,
    depth_mode_from_config,
    load_d435i_pose_config,
)
from test_mujoco_pick_and_place_demo import build_scene_xml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize a recommended top-down RGB-D camera mount.")
    parser.add_argument(
        "--urdf",
        default=r".\assets\robot_model\meca_suction_mujoco_visual.urdf",
        help="Robot URDF path.",
    )
    parser.add_argument(
        "--environment-urdf",
        default=r".\assets\environment_model\environment.urdf",
        help="Environment URDF path.",
    )
    parser.add_argument(
        "--save-xml",
        default=r".\assets\robot_model\_debug_overhead_camera_mount.xml",
        help="Path to save generated MJCF XML.",
    )
    parser.add_argument(
        "--camera-config",
        default=str(DEFAULT_D435I_POSE_CONFIG_PATH),
        help="Path to the JSON camera pose/config file.",
    )
    parser.add_argument("--headless", action="store_true", help="Run without interactive viewer.")
    return parser.parse_args()
def main() -> int:
    args = parse_args()
    camera_config = load_d435i_pose_config(Path(args.camera_config).resolve())
    color_mode = color_mode_from_config(camera_config)
    depth_mode = depth_mode_from_config(camera_config)
    scene_xml = build_scene_xml(
        urdf_path=Path(args.urdf).resolve(),
        mesh_source="visual",
        selected=[],
        target_piece={"piece_id": "dummy"},
        placements={"dummy": (0.0, 0.0, 0.0)},
        environment_urdf=Path(args.environment_urdf).resolve(),
        include_d435i_camera=False,
        camera_config=camera_config,
    )
    root = ET.fromstring(scene_xml)
    asset = root.find("asset")
    worldbody = root.find("worldbody")
    if asset is None or worldbody is None:
        raise RuntimeError("Scene MJCF missing asset/worldbody.")
    info = append_d435i_visual(asset, worldbody, **camera_append_kwargs_from_config(camera_config))
    scene_xml = ET.tostring(root, encoding="unicode")

    save_xml = Path(args.save_xml).resolve()
    save_xml.parent.mkdir(parents=True, exist_ok=True)
    save_xml.write_text(scene_xml, encoding="utf-8")
    print(f"Generated MJCF: {save_xml}")
    print(
        "Recommended optical center xyz: "
        f"{camera_config['camera_mount']['body_origin_world_xyz_m'][0]:.4f} "
        f"{camera_config['camera_mount']['body_origin_world_xyz_m'][1]:.4f} "
        f"{camera_config['camera_mount']['body_origin_world_xyz_m'][2]:.4f} m"
    )
    print(
        f"D435i RGB {color_mode['width']}x{color_mode['height']} @ {color_mode['fps']} fps, "
        f"Depth {depth_mode['width']}x{depth_mode['height']} @ {depth_mode['fps']} fps"
    )
    print(
        f"Projected RGB footprint on table: {info['color_width_m']:.3f} m x {info['color_height_m']:.3f} m; "
        f"Depth footprint: {info['depth_width_m']:.3f} m x {info['depth_height_m']:.3f} m"
    )

    model = mujoco.MjModel.from_xml_string(scene_xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    if args.headless:
        print("Headless camera-mount visualization complete.")
        return 0

    try:
        import mujoco.viewer as viewer
    except Exception as e:
        raise RuntimeError(f"MuJoCo viewer unavailable: {e}") from e

    cam = make_d435i_overview_camera()
    with viewer.launch_passive(model, data) as v:
        v.cam.lookat[:] = cam.lookat
        v.cam.distance = cam.distance
        v.cam.azimuth = cam.azimuth
        v.cam.elevation = cam.elevation
        start = time.time()
        while v.is_running():
            mujoco.mj_forward(model, data)
            v.sync()
            time.sleep(model.opt.timestep)
            if (time.time() - start) > 120.0:
                break

    print("Camera-mount viewer run complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
