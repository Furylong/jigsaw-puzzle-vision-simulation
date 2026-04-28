#!/usr/bin/env python3
"""
Utilities for placing an Intel RealSense D435i model in MuJoCo.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


# Official D435/D435i body dimensions and nominal frame offsets adapted from
# IntelRealSense/realsense-ros `realsense2_description/urdf/_d435.urdf.xacro`.
D435I_CAM_WIDTH = 0.090
D435I_CAM_HEIGHT = 0.025
D435I_CAM_DEPTH = 0.02505
D435I_MOUNT_FROM_CENTER = 0.0149
D435I_GLASS_TO_FRONT = 0.0001
D435I_ZERO_DEPTH_TO_GLASS = 0.0042
D435I_DEPTH_TO_COLOR = 0.015
D435I_DEPTH_TO_INFRA2 = -0.050
D435I_DEPTH_FROM_FRONT = D435I_ZERO_DEPTH_TO_GLASS + D435I_GLASS_TO_FRONT
D435I_DEPTH_BEHIND_FRONT = 0.5 * D435I_CAM_DEPTH - D435I_DEPTH_FROM_FRONT

# Mount the camera directly under the middle rail so the top housing face
# touches the rail underside, with the depth optical origin at the nominal
# RealSense depth frame location inside the housing.
D435I_RECOMMENDED_POS = np.asarray(
    [0.0, -0.0125, 1.125 - 0.0125 - 0.5 * D435I_CAM_HEIGHT],
    dtype=np.float64,
)
D435I_TABLE_Z = 0.0
D435I_COLOR_HFOV_DEG = 69.4
D435I_COLOR_VFOV_DEG = 42.5
D435I_DEPTH_HFOV_DEG = 87.0
D435I_DEPTH_VFOV_DEG = 58.0
D435I_COLOR_MODE = {"width": 1280, "height": 720, "fps": 30}
D435I_DEPTH_MODE = {"width": 848, "height": 480, "fps": 30}
D435I_BODY_QUAT = np.asarray([0.707106781, 0.0, 0.0, 0.707106781], dtype=np.float64)

_TOP_RAIL_Z = 1.125
_TOP_RAIL_HALF_Y = 0.1875
_TOP_RAIL_BAR_HALF = 0.0125
_D435I_VISUAL_MESH_NAME = "d435i_visual_mesh"
_D435I_VISUAL_MESH_PATH = (
    Path(__file__).resolve().parent / "assets" / "robot_model" / "camera_model" / "d435_visual_v2_binary.stl"
)
# The updated STEP mesh uses x=long axis, y=short axis, z=front-to-back depth with
# the front plate near z=0 and the back shell near z=24 mm. Rotate it so depth points
# along local -z, then shift it so the housing is centered around the camera body frame.
_D435I_VISUAL_OFFSET = np.asarray(
    [0.000020948, 0.0, 0.011950000],
    dtype=np.float64,
)
_D435I_VISUAL_QUAT = np.asarray([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
_D435I_COLOR_FRAME_OFFSET = np.asarray([D435I_DEPTH_TO_COLOR, 0.0, 0.0], dtype=np.float64)
_D435I_COLOR_LENS_ORIGIN = _D435I_COLOR_FRAME_OFFSET + np.asarray([0.0, 0.0, -D435I_DEPTH_BEHIND_FRONT], dtype=np.float64)
_D435I_BOTTOM_SCREW_OFFSET = np.asarray(
    [-0.0175, 0.0106, -0.5 * D435I_CAM_HEIGHT],
    dtype=np.float64,
)
_D435I_FRONT_GLASS_CENTER = np.asarray([0.010, -0.0076, -D435I_DEPTH_BEHIND_FRONT + 0.00035], dtype=np.float64)
_D435I_FRONT_GLASS_HALF_SIZE = np.asarray([0.018, 0.0016, 0.0060], dtype=np.float64)


def footprint_size(depth: float, hfov_deg: float, vfov_deg: float) -> tuple[float, float]:
    width = 2.0 * depth * math.tan(math.radians(hfov_deg * 0.5))
    height = 2.0 * depth * math.tan(math.radians(vfov_deg * 0.5))
    return width, height


def append_d435i_visual(
    asset: ET.Element,
    worldbody: ET.Element,
    pos: np.ndarray = D435I_RECOMMENDED_POS,
    color_hfov_deg: float = D435I_COLOR_HFOV_DEG,
    color_vfov_deg: float = D435I_COLOR_VFOV_DEG,
    depth_hfov_deg: float = D435I_DEPTH_HFOV_DEG,
    depth_vfov_deg: float = D435I_DEPTH_VFOV_DEG,
    table_z: float = D435I_TABLE_Z,
    color_mode: dict[str, int] | None = None,
    depth_mode: dict[str, int] | None = None,
) -> dict[str, float]:
    if color_mode is None:
        color_mode = D435I_COLOR_MODE
    if depth_mode is None:
        depth_mode = D435I_DEPTH_MODE
    depth_to_table = float(pos[2] - table_z)
    color_origin = _D435I_COLOR_FRAME_OFFSET
    color_width, color_height = footprint_size(depth_to_table, color_hfov_deg, color_vfov_deg)
    depth_width, depth_height = footprint_size(depth_to_table, depth_hfov_deg, depth_vfov_deg)

    if asset.find(f"./mesh[@name='{_D435I_VISUAL_MESH_NAME}']") is None:
        ET.SubElement(
            asset,
            "mesh",
            name=_D435I_VISUAL_MESH_NAME,
            file=_D435I_VISUAL_MESH_PATH.resolve().as_posix(),
            scale="0.001 0.001 0.001",
        )

    camera_body = ET.SubElement(
        worldbody,
        "body",
        name="d435i_body",
        pos=f"{pos[0]:.9f} {pos[1]:.9f} {pos[2]:.9f}",
        quat=(
            f"{D435I_BODY_QUAT[0]:.9f} {D435I_BODY_QUAT[1]:.9f} "
            f"{D435I_BODY_QUAT[2]:.9f} {D435I_BODY_QUAT[3]:.9f}"
        ),
    )
    ET.SubElement(
        camera_body,
        "geom",
        name="d435i_visual",
        type="mesh",
        mesh=_D435I_VISUAL_MESH_NAME,
        pos=(
            f"{_D435I_VISUAL_OFFSET[0]:.9f} "
            f"{_D435I_VISUAL_OFFSET[1]:.9f} "
            f"{_D435I_VISUAL_OFFSET[2]:.9f}"
        ),
        quat=(
            f"{_D435I_VISUAL_QUAT[0]:.9f} "
            f"{_D435I_VISUAL_QUAT[1]:.9f} "
            f"{_D435I_VISUAL_QUAT[2]:.9f} "
            f"{_D435I_VISUAL_QUAT[3]:.9f}"
        ),
        rgba="0.58 0.61 0.66 1",
        contype="0",
        conaffinity="0",
        group="1",
    )
    ET.SubElement(
        camera_body,
        "geom",
        name="d435i_front_glass",
        type="box",
        pos=(
            f"{_D435I_FRONT_GLASS_CENTER[0]:.9f} "
            f"{_D435I_FRONT_GLASS_CENTER[1]:.9f} "
            f"{_D435I_FRONT_GLASS_CENTER[2]:.9f}"
        ),
        size=(
            f"{_D435I_FRONT_GLASS_HALF_SIZE[0]:.9f} "
            f"{_D435I_FRONT_GLASS_HALF_SIZE[1]:.9f} "
            f"{_D435I_FRONT_GLASS_HALF_SIZE[2]:.9f}"
        ),
        rgba="0.10 0.11 0.13 0.24",
        contype="0",
        conaffinity="0",
        group="1",
    )
    ET.SubElement(
        camera_body,
        "geom",
        name="d435i_rgb_window",
        type="cylinder",
        pos=f"{_D435I_COLOR_LENS_ORIGIN[0]:.9f} {-0.0006:.9f} {_D435I_COLOR_LENS_ORIGIN[2]:.9f}",
        quat="0.707106781 0 0.707106781 0",
        size="0.004800000 0.000550000",
        rgba="0.20 0.32 0.55 0.78",
        contype="0",
        conaffinity="0",
        group="1",
    )

    ET.SubElement(
        camera_body,
        "site",
        name="d435i_camera_link",
        type="sphere",
        size="0.0015",
        rgba="0.85 0.20 0.20 0.18",
    )
    ET.SubElement(
        camera_body,
        "site",
        name="d435i_bottom_screw_frame",
        pos=(
            f"{_D435I_BOTTOM_SCREW_OFFSET[0]:.9f} "
            f"{_D435I_BOTTOM_SCREW_OFFSET[1]:.9f} "
            f"{_D435I_BOTTOM_SCREW_OFFSET[2]:.9f}"
        ),
        type="sphere",
        size="0.0015",
        rgba="0.90 0.85 0.25 0.18",
    )
    ET.SubElement(
        camera_body,
        "site",
        name="d435i_color_frame",
        pos=(
            f"{color_origin[0]:.9f} "
            f"{color_origin[1]:.9f} "
            f"{color_origin[2]:.9f}"
        ),
        type="sphere",
        size="0.0015",
        rgba="0.95 0.55 0.20 0.18",
    )
    ET.SubElement(
        camera_body,
        "site",
        name="d435i_color_lens_origin",
        pos=(
            f"{_D435I_COLOR_LENS_ORIGIN[0]:.9f} "
            f"{_D435I_COLOR_LENS_ORIGIN[1]:.9f} "
            f"{_D435I_COLOR_LENS_ORIGIN[2]:.9f}"
        ),
        type="sphere",
        size="0.0015",
        rgba="0.20 0.55 0.95 0.10",
    )
    ET.SubElement(
        camera_body,
        "site",
        name="d435i_color_optical_frame",
        pos=(
            f"{color_origin[0]:.9f} "
            f"{color_origin[1]:.9f} "
            f"{color_origin[2]:.9f}"
        ),
        quat="1 0 0 0",
        type="sphere",
        size="0.0020",
        rgba="0.95 0.35 0.20 0.22",
    )
    ET.SubElement(
        camera_body,
        "site",
        name="d435i_depth_optical_frame",
        pos="0 0 0",
        quat="1 0 0 0",
        type="sphere",
        size="0.0020",
        rgba="0.20 0.55 0.95 0.22",
    )
    ET.SubElement(
        camera_body,
        "camera",
        name="d435i_color_camera",
        pos=(
            f"{_D435I_COLOR_LENS_ORIGIN[0]:.9f} "
            f"{_D435I_COLOR_LENS_ORIGIN[1]:.9f} "
            f"{_D435I_COLOR_LENS_ORIGIN[2]:.9f}"
        ),
        quat="1 0 0 0",
        fovy=f"{color_vfov_deg:.6f}",
    )
    ET.SubElement(
        camera_body,
        "camera",
        name="d435i_depth_camera",
        pos="0 0 0",
        quat="1 0 0 0",
        fovy=f"{depth_vfov_deg:.6f}",
    )

    ET.SubElement(
        camera_body,
        "geom",
        name="d435i_color_footprint",
        type="box",
        pos=f"{color_origin[0]:.9f} {color_origin[1]:.9f} {-depth_to_table:.9f}",
        size=f"{0.5 * color_width:.9f} {0.5 * color_height:.9f} 0.0008",
        rgba="0.90 0.35 0.15 0.12",
        contype="0",
        conaffinity="0",
        group="1",
    )
    ET.SubElement(
        camera_body,
        "geom",
        name="d435i_depth_footprint",
        type="box",
        pos=f"0 0 {-depth_to_table:.9f}",
        size=f"{0.5 * depth_width:.9f} {0.5 * depth_height:.9f} 0.0004",
        rgba="0.15 0.55 0.95 0.08",
        contype="0",
        conaffinity="0",
        group="1",
    )

    color_corners = [
        (-0.5 * color_width, -0.5 * color_height, -depth_to_table),
        (-0.5 * color_width, 0.5 * color_height, -depth_to_table),
        (0.5 * color_width, -0.5 * color_height, -depth_to_table),
        (0.5 * color_width, 0.5 * color_height, -depth_to_table),
    ]
    for idx, corner in enumerate(color_corners, start=1):
        ET.SubElement(
            camera_body,
            "geom",
            name=f"d435i_color_frustum_{idx}",
            type="capsule",
            fromto=(
                f"{_D435I_COLOR_LENS_ORIGIN[0]:.9f} "
                f"{_D435I_COLOR_LENS_ORIGIN[1]:.9f} "
                f"{_D435I_COLOR_LENS_ORIGIN[2]:.9f} "
                f"{color_origin[0] + corner[0]:.9f} "
                f"{color_origin[1] + corner[1]:.9f} "
                f"{color_origin[2] + corner[2]:.9f}"
            ),
            size="0.0012",
            rgba="0.90 0.35 0.15 0.18",
            contype="0",
            conaffinity="0",
            group="1",
        )

    # Add a single center rail and mount the camera directly under it.
    ET.SubElement(
        worldbody,
        "geom",
        name="d435i_top_center_rail",
        type="box",
        pos=f"0.000000000 {-0.0125:.9f} {_TOP_RAIL_Z:.9f}",
        size=f"{_TOP_RAIL_BAR_HALF:.9f} {_TOP_RAIL_HALF_Y:.9f} {_TOP_RAIL_BAR_HALF:.9f}",
        rgba="0.32 0.35 0.40 1",
        contype="0",
        conaffinity="0",
        group="1",
    )

    return {
        "camera_x": float(pos[0]),
        "camera_y": float(pos[1]),
        "camera_z": float(pos[2]),
        "color_width_m": float(color_width),
        "color_height_m": float(color_height),
        "depth_width_m": float(depth_width),
        "depth_height_m": float(depth_height),
        "color_width_px": float(color_mode["width"]),
        "color_height_px": float(color_mode["height"]),
        "depth_width_px": float(depth_mode["width"]),
        "depth_height_px": float(depth_mode["height"]),
        "fps": float(color_mode["fps"]),
    }


def make_d435i_overview_camera():
    import mujoco

    cam = mujoco.MjvCamera()
    cam.lookat[:] = np.asarray([0.0, 0.0, 0.48], dtype=np.float64)
    cam.distance = 1.95
    cam.azimuth = 132.0
    cam.elevation = -28.0
    return cam
