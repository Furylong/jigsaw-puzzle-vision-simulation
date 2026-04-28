#!/usr/bin/env python3
"""
Centralized JSON-backed D435 pose/config utilities.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from d435i_camera_utils import (
    D435I_BODY_QUAT,
    D435I_COLOR_HFOV_DEG,
    D435I_COLOR_MODE,
    D435I_COLOR_VFOV_DEG,
    D435I_DEPTH_BEHIND_FRONT,
    D435I_DEPTH_HFOV_DEG,
    D435I_DEPTH_MODE,
    D435I_DEPTH_TO_COLOR,
    D435I_DEPTH_VFOV_DEG,
    D435I_RECOMMENDED_POS,
    D435I_TABLE_Z,
)


DEFAULT_D435I_POSE_CONFIG_PATH = (
    Path(__file__).resolve().parent / "assets" / "robot_model" / "d435i_pose_config.json"
)
LEFT_ROBOT_BASE_WORLD_XYZ = np.asarray([-0.25, 0.0, 0.0], dtype=np.float64)
RIGHT_ROBOT_BASE_WORLD_XYZ = np.asarray([0.25, 0.0, 0.0], dtype=np.float64)
_DEPTH_OPTICAL_LOCAL = np.zeros(3, dtype=np.float64)
_COLOR_OPTICAL_LOCAL = np.asarray([D435I_DEPTH_TO_COLOR, 0.0, 0.0], dtype=np.float64)
_COLOR_LENS_LOCAL = _COLOR_OPTICAL_LOCAL + np.asarray(
    [0.0, 0.0, -D435I_DEPTH_BEHIND_FRONT],
    dtype=np.float64,
)


def _quat_to_rotmat_wxyz(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = quat
    return np.asarray(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _world_point(body_pos: np.ndarray, body_rot: np.ndarray, local_point: np.ndarray) -> np.ndarray:
    return body_pos + body_rot @ local_point


def compute_d435i_pose_config() -> dict:
    body_pos = np.asarray(D435I_RECOMMENDED_POS, dtype=np.float64)
    body_quat = np.asarray(D435I_BODY_QUAT, dtype=np.float64)
    body_rot = _quat_to_rotmat_wxyz(body_quat)

    depth_optical_world = _world_point(body_pos, body_rot, _DEPTH_OPTICAL_LOCAL)
    rgb_optical_frame_world = _world_point(body_pos, body_rot, _COLOR_OPTICAL_LOCAL)
    rgb_lens_world = _world_point(body_pos, body_rot, _COLOR_LENS_LOCAL)
    optical_axis_world = body_rot @ np.asarray([0.0, 0.0, -1.0], dtype=np.float64)
    camera_right_world = body_rot @ np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
    camera_down_image_world = body_rot @ np.asarray([0.0, -1.0, 0.0], dtype=np.float64)

    return {
        "world_frame": "simulation_world",
        "table_plane_z_m": float(D435I_TABLE_Z),
        "camera_mount": {
            "body_origin_world_xyz_m": body_pos.tolist(),
            "body_quaternion_wxyz": body_quat.tolist(),
            "body_rotation_matrix": body_rot.tolist(),
        },
        "modes": {
            "color": {
                "width_px": int(D435I_COLOR_MODE["width"]),
                "height_px": int(D435I_COLOR_MODE["height"]),
                "fps": int(D435I_COLOR_MODE["fps"]),
                "hfov_deg": float(D435I_COLOR_HFOV_DEG),
                "vfov_deg": float(D435I_COLOR_VFOV_DEG),
            },
            "depth": {
                "width_px": int(D435I_DEPTH_MODE["width"]),
                "height_px": int(D435I_DEPTH_MODE["height"]),
                "fps": int(D435I_DEPTH_MODE["fps"]),
                "hfov_deg": float(D435I_DEPTH_HFOV_DEG),
                "vfov_deg": float(D435I_DEPTH_VFOV_DEG),
            },
        },
        "frames": {
            "depth_optical_world_xyz_m": depth_optical_world.tolist(),
            "rgb_optical_frame_world_xyz_m": rgb_optical_frame_world.tolist(),
            "rgb_lens_world_xyz_m": rgb_lens_world.tolist(),
            "rgb_optical_world_xyz_m": rgb_lens_world.tolist(),
            "optical_axis_world": optical_axis_world.tolist(),
            "camera_right_world": camera_right_world.tolist(),
            "camera_down_image_world": camera_down_image_world.tolist(),
        },
        "distances": {
            "depth_optical_to_table_m": float(depth_optical_world[2] - D435I_TABLE_Z),
            "rgb_optical_frame_to_table_m": float(rgb_optical_frame_world[2] - D435I_TABLE_Z),
            "rgb_lens_to_table_m": float(rgb_lens_world[2] - D435I_TABLE_Z),
            "rgb_optical_to_table_m": float(rgb_lens_world[2] - D435I_TABLE_Z),
        },
        "robot_frames": {
            "left_robot_base_world_xyz_m": LEFT_ROBOT_BASE_WORLD_XYZ.tolist(),
            "right_robot_base_world_xyz_m": RIGHT_ROBOT_BASE_WORLD_XYZ.tolist(),
            "rgb_lens_in_left_robot_world_xyz_m": (rgb_lens_world - LEFT_ROBOT_BASE_WORLD_XYZ).tolist(),
            "rgb_optical_in_left_robot_world_xyz_m": (rgb_lens_world - LEFT_ROBOT_BASE_WORLD_XYZ).tolist(),
            "depth_optical_in_left_robot_world_xyz_m": (depth_optical_world - LEFT_ROBOT_BASE_WORLD_XYZ).tolist(),
        },
    }


def write_d435i_pose_config(path: Path | None = None) -> Path:
    config_path = Path(path) if path is not None else DEFAULT_D435I_POSE_CONFIG_PATH
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config = compute_d435i_pose_config()
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return config_path


def load_d435i_pose_config(path: Path | None = None, create_if_missing: bool = True) -> dict:
    config_path = Path(path) if path is not None else DEFAULT_D435I_POSE_CONFIG_PATH
    if not config_path.exists():
        if not create_if_missing:
            raise FileNotFoundError(f"D435 pose config not found: {config_path}")
        write_d435i_pose_config(config_path)
    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def color_mode_from_config(config: dict) -> dict[str, int]:
    color = config["modes"]["color"]
    return {
        "width": int(color["width_px"]),
        "height": int(color["height_px"]),
        "fps": int(color["fps"]),
    }


def depth_mode_from_config(config: dict) -> dict[str, int]:
    depth = config["modes"]["depth"]
    return {
        "width": int(depth["width_px"]),
        "height": int(depth["height_px"]),
        "fps": int(depth["fps"]),
    }


def camera_append_kwargs_from_config(config: dict) -> dict:
    color = config["modes"]["color"]
    depth = config["modes"]["depth"]
    return {
        "pos": np.asarray(config["camera_mount"]["body_origin_world_xyz_m"], dtype=np.float64),
        "color_hfov_deg": float(color["hfov_deg"]),
        "color_vfov_deg": float(color["vfov_deg"]),
        "depth_hfov_deg": float(depth["hfov_deg"]),
        "depth_vfov_deg": float(depth["vfov_deg"]),
        "table_z": float(config["table_plane_z_m"]),
        "color_mode": color_mode_from_config(config),
        "depth_mode": depth_mode_from_config(config),
    }
