#!/usr/bin/env python3
"""
Camera geometry helpers for projecting image pixels to the shared world frame.
"""

from __future__ import annotations

import math

import numpy as np


def intrinsics_from_config(config: dict, stream: str = "color") -> dict[str, float]:
    mode = config["modes"][stream]
    width = float(mode["width_px"])
    height = float(mode["height_px"])
    hfov = float(mode["hfov_deg"])
    vfov = float(mode["vfov_deg"])
    fx = 0.5 * width / math.tan(math.radians(0.5 * hfov))
    fy = 0.5 * height / math.tan(math.radians(0.5 * vfov))
    cx = 0.5 * (width - 1.0)
    cy = 0.5 * (height - 1.0)
    return {
        "width_px": width,
        "height_px": height,
        "hfov_deg": hfov,
        "vfov_deg": vfov,
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
    }


def pixel_to_world_on_plane(
    pixel_uv: tuple[float, float],
    config: dict,
    plane_z_m: float,
    stream: str = "color",
) -> np.ndarray:
    intr = intrinsics_from_config(config, stream=stream)
    u, v = float(pixel_uv[0]), float(pixel_uv[1])

    if stream == "color":
        origin = np.asarray(config["frames"]["rgb_lens_world_xyz_m"], dtype=np.float64)
    elif stream == "depth":
        origin = np.asarray(config["frames"]["depth_optical_world_xyz_m"], dtype=np.float64)
    else:
        raise ValueError(f"Unsupported stream: {stream}")

    camera_right_world = np.asarray(config["frames"]["camera_right_world"], dtype=np.float64)
    camera_down_world = np.asarray(config["frames"]["camera_down_image_world"], dtype=np.float64)
    optical_axis_world = np.asarray(config["frames"]["optical_axis_world"], dtype=np.float64)

    x = (u - intr["cx"]) / intr["fx"]
    y = (v - intr["cy"]) / intr["fy"]
    ray_dir = optical_axis_world + x * camera_right_world + y * camera_down_world
    ray_dir = ray_dir / np.linalg.norm(ray_dir)

    if abs(ray_dir[2]) < 1e-9:
        raise RuntimeError("Camera ray is parallel to the target plane.")

    t = (plane_z_m - origin[2]) / ray_dir[2]
    if t <= 0.0:
        raise RuntimeError("Plane intersection lies behind the camera.")

    return origin + t * ray_dir
