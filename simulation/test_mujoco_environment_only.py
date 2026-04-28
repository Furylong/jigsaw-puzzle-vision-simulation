#!/usr/bin/env python3
"""
Visualize only the imported meca_ws environment in MuJoCo.

This isolates the environment geometry from the dual-robot demo so the viewer
camera can be set specifically for the breadboard / rail structure.
"""

from __future__ import annotations

import argparse
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from test_mujoco_pick_and_place_demo import ENV_ROOT_POS, append_environment_visuals


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize only the imported environment in MuJoCo.")
    parser.add_argument(
        "--environment-urdf",
        default=r".\assets\environment_model\environment.urdf",
        help="Environment URDF path.",
    )
    parser.add_argument(
        "--save-xml",
        default=r".\assets\environment_model\_debug_environment_only.xml",
        help="Path to save generated MJCF XML.",
    )
    parser.add_argument("--headless", action="store_true", help="Run without interactive viewer.")
    return parser.parse_args()


def build_environment_only_mjcf(environment_urdf: Path) -> str:
    root = ET.Element("mujoco", model="environment_only")
    ET.SubElement(root, "compiler", angle="radian", coordinate="local")
    ET.SubElement(root, "option", timestep="0.002", gravity="0 0 0", iterations="80")
    ET.SubElement(root, "size", njmax="2000", nconmax="4000")

    asset = ET.SubElement(root, "asset")
    ET.SubElement(
        asset,
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1="0.88 0.92 0.98",
        rgb2="0.62 0.70 0.82",
        width="256",
        height="256",
    )

    worldbody = ET.SubElement(root, "worldbody")
    ET.SubElement(
        worldbody,
        "light",
        name="light0",
        pos="0 0 2.2",
        dir="0 0 -1",
        directional="true",
    )
    ET.SubElement(
        worldbody,
        "geom",
        name="floor",
        type="plane",
        pos="0 0 -0.03",
        size="2 2 0.1",
        rgba="0.90 0.91 0.93 1",
        contype="0",
        conaffinity="0",
    )

    append_environment_visuals(asset, worldbody, environment_urdf, ENV_ROOT_POS)
    return ET.tostring(root, encoding="unicode")


def make_environment_camera() -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.lookat[:] = np.asarray([0.02, 0.02, 0.20], dtype=np.float64)
    cam.distance = 1.55
    cam.azimuth = 128.0
    cam.elevation = -18.0
    return cam


def main() -> int:
    args = parse_args()
    environment_urdf = Path(args.environment_urdf).resolve()
    if not environment_urdf.exists():
        raise FileNotFoundError(f"Environment URDF not found: {environment_urdf}")

    xml = build_environment_only_mjcf(environment_urdf)
    save_xml = Path(args.save_xml).resolve()
    save_xml.parent.mkdir(parents=True, exist_ok=True)
    save_xml.write_text(xml, encoding="utf-8")
    print(f"Generated MJCF: {save_xml}")

    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    if args.headless:
        env_root_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "env__world")
        if env_root_id >= 0:
            env_pos = np.asarray(data.xpos[env_root_id], dtype=np.float64)
            print(f"env__world xyz: {env_pos[0]:.6f} {env_pos[1]:.6f} {env_pos[2]:.6f}")
        print("Headless environment-only run complete.")
        return 0

    try:
        import mujoco.viewer as viewer
    except Exception as e:
        raise RuntimeError(f"MuJoCo viewer unavailable: {e}") from e

    cam = make_environment_camera()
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

    print("Environment-only viewer run complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
