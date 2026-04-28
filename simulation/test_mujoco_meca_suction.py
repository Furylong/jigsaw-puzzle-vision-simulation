#!/usr/bin/env python3
"""
Visual sanity test for Meca500 + suction tool in MuJoCo.

This script reads a URDF (default: assets/robot_model/meca_suction.urdf),
builds a lightweight MJCF model (using STL/OBJ meshes), and launches MuJoCo
viewer so you can inspect:
1) robot link chain placement
2) suction tool mounting pose
3) TCP marker position
"""

from __future__ import annotations

import argparse
import math
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np


SUPPORTED_MESH_EXT = {".stl", ".obj", ".msh"}
SUCTION_CONTACT_RADIUS = 0.0022


def parse_xyz(s: str | None, default=(0.0, 0.0, 0.0)) -> np.ndarray:
    if not s:
        return np.asarray(default, dtype=np.float64)
    vals = [float(x) for x in s.strip().split()]
    if len(vals) != 3:
        return np.asarray(default, dtype=np.float64)
    return np.asarray(vals, dtype=np.float64)


def parse_rpy(s: str | None, default=(0.0, 0.0, 0.0)) -> np.ndarray:
    return parse_xyz(s, default=default)


def rpy_to_quat_wxyz(rpy: np.ndarray) -> np.ndarray:
    r, p, y = rpy.tolist()
    cr = math.cos(r * 0.5)
    sr = math.sin(r * 0.5)
    cp = math.cos(p * 0.5)
    sp = math.sin(p * 0.5)
    cy = math.cos(y * 0.5)
    sy = math.sin(y * 0.5)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    yv = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return np.asarray([w, x, yv, z], dtype=np.float64)


def load_urdf(urdf_path: Path) -> tuple[dict, list[dict]]:
    root = ET.parse(str(urdf_path)).getroot()
    links = {}
    for l in root.findall("link"):
        lname = l.get("name", "")
        links[lname] = {"visual": [], "collision": []}

        for key in ("visual", "collision"):
            for node in l.findall(key):
                origin = node.find("origin")
                xyz = parse_xyz(origin.get("xyz") if origin is not None else None)
                rpy = parse_rpy(origin.get("rpy") if origin is not None else None)
                geom = node.find("geometry")
                if geom is None:
                    continue
                mesh = geom.find("mesh")
                if mesh is None:
                    continue
                fname = mesh.get("filename", "")
                scale = parse_xyz(mesh.get("scale"), default=(1.0, 1.0, 1.0))
                links[lname][key].append(
                    {
                        "filename": fname,
                        "xyz": xyz,
                        "rpy": rpy,
                        "scale": scale,
                    }
                )

    joints = []
    for j in root.findall("joint"):
        jname = j.get("name", "")
        jtype = j.get("type", "fixed")
        parent = j.find("parent").get("link")
        child = j.find("child").get("link")
        origin = j.find("origin")
        xyz = parse_xyz(origin.get("xyz") if origin is not None else None)
        rpy = parse_rpy(origin.get("rpy") if origin is not None else None)
        axis_node = j.find("axis")
        axis = parse_xyz(axis_node.get("xyz") if axis_node is not None else None, default=(0.0, 0.0, 1.0))
        lim = j.find("limit")
        lower = float(lim.get("lower")) if lim is not None and lim.get("lower") is not None else None
        upper = float(lim.get("upper")) if lim is not None and lim.get("upper") is not None else None
        joints.append(
            {
                "name": jname,
                "type": jtype,
                "parent": parent,
                "child": child,
                "xyz": xyz,
                "rpy": rpy,
                "axis": axis,
                "lower": lower,
                "upper": upper,
            }
        )
    return links, joints


def choose_mesh_entry(link_entry: dict, preferred: str = "collision") -> dict | None:
    # Choose preferred source first, then fallback to the other one.
    order = ("collision", "visual")
    if preferred == "visual":
        order = ("visual", "collision")
    for key in order:
        for e in link_entry[key]:
            ext = Path(e["filename"]).suffix.lower()
            if ext in SUPPORTED_MESH_EXT:
                return e
    return None


def build_mjcf_from_urdf(urdf_path: Path, mesh_source: str = "collision") -> str:
    links, joints = load_urdf(urdf_path)
    urdf_dir = urdf_path.parent

    # Build parent->children joint adjacency
    children = {}
    child_link_set = set()
    for j in joints:
        children.setdefault(j["parent"], []).append(j)
        child_link_set.add(j["child"])

    # Root link candidates: links that are never child of any joint.
    root_candidates = [k for k in links.keys() if k not in child_link_set]
    # Prefer meca_base_link if present.
    root_link = "meca_base_link" if "meca_base_link" in links else (root_candidates[0] if root_candidates else None)
    if root_link is None:
        raise RuntimeError("Could not determine URDF root link.")

    # Find optional world->base fixed offset.
    root_body_pos = np.zeros(3)
    root_body_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    for j in joints:
        if j["child"] == root_link and j["type"] == "fixed":
            root_body_pos = j["xyz"]
            root_body_quat = rpy_to_quat_wxyz(j["rpy"])
            break

    mesh_asset_lines = []
    body_lines = []
    used_meshes: dict[str, str] = {}
    mesh_counter = 0

    def mesh_name_for_file(mesh_rel: str, mesh_scale: np.ndarray) -> str:
        nonlocal mesh_counter
        key = (
            f"{Path(mesh_rel).as_posix()}|"
            f"{mesh_scale[0]:.9g},{mesh_scale[1]:.9g},{mesh_scale[2]:.9g}"
        )
        if key in used_meshes:
            return used_meshes[key]
        mname = f"mesh_{mesh_counter}"
        mesh_counter += 1
        abs_path = (urdf_dir / mesh_rel).resolve().as_posix()
        mesh_asset_lines.append(
            f'    <mesh name="{mname}" file="{abs_path}" '
            f'scale="{mesh_scale[0]:.9f} {mesh_scale[1]:.9f} {mesh_scale[2]:.9f}"/>'
        )
        used_meshes[key] = mname
        return mname

    def emit_link_geom(link_name: str, indent: str) -> list[str]:
        out = []
        e = choose_mesh_entry(
            links.get(link_name, {"visual": [], "collision": []}),
            preferred=mesh_source,
        )
        if e is None:
            return out
        mname = mesh_name_for_file(e["filename"], e["scale"])
        q = rpy_to_quat_wxyz(e["rpy"])
        out.append(
            f'{indent}<geom type="mesh" mesh="{mname}" '
            f'pos="{e["xyz"][0]:.9f} {e["xyz"][1]:.9f} {e["xyz"][2]:.9f}" '
            f'quat="{q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}" '
            f'rgba="0.82 0.82 0.84 1" contype="0" conaffinity="0"/>'
        )
        return out

    def recurse_emit(link_name: str, indent: str) -> list[str]:
        out = []
        out.extend(emit_link_geom(link_name, indent))
        # Mark TCP visually
        if link_name == "meca_suction_tcp_link":
            out.append(
                f'{indent}<geom name="suction_contact_geom" type="sphere" '
                f'size="{SUCTION_CONTACT_RADIUS:.6f}" rgba="1 0 0 0.18" '
                f'contype="1" conaffinity="1" group="4"/>'
            )
            out.append(f'{indent}<site name="suction_tcp" type="sphere" size="0.004" rgba="1 0.2 0.2 1"/>')
        for j in children.get(link_name, []):
            q = rpy_to_quat_wxyz(j["rpy"])
            out.append(
                f'{indent}<body name="{j["child"]}" '
                f'pos="{j["xyz"][0]:.9f} {j["xyz"][1]:.9f} {j["xyz"][2]:.9f}" '
                f'quat="{q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}">'
            )
            if j["type"] == "revolute":
                rng = ""
                if j["lower"] is not None and j["upper"] is not None:
                    rng = f' range="{j["lower"]:.9f} {j["upper"]:.9f}"'
                out.append(
                    f'{indent}  <joint name="{j["name"]}" type="hinge" '
                    f'axis="{j["axis"][0]:.9f} {j["axis"][1]:.9f} {j["axis"][2]:.9f}"{rng} '
                    f'damping="0.2"/>'
                )
            out.extend(recurse_emit(j["child"], indent + "  "))
            out.append(f"{indent}</body>")
        return out

    body_lines.append(
        f'    <body name="{root_link}" '
        f'pos="{root_body_pos[0]:.9f} {root_body_pos[1]:.9f} {root_body_pos[2]:.9f}" '
        f'quat="{root_body_quat[0]:.9f} {root_body_quat[1]:.9f} {root_body_quat[2]:.9f} {root_body_quat[3]:.9f}">'
    )
    body_lines.extend(recurse_emit(root_link, "      "))
    body_lines.append("    </body>")

    # Build simple actuators for manual slider testing in viewer UI.
    act_lines = []
    for j in joints:
        if j["type"] == "revolute":
            act_lines.append(
                f'    <position name="act_{j["name"]}" joint="{j["name"]}" kp="80"/>'
            )

    lines = []
    lines.append('<mujoco model="meca500_suction_visual_test">')
    lines.append('  <compiler angle="radian" coordinate="local"/>')
    lines.append('  <option timestep="0.002" gravity="0 0 0" iterations="80"/>')
    lines.append('  <size njmax="4000" nconmax="8000"/>')
    lines.append("  <asset>")
    lines.append('    <texture type="skybox" builtin="gradient" rgb1="0.88 0.92 0.98" rgb2="0.62 0.70 0.82" width="256" height="256"/>')
    lines.extend(mesh_asset_lines)
    lines.append("  </asset>")
    lines.append("  <worldbody>")
    lines.append('    <light name="light0" pos="0 0 1.8" dir="0 0 -1" directional="true"/>')
    lines.append('    <geom name="floor" type="plane" pos="0 0 -0.03" size="2 2 0.1" rgba="0.88 0.89 0.91 1" contype="0" conaffinity="0"/>')
    lines.append('    <geom name="table" type="box" pos="-0.25 0 -0.03" size="0.30 0.30 0.03" rgba="0.82 0.84 0.87 1" contype="0" conaffinity="0"/>')
    lines.extend(body_lines)
    lines.append("  </worldbody>")
    lines.append("  <actuator>")
    lines.extend(act_lines)
    lines.append("  </actuator>")
    lines.append("</mujoco>")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Visualize Meca500 + suction tool in MuJoCo.")
    parser.add_argument(
        "--urdf",
        default=r".\assets\robot_model\meca_suction_mujoco_visual.urdf",
        help="Input URDF path.",
    )
    parser.add_argument("--headless", action="store_true", help="Run without viewer.")
    parser.add_argument("--steps", type=int, default=2000, help="Simulation steps.")
    parser.add_argument(
        "--mesh-source",
        choices=("visual", "collision"),
        default="visual",
        help="Prefer which URDF mesh source to render per link.",
    )
    parser.add_argument(
        "--save-xml",
        default=r".\assets\robot_model\_debug_meca_suction.xml",
        help="Where to save generated MJCF XML.",
    )
    args = parser.parse_args()

    urdf_path = Path(args.urdf).resolve()
    if not urdf_path.exists():
        raise FileNotFoundError(f"URDF not found: {urdf_path}")

    xml = build_mjcf_from_urdf(urdf_path, mesh_source=args.mesh_source)
    save_xml = Path(args.save_xml).resolve()
    save_xml.parent.mkdir(parents=True, exist_ok=True)
    save_xml.write_text(xml, encoding="utf-8")
    print(f"Generated MJCF: {save_xml}")

    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    if args.headless:
        mujoco.mj_forward(model, data)
        tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "suction_tcp")
        if tcp_id >= 0:
            tcp = data.site_xpos[tcp_id]
            print(f"suction_tcp world xyz: {tcp[0]:.6f} {tcp[1]:.6f} {tcp[2]:.6f}")
        print("Headless run complete.")
        return 0

    try:
        import mujoco.viewer as viewer
    except Exception as e:
        raise RuntimeError(f"MuJoCo viewer unavailable: {e}") from e

    with viewer.launch_passive(model, data) as v:
        start = time.time()
        while v.is_running():
            mujoco.mj_forward(model, data)
            v.sync()
            time.sleep(model.opt.timestep)
            if (time.time() - start) > 120.0:
                break

    tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "suction_tcp")
    if tcp_id >= 0:
        tcp = data.site_xpos[tcp_id]
        print(f"suction_tcp world xyz: {tcp[0]:.6f} {tcp[1]:.6f} {tcp[2]:.6f}")
    print("Viewer run complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
