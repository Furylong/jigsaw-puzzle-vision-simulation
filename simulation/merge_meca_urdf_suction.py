#!/usr/bin/env python3
"""
Build a suction-tool URDF from the existing meca.urdf in meca_ws.

What it does:
1) Keeps the Meca500 base + joints + links untouched.
2) Removes the parallel gripper/finger links and joints.
3) Appends a fixed suction tool link to axis-6.
4) Appends a fixed TCP link for grasp reference.

If suction mesh files are present, it uses them.
If not, it falls back to simple primitive cylinder geometry.
"""

from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path


def _origin(xyz: str, rpy: str) -> ET.Element:
    e = ET.Element("origin")
    e.set("xyz", xyz)
    e.set("rpy", rpy)
    return e


def _mesh_geom(filename: str, scale: str) -> ET.Element:
    g = ET.Element("geometry")
    m = ET.SubElement(g, "mesh")
    m.set("filename", filename)
    m.set("scale", scale)
    return g


def _cylinder_geom(radius: str, length: str) -> ET.Element:
    g = ET.Element("geometry")
    c = ET.SubElement(g, "cylinder")
    c.set("radius", radius)
    c.set("length", length)
    return g


def _link_with_visual_collision_mesh(
    name: str,
    mesh_visual: str,
    mesh_collision: str,
    scale: str,
    xyz: str,
    rpy: str,
) -> ET.Element:
    link = ET.Element("link")
    link.set("name", name)

    vis = ET.SubElement(link, "visual")
    vis.append(_origin(xyz, rpy))
    vis.append(_mesh_geom(mesh_visual, scale))

    col = ET.SubElement(link, "collision")
    col.append(_origin(xyz, rpy))
    col.append(_mesh_geom(mesh_collision, scale))
    return link


def _link_with_visual_collision_cylinder(
    name: str,
    radius: str,
    length: str,
    xyz: str,
    rpy: str,
) -> ET.Element:
    link = ET.Element("link")
    link.set("name", name)

    vis = ET.SubElement(link, "visual")
    vis.append(_origin(xyz, rpy))
    vis.append(_cylinder_geom(radius, length))

    col = ET.SubElement(link, "collision")
    col.append(_origin(xyz, rpy))
    col.append(_cylinder_geom(radius, length))
    return link


def _fixed_joint(name: str, parent: str, child: str, xyz: str, rpy: str) -> ET.Element:
    j = ET.Element("joint")
    j.set("name", name)
    j.set("type", "fixed")
    j.append(_origin(xyz, rpy))
    p = ET.SubElement(j, "parent")
    p.set("link", parent)
    c = ET.SubElement(j, "child")
    c.set("link", child)
    return j


def remove_old_gripper(root: ET.Element) -> None:
    remove_link_names = {
        "meca_gripper_link",
        "meca_gripper_finger1",
        "meca_gripper_finger2",
    }
    remove_joint_names = {
        "meca_gripper_joint",
        "meca_gripper_finger1_joint",
        "meca_gripper_finger2_joint",
    }

    for child in list(root):
        tag = child.tag.lower()
        if tag == "link" and child.get("name", "") in remove_link_names:
            root.remove(child)
        elif tag == "joint" and child.get("name", "") in remove_joint_names:
            root.remove(child)


def add_suction_section(
    root: ET.Element,
    use_mesh: bool,
    mesh_visual_rel: str,
    mesh_collision_rel: str,
    mesh_scale: str,
    tool_mount_xyz: str,
    tool_mount_rpy: str,
    tool_geom_xyz: str,
    tool_geom_rpy: str,
    tcp_offset_xyz: str,
) -> None:
    # Main suction tool link
    if use_mesh:
        tool_link = _link_with_visual_collision_mesh(
            name="meca_suction_tool_link",
            mesh_visual=mesh_visual_rel,
            mesh_collision=mesh_collision_rel,
            scale=mesh_scale,
            xyz=tool_geom_xyz,
            rpy=tool_geom_rpy,
        )
    else:
        # Fallback primitive: simple short cup/body proxy.
        tool_link = _link_with_visual_collision_cylinder(
            name="meca_suction_tool_link",
            radius="0.010",
            length="0.030",
            xyz=tool_geom_xyz,
            rpy=tool_geom_rpy,
        )

    tool_joint = _fixed_joint(
        name="meca_suction_tool_joint",
        parent="meca_axis_6_link",
        child="meca_suction_tool_link",
        xyz=tool_mount_xyz,
        rpy=tool_mount_rpy,
    )

    # TCP helper link (no geometry needed).
    tcp_link = ET.Element("link")
    tcp_link.set("name", "meca_suction_tcp_link")
    tcp_joint = _fixed_joint(
        name="meca_suction_tcp_joint",
        parent="meca_suction_tool_link",
        child="meca_suction_tcp_link",
        xyz=tcp_offset_xyz,
        rpy="0 0 0",
    )

    root.append(tool_link)
    root.append(tool_joint)
    root.append(tcp_link)
    root.append(tcp_joint)


def indent_xml(elem: ET.Element, level: int = 0) -> None:
    i = "\n" + level * "  "
    if len(elem):
        if not elem.text or not elem.text.strip():
            elem.text = i + "  "
        for e in elem:
            indent_xml(e, level + 1)
        if not elem[-1].tail or not elem[-1].tail.strip():
            elem[-1].tail = i
    if level and (not elem.tail or not elem.tail.strip()):
        elem.tail = i


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge Meca500 URDF with suction tool.")
    parser.add_argument(
        "--input-urdf",
        default=r".\assets\robot_model\meca.urdf",
    )
    parser.add_argument(
        "--output-urdf",
        default=r".\assets\robot_model\meca_suction.urdf",
    )
    parser.add_argument(
        "--mesh-visual-rel",
        default="meshes/suction_tool_visual.stl",
        help="URDF-relative mesh path under resources/meca/",
    )
    parser.add_argument(
        "--mesh-collision-rel",
        default="meshes/suction_tool_collision.stl",
        help="URDF-relative mesh path under resources/meca/",
    )
    parser.add_argument(
        "--mesh-scale",
        default="0.001 0.001 0.001",
        help="Mesh scale in URDF (SolidWorks STL usually mm -> use 0.001).",
    )
    parser.add_argument(
        "--tool-mount-xyz",
        default="0 0 0",
        help="Fixed joint offset from axis6 link to tool link.",
    )
    parser.add_argument(
        "--tool-mount-rpy",
        default="0 0 0",
        help="Fixed joint orientation from axis6 link to tool link.",
    )
    parser.add_argument(
        "--tool-geom-xyz",
        default="0 0 0",
        help="Geometry origin offset inside tool link.",
    )
    parser.add_argument(
        "--tool-geom-rpy",
        default="0 0 0",
        help="Geometry orientation offset inside tool link.",
    )
    parser.add_argument(
        "--tcp-offset-xyz",
        default="0 0 -0.030",
        help="TCP offset from tool link frame.",
    )
    args = parser.parse_args()

    input_urdf = Path(args.input_urdf).resolve()
    output_urdf = Path(args.output_urdf).resolve()
    meca_dir = input_urdf.parent
    mesh_visual_abs = (meca_dir / args.mesh_visual_rel).resolve()
    mesh_collision_abs = (meca_dir / args.mesh_collision_rel).resolve()
    use_mesh = mesh_visual_abs.exists() and mesh_collision_abs.exists()

    if not input_urdf.exists():
        raise FileNotFoundError(f"Input URDF not found: {input_urdf}")

    tree = ET.parse(str(input_urdf))
    root = tree.getroot()

    remove_old_gripper(root)
    add_suction_section(
        root=root,
        use_mesh=use_mesh,
        mesh_visual_rel=args.mesh_visual_rel,
        mesh_collision_rel=args.mesh_collision_rel,
        mesh_scale=args.mesh_scale,
        tool_mount_xyz=args.tool_mount_xyz,
        tool_mount_rpy=args.tool_mount_rpy,
        tool_geom_xyz=args.tool_geom_xyz,
        tool_geom_rpy=args.tool_geom_rpy,
        tcp_offset_xyz=args.tcp_offset_xyz,
    )

    indent_xml(root)
    output_urdf.parent.mkdir(parents=True, exist_ok=True)
    tree.write(str(output_urdf), encoding="utf-8", xml_declaration=True)

    print(f"Input URDF:  {input_urdf}")
    print(f"Output URDF: {output_urdf}")
    if use_mesh:
        print("Mode: using suction mesh files.")
        print(f"  visual mesh   : {mesh_visual_abs}")
        print(f"  collision mesh: {mesh_collision_abs}")
    else:
        print("Mode: fallback primitive cylinder (mesh file(s) missing).")
        print(f"  expected visual mesh   : {mesh_visual_abs}")
        print(f"  expected collision mesh: {mesh_collision_abs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
