#!/usr/bin/env python3
"""
Convert Meca visual meshes from DAE to OBJ and patch URDF visual mesh filenames.

Why:
- MuJoCo test script currently supports STL/OBJ/MSH meshes.
- Meca URDF visual meshes are DAE, so viewer falls back to coarse collision STL.
"""

from __future__ import annotations

import argparse
import copy
import xml.etree.ElementTree as ET
from pathlib import Path

import trimesh


def convert_dae_to_obj(meshes_dir: Path) -> list[tuple[Path, Path, int, int]]:
    converted: list[tuple[Path, Path, int, int]] = []
    dae_files = sorted(meshes_dir.glob("meca_500_r3_*.dae"))
    for dae_path in dae_files:
        scene_or_mesh = trimesh.load(str(dae_path), force="scene")
        if isinstance(scene_or_mesh, trimesh.Scene):
            mesh = scene_or_mesh.to_geometry()
        else:
            mesh = scene_or_mesh
        if mesh is None or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
            raise RuntimeError(f"Invalid geometry in {dae_path}")
        obj_path = dae_path.with_suffix(".obj")
        mesh.export(str(obj_path))
        converted.append((dae_path, obj_path, len(mesh.vertices), len(mesh.faces)))
    return converted


def patch_urdf_visual_meshes(urdf_in: Path, urdf_out: Path) -> int:
    tree = ET.parse(str(urdf_in))
    root = tree.getroot()
    changed = 0
    for visual in root.findall(".//visual"):
        geom = visual.find("geometry")
        if geom is None:
            continue
        mesh = geom.find("mesh")
        if mesh is None:
            continue
        filename = mesh.get("filename")
        if not filename:
            continue
        if filename.startswith("meshes/meca_500_r3_") and filename.lower().endswith(".dae"):
            mesh.set("filename", str(Path(filename).with_suffix(".obj")).replace("\\", "/"))
            changed += 1

    out_tree = copy.deepcopy(tree)
    out_tree.write(str(urdf_out), encoding="utf-8", xml_declaration=True)
    return changed


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prepare high-res Meca visual meshes for MuJoCo by converting DAE->OBJ and patching URDF."
    )
    parser.add_argument(
        "--urdf-in",
        default=r".\assets\robot_model\meca_suction.urdf",
        help="Input URDF path.",
    )
    parser.add_argument(
        "--urdf-out",
        default=r".\assets\robot_model\meca_suction_mujoco_visual.urdf",
        help="Output URDF path with OBJ visual mesh filenames.",
    )
    parser.add_argument(
        "--meshes-dir",
        default=r".\assets\robot_model\meshes",
        help="Directory containing meca_500_r3_*.dae files.",
    )
    args = parser.parse_args()

    urdf_in = Path(args.urdf_in).resolve()
    urdf_out = Path(args.urdf_out).resolve()
    meshes_dir = Path(args.meshes_dir).resolve()

    if not urdf_in.exists():
        raise FileNotFoundError(f"URDF not found: {urdf_in}")
    if not meshes_dir.exists():
        raise FileNotFoundError(f"Meshes directory not found: {meshes_dir}")

    converted = convert_dae_to_obj(meshes_dir)
    changed = patch_urdf_visual_meshes(urdf_in, urdf_out)

    print(f"Converted {len(converted)} DAE files to OBJ in: {meshes_dir}")
    for dae, obj, nvert, nface in converted:
        print(f"- {dae.name} -> {obj.name} (v={nvert}, f={nface})")
    print(f"Patched {changed} visual mesh entries")
    print(f"Output URDF: {urdf_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

