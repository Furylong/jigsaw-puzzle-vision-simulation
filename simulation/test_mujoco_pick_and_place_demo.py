#!/usr/bin/env python3
"""
MuJoCo scripted pick-and-place demo for Meca500 + suction tool + puzzle pieces.

What it does:
1. Load the current Meca500 suction URDF visual model.
2. Spawn a single puzzle piece at a fixed feed location with a random yaw.
3. Identify that piece through the overhead camera.
4. Convert the detected center pixel into the shared world frame.
5. Move the robot to pick the piece and place it at its solved assembly target pose.
6. Return the robot to its home configuration.

This is a deterministic demo script. Suction is implemented as a scripted
attachment to the TCP rather than pressure/contact simulation.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import imageio
import mujoco
import numpy as np

from camera_geometry import pixel_to_world_on_plane
from d435i_camera_utils import append_d435i_visual
from d435i_pose_config import (
    DEFAULT_D435I_POSE_CONFIG_PATH,
    camera_append_kwargs_from_config,
    color_mode_from_config,
    load_d435i_pose_config,
)
from sim_puzzle_piece_detection import (
    build_piece_geom_lookup,
    detect_puzzle_pieces_from_segmentation,
    overlay_piece_detections_bgr,
)
from test_mujoco_meca_suction import SUCTION_CONTACT_RADIUS, build_mjcf_from_urdf

try:
    import cv2
except Exception:
    cv2 = None


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
TABLE_Z = 0.0
PIECE_THICKNESS = 0.005
SUCTION_CONTACT_MARGIN = 0.0010
DEFAULT_ASSEMBLY_LAYOUT_PATH = REPO_ROOT / "results" / "puzzle_cutting" / "global_assembly_results" / "proposed" / "global_assembly_layout.json"
DEFAULT_WORKSPACE_POINTS_PATH = SCRIPT_DIR / "assets" / "robot_model" / "meca_pick_workspace.json"
DEFAULT_URDF_PATH = SCRIPT_DIR / "assets" / "robot_model" / "meca_suction_mujoco_visual.urdf"
DEFAULT_MANIFEST_PATH = SCRIPT_DIR / "assets" / "piece_model" / "piece_manifest.json"
DEFAULT_SAVE_XML_PATH = SCRIPT_DIR / "assets" / "robot_model" / "_debug_pick_and_place_demo.xml"
DEFAULT_OBSERVATIONS_PATH = SCRIPT_DIR / "assets" / "robot_model" / "piece_detection_sequence.json"
DEFAULT_FINAL_RGB_PATH = SCRIPT_DIR / "assets" / "robot_model" / "final_d435_rgb.png"
DEFAULT_FINAL_RGB_OVERLAY_PATH = SCRIPT_DIR / "assets" / "robot_model" / "final_d435_rgb_overlay.png"
DEFAULT_ENVIRONMENT_URDF_PATH = SCRIPT_DIR / "assets" / "environment_model" / "environment.urdf"
FEED_X = -0.120
FEED_Y = -0.130
ROBOT2_FEED_X = 0.120
ROBOT2_FEED_Y = -0.130
HIDDEN_X = 2.0
HIDDEN_Y = 2.0
HIDDEN_Z = -0.25
ASSEMBLY_CENTER_X = -0.020
ASSEMBLY_CENTER_Y = 0.000
ASSEMBLY_COL_PITCH = 0.03810
ASSEMBLY_ROW_PITCH = 0.04017
ASSEMBLY_GLOBAL_ROTATION_DEG = 0.0
SUBSET_COL_COUNT = 16
SUBSET_ROW_COUNT = 10
SUBSET_COL_START = 0
SUBSET_ROW_START = 0
ROW_LABELS = "ABCDEFGHIJ"
ENV_ROOT_POS = np.asarray([-0.0375, 0.0, 0.0], dtype=np.float64)
ENV_EXCLUDED_LINKS = {
    "tall_rail_middle_front",
    "tall_rail_middle_back",
    "middle_short_rail",
    "middle_construction_back_cube",
    "middle_construction_front_cube",
}
TOP_CONNECTOR_HALF_LENGTH = 0.4
TOP_CONNECTOR_HALF_THICKNESS = 0.0125
TOP_CONNECTOR_Y_FRONT = -0.2125
TOP_CONNECTOR_Y_BACK = 0.1875
TOP_CONNECTOR_Z = 1.125


def configure_scene_lighting(root: ET.Element, worldbody: ET.Element) -> None:
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    headlight = visual.find("headlight")
    if headlight is None:
        headlight = ET.SubElement(visual, "headlight")
    headlight.set("ambient", "0.28 0.28 0.28")
    headlight.set("diffuse", "0.10 0.10 0.10")
    headlight.set("specular", "0.02 0.02 0.02")

    for light in list(worldbody.findall("light")):
        worldbody.remove(light)

    lights = [
        {
            "name": "light_top_center",
            "pos": "0.000 0.000 1.95",
            "dir": "0 0 -1",
            "diffuse": "0.38 0.38 0.38",
        },
        {
            "name": "light_top_left",
            "pos": "-0.28 0.000 1.65",
            "dir": "0.10 0.00 -1",
            "diffuse": "0.24 0.24 0.24",
        },
        {
            "name": "light_top_right",
            "pos": "0.28 0.000 1.65",
            "dir": "-0.10 0.00 -1",
            "diffuse": "0.24 0.24 0.24",
        },
    ]
    for cfg in lights:
        ET.SubElement(
            worldbody,
            "light",
            name=cfg["name"],
            pos=cfg["pos"],
            dir=cfg["dir"],
            directional="true",
            castshadow="false",
            ambient="0.10 0.10 0.10",
            diffuse=cfg["diffuse"],
            specular="0.02 0.02 0.02",
        )


@dataclass
class Segment:
    name: str
    duration: float
    q_start: np.ndarray
    q_goal: np.ndarray
    suction_on: bool = False
    suction_off: bool = False


@dataclass
class IKResult:
    q: np.ndarray
    pos_err: float
    rot_err: float


@dataclass
class LayoutPlan:
    placements: dict[str, tuple[float, float, float]]
    source_pose: tuple[float, float, float]
    place_pose: tuple[float, float, float]


@dataclass
class PieceObservation:
    piece_id: str
    center_px: tuple[int, int]
    yaw_deg: float
    top_surface_world_xyz_m: np.ndarray
    center_world_xyz_m: np.ndarray
    thickness_m: float


@dataclass
class AssemblyTarget:
    manifest_piece_id: str
    layout_piece_id: str
    row: int
    col: int
    rotation_steps: int
    place_pose: tuple[float, float, float]
    sequence_index: int = -1


@dataclass
class PieceTask:
    piece: dict
    assembly_target: AssemblyTarget
    feed_pose: tuple[float, float, float]
    arm: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scripted MuJoCo pick-and-place demo.")
    parser.add_argument(
        "--urdf",
        default=str(DEFAULT_URDF_PATH),
        help="Robot URDF path.",
    )
    parser.add_argument(
        "--manifest",
        default=str(DEFAULT_MANIFEST_PATH),
        help="Puzzle piece manifest path.",
    )
    parser.add_argument(
        "--assembly-layout",
        default=str(DEFAULT_ASSEMBLY_LAYOUT_PATH),
        help="Solved assembly layout JSON path.",
    )
    parser.add_argument(
        "--num-pieces",
        type=int,
        default=1,
        help="Number of puzzle pieces to place in the scene. This demo currently uses a single fed piece.",
    )
    parser.add_argument(
        "--target-piece-id",
        default="",
        help="Optional specific piece id to use as the picked target. Accepts either manifest ids like A1 or layout ids like 0001_piece_001.",
    )
    parser.add_argument("--feed-x", type=float, default=FEED_X, help="Fixed feed location x in meters.")
    parser.add_argument("--feed-y", type=float, default=FEED_Y, help="Fixed feed location y in meters.")
    parser.add_argument("--robot2-feed-x", type=float, default=ROBOT2_FEED_X, help="Fixed robot2 feed location x in meters.")
    parser.add_argument("--robot2-feed-y", type=float, default=ROBOT2_FEED_Y, help="Fixed robot2 feed location y in meters.")
    parser.add_argument(
        "--assembly-piece-count",
        type=int,
        default=50,
        help="How many pieces to assemble sequentially in one run.",
    )
    parser.add_argument(
        "--feed-yaw-attempts",
        type=int,
        default=16,
        help="Random feed-yaw samples to try per piece when checking reachability.",
    )
    parser.add_argument("--assembly-center-x", type=float, default=ASSEMBLY_CENTER_X, help="Assembly center x in meters.")
    parser.add_argument("--assembly-center-y", type=float, default=ASSEMBLY_CENTER_Y, help="Assembly center y in meters.")
    parser.add_argument("--assembly-col-pitch", type=float, default=ASSEMBLY_COL_PITCH, help="Assembly column pitch in meters.")
    parser.add_argument("--assembly-row-pitch", type=float, default=ASSEMBLY_ROW_PITCH, help="Assembly row pitch in meters.")
    parser.add_argument("--assembly-global-rotation-deg", type=float, default=ASSEMBLY_GLOBAL_ROTATION_DEG, help="Global rotation applied to the selected assembly subset.")
    parser.add_argument("--subset-col-count", type=int, default=SUBSET_COL_COUNT, help="How many original assembly columns to keep.")
    parser.add_argument("--subset-row-count", type=int, default=SUBSET_ROW_COUNT, help="How many original assembly rows to keep.")
    parser.add_argument("--subset-col-start", type=int, default=SUBSET_COL_START, help="Zero-based start column in the 160-piece solved layout.")
    parser.add_argument("--subset-row-start", type=int, default=SUBSET_ROW_START, help="Zero-based start row in the 160-piece solved layout.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed.")
    parser.add_argument(
        "--speed-scale",
        type=float,
        default=15.0,
        help="Overall motion speed multiplier. >1 is faster.",
    )
    parser.add_argument(
        "--mesh-source",
        choices=("visual", "collision"),
        default="visual",
        help="Prefer which URDF mesh source to render.",
    )
    parser.add_argument("--headless", action="store_true", help="Run without viewer.")
    parser.add_argument(
        "--no-rgb-window",
        action="store_true",
        help="Disable the live D435 RGB preview window in interactive mode.",
    )
    parser.add_argument(
        "--no-piece-overlay",
        action="store_true",
        help="Disable puzzle piece contour overlay in the D435 RGB window.",
    )
    parser.add_argument(
        "--record-gif",
        default="",
        help="Optional path to save an offscreen GIF of the full demo.",
    )
    parser.add_argument(
        "--record-video",
        default="",
        help="Optional path to save an offscreen MP4 of the full demo.",
    )
    parser.add_argument(
        "--record-fps",
        type=int,
        default=20,
        help="Frame rate for GIF/MP4 recording.",
    )
    parser.add_argument(
        "--record-width",
        type=int,
        default=960,
        help="Width of the offscreen recording output.",
    )
    parser.add_argument(
        "--record-height",
        type=int,
        default=720,
        help="Height of the offscreen recording output.",
    )
    parser.add_argument(
        "--record-frame-stride",
        type=int,
        default=25,
        help="Capture one recording frame every N simulation steps.",
    )
    parser.add_argument(
        "--record-clean-scene",
        action="store_true",
        help="Hide the overhead camera, tall rails, top connectors, and suction debug markers in recordings.",
    )
    parser.add_argument(
        "--save-xml",
        default=str(DEFAULT_SAVE_XML_PATH),
        help="Path to save generated MJCF XML.",
    )
    parser.add_argument(
        "--save-observations",
        default=str(DEFAULT_OBSERVATIONS_PATH),
        help="Path to save structured piece detection / target records.",
    )
    parser.add_argument(
        "--save-final-rgb",
        default=str(DEFAULT_FINAL_RGB_PATH),
        help="Path to save the final RGB frame from the D435 camera after the run.",
    )
    parser.add_argument(
        "--save-final-rgb-overlay",
        default=str(DEFAULT_FINAL_RGB_OVERLAY_PATH),
        help="Path to save the final RGB frame with detected piece overlay after the run.",
    )
    parser.add_argument(
        "--environment-urdf",
        default=str(DEFAULT_ENVIRONMENT_URDF_PATH),
        help="Optional environment URDF to visualize in the scene.",
    )
    parser.add_argument(
        "--camera-config",
        default=str(DEFAULT_D435I_POSE_CONFIG_PATH),
        help="Path to the JSON camera pose/config file.",
    )
    return parser.parse_args()


def load_manifest(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    items = data.get("items", [])
    if not items:
        raise RuntimeError(f"No puzzle pieces found in manifest: {path}")
    manifest_dir = path.parent
    for item in items:
        for key in ("visual_obj", "collision_obj"):
            raw = item.get(key)
            if raw and not Path(str(raw)).is_absolute():
                item[key] = str((manifest_dir / str(raw)).resolve())
    return items


def assembly_piece_id_to_manifest_piece_id(layout_piece_id: str) -> str:
    token = layout_piece_id
    if "_piece_" in token:
        token = token.split("_piece_", 1)[0]
    if token and token[0].isalpha():
        return token
    order = int(token)
    row_idx = (order - 1) % len(ROW_LABELS)
    col_idx = (order - 1) // len(ROW_LABELS) + 1
    return f"{ROW_LABELS[row_idx]}{col_idx}"


def manifest_piece_id_to_order(manifest_piece_id: str) -> int:
    row_label = manifest_piece_id[0].upper()
    col_idx = int(manifest_piece_id[1:])
    row_idx = ROW_LABELS.index(row_label)
    return col_idx * len(ROW_LABELS) - (len(ROW_LABELS) - row_idx - 1)


def load_assembly_targets(
    path: Path,
    assembly_center_xy: tuple[float, float],
    col_pitch: float,
    row_pitch: float,
) -> tuple[dict[str, AssemblyTarget], dict]:
    if not path.exists():
        raise FileNotFoundError(f"Assembly layout not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    targets: dict[str, AssemblyTarget] = {}
    if "placements" in data:
        for idx, entry in enumerate(data["placements"]):
            layout_piece_id = str(entry.get("layout_piece_id", entry["piece_id"]))
            manifest_piece_id = str(entry.get("piece_id", "")).strip()
            if not manifest_piece_id:
                manifest_piece_id = assembly_piece_id_to_manifest_piece_id(layout_piece_id)
            yaw = float(entry.get("yaw_rad", entry.get("yaw", 0.0)))
            targets[manifest_piece_id] = AssemblyTarget(
                manifest_piece_id=manifest_piece_id,
                layout_piece_id=layout_piece_id,
                row=int(entry.get("row", 0)),
                col=int(entry.get("col", 0)),
                rotation_steps=int(entry.get("rotation_steps", 0)),
                place_pose=(float(entry["x"]), float(entry["y"]), yaw),
                sequence_index=int(entry.get("sequence_index", idx)),
            )
        return targets, data

    rows = int(data["rows"])
    cols = int(data["cols"])
    center_x, center_y = assembly_center_xy
    x0 = center_x - 0.5 * (cols - 1) * col_pitch
    y0 = center_y + 0.5 * (rows - 1) * row_pitch
    for row_idx, row in enumerate(data["grid"]):
        for col_idx, cell in enumerate(row):
            layout_piece_id = cell["piece_id"]
            manifest_piece_id = assembly_piece_id_to_manifest_piece_id(layout_piece_id)
            x = x0 + col_idx * col_pitch
            y = y0 - row_idx * row_pitch
            yaw = -0.5 * math.pi * int(cell.get("rotation", 0))
            targets[manifest_piece_id] = AssemblyTarget(
                manifest_piece_id=manifest_piece_id,
                layout_piece_id=layout_piece_id,
                row=row_idx,
                col=col_idx,
                rotation_steps=int(cell.get("rotation", 0)),
                place_pose=(x, y, yaw),
                sequence_index=row_idx * cols + col_idx,
            )
    return targets, data


def build_rotated_subset_targets(
    assembly_layout: dict,
    center_xy: tuple[float, float],
    row_pitch: float,
    col_pitch: float,
    subset_row_count: int,
    subset_col_count: int,
    subset_row_start: int,
    subset_col_start: int,
    global_rotation_deg: float,
) -> dict[str, AssemblyTarget]:
    rows = int(assembly_layout["rows"])
    cols = int(assembly_layout["cols"])
    if subset_row_start < 0 or subset_row_start + subset_row_count > rows:
        raise ValueError(
            f"Subset rows [{subset_row_start}, {subset_row_start + subset_row_count}) exceed layout rows={rows}."
        )
    if subset_col_start < 0 or subset_col_start + subset_col_count > cols:
        raise ValueError(
            f"Subset columns [{subset_col_start}, {subset_col_start + subset_col_count}) exceed layout cols={cols}."
        )
    center_x, center_y = center_xy
    x0 = center_x - 0.5 * (subset_row_count - 1) * row_pitch
    y0 = center_y - 0.5 * (subset_col_count - 1) * col_pitch
    global_rot = math.radians(global_rotation_deg)
    targets: dict[str, AssemblyTarget] = {}
    for local_row_idx in range(subset_row_count):
        global_row_idx = subset_row_start + local_row_idx
        row = assembly_layout["grid"][global_row_idx]
        for local_col_idx in range(subset_col_count):
            global_col_idx = subset_col_start + local_col_idx
            cell = row[global_col_idx]
            manifest_piece_id = assembly_piece_id_to_manifest_piece_id(cell["piece_id"])
            x = x0 + local_row_idx * row_pitch
            y = y0 + local_col_idx * col_pitch
            yaw = global_rot - 0.5 * math.pi * int(cell.get("rotation", 0))
            targets[manifest_piece_id] = AssemblyTarget(
                manifest_piece_id=manifest_piece_id,
                layout_piece_id=cell["piece_id"],
                row=global_row_idx,
                col=local_col_idx,
                rotation_steps=int(cell.get("rotation", 0)),
                place_pose=(x, y, yaw),
            )
    return targets


def estimate_layout_footprint(manifest_items: list[dict], rows: int, cols: int, row_pitch: float, col_pitch: float) -> tuple[float, float]:
    max_x = max(float(item["bbox_xy_size_m"][0]) for item in manifest_items)
    max_y = max(float(item["bbox_xy_size_m"][1]) for item in manifest_items)
    width_x = (cols - 1) * col_pitch + max_x
    width_y = (rows - 1) * row_pitch + max_y
    return width_x, width_y


def estimate_explicit_layout_footprint(manifest_items: list[dict], targets: dict[str, AssemblyTarget]) -> tuple[float, float]:
    manifest_by_id = {item["piece_id"]: item for item in manifest_items}
    min_x = float("inf")
    max_x = float("-inf")
    min_y = float("inf")
    max_y = float("-inf")
    for manifest_piece_id, target in targets.items():
        item = manifest_by_id[manifest_piece_id]
        scale = np.asarray(item.get("mesh_scale", [1.0, 1.0, 1.0]), dtype=np.float64)
        half_x = 0.5 * float(item["bbox_xy_size_m"][0]) * float(scale[0])
        half_y = 0.5 * float(item["bbox_xy_size_m"][1]) * float(scale[1])
        min_x = min(min_x, target.place_pose[0] - half_x)
        max_x = max(max_x, target.place_pose[0] + half_x)
        min_y = min(min_y, target.place_pose[1] - half_y)
        max_y = max(max_y, target.place_pose[1] + half_y)
    return max_x - min_x, max_y - min_y


def normalize_target_piece_id(target_piece_id: str) -> str:
    if not target_piece_id:
        return ""
    if "_piece_" in target_piece_id:
        return assembly_piece_id_to_manifest_piece_id(target_piece_id)
    return target_piece_id


def hidden_pose(index: int) -> tuple[np.ndarray, np.ndarray]:
    pos = np.asarray([HIDDEN_X + 0.10 * index, HIDDEN_Y, HIDDEN_Z], dtype=np.float64)
    quat = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return pos, quat


def load_workspace_points(path: Path) -> np.ndarray:
    if not path.exists():
        return np.zeros((0, 2), dtype=np.float64)
    data = json.loads(path.read_text(encoding="utf-8"))
    pts = [[float(p["x"]), float(p["y"])] for p in data.get("reachable_points", [])]
    if not pts:
        return np.zeros((0, 2), dtype=np.float64)
    return np.asarray(pts, dtype=np.float64)


def point_near_workspace(point_xy: tuple[float, float], workspace_points: np.ndarray, tolerance: float = 0.018) -> bool:
    if workspace_points.size == 0:
        return True
    point = np.asarray(point_xy, dtype=np.float64)
    dists = np.linalg.norm(workspace_points - point[None, :], axis=1)
    return bool(np.min(dists) <= tolerance)


def mirrored_workspace_points(workspace_points: np.ndarray) -> np.ndarray:
    if workspace_points.size == 0:
        return workspace_points.copy()
    return np.column_stack([-workspace_points[:, 0], workspace_points[:, 1]])


def parse_xyz(s: str | None, default=(0.0, 0.0, 0.0)) -> np.ndarray:
    if not s:
        return np.asarray(default, dtype=np.float64)
    vals = [float(x) for x in s.strip().split()]
    if len(vals) != 3:
        return np.asarray(default, dtype=np.float64)
    return np.asarray(vals, dtype=np.float64)


def choose_pieces(items: list[dict], num_pieces: int, target_piece_id: str, rng: random.Random) -> tuple[list[dict], dict]:
    by_id = {item["piece_id"]: item for item in items}
    if target_piece_id:
        if target_piece_id not in by_id:
            raise ValueError(f"Target piece id not found: {target_piece_id}")
        target = by_id[target_piece_id]
    else:
        target = rng.choice(items)

    remaining = [item for item in items if item["piece_id"] != target["piece_id"]]
    extra = rng.sample(remaining, max(0, min(num_pieces - 1, len(remaining))))
    selected = [target] + extra
    return selected, target


def select_dual_arm_piece_tasks(
    items: list[dict],
    assembly_targets: dict[str, AssemblyTarget],
    urdf_path: Path,
    mesh_source: str,
    left_feed_xy: tuple[float, float],
    right_feed_xy: tuple[float, float],
    left_workspace_points: np.ndarray,
    right_workspace_points: np.ndarray,
    environment_urdf: Path | None,
    rng: random.Random,
    target_piece_id: str,
    max_count: int,
    feed_yaw_attempts: int,
) -> tuple[list[PieceTask], int]:
    manifest_by_id = {item["piece_id"]: item for item in items}
    requested_target = normalize_target_piece_id(target_piece_id)
    ordered_target_ids = sorted(
        (pid for pid in assembly_targets if pid in manifest_by_id),
        key=lambda pid: (
            assembly_targets[pid].sequence_index if assembly_targets[pid].sequence_index >= 0 else 10**9,
            assembly_targets[pid].row,
            assembly_targets[pid].col,
        ),
    )
    if requested_target:
        if requested_target not in manifest_by_id:
            raise ValueError(f"Requested target piece not found in manifest: {target_piece_id}")
        if requested_target not in assembly_targets:
            raise ValueError(f"Requested target piece not found in solved assembly layout: {target_piece_id}")
        ordered_target_ids = [requested_target]

    planner_model, planner_data, left_joint_infos, right_joint_infos, left_tcp_id, right_tcp_id = build_dual_robot_planner_model(
        urdf_path=urdf_path,
        mesh_source=mesh_source,
        environment_urdf=environment_urdf,
    )

    reachable_candidates: list[PieceTask] = []
    reachable_total = 0
    for manifest_piece_id in ordered_target_ids:
        assembly_target = assembly_targets[manifest_piece_id]
        target_xy = (assembly_target.place_pose[0], assembly_target.place_pose[1])
        arm = "left" if assembly_target.place_pose[0] <= 0.0 else "right"
        if arm == "left":
            if not point_near_workspace(target_xy, left_workspace_points):
                continue
            feed_xy = left_feed_xy
            joint_infos = left_joint_infos
            tcp_id = left_tcp_id
        else:
            if not point_near_workspace(target_xy, right_workspace_points):
                continue
            feed_xy = right_feed_xy
            joint_infos = right_joint_infos
            tcp_id = right_tcp_id

        chosen_feed_pose = None
        if arm == "left":
            for info in right_joint_infos:
                planner_data.qpos[int(info["qadr"])] = 0.0
        else:
            for info in left_joint_infos:
                planner_data.qpos[int(info["qadr"])] = 0.0
        mujoco.mj_forward(planner_model, planner_data)

        feed_yaw = float(assembly_target.place_pose[2])
        feed_pose = (feed_xy[0], feed_xy[1], feed_yaw)
        try:
            plan_single_piece_layout_for_robot(
                model=planner_model,
                data=planner_data,
                joint_infos=joint_infos,
                site_id=tcp_id,
                source_pose=(feed_pose[0], feed_pose[1], 0.0),
                place_pose=(assembly_target.place_pose[0], assembly_target.place_pose[1], 0.0),
            )
            chosen_feed_pose = feed_pose
        except RuntimeError:
            chosen_feed_pose = None

        if chosen_feed_pose is None:
            continue

        reachable_total += 1
        reachable_candidates.append(
            PieceTask(
                piece=manifest_by_id[manifest_piece_id],
                assembly_target=assembly_target,
                feed_pose=chosen_feed_pose,
                arm=arm,
            )
        )

    if requested_target and not reachable_candidates:
        raise RuntimeError(
            f"Requested piece {requested_target} is not reachable from the fixed feed pose to its solved target pose."
        )
    if not reachable_candidates:
        raise RuntimeError(
            "No solved piece targets are reachable from the fixed feed pose under the current robot/tool setup."
        )
    if requested_target:
        return [reachable_candidates[0]], reachable_total

    has_explicit_sequence = all(
        assembly_targets[task.piece["piece_id"]].sequence_index >= 0 for task in reachable_candidates
    )
    if has_explicit_sequence:
        reachable_candidates.sort(key=lambda task: task.assembly_target.sequence_index)
        return reachable_candidates[: min(max_count, len(reachable_candidates))], reachable_total

    task_by_grid = {
        (task.assembly_target.row, task.assembly_target.col): task
        for task in reachable_candidates
    }
    remaining = set(task_by_grid)
    components: list[list[tuple[int, int]]] = []
    while remaining:
        seed = next(iter(remaining))
        queue = [seed]
        remaining.remove(seed)
        component: list[tuple[int, int]] = []
        while queue:
            rc = queue.pop(0)
            component.append(rc)
            r, c = rc
            for nb in ((r, c - 1), (r - 1, c), (r + 1, c), (r, c + 1)):
                if nb in remaining:
                    remaining.remove(nb)
                    queue.append(nb)
        components.append(component)
    largest_component = max(components, key=len)
    task_by_grid = {rc: task_by_grid[rc] for rc in largest_component}
    component_tasks = list(task_by_grid.values())
    center_rc = np.asarray(
        [
            0.5 * (max(task.assembly_target.row for task in component_tasks) + min(task.assembly_target.row for task in component_tasks)),
            0.5 * (max(task.assembly_target.col for task in component_tasks) + min(task.assembly_target.col for task in component_tasks)),
        ],
        dtype=np.float64,
    )
    start_rc = min(
        task_by_grid,
        key=lambda rc: float(np.linalg.norm(np.asarray(rc, dtype=np.float64) - center_rc)),
    )
    compact_positions: list[tuple[int, int]] = []
    queue: list[tuple[int, int]] = [start_rc]
    seen: set[tuple[int, int]] = {start_rc}
    while queue and len(compact_positions) < min(max_count, len(task_by_grid)):
        rc = queue.pop(0)
        compact_positions.append(rc)
        r, c = rc
        neighbors = [(r, c - 1), (r - 1, c), (r + 1, c), (r, c + 1)]
        neighbors = [nb for nb in neighbors if nb in task_by_grid and nb not in seen]
        neighbors.sort(key=lambda nb: float(np.linalg.norm(np.asarray(nb, dtype=np.float64) - center_rc)))
        for nb in neighbors:
            seen.add(nb)
            queue.append(nb)

    compact_tasks = [task_by_grid[rc] for rc in compact_positions]
    left_candidates = sorted(
        (task for task in compact_tasks if task.arm == "left"),
        key=lambda task: (task.assembly_target.col, task.assembly_target.row),
    )
    right_candidates = sorted(
        (task for task in compact_tasks if task.arm == "right"),
        key=lambda task: (task.assembly_target.col, task.assembly_target.row),
    )

    tasks: list[PieceTask] = []
    turn = "left" if len(left_candidates) >= len(right_candidates) else "right"
    while len(tasks) < min(max_count, len(compact_tasks)) and (left_candidates or right_candidates):
        if turn == "left":
            if left_candidates:
                tasks.append(left_candidates.pop(0))
            elif right_candidates:
                tasks.append(right_candidates.pop(0))
            turn = "right"
        else:
            if right_candidates:
                tasks.append(right_candidates.pop(0))
            elif left_candidates:
                tasks.append(left_candidates.pop(0))
            turn = "left"
    return tasks, reachable_total


def yaw_to_quat_wxyz(yaw_rad: float) -> np.ndarray:
    half = 0.5 * yaw_rad
    return np.asarray([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)


def rpy_to_quat_wxyz(rpy: np.ndarray) -> np.ndarray:
    r, p, y = rpy.tolist()
    cr = math.cos(r * 0.5)
    sr = math.sin(r * 0.5)
    cp = math.cos(p * 0.5)
    sp = math.sin(p * 0.5)
    cy = math.cos(y * 0.5)
    sy = math.sin(y * 0.5)
    return np.asarray(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )


def quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.asarray(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def quat_conj_wxyz(q: np.ndarray) -> np.ndarray:
    return np.asarray([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_rotate_vec_wxyz(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qv = np.asarray([0.0, v[0], v[1], v[2]], dtype=np.float64)
    return quat_mul_wxyz(quat_mul_wxyz(q, qv), quat_conj_wxyz(q))[1:]


def mat33_to_quat_wxyz(mat: np.ndarray) -> np.ndarray:
    m = mat.reshape(3, 3)
    tr = float(np.trace(m))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        return np.asarray(
            [
                0.25 * s,
                (m[2, 1] - m[1, 2]) / s,
                (m[0, 2] - m[2, 0]) / s,
                (m[1, 0] - m[0, 1]) / s,
            ],
            dtype=np.float64,
        )
    if m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        return np.asarray(
            [
                (m[2, 1] - m[1, 2]) / s,
                0.25 * s,
                (m[0, 1] + m[1, 0]) / s,
                (m[0, 2] + m[2, 0]) / s,
            ],
            dtype=np.float64,
        )
    if m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        return np.asarray(
            [
                (m[0, 2] - m[2, 0]) / s,
                (m[0, 1] + m[1, 0]) / s,
                0.25 * s,
                (m[1, 2] + m[2, 1]) / s,
            ],
            dtype=np.float64,
        )
    s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
    return np.asarray(
        [
            (m[1, 0] - m[0, 1]) / s,
            (m[0, 2] + m[2, 0]) / s,
            (m[1, 2] + m[2, 1]) / s,
            0.25 * s,
        ],
        dtype=np.float64,
    )


def parse_quat_wxyz(s: str | None, default=(1.0, 0.0, 0.0, 0.0)) -> np.ndarray:
    if not s:
        return np.asarray(default, dtype=np.float64)
    vals = [float(x) for x in s.strip().split()]
    if len(vals) != 4:
        return np.asarray(default, dtype=np.float64)
    return np.asarray(vals, dtype=np.float64)


def load_visual_urdf(path: Path) -> tuple[dict[str, list[dict]], list[dict]]:
    root = ET.parse(str(path)).getroot()
    links: dict[str, list[dict]] = {}
    for link in root.findall("link"):
        name = link.get("name", "")
        geoms: list[dict] = []
        for node in link.findall("visual"):
            origin = node.find("origin")
            xyz = parse_xyz(origin.get("xyz") if origin is not None else None)
            rpy = parse_xyz(origin.get("rpy") if origin is not None else None)
            geom = node.find("geometry")
            if geom is None:
                continue
            mesh = geom.find("mesh")
            box = geom.find("box")
            if mesh is not None:
                geoms.append(
                    {
                        "type": "mesh",
                        "filename": mesh.get("filename", ""),
                        "scale": parse_xyz(mesh.get("scale"), default=(1.0, 1.0, 1.0)),
                        "xyz": xyz,
                        "rpy": rpy,
                    }
                )
            elif box is not None:
                geoms.append(
                    {
                        "type": "box",
                        "size": parse_xyz(box.get("size")),
                        "xyz": xyz,
                        "rpy": rpy,
                    }
                )
        links[name] = geoms

    joints: list[dict] = []
    for joint in root.findall("joint"):
        origin = joint.find("origin")
        joints.append(
            {
                "name": joint.get("name", ""),
                "type": joint.get("type", "fixed"),
                "parent": joint.find("parent").get("link"),
                "child": joint.find("child").get("link"),
                "xyz": parse_xyz(origin.get("xyz") if origin is not None else None),
                "rpy": parse_xyz(origin.get("rpy") if origin is not None else None),
            }
        )
    return links, joints


def build_mesh_asset_name(
    asset: ET.Element,
    asset_cache: dict[tuple[str, tuple[float, float, float]], str],
    abs_path: Path,
    scale: np.ndarray,
    name_prefix: str,
) -> str:
    key = (abs_path.as_posix(), (float(scale[0]), float(scale[1]), float(scale[2])))
    if key in asset_cache:
        return asset_cache[key]
    mesh_name = f"{name_prefix}_{len(asset_cache)}"
    ET.SubElement(
        asset,
        "mesh",
        name=mesh_name,
        file=abs_path.as_posix(),
        scale=f"{scale[0]:.9f} {scale[1]:.9f} {scale[2]:.9f}",
    )
    asset_cache[key] = mesh_name
    return mesh_name


def prefer_mujoco_mesh_path(path: Path) -> Path:
    if path.suffix.lower() == ".stl":
        obj_path = path.with_suffix(".obj")
        if obj_path.exists():
            return obj_path
    return path


def append_environment_visuals(
    asset: ET.Element,
    worldbody: ET.Element,
    environment_urdf: Path,
    root_pos: np.ndarray,
) -> None:
    links, joints = load_visual_urdf(environment_urdf)
    env_dir = environment_urdf.parent
    children: dict[str, list[dict]] = {}
    child_link_set: set[str] = set()
    for joint in joints:
        children.setdefault(joint["parent"], []).append(joint)
        child_link_set.add(joint["child"])

    root_links = [name for name in links if name not in child_link_set]
    if not root_links:
        raise RuntimeError(f"Could not determine environment root link from {environment_urdf}")

    asset_cache: dict[tuple[str, tuple[float, float, float]], str] = {}

    def emit_link_visuals(parent_body: ET.Element, link_name: str) -> None:
        if link_name in ENV_EXCLUDED_LINKS:
            return
        for geom in links.get(link_name, []):
            quat = rpy_to_quat_wxyz(geom["rpy"])
            if geom["type"] == "mesh":
                mesh_name = build_mesh_asset_name(
                    asset,
                    asset_cache,
                    prefer_mujoco_mesh_path((env_dir / geom["filename"]).resolve()),
                    geom["scale"],
                    "env_mesh",
                )
                ET.SubElement(
                    parent_body,
                    "geom",
                    type="mesh",
                    mesh=mesh_name,
                    pos=f"{geom['xyz'][0]:.9f} {geom['xyz'][1]:.9f} {geom['xyz'][2]:.9f}",
                    quat=f"{quat[0]:.9f} {quat[1]:.9f} {quat[2]:.9f} {quat[3]:.9f}",
                    rgba="0.64 0.66 0.70 1",
                    contype="0",
                    conaffinity="0",
                    group="1",
                )
            elif geom["type"] == "box":
                half = 0.5 * geom["size"]
                ET.SubElement(
                    parent_body,
                    "geom",
                    type="box",
                    size=f"{half[0]:.9f} {half[1]:.9f} {half[2]:.9f}",
                    pos=f"{geom['xyz'][0]:.9f} {geom['xyz'][1]:.9f} {geom['xyz'][2]:.9f}",
                    quat=f"{quat[0]:.9f} {quat[1]:.9f} {quat[2]:.9f} {quat[3]:.9f}",
                    rgba="0.45 0.49 0.55 0.45",
                    contype="0",
                    conaffinity="0",
                    group="1",
                )

        for joint in children.get(link_name, []):
            if joint["child"] in ENV_EXCLUDED_LINKS:
                continue
            child_quat = rpy_to_quat_wxyz(joint["rpy"])
            child_body = ET.SubElement(
                parent_body,
                "body",
                name=f"env__{joint['child']}",
                pos=f"{joint['xyz'][0]:.9f} {joint['xyz'][1]:.9f} {joint['xyz'][2]:.9f}",
                quat=f"{child_quat[0]:.9f} {child_quat[1]:.9f} {child_quat[2]:.9f} {child_quat[3]:.9f}",
            )
            emit_link_visuals(child_body, joint["child"])

    for root_link in root_links:
        root_body = ET.SubElement(
            worldbody,
            "body",
            name=f"env__{root_link}",
            pos=f"{root_pos[0]:.9f} {root_pos[1]:.9f} {root_pos[2]:.9f}",
            quat="1 0 0 0",
        )
        emit_link_visuals(root_body, root_link)

    # Add two synthetic top connector bars to span between the left and right
    # side frames after the middle frame is removed.
    for name, y in (
        ("env__custom_top_front_connector", TOP_CONNECTOR_Y_FRONT),
        ("env__custom_top_back_connector", TOP_CONNECTOR_Y_BACK),
    ):
        ET.SubElement(
            worldbody,
            "geom",
            name=name,
            type="box",
            pos=f"0.000000000 {y:.9f} {TOP_CONNECTOR_Z:.9f}",
            size=f"{TOP_CONNECTOR_HALF_LENGTH:.9f} {TOP_CONNECTOR_HALF_THICKNESS:.9f} {TOP_CONNECTOR_HALF_THICKNESS:.9f}",
            rgba="0.36 0.39 0.44 1",
            contype="0",
            conaffinity="0",
            group="1",
        )


def clone_robot_subtree(body: ET.Element, prefix: str, rgba: str) -> ET.Element:
    clone = ET.fromstring(ET.tostring(body, encoding="unicode"))
    for elem in clone.iter():
        name = elem.get("name")
        if name:
            elem.set("name", f"{prefix}{name}")
        if elem.tag == "geom":
            elem.set("rgba", rgba)
    return clone


def clone_robot_actuators(actuator_root: ET.Element, prefix: str) -> list[ET.Element]:
    cloned: list[ET.Element] = []
    for actuator in list(actuator_root):
        act_clone = ET.fromstring(ET.tostring(actuator, encoding="unicode"))
        if act_clone.get("name"):
            act_clone.set("name", f"{prefix}{act_clone.get('name')}")
        if act_clone.get("joint"):
            act_clone.set("joint", f"{prefix}{act_clone.get('joint')}")
        cloned.append(act_clone)
    return cloned


def site_rotmat(data: mujoco.MjData, site_id: int) -> np.ndarray:
    return np.asarray(data.site_xmat[site_id], dtype=np.float64).reshape(3, 3).copy()


def orientation_error_world(desired_rot: np.ndarray, current_rot: np.ndarray) -> np.ndarray:
    # Standard orientation error expressed in the world frame.
    return 0.5 * (
        np.cross(current_rot[:, 0], desired_rot[:, 0])
        + np.cross(current_rot[:, 1], desired_rot[:, 1])
        + np.cross(current_rot[:, 2], desired_rot[:, 2])
    )


def smoothstep01(alpha: float) -> float:
    alpha = min(1.0, max(0.0, alpha))
    return alpha * alpha * (3.0 - 2.0 * alpha)


def rotz(theta: float) -> np.ndarray:
    c = math.cos(theta)
    s = math.sin(theta)
    return np.asarray([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def tool_rotation_from_piece_yaw(base_rot: np.ndarray, piece_yaw_rad: float) -> np.ndarray:
    return rotz(piece_yaw_rad) @ base_rot


def wrap_angle_rad(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def apply_tool_axis_yaw_offset(q: np.ndarray, joint_infos: list[dict], yaw_offset_rad: float) -> np.ndarray:
    q_out = np.asarray(q, dtype=np.float64).copy()
    yaw_offset_rad = wrap_angle_rad(yaw_offset_rad)
    q_out[-1] = float(np.clip(q_out[-1] + yaw_offset_rad, joint_infos[-1]["low"], joint_infos[-1]["high"]))
    return q_out


def align_detected_yaw_to_reference(detected_yaw_deg: float, reference_yaw_rad: float) -> float:
    detected = math.radians(detected_yaw_deg)
    candidates = [
        detected,
        -detected,
        detected + math.pi,
        -detected + math.pi,
        detected - math.pi,
        -detected - math.pi,
    ]
    return min(candidates, key=lambda a: abs(wrap_angle_rad(a - reference_yaw_rad)))


def get_robot_joint_info(
    model: mujoco.MjModel,
    include_prefix: str | None = None,
    exclude_prefix: str | None = None,
) -> list[dict]:
    infos: list[dict] = []
    for jid in range(model.njnt):
        if model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or f"joint_{jid}"
        if include_prefix is not None and not name.startswith(include_prefix):
            continue
        if exclude_prefix is not None and name.startswith(exclude_prefix):
            continue
        qadr = model.jnt_qposadr[jid]
        vadr = model.jnt_dofadr[jid]
        low, high = model.jnt_range[jid]
        infos.append(
            {
                "jid": jid,
                "name": name,
                "qadr": qadr,
                "vadr": vadr,
                "low": float(low),
                "high": float(high),
            }
        )
    return infos


def get_piece_state_handles(model: mujoco.MjModel, selected: list[dict]) -> dict[str, dict]:
    handles: dict[str, dict] = {}
    for item in selected:
        joint_name = f"{item['piece_id']}_freejoint"
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if jid < 0:
            raise RuntimeError(f"Could not find freejoint for piece: {item['piece_id']}")
        handles[item["piece_id"]] = {
            "jid": jid,
            "qadr": model.jnt_qposadr[jid],
            "vadr": model.jnt_dofadr[jid],
        }
    return handles


def write_piece_pose(data: mujoco.MjData, handle: dict, pos: np.ndarray, quat: np.ndarray) -> None:
    qadr = int(handle["qadr"])
    vadr = int(handle["vadr"])
    data.qpos[qadr : qadr + 3] = pos
    data.qpos[qadr + 3 : qadr + 7] = quat
    data.qvel[vadr : vadr + 6] = 0.0


def build_scene_xml(
    urdf_path: Path,
    mesh_source: str,
    selected: list[dict],
    target_piece: dict | None,
    placements: dict[str, tuple[float, float, float]],
    environment_urdf: Path | None = None,
    include_d435i_camera: bool = False,
    camera_config: dict | None = None,
    offscreen_width: int | None = None,
    offscreen_height: int | None = None,
) -> str:
    robot_xml = build_mjcf_from_urdf(urdf_path, mesh_source=mesh_source)
    root = ET.fromstring(robot_xml)
    root.set("model", "meca_puzzle_pick_place_demo")

    asset = root.find("asset")
    worldbody = root.find("worldbody")
    option = root.find("option")
    visual = root.find("visual")
    actuator = root.find("actuator")
    if asset is None or worldbody is None or option is None:
        raise RuntimeError("Unexpected MJCF generated from URDF.")
    if actuator is None:
        raise RuntimeError("Generated robot MJCF is missing actuators.")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    global_visual = visual.find("global")
    if global_visual is None:
        global_visual = ET.SubElement(visual, "global")
    color_mode = color_mode_from_config(camera_config) if camera_config is not None else {"width": 1280, "height": 720, "fps": 30}
    offwidth = max(int(color_mode["width"]), int(offscreen_width or 0))
    offheight = max(int(color_mode["height"]), int(offscreen_height or 0))
    if offwidth <= 0:
        offwidth = int(color_mode["width"])
    if offheight <= 0:
        offheight = int(color_mode["height"])
    global_visual.set("offwidth", str(offwidth))
    global_visual.set("offheight", str(offheight))
    configure_scene_lighting(root, worldbody)

    table_geom = next((geom for geom in worldbody.findall("geom") if geom.get("name") == "table"), None)
    if table_geom is not None:
        worldbody.remove(table_geom)

    robot_root_body = None
    for child in worldbody.findall("body"):
        if child.get("name") == "meca_base_link":
            robot_root_body = child
            break
    if robot_root_body is None:
        raise RuntimeError("Could not find the primary robot root body in generated MJCF.")

    option.set("gravity", "0 0 0")
    option.set("timestep", "0.002")

    ET.SubElement(asset, "material", name="mat_piece", rgba="0.93 0.93 0.93 1", specular="0.03", shininess="0.05")
    ET.SubElement(asset, "material", name="mat_target", rgba="0.94 0.76 0.22 1", specular="0.06", shininess="0.08")
    ET.SubElement(asset, "material", name="mat_outline", rgba="0.08 0.08 0.08 1", specular="0.00", shininess="0.00")

    if environment_urdf is not None and environment_urdf.exists():
        append_environment_visuals(asset, worldbody, environment_urdf, ENV_ROOT_POS)
    if include_d435i_camera:
        append_d435i_visual(
            asset,
            worldbody,
            **(camera_append_kwargs_from_config(camera_config) if camera_config is not None else {}),
        )

    # Mirror the existing left robot across the shared world frame to match the
    # dual-arm `meca_ws` layout: left robot at x=-0.25, right robot at x=+0.25.
    second_robot = clone_robot_subtree(robot_root_body, "robot2__", "0.70 0.74 0.80 1")
    root_pos = parse_xyz(robot_root_body.get("pos"))
    root_quat = parse_quat_wxyz(robot_root_body.get("quat"))
    mirror_quat = quat_mul_wxyz(yaw_to_quat_wxyz(math.pi), root_quat)
    second_robot.set("pos", f"{-root_pos[0]:.9f} {root_pos[1]:.9f} {root_pos[2]:.9f}")
    second_robot.set(
        "quat",
        f"{mirror_quat[0]:.9f} {mirror_quat[1]:.9f} {mirror_quat[2]:.9f} {mirror_quat[3]:.9f}",
    )
    worldbody.append(second_robot)
    for actuator_clone in clone_robot_actuators(actuator, "robot2__"):
        actuator.append(actuator_clone)

    target_piece_id = target_piece["piece_id"] if target_piece is not None else ""
    if target_piece_id and target_piece_id not in placements:
        raise RuntimeError("Target piece placement missing.")

    for i, item in enumerate(selected):
        vis = Path(item["visual_obj"]).resolve().as_posix()
        col = Path(item["collision_obj"]).resolve().as_posix()
        vis_scale = np.asarray(item.get("mesh_scale", [1.0, 1.0, 1.0]), dtype=np.float64)
        col_scale = np.asarray(item.get("collision_mesh_scale", vis_scale), dtype=np.float64)
        outline_scale = vis_scale.copy()
        outline_scale[0] *= 1.015
        outline_scale[1] *= 1.015
        ET.SubElement(
            asset,
            "mesh",
            name=f"piece_vis_{i}",
            file=vis,
            scale=f"{vis_scale[0]:.9f} {vis_scale[1]:.9f} {vis_scale[2]:.9f}",
        )
        ET.SubElement(
            asset,
            "mesh",
            name=f"piece_outline_{i}",
            file=vis,
            scale=f"{outline_scale[0]:.9f} {outline_scale[1]:.9f} {outline_scale[2]:.9f}",
        )
        ET.SubElement(
            asset,
            "mesh",
            name=f"piece_col_{i}",
            file=col,
            scale=f"{col_scale[0]:.9f} {col_scale[1]:.9f} {col_scale[2]:.9f}",
        )

    for i, item in enumerate(selected):
        pose = placements[item["piece_id"]]
        px, py, pz, pyaw = pose
        quat = yaw_to_quat_wxyz(pyaw)
        body = ET.SubElement(
            worldbody,
            "body",
            name=f"piece_body_{item['piece_id']}",
            pos=f"{px:.6f} {py:.6f} {pz:.6f}",
            quat=f"{quat[0]:.9f} {quat[1]:.9f} {quat[2]:.9f} {quat[3]:.9f}",
        )
        ET.SubElement(body, "freejoint", name=f"{item['piece_id']}_freejoint")
        material = "mat_target" if item["piece_id"] == target_piece_id else "mat_piece"
        ET.SubElement(
            body,
            "geom",
            name=f"{item['piece_id']}_outline_geom",
            type="mesh",
            mesh=f"piece_outline_{i}",
            material="mat_outline",
            pos="0 0 -0.00012",
            contype="0",
            conaffinity="0",
            group="2",
        )
        ET.SubElement(
            body,
            "geom",
            name=f"{item['piece_id']}_visual_geom",
            type="mesh",
            mesh=f"piece_vis_{i}",
            material=material,
            contype="0",
            conaffinity="0",
            group="2",
        )
        ET.SubElement(
            body,
            "geom",
            name=f"{item['piece_id']}_collision_geom",
            type="mesh",
            mesh=f"piece_col_{i}",
            density="750",
            friction="1.0 0.02 0.001",
            rgba="0 0 0 0",
            group="3",
        )

    return ET.tostring(root, encoding="unicode")


def build_dual_robot_planner_model(
    urdf_path: Path,
    mesh_source: str,
    environment_urdf: Path | None = None,
) -> tuple[mujoco.MjModel, mujoco.MjData, list[dict], list[dict], int, int]:
    scene_xml = build_scene_xml(
        urdf_path=urdf_path,
        mesh_source="collision",
        selected=[],
        target_piece=None,
        placements={},
        environment_urdf=environment_urdf,
        include_d435i_camera=False,
        camera_config=None,
        offscreen_width=None,
        offscreen_height=None,
    )
    model = mujoco.MjModel.from_xml_string(scene_xml)
    data = mujoco.MjData(model)
    left_joint_infos = get_robot_joint_info(model, exclude_prefix="robot2__")
    right_joint_infos = get_robot_joint_info(model, include_prefix="robot2__")
    left_tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "suction_tcp")
    right_tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "robot2__suction_tcp")
    if len(left_joint_infos) != 6 or len(right_joint_infos) != 6:
        raise RuntimeError(
            f"Expected 6 joints per robot in planner model, got left={len(left_joint_infos)} right={len(right_joint_infos)}"
        )
    if left_tcp_id < 0 or right_tcp_id < 0:
        raise RuntimeError("Planner model missing suction TCP sites.")
    return model, data, left_joint_infos, right_joint_infos, left_tcp_id, right_tcp_id


def solve_pose_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    joint_infos: list[dict],
    site_id: int,
    q_init: np.ndarray,
    target_pos: np.ndarray,
    target_rot: np.ndarray,
    max_iters: int = 250,
    tol: float = 0.003,
    rot_tol: float = 0.08,
    rot_weight: float = 0.35,
) -> IKResult:
    q = q_init.copy()
    qadrs = [int(info["qadr"]) for info in joint_infos]
    vadrs = [int(info["vadr"]) for info in joint_infos]
    lowers = np.asarray([info["low"] for info in joint_infos], dtype=np.float64)
    uppers = np.asarray([info["high"] for info in joint_infos], dtype=np.float64)

    for _ in range(max_iters):
        for idx, qadr in enumerate(qadrs):
            data.qpos[qadr] = q[idx]
        mujoco.mj_forward(model, data)
        pos_err_vec = target_pos - data.site_xpos[site_id]
        current_rot = site_rotmat(data, site_id)
        rot_err_vec = orientation_error_world(target_rot, current_rot)
        pos_err = float(np.linalg.norm(pos_err_vec))
        rot_err = float(np.linalg.norm(rot_err_vec))
        if pos_err < tol and rot_err < rot_tol:
            return IKResult(q=q.copy(), pos_err=pos_err, rot_err=rot_err)

        jacp = np.zeros((3, model.nv), dtype=np.float64)
        jacr = np.zeros((3, model.nv), dtype=np.float64)
        mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
        j = np.vstack([jacp[:, vadrs], rot_weight * jacr[:, vadrs]])
        err = np.concatenate([pos_err_vec, rot_weight * rot_err_vec])
        damp = 1e-4
        dq = j.T @ np.linalg.solve(j @ j.T + damp * np.eye(6), err)
        q = np.clip(q + 0.8 * dq, lowers, uppers)

    for idx, qadr in enumerate(qadrs):
        data.qpos[qadr] = q[idx]
    mujoco.mj_forward(model, data)
    final_pos_err_vec = target_pos - data.site_xpos[site_id]
    final_rot_err_vec = orientation_error_world(target_rot, site_rotmat(data, site_id))
    raise RuntimeError(
        "IK did not converge. "
        f"target={target_pos.tolist()} "
        f"final_pos_error={float(np.linalg.norm(final_pos_err_vec)):.6f} "
        f"final_rot_error={float(np.linalg.norm(final_rot_err_vec)):.6f}"
    )


def solve_pose_ik_multi_seed(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    joint_infos: list[dict],
    site_id: int,
    q_inits: list[np.ndarray],
    target_pos: np.ndarray,
    target_rot: np.ndarray,
    max_iters: int = 250,
    tol: float = 0.003,
    rot_tol: float = 0.08,
    rot_weight: float = 0.35,
) -> IKResult:
    last_error: RuntimeError | None = None
    for q_init in q_inits:
        try:
            return solve_pose_ik(
                model=model,
                data=data,
                joint_infos=joint_infos,
                site_id=site_id,
                q_init=np.asarray(q_init, dtype=np.float64),
                target_pos=target_pos,
                target_rot=target_rot,
                max_iters=max_iters,
                tol=tol,
                rot_tol=rot_tol,
                rot_weight=rot_weight,
            )
        except RuntimeError as exc:
            last_error = exc
    if last_error is None:
        raise RuntimeError("IK failed before any seed was evaluated.")
    raise last_error


def plan_single_piece_layout_for_robot(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    joint_infos: list[dict],
    site_id: int,
    source_pose: tuple[float, float, float],
    place_pose: tuple[float, float, float],
) -> LayoutPlan:
    home_q = np.zeros(len(joint_infos), dtype=np.float64)
    for i, info in enumerate(joint_infos):
        data.qpos[int(info["qadr"])] = home_q[i]
    mujoco.mj_forward(model, data)
    base_rot = site_rotmat(data, site_id)

    def can_reach_pose(x: float, y: float, yaw_rad: float) -> bool:
        piece_pos = np.asarray([x, y, TABLE_Z + 0.5 * PIECE_THICKNESS], dtype=np.float64)
        desired_rot = tool_rotation_from_piece_yaw(base_rot, yaw_rad)
        hover_target = piece_pos + np.asarray([0.0, 0.0, 0.085], dtype=np.float64)
        pick_target = piece_pos + np.asarray([0.0, 0.0, SUCTION_CONTACT_MARGIN], dtype=np.float64)
        try:
            hover_sol = solve_pose_ik_multi_seed(
                model, data, joint_infos, site_id, [home_q], hover_target, desired_rot
            )
            solve_pose_ik_multi_seed(
                model, data, joint_infos, site_id, [hover_sol.q, home_q], pick_target, desired_rot
            )
            return hover_sol.q.copy()
        except RuntimeError:
            return None

    source_hover_q = can_reach_pose(source_pose[0], source_pose[1], source_pose[2])
    if source_hover_q is None:
        raise RuntimeError(
            "Fixed feed pose is not reachable by the current robot/tool setup. "
            f"feed_pose=({source_pose[0]:.4f}, {source_pose[1]:.4f}, {math.degrees(source_pose[2]):.1f} deg)"
        )
    place_hover_q = can_reach_pose(place_pose[0], place_pose[1], place_pose[2])
    if place_hover_q is None:
        raise RuntimeError(
            "Target assembly pose is not reachable by the current robot/tool setup. "
            f"place_pose=({place_pose[0]:.4f}, {place_pose[1]:.4f}, {math.degrees(place_pose[2]):.1f} deg)"
        )
    piece_pos = np.asarray([place_pose[0], place_pose[1], TABLE_Z + 0.5 * PIECE_THICKNESS], dtype=np.float64)
    place_rot = tool_rotation_from_piece_yaw(base_rot, place_pose[2])
    place_hover_target = piece_pos + np.asarray([0.0, 0.0, 0.085], dtype=np.float64)
    place_pick_target = piece_pos + np.asarray([0.0, 0.0, SUCTION_CONTACT_MARGIN], dtype=np.float64)
    try:
        place_hover_from_source = solve_pose_ik_multi_seed(
            model,
            data,
            joint_infos,
            site_id,
            [source_hover_q, place_hover_q, home_q],
            place_hover_target,
            place_rot,
        ).q
        solve_pose_ik_multi_seed(
            model,
            data,
            joint_infos,
            site_id,
            [place_hover_from_source, place_hover_q, home_q],
            place_pick_target,
            place_rot,
        )
    except RuntimeError as exc:
        raise RuntimeError(
            "Source-to-place transition is not reachable for the current feed yaw and target pose."
        ) from exc

    return LayoutPlan(
        placements={},
        source_pose=source_pose,
        place_pose=place_pose,
    )


def build_motion_plan(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    joint_infos: list[dict],
    site_id: int,
    source_piece_center_pos: np.ndarray,
    place_piece_center_pos: np.ndarray,
    piece_thickness: float,
    base_tool_rot: np.ndarray,
    source_piece_yaw_rad: float,
    place_piece_yaw_rad: float,
    rng: random.Random,
    speed_scale: float,
) -> list[Segment]:
    home_q = np.zeros(len(joint_infos), dtype=np.float64)
    top_offset = np.asarray([0.0, 0.0, 0.5 * piece_thickness], dtype=np.float64)
    source_rot = base_tool_rot
    place_rot = base_tool_rot
    source_hover_pos = source_piece_center_pos + top_offset + np.asarray([0.0, 0.0, 0.085], dtype=np.float64)
    source_pick_pos = source_piece_center_pos + top_offset + np.asarray([0.0, 0.0, SUCTION_CONTACT_MARGIN], dtype=np.float64)
    place_hover_pos = place_piece_center_pos + top_offset + np.asarray([0.0, 0.0, 0.085], dtype=np.float64)
    place_pick_pos = place_piece_center_pos + top_offset + np.asarray([0.0, 0.0, SUCTION_CONTACT_MARGIN], dtype=np.float64)

    source_hover_q = solve_pose_ik_multi_seed(
        model, data, joint_infos, site_id, [home_q], source_hover_pos, source_rot
    ).q
    source_pick_q = solve_pose_ik_multi_seed(
        model, data, joint_infos, site_id, [source_hover_q, home_q], source_pick_pos, source_rot
    ).q
    place_hover_q = solve_pose_ik_multi_seed(
        model, data, joint_infos, site_id, [source_hover_q, home_q], place_hover_pos, place_rot
    ).q
    place_pick_q = solve_pose_ik_multi_seed(
        model, data, joint_infos, site_id, [place_hover_q, home_q], place_pick_pos, place_rot
    ).q

    place_hover_q_aligned = place_hover_q.copy()
    place_pick_q_aligned = place_pick_q.copy()

    def dt(base: float) -> float:
        scale = max(speed_scale, 1e-6)
        return max(0.04, base / scale)

    segments: list[Segment] = []
    current = home_q.copy()
    segments.append(Segment("hold_home", dt(0.5), current.copy(), current.copy()))
    segments.append(Segment("move_source_hover", dt(3.5), current.copy(), source_hover_q.copy()))
    current = source_hover_q.copy()
    segments.append(Segment("move_source_pick", dt(2.0), current.copy(), source_pick_q.copy()))
    current = source_pick_q.copy()
    segments.append(Segment("attach_piece", dt(0.35), current.copy(), current.copy(), suction_on=True))
    segments.append(Segment("lift_piece", dt(2.0), current.copy(), source_hover_q.copy()))
    current = source_hover_q.copy()
    segments.append(Segment("move_place_hover", dt(3.0), current.copy(), place_hover_q_aligned.copy()))
    current = place_hover_q_aligned.copy()
    segments.append(Segment("move_place_pick", dt(2.0), current.copy(), place_pick_q_aligned.copy()))
    current = place_pick_q_aligned.copy()
    segments.append(Segment("release_piece", dt(0.35), current.copy(), current.copy(), suction_off=True))
    segments.append(Segment("retreat_hover", dt(2.0), current.copy(), place_hover_q_aligned.copy()))
    current = place_hover_q_aligned.copy()
    segments.append(Segment("realign_tool_home_yaw", dt(0.8), current.copy(), place_hover_q.copy()))
    current = place_hover_q.copy()
    segments.append(Segment("return_home", dt(3.0), current.copy(), home_q.copy()))
    return segments


def build_secondary_motion_plan(
    joint_infos: list[dict],
    total_duration: float,
    rng: random.Random,
) -> list[Segment]:
    q_home = np.zeros(len(joint_infos), dtype=np.float64)
    lower = np.asarray([info["low"] for info in joint_infos], dtype=np.float64)
    upper = np.asarray([info["high"] for info in joint_infos], dtype=np.float64)

    # Small irregular motions so the second arm is visibly alive without sweeping
    # through a large workspace volume.
    amplitude = np.asarray([0.18, 0.22, 0.20, 0.30, 0.20, 0.30], dtype=np.float64)
    amplitude = np.minimum(amplitude, 0.10 * (upper - lower))

    waypoint_count = max(5, int(total_duration / 0.8))
    hold_duration = max(0.04, min(0.10, 0.08 * total_duration))
    move_duration = max(0.05, (total_duration - 2.0 * hold_duration) / max(1, waypoint_count + 1))

    segments: list[Segment] = [Segment("robot2_hold_start", hold_duration, q_home.copy(), q_home.copy())]
    current = q_home.copy()
    for idx in range(waypoint_count):
        q_rand = np.clip(
            np.asarray([rng.uniform(-1.0, 1.0) for _ in joint_infos], dtype=np.float64) * amplitude,
            lower,
            upper,
        )
        segments.append(Segment(f"robot2_random_{idx+1}", move_duration, current.copy(), q_rand.copy()))
        current = q_rand.copy()
    segments.append(Segment("robot2_return_home", hold_duration + move_duration, current.copy(), q_home.copy()))
    return segments


def observe_piece_from_camera(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    camera_config: dict,
    target_piece_id: str,
) -> PieceObservation:
    color_mode = color_mode_from_config(camera_config)
    seg_renderer = mujoco.Renderer(
        model,
        height=int(color_mode["height"]),
        width=int(color_mode["width"]),
    )
    seg_renderer.enable_segmentation_rendering()
    try:
        seg_renderer.update_scene(data, camera="d435i_color_camera")
        seg = seg_renderer.render()
        detections = detect_puzzle_pieces_from_segmentation(
            model,
            seg,
            piece_geom_lookup=build_piece_geom_lookup(model),
        )
    finally:
        seg_renderer.close()

    target_detection = next((d for d in detections if d.piece_id == target_piece_id), None)
    if target_detection is None:
        raise RuntimeError(f"Camera did not detect target piece {target_piece_id}.")

    top_point = pixel_to_world_on_plane(
        target_detection.center_px,
        camera_config,
        plane_z_m=TABLE_Z + PIECE_THICKNESS,
        stream="color",
    )
    center_point = top_point.copy()
    center_point[2] = TABLE_Z + 0.5 * PIECE_THICKNESS
    return PieceObservation(
        piece_id=target_detection.piece_id,
        center_px=target_detection.center_px,
        yaw_deg=target_detection.yaw_deg,
        top_surface_world_xyz_m=top_point,
        center_world_xyz_m=center_point,
        thickness_m=PIECE_THICKNESS,
    )


def segment_target(seg: Segment, elapsed: float) -> np.ndarray:
    if seg.duration <= 1e-9:
        return seg.q_goal.copy()
    alpha = smoothstep01(elapsed / seg.duration)
    return seg.q_start + alpha * (seg.q_goal - seg.q_start)


def advance_segment_state(
    plan: list[Segment],
    seg_idx: int,
    seg_elapsed: float,
    dt: float,
) -> tuple[int, float, Segment, bool]:
    seg_elapsed += dt
    current_seg = plan[seg_idx]
    if seg_elapsed >= current_seg.duration:
        if seg_idx + 1 < len(plan):
            seg_idx += 1
            current_seg = plan[seg_idx]
            seg_elapsed = 0.0
            just_started = True
        else:
            just_started = False
    else:
        just_started = False
    return seg_idx, seg_elapsed, current_seg, just_started


def set_robot_configuration(
    data: mujoco.MjData,
    joint_infos: list[dict],
    q_target: np.ndarray,
) -> None:
    for i, info in enumerate(joint_infos):
        data.qpos[int(info["qadr"])] = q_target[i]
        data.qvel[int(info["vadr"])] = 0.0


def has_contact_between_geoms(data: mujoco.MjData, geom1_id: int, geom2_id: int) -> bool:
    for i in range(int(data.ncon)):
        contact = data.contact[i]
        g1 = int(contact.geom1)
        g2 = int(contact.geom2)
        if (g1 == geom1_id and g2 == geom2_id) or (g1 == geom2_id and g2 == geom1_id):
            return True
    return False


def make_demo_camera() -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.lookat[:] = np.asarray([-0.03, 0.0, 0.12], dtype=np.float64)
    cam.distance = 0.76
    cam.azimuth = 132.0
    cam.elevation = -33.0
    return cam


def hide_clean_recording_visuals(model: mujoco.MjModel) -> None:
    """Hide tall rails, overhead camera visuals, and debug markers for clean overview renders."""
    hidden_geom_names = {
        "env__custom_top_front_connector",
        "env__custom_top_back_connector",
        "suction_contact_geom",
        "robot2__suction_contact_geom",
    }
    hidden_site_names = {
        "suction_tcp",
        "robot2__suction_tcp",
    }
    env_mesh_1_id = None
    for mesh_id in range(model.nmesh):
        mesh_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mesh_id)
        if mesh_name == "env_mesh_1":
            env_mesh_1_id = mesh_id
            break

    for geom_id in range(model.ngeom):
        geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
        should_hide = False
        if geom_name.startswith("d435i_") or geom_name in hidden_geom_names:
            should_hide = True
        elif env_mesh_1_id is not None and int(model.geom_dataid[geom_id]) == env_mesh_1_id:
            should_hide = True
        if should_hide:
            model.geom_rgba[geom_id, 3] = 0.0

    for site_id in range(model.nsite):
        site_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, site_id) or ""
        if site_name in hidden_site_names:
            model.site_rgba[site_id, 3] = 0.0


def open_video_writer(path: Path, fps: int, width: int, height: int):
    if cv2 is None:
        raise RuntimeError(
            "OpenCV is required to save MP4 recordings in this environment. "
            "Install `opencv-python`, or record a GIF instead."
        )
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (int(width), int(height)))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open MP4 writer: {path}")
    return writer


def run_demo(args: argparse.Namespace) -> int:
    camera_config = load_d435i_pose_config(Path(args.camera_config).resolve())
    color_mode = color_mode_from_config(camera_config)
    rng = random.Random(args.seed)
    items = load_manifest(Path(args.manifest).resolve())
    assembly_layout_path = Path(args.assembly_layout).resolve()
    assembly_layout = json.loads(assembly_layout_path.read_text(encoding="utf-8"))
    if args.num_pieces != 1:
        print(
            f"Warning: legacy --num-pieces is ignored in the dual-arm assembly flow; "
            f"use --assembly-piece-count instead (requested num_pieces={args.num_pieces})."
        )
    if "placements" in assembly_layout:
        subset_targets, _ = load_assembly_targets(
            assembly_layout_path,
            assembly_center_xy=(args.assembly_center_x, args.assembly_center_y),
            col_pitch=args.assembly_col_pitch,
            row_pitch=args.assembly_row_pitch,
        )
        full_layout_x, full_layout_y = estimate_explicit_layout_footprint(items, subset_targets)
        print(
            "Assembly layout footprint estimate: "
            f"{full_layout_x:.3f}m x {full_layout_y:.3f}m "
            f"for explicit placement set with {len(subset_targets)} pieces."
        )
        print(
            "Selected assembly target set: "
            f"{len(subset_targets)} explicit placements from {assembly_layout_path.name}."
        )
    else:
        full_layout_x, full_layout_y = estimate_layout_footprint(
            items,
            int(assembly_layout["rows"]),
            int(assembly_layout["cols"]),
            args.assembly_row_pitch,
            args.assembly_col_pitch,
        )
        print(
            "Assembly layout footprint estimate: "
            f"{full_layout_x:.3f}m x {full_layout_y:.3f}m "
            f"for {assembly_layout['rows']}x{assembly_layout['cols']}={assembly_layout['rows'] * assembly_layout['cols']} pieces."
        )
        subset_targets = build_rotated_subset_targets(
            assembly_layout=assembly_layout,
            center_xy=(args.assembly_center_x, args.assembly_center_y),
            row_pitch=args.assembly_row_pitch,
            col_pitch=args.assembly_col_pitch,
            subset_row_count=int(args.subset_row_count),
            subset_col_count=int(args.subset_col_count),
            subset_row_start=int(args.subset_row_start),
            subset_col_start=int(args.subset_col_start),
            global_rotation_deg=float(args.assembly_global_rotation_deg),
        )
        print(
            "Selected assembly subset: "
            f"{args.subset_row_count}x{args.subset_col_count}={len(subset_targets)} pieces, "
            f"rows [{args.subset_row_start}, {args.subset_row_start + args.subset_row_count - 1}], "
            f"columns [{args.subset_col_start}, {args.subset_col_start + args.subset_col_count - 1}], "
            f"global_rotation={args.assembly_global_rotation_deg:.1f} deg."
        )

    if ("rows" in assembly_layout and "cols" in assembly_layout) and assembly_layout["rows"] * assembly_layout["cols"] >= 160:
        print(
            "Warning: the current solved layout has 160 pieces. "
            "That footprint is larger than the reliable single-arm assembly region in this demo. "
            "For stable experiments, expect to switch to a smaller puzzle set or add explicit dual-arm placement planning."
        )

    urdf_path = Path(args.urdf).resolve()
    left_workspace_points = load_workspace_points(DEFAULT_WORKSPACE_POINTS_PATH.resolve())
    right_workspace_points = mirrored_workspace_points(left_workspace_points)
    environment_urdf = Path(args.environment_urdf).resolve() if args.environment_urdf else None
    tasks, reachable_total = select_dual_arm_piece_tasks(
        items=items,
        assembly_targets=subset_targets,
        urdf_path=urdf_path,
        mesh_source=args.mesh_source,
        left_feed_xy=(args.feed_x, args.feed_y),
        right_feed_xy=(args.robot2_feed_x, args.robot2_feed_y),
        left_workspace_points=left_workspace_points,
        right_workspace_points=right_workspace_points,
        environment_urdf=environment_urdf,
        rng=rng,
        target_piece_id=args.target_piece_id,
        max_count=min(len(subset_targets), max(1, int(args.assembly_piece_count))),
        feed_yaw_attempts=max(1, int(args.feed_yaw_attempts)),
    )
    print(
        f"Reachable solved piece targets from dual fixed feed poses: {reachable_total} / {len(subset_targets)}. "
        f"Sequential assembly count for this run: {len(tasks)}."
    )
    if len(tasks) < min(len(subset_targets), max(1, int(args.assembly_piece_count))):
        print(
            f"Warning: requested {args.assembly_piece_count} pieces, but the current dual-arm setup can only execute "
            f"{len(tasks)} pieces in this subset without IK failures."
        )
    selected = [task.piece for task in tasks]
    target_piece = tasks[0].piece
    target_assembly = tasks[0].assembly_target
    overlay_labels_by_piece_id = {
        task.piece["piece_id"]: f"r{task.assembly_target.row + 1}c{task.assembly_target.col + 1}"
        for task in tasks
    }
    layout = LayoutPlan(
        placements={},
        source_pose=tasks[0].feed_pose,
        place_pose=tasks[0].assembly_target.place_pose,
    )
    for idx, task in enumerate(tasks):
        if idx == 0:
            layout.placements[task.piece["piece_id"]] = (
                task.feed_pose[0],
                task.feed_pose[1],
                TABLE_Z + 0.5 * PIECE_THICKNESS,
                task.feed_pose[2],
            )
        else:
            hidden_pos, _ = hidden_pose(idx)
            layout.placements[task.piece["piece_id"]] = (
                float(hidden_pos[0]),
                float(hidden_pos[1]),
                float(hidden_pos[2]),
                0.0,
            )
    scene_xml = build_scene_xml(
        urdf_path=urdf_path,
        mesh_source=args.mesh_source,
        selected=selected,
        target_piece=target_piece,
        placements=layout.placements,
        environment_urdf=environment_urdf,
        include_d435i_camera=True,
        camera_config=camera_config,
        offscreen_width=max(int(args.record_width), int(color_mode["width"])) if (args.record_gif or args.record_video) else None,
        offscreen_height=max(int(args.record_height), int(color_mode["height"])) if (args.record_gif or args.record_video) else None,
    )

    save_xml = Path(args.save_xml).resolve()
    save_xml.parent.mkdir(parents=True, exist_ok=True)
    save_xml.write_text(scene_xml, encoding="utf-8")
    print(f"Generated MJCF: {save_xml}")
    print(
        f"Feed poses fixed at left=({args.feed_x:.3f}, {args.feed_y:.3f}) m "
        f"right=({args.robot2_feed_x:.3f}, {args.robot2_feed_y:.3f}) m. "
        f"First piece: {target_piece['piece_id']} ({tasks[0].arm}) -> {target_assembly.layout_piece_id} "
        f"grid=({target_assembly.row}, {target_assembly.col}) "
        f"place=({layout.place_pose[0]:.3f}, {layout.place_pose[1]:.3f}) "
        f"place_yaw={math.degrees(layout.place_pose[2]):.1f} deg "
        f"feed_yaw={math.degrees(layout.source_pose[2]):.1f} deg"
    )

    model = mujoco.MjModel.from_xml_string(scene_xml)
    data = mujoco.MjData(model)
    joint_infos = get_robot_joint_info(model, exclude_prefix="robot2__")
    robot2_joint_infos = get_robot_joint_info(model, include_prefix="robot2__")
    if len(joint_infos) != 6:
        raise RuntimeError(f"Expected 6 joints for robot1, found {len(joint_infos)}")
    if len(robot2_joint_infos) != 6:
        raise RuntimeError(f"Expected 6 joints for robot2, found {len(robot2_joint_infos)}")

    piece_handles = get_piece_state_handles(model, selected)
    for idx, task in enumerate(tasks):
        handle = piece_handles[task.piece["piece_id"]]
        if idx == 0:
            source_piece_pos = np.asarray([task.feed_pose[0], task.feed_pose[1], TABLE_Z + 0.5 * PIECE_THICKNESS], dtype=np.float64)
            source_piece_quat = yaw_to_quat_wxyz(task.feed_pose[2])
            write_piece_pose(data, handle, source_piece_pos, source_piece_quat)
        else:
            pos, quat = hidden_pose(idx)
            write_piece_pose(data, handle, pos, quat)

    tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "suction_tcp")
    if tcp_id < 0:
        raise RuntimeError("Could not find suction_tcp site in model.")
    robot2_tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "robot2__suction_tcp")
    if robot2_tcp_id < 0:
        raise RuntimeError("Could not find robot2__suction_tcp site in model.")
    suction_contact_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "suction_contact_geom")
    robot2_suction_contact_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "robot2__suction_contact_geom")
    if suction_contact_geom_id < 0 or robot2_suction_contact_geom_id < 0:
        raise RuntimeError("Could not find suction contact geoms for both robots in model.")
    for info in joint_infos:
        data.qpos[info["qadr"]] = 0.0
    for info in robot2_joint_infos:
        data.qpos[info["qadr"]] = 0.0
    mujoco.mj_forward(model, data)
    q_home_left = np.zeros(len(joint_infos), dtype=np.float64)
    q_home_right = np.zeros(len(robot2_joint_infos), dtype=np.float64)
    left_qadrs = [int(info["qadr"]) for info in joint_infos]
    right_qadrs = [int(info["qadr"]) for info in robot2_joint_infos]
    arm_configs = {
        "left": {
            "joint_infos": joint_infos,
            "tcp_id": tcp_id,
            "contact_geom_id": suction_contact_geom_id,
            "q_home": q_home_left,
        },
        "right": {
            "joint_infos": robot2_joint_infos,
            "tcp_id": robot2_tcp_id,
            "contact_geom_id": robot2_suction_contact_geom_id,
            "q_home": q_home_right,
        },
    }
    record_frames: list[np.ndarray] = []
    record_writer = None
    renderer = None
    rgb_renderer = None
    seg_renderer = None
    cam = None
    frame_stride = max(1, int(args.record_frame_stride))
    rgb_frame_stride = 2
    show_rgb_window = (not args.headless) and (not args.no_rgb_window)
    show_piece_overlay = show_rgb_window and (not args.no_piece_overlay)
    piece_geom_lookup = build_piece_geom_lookup(model) if show_piece_overlay else {}

    if args.record_gif or args.record_video:
        if args.record_clean_scene:
            hide_clean_recording_visuals(model)
            mujoco.mj_forward(model, data)
        renderer = mujoco.Renderer(model, height=int(args.record_height), width=int(args.record_width))
        cam = make_demo_camera()
        if args.record_video:
            video_path = Path(args.record_video).resolve()
            video_path.parent.mkdir(parents=True, exist_ok=True)
            record_writer = open_video_writer(
                video_path,
                fps=int(args.record_fps),
                width=int(args.record_width),
                height=int(args.record_height),
            )

    if show_rgb_window:
        if cv2 is None:
            raise RuntimeError(
                "OpenCV is required for the live RGB camera window. "
                "Install `opencv-python`, or rerun with `--no-rgb-window`."
            )
        rgb_renderer = mujoco.Renderer(
            model,
            height=int(color_mode["height"]),
            width=int(color_mode["width"]),
        )
        if show_piece_overlay:
            seg_renderer = mujoco.Renderer(
                model,
                height=int(color_mode["height"]),
                width=int(color_mode["width"]),
            )
            seg_renderer.enable_segmentation_rendering()
        cv2.namedWindow("D435 RGB", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("D435 RGB", 960, 540)

    target_handle = None
    target_collision_geom_id = -1
    place_piece_pos = np.zeros(3, dtype=np.float64)
    place_piece_quat = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    active_arm = "left"
    active_joint_infos = joint_infos
    active_tcp_id = tcp_id
    active_contact_geom_id = suction_contact_geom_id
    grasp_active = False
    rel_pos = np.zeros(3, dtype=np.float64)
    rel_quat = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    plan: list[Segment] = []
    total_duration = 0.0
    task_idx = 0
    completed_records: list[dict] = []

    def maybe_show_rgb(step_idx: int) -> None:
        if rgb_renderer is None or (step_idx % rgb_frame_stride != 0):
            return
        rgb_renderer.update_scene(data, camera="d435i_color_camera")
        rgb = rgb_renderer.render()
        bgr = rgb[:, :, ::-1].copy()
        if seg_renderer is not None:
            seg_renderer.update_scene(data, camera="d435i_color_camera")
            seg = seg_renderer.render()
            detections = detect_puzzle_pieces_from_segmentation(
                model,
                seg,
                piece_geom_lookup=piece_geom_lookup,
            )
            bgr = overlay_piece_detections_bgr(
                bgr,
                detections,
                labels_by_piece_id=overlay_labels_by_piece_id,
            )
        cv2.imshow("D435 RGB", bgr)
        cv2.waitKey(1)

    def update_piece_follow() -> None:
        nonlocal grasp_active, rel_pos, rel_quat
        if not grasp_active:
            return
        if target_handle is None:
            return
        tcp_pos = np.asarray(data.site_xpos[active_tcp_id], dtype=np.float64)
        tcp_quat = mat33_to_quat_wxyz(np.asarray(data.site_xmat[active_tcp_id], dtype=np.float64))
        piece_pos = tcp_pos + quat_rotate_vec_wxyz(tcp_quat, rel_pos)
        piece_quat = quat_mul_wxyz(tcp_quat, rel_quat)
        write_piece_pose(data, target_handle, piece_pos, piece_quat)

    def maybe_toggle_suction(seg: Segment, just_started: bool) -> None:
        nonlocal grasp_active, rel_pos, rel_quat
        if not just_started:
            return
        if seg.suction_on and not grasp_active:
            if target_handle is None:
                raise RuntimeError("No active target handle set for suction_on.")
            set_robot_configuration(data, active_joint_infos, seg.q_start)
            mujoco.mj_forward(model, data)
            tcp_pos = np.asarray(data.site_xpos[active_tcp_id], dtype=np.float64)
            tcp_quat = mat33_to_quat_wxyz(np.asarray(data.site_xmat[active_tcp_id], dtype=np.float64))
            piece_pos = np.asarray(data.qpos[target_handle["qadr"] : target_handle["qadr"] + 3], dtype=np.float64)
            piece_quat = np.asarray(data.qpos[target_handle["qadr"] + 3 : target_handle["qadr"] + 7], dtype=np.float64)
            contact_distance = float(np.linalg.norm(tcp_pos - piece_pos))
            if not has_contact_between_geoms(data, active_contact_geom_id, target_collision_geom_id):
                raise RuntimeError(
                    f"Suction engage requested before suction contact was established. "
                    f"tcp_to_piece_center_distance={contact_distance:.6f} m"
                )
            rel_pos = quat_rotate_vec_wxyz(quat_conj_wxyz(tcp_quat), piece_pos - tcp_pos)
            rel_quat = quat_mul_wxyz(quat_conj_wxyz(tcp_quat), piece_quat)
            grasp_active = True
            print("Suction engaged.")
        if seg.suction_off and grasp_active:
            if target_handle is None:
                raise RuntimeError("No active target handle set for suction_off.")
            set_robot_configuration(data, active_joint_infos, seg.q_start)
            mujoco.mj_forward(model, data)
            update_piece_follow()
            mujoco.mj_forward(model, data)
            piece_pos = np.asarray(data.qpos[target_handle["qadr"] : target_handle["qadr"] + 3], dtype=np.float64)
            piece_pos[0] = place_piece_pos[0]
            piece_pos[1] = place_piece_pos[1]
            piece_pos[2] = place_piece_pos[2]
            write_piece_pose(data, target_handle, piece_pos, place_piece_quat.copy())
            grasp_active = False
            print("Suction released.")
    
    def activate_task(current_task_idx: int) -> tuple[int, float, Segment]:
        nonlocal target_handle, target_collision_geom_id, place_piece_pos, place_piece_quat, plan, total_duration
        nonlocal active_arm, active_joint_infos, active_tcp_id, active_contact_geom_id
        nonlocal grasp_active, rel_pos, rel_quat
        grasp_active = False
        rel_pos[:] = 0.0
        rel_quat[:] = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        task = tasks[current_task_idx]
        active_arm = task.arm
        active_joint_infos = arm_configs[active_arm]["joint_infos"]
        active_tcp_id = arm_configs[active_arm]["tcp_id"]
        active_contact_geom_id = arm_configs[active_arm]["contact_geom_id"]
        target_handle = piece_handles[task.piece["piece_id"]]
        target_collision_geom_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_GEOM,
            f"{task.piece['piece_id']}_collision_geom",
        )
        if target_collision_geom_id < 0:
            raise RuntimeError(f"Could not find collision geom for target piece {task.piece['piece_id']}.")
        source_piece_pos = np.asarray([task.feed_pose[0], task.feed_pose[1], TABLE_Z + 0.5 * PIECE_THICKNESS], dtype=np.float64)
        source_piece_quat = yaw_to_quat_wxyz(task.feed_pose[2])
        place_piece_pos = np.asarray(
            [task.assembly_target.place_pose[0], task.assembly_target.place_pose[1], TABLE_Z + 0.5 * PIECE_THICKNESS],
            dtype=np.float64,
        )
        place_piece_quat = yaw_to_quat_wxyz(task.assembly_target.place_pose[2])
        set_robot_configuration(data, joint_infos, q_home_left)
        set_robot_configuration(data, robot2_joint_infos, q_home_right)
        mujoco.mj_forward(model, data)
        write_piece_pose(data, target_handle, source_piece_pos, source_piece_quat)
        mujoco.mj_forward(model, data)
        observation = observe_piece_from_camera(model, data, camera_config, task.piece["piece_id"])
        grasp_yaw_rad = task.feed_pose[2]
        base_tool_rot = site_rotmat(data, active_tcp_id)
        record = {
            "piece_id": observation.piece_id,
            "layout_piece_id": task.assembly_target.layout_piece_id,
            "arm": active_arm,
            "world_xyz_m": [float(v) for v in observation.center_world_xyz_m.tolist()],
            "yaw_deg": float(observation.yaw_deg),
            "grasp_yaw_deg": float(math.degrees(grasp_yaw_rad)),
            "target_xyz_m": [float(place_piece_pos[0]), float(place_piece_pos[1]), float(place_piece_pos[2])],
            "target_yaw_deg": float(math.degrees(task.assembly_target.place_pose[2])),
            "thickness_m": float(observation.thickness_m),
            "feed_pose_xyz_yaw_m_deg": [
                float(task.feed_pose[0]),
                float(task.feed_pose[1]),
                float(TABLE_Z + 0.5 * PIECE_THICKNESS),
                float(math.degrees(task.feed_pose[2])),
            ],
            "grid_rc": [int(task.assembly_target.row), int(task.assembly_target.col)],
        }
        completed_records.append(record)
        print(json.dumps(record, ensure_ascii=False))
        plan = build_motion_plan(
            model,
            data,
            active_joint_infos,
            active_tcp_id,
            observation.center_world_xyz_m,
            place_piece_pos,
            observation.thickness_m,
            base_tool_rot,
            0.0,
            task.assembly_target.place_pose[2],
            rng,
            args.speed_scale,
        )
        total_duration = sum(seg.duration for seg in plan)
        print(
            f"Piece {current_task_idx + 1}/{len(tasks)} ({active_arm}) motion duration: "
            f"{total_duration:.1f}s across {len(plan)} segments"
        )
        seg_idx_local = 0
        seg_elapsed_local = 0.0
        current_seg_local = plan[0]
        maybe_toggle_suction(current_seg_local, just_started=True)
        return seg_idx_local, seg_elapsed_local, current_seg_local

    seg_idx, seg_elapsed, current_seg = activate_task(task_idx)
    sequence_completed = False

    if args.headless:
        max_total_steps = int(max(1.0, math.ceil(sum(2.0 for _ in tasks) / model.opt.timestep) + 2000))
        for step_idx in range(max_total_steps):
            q_target = segment_target(current_seg, seg_elapsed)
            if active_arm == "left":
                set_robot_configuration(data, joint_infos, q_target)
                set_robot_configuration(data, robot2_joint_infos, q_home_right)
            else:
                set_robot_configuration(data, joint_infos, q_home_left)
                set_robot_configuration(data, robot2_joint_infos, q_target)
            update_piece_follow()
            mujoco.mj_forward(model, data)
            if renderer is not None and cam is not None and (step_idx % frame_stride == 0):
                renderer.update_scene(data, camera=cam)
                frame = renderer.render().copy()
                if record_writer is not None:
                    record_writer.write(frame[:, :, ::-1])
                elif args.record_gif:
                    record_frames.append(frame)

            seg_idx, seg_elapsed, current_seg, just_started = advance_segment_state(
                plan, seg_idx, seg_elapsed, model.opt.timestep
            )
            if just_started:
                maybe_toggle_suction(current_seg, just_started=True)
            if seg_idx == (len(plan) - 1) and seg_elapsed >= current_seg.duration:
                if task_idx + 1 < len(tasks):
                    task_idx += 1
                    seg_idx, seg_elapsed, current_seg = activate_task(task_idx)
                    continue
                sequence_completed = True
                break
    else:
        try:
            import mujoco.viewer as viewer
        except Exception as e:
            raise RuntimeError(f"MuJoCo viewer unavailable: {e}") from e

        with viewer.launch_passive(model, data) as v:
            step_idx = 0
            while v.is_running():
                q_target = segment_target(current_seg, seg_elapsed)
                if active_arm == "left":
                    set_robot_configuration(data, joint_infos, q_target)
                    set_robot_configuration(data, robot2_joint_infos, q_home_right)
                else:
                    set_robot_configuration(data, joint_infos, q_home_left)
                    set_robot_configuration(data, robot2_joint_infos, q_target)
                update_piece_follow()
                mujoco.mj_forward(model, data)
                if renderer is not None and cam is not None and (step_idx % frame_stride == 0):
                    renderer.update_scene(data, camera=cam)
                    frame = renderer.render().copy()
                    if record_writer is not None:
                        record_writer.write(frame[:, :, ::-1])
                    elif args.record_gif:
                        record_frames.append(frame)
                maybe_show_rgb(step_idx)
                v.sync()
                time.sleep(model.opt.timestep)
                step_idx += 1

                seg_idx, seg_elapsed, current_seg, just_started = advance_segment_state(
                    plan, seg_idx, seg_elapsed, model.opt.timestep
                )
                if just_started:
                    maybe_toggle_suction(current_seg, just_started=True)

                if seg_idx == (len(plan) - 1) and seg_elapsed >= current_seg.duration:
                    if task_idx + 1 < len(tasks):
                        task_idx += 1
                        seg_idx, seg_elapsed, current_seg = activate_task(task_idx)
                        continue
                    sequence_completed = True
                    break

    if (not sequence_completed) and seg_idx == (len(plan) - 1) and seg_elapsed >= (current_seg.duration - 1e-6) and task_idx == len(tasks) - 1:
        sequence_completed = True

    if not sequence_completed:
        raise RuntimeError("Sequential assembly demo did not complete all piece cycles.")

    final_rgb_path = Path(args.save_final_rgb).resolve()
    final_rgb_path.parent.mkdir(parents=True, exist_ok=True)
    final_rgb_renderer = rgb_renderer
    owns_final_rgb_renderer = False
    if final_rgb_renderer is None:
        final_rgb_renderer = mujoco.Renderer(
            model,
            height=int(color_mode["height"]),
            width=int(color_mode["width"]),
        )
        owns_final_rgb_renderer = True
    final_rgb_renderer.update_scene(data, camera="d435i_color_camera")
    final_rgb = final_rgb_renderer.render()
    imageio.imwrite(final_rgb_path, final_rgb)
    print(f"Saved final D435 RGB frame: {final_rgb_path}")

    final_overlay_path = Path(args.save_final_rgb_overlay).resolve()
    final_overlay_path.parent.mkdir(parents=True, exist_ok=True)
    final_seg_renderer = seg_renderer
    owns_final_seg_renderer = False
    if final_seg_renderer is None:
        final_seg_renderer = mujoco.Renderer(
            model,
            height=int(color_mode["height"]),
            width=int(color_mode["width"]),
        )
        final_seg_renderer.enable_segmentation_rendering()
        owns_final_seg_renderer = True
    final_seg_renderer.update_scene(data, camera="d435i_color_camera")
    final_seg = final_seg_renderer.render()
    final_detections = detect_puzzle_pieces_from_segmentation(
        model,
        final_seg,
        piece_geom_lookup=build_piece_geom_lookup(model),
    )
    final_overlay_bgr = overlay_piece_detections_bgr(
        final_rgb[:, :, ::-1].copy(),
        final_detections,
        labels_by_piece_id=overlay_labels_by_piece_id,
    )
    imageio.imwrite(final_overlay_path, final_overlay_bgr[:, :, ::-1])
    print(f"Saved final D435 RGB overlay frame: {final_overlay_path}")

    if record_writer is not None:
        record_writer.release()
        print(f"Saved video: {Path(args.record_video).resolve()}")
    if renderer is not None and args.record_gif:
        gif_path = Path(args.record_gif).resolve()
        gif_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(gif_path, record_frames, fps=int(args.record_fps))
        print(f"Saved GIF: {gif_path}")
    if renderer is not None:
        renderer.close()
    if rgb_renderer is not None:
        rgb_renderer.close()
    if owns_final_rgb_renderer and final_rgb_renderer is not None:
        final_rgb_renderer.close()
    if owns_final_seg_renderer and final_seg_renderer is not None:
        final_seg_renderer.close()
    if seg_renderer is not None:
        seg_renderer.close()
        seg_renderer = None
    if rgb_renderer is not None:
        cv2.destroyAllWindows()

    for i, qadr in enumerate(left_qadrs):
        q_home_left[i] = data.qpos[qadr]
    for i, qadr in enumerate(right_qadrs):
        q_home_right[i] = data.qpos[qadr]

    final_piece_pos = np.asarray(data.qpos[target_handle["qadr"] : target_handle["qadr"] + 3], dtype=np.float64)
    print(f"Final active piece xyz: {final_piece_pos[0]:.6f} {final_piece_pos[1]:.6f} {final_piece_pos[2]:.6f}")
    print(f"Final left robot qpos: {' '.join(f'{q_home_left[i]:.4f}' for i in range(len(q_home_left)))}")
    print(f"Final right robot qpos: {' '.join(f'{q_home_right[i]:.4f}' for i in range(len(q_home_right)))}")
    save_obs = Path(args.save_observations).resolve()
    save_obs.parent.mkdir(parents=True, exist_ok=True)
    save_obs.write_text(json.dumps(completed_records, indent=2), encoding="utf-8")
    print(f"Saved structured observations: {save_obs}")
    print("Sequential pick-and-place demo complete.")
    return 0


def main() -> int:
    args = parse_args()
    return run_demo(args)


if __name__ == "__main__":
    raise SystemExit(main())
