#!/usr/bin/env python3
"""
Simulation-side puzzle piece detection using MuJoCo segmentation rendering.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import mujoco
import numpy as np


@dataclass
class PuzzlePieceDetection:
    piece_id: str
    body_name: str
    geom_id: int
    contour_px: np.ndarray
    center_px: tuple[int, int]
    bbox_px: tuple[int, int, int, int]
    area_px: float
    yaw_deg: float


def build_piece_geom_lookup(model: mujoco.MjModel) -> dict[int, tuple[str, str]]:
    lookup: dict[int, tuple[str, str]] = {}
    for geom_id in range(model.ngeom):
        if int(model.geom_group[geom_id]) != 2:
            continue
        body_id = int(model.geom_bodyid[geom_id])
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
        if not body_name or not body_name.startswith("piece_body_"):
            continue
        piece_id = body_name.removeprefix("piece_body_")
        lookup[geom_id] = (piece_id, body_name)
    return lookup


def _normalize_min_area_rect_angle(rect: tuple) -> float:
    (_, _), (w, h), angle = rect
    if w < h:
        angle += 90.0
    if angle >= 180.0:
        angle -= 180.0
    return float(angle)


def detect_puzzle_pieces_from_segmentation(
    model: mujoco.MjModel,
    segmentation_image: np.ndarray,
    piece_geom_lookup: dict[int, tuple[str, str]] | None = None,
    min_area_px: float = 40.0,
) -> list[PuzzlePieceDetection]:
    if segmentation_image.ndim != 3 or segmentation_image.shape[2] != 2:
        raise ValueError(
            f"Expected segmentation image with shape (H, W, 2), got {segmentation_image.shape}"
        )

    if piece_geom_lookup is None:
        piece_geom_lookup = build_piece_geom_lookup(model)

    obj_ids = segmentation_image[..., 0]
    obj_types = segmentation_image[..., 1]
    geom_type_id = int(mujoco.mjtObj.mjOBJ_GEOM)
    detections: list[PuzzlePieceDetection] = []

    for geom_id, (piece_id, body_name) in piece_geom_lookup.items():
        mask = np.logical_and(obj_types == geom_type_id, obj_ids == geom_id)
        if not np.any(mask):
            continue

        mask_u8 = (mask.astype(np.uint8) * 255)
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        contour = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(contour))
        if area < min_area_px:
            continue

        moments = cv2.moments(contour)
        if abs(moments["m00"]) < 1e-9:
            x, y, w, h = cv2.boundingRect(contour)
            cx = int(x + 0.5 * w)
            cy = int(y + 0.5 * h)
        else:
            cx = int(round(moments["m10"] / moments["m00"]))
            cy = int(round(moments["m01"] / moments["m00"]))

        x, y, w, h = cv2.boundingRect(contour)
        yaw_deg = _normalize_min_area_rect_angle(cv2.minAreaRect(contour))
        detections.append(
            PuzzlePieceDetection(
                piece_id=piece_id,
                body_name=body_name,
                geom_id=int(geom_id),
                contour_px=contour,
                center_px=(cx, cy),
                bbox_px=(x, y, w, h),
                area_px=area,
                yaw_deg=yaw_deg,
            )
        )

    detections.sort(key=lambda d: (d.center_px[1], d.center_px[0]))
    return detections


def overlay_piece_detections_bgr(
    bgr_image: np.ndarray,
    detections: list[PuzzlePieceDetection],
    labels_by_piece_id: dict[str, str] | None = None,
) -> np.ndarray:
    overlay = bgr_image.copy()
    for det in detections:
        cv2.drawContours(overlay, [det.contour_px], -1, (10, 10, 10), 3, lineType=cv2.LINE_AA)
        cv2.circle(overlay, det.center_px, 3, (40, 90, 240), -1, lineType=cv2.LINE_AA)
        if labels_by_piece_id is not None and det.piece_id in labels_by_piece_id:
            label = str(labels_by_piece_id[det.piece_id])
        else:
            label = f"{det.piece_id}"
        label_pos = (det.center_px[0] + 6, det.center_px[1] - 6)
        cv2.putText(
            overlay,
            label,
            label_pos,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (10, 10, 10),
            3,
            lineType=cv2.LINE_AA,
        )
        cv2.putText(
            overlay,
            label,
            label_pos,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (235, 245, 245),
            1,
            lineType=cv2.LINE_AA,
        )
    status = f"detected pieces: {len(detections)}"
    cv2.putText(
        overlay,
        status,
        (18, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (15, 15, 15),
        3,
        lineType=cv2.LINE_AA,
    )
    cv2.putText(
        overlay,
        status,
        (18, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (30, 220, 250),
        1,
        lineType=cv2.LINE_AA,
    )
    return overlay
