#!/usr/bin/env python3
"""
Batch-convert puzzle SVG pieces to MuJoCo-ready OBJ meshes.

Pipeline covered (first four steps):
1) Validate/parse SVG contour path
2) Extrude 2D polygon to thin 3D mesh (visual)
3) Mesh post-process: center mesh origin, enforce winding
4) Build simplified collision mesh (convex hull or box)

Outputs:
- visual_objs/*.obj
- collision_objs/*.obj
- piece_manifest.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable

import numpy as np


_CMD_RE = re.compile(r"[MmLlHhVvCcQqSsTtAaZz]|[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
_LEN_RE = re.compile(r"^\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*([a-zA-Z%]*)\s*$")
REPO_ROOT = Path(__file__).resolve().parent.parent


def resolve_repo_path(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else REPO_ROOT / path


def parse_length_to_mm(raw: str | None) -> float | None:
    if raw is None:
        return None
    m = _LEN_RE.match(raw.strip())
    if not m:
        return None
    val = float(m.group(1))
    unit = (m.group(2) or "").lower()
    if unit in ("", "px"):
        # SVG default: 96 px/in.
        return val * 25.4 / 96.0
    if unit == "mm":
        return val
    if unit == "cm":
        return val * 10.0
    if unit == "m":
        return val * 1000.0
    if unit == "in":
        return val * 25.4
    if unit == "pt":
        return val * 25.4 / 72.0
    if unit == "pc":
        return val * 25.4 / 6.0
    return None


def parse_viewbox(root: ET.Element) -> tuple[float, float, float, float] | None:
    vb = root.attrib.get("viewBox", None)
    if not vb:
        return None
    vals = vb.replace(",", " ").split()
    if len(vals) != 4:
        return None
    return float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3])


def pick_main_path_d(root: ET.Element) -> str:
    best_d = None
    best_score = None
    for elem in root.iter():
        if not elem.tag.lower().endswith("path"):
            continue
        d = elem.attrib.get("d", "").strip()
        if not d:
            continue
        score = float(len(d))
        stroke = str(elem.attrib.get("stroke", "")).strip().lower()
        fill = str(elem.attrib.get("fill", "")).strip().lower()
        if stroke and stroke != "none":
            score += 1e6
        if "z" in d.lower():
            score += 1e5
        if fill == "none":
            score += 1e4
        if best_score is None or score > best_score:
            best_score = score
            best_d = d
    if not best_d:
        raise ValueError("No valid <path d='...'> found in SVG.")
    return best_d


def _sample_line(p0: np.ndarray, p1: np.ndarray, max_step: float) -> np.ndarray:
    dist = float(np.linalg.norm(p1 - p0))
    n = max(2, int(math.ceil(dist / max(1e-9, max_step))) + 1)
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)[1:]
    return p0[None, :] * (1.0 - t[:, None]) + p1[None, :] * t[:, None]


def _sample_quadratic(
    p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, max_step: float
) -> np.ndarray:
    chord = float(np.linalg.norm(p2 - p0))
    n = max(10, int(math.ceil(chord / max(1e-9, max_step))) * 2 + 1)
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)[1:]
    omt = 1.0 - t
    pts = (omt**2)[:, None] * p0 + (2.0 * omt * t)[:, None] * p1 + (t**2)[:, None] * p2
    return pts


def _sample_cubic(
    p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, max_step: float
) -> np.ndarray:
    chord = float(np.linalg.norm(p3 - p0))
    n = max(12, int(math.ceil(chord / max(1e-9, max_step))) * 3 + 1)
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)[1:]
    omt = 1.0 - t
    pts = (
        (omt**3)[:, None] * p0
        + (3.0 * (omt**2) * t)[:, None] * p1
        + (3.0 * omt * (t**2))[:, None] * p2
        + (t**3)[:, None] * p3
    )
    return pts


def _tokenize_svg_path(d: str) -> list[str]:
    return _CMD_RE.findall(d.replace(",", " "))


def parse_svg_path_points(d: str, max_step: float) -> np.ndarray:
    toks = _tokenize_svg_path(d)
    if not toks:
        raise ValueError("Empty path data.")

    i = 0
    cmd = None
    prev_cmd = None
    cur = np.array([0.0, 0.0], dtype=np.float64)
    start = None
    points: list[list[float]] = []
    last_ctrl_cubic = None
    last_ctrl_quad = None

    def is_cmd(x: str) -> bool:
        return bool(re.fullmatch(r"[MmLlHhVvCcQqSsTtAaZz]", x))

    def read_num() -> float:
        nonlocal i
        if i >= len(toks):
            raise ValueError("Unexpected end of path data.")
        v = float(toks[i])
        i += 1
        return v

    while i < len(toks):
        tok = toks[i]
        if is_cmd(tok):
            cmd = tok
            i += 1
        elif cmd is None:
            raise ValueError("Path starts without command.")

        if cmd in ("M", "m"):
            first = True
            while i < len(toks) and not is_cmd(toks[i]):
                x = read_num()
                y = read_num()
                p = np.array([x, y], dtype=np.float64)
                if cmd == "m":
                    p = cur + p
                if first:
                    cur = p
                    start = p.copy()
                    points.append(cur.tolist())
                    first = False
                else:
                    seg = _sample_line(cur, p, max_step=max_step)
                    points.extend(seg.tolist())
                    cur = p
            last_ctrl_cubic = None
            last_ctrl_quad = None
            prev_cmd = cmd
            cmd = "L" if cmd == "M" else "l"
            continue

        if cmd in ("L", "l"):
            while i < len(toks) and not is_cmd(toks[i]):
                x = read_num()
                y = read_num()
                p = np.array([x, y], dtype=np.float64)
                if cmd == "l":
                    p = cur + p
                seg = _sample_line(cur, p, max_step=max_step)
                points.extend(seg.tolist())
                cur = p
            last_ctrl_cubic = None
            last_ctrl_quad = None
            prev_cmd = cmd
            continue

        if cmd in ("H", "h"):
            while i < len(toks) and not is_cmd(toks[i]):
                x = read_num()
                p = np.array([x, cur[1]], dtype=np.float64)
                if cmd == "h":
                    p = np.array([cur[0] + x, cur[1]], dtype=np.float64)
                seg = _sample_line(cur, p, max_step=max_step)
                points.extend(seg.tolist())
                cur = p
            last_ctrl_cubic = None
            last_ctrl_quad = None
            prev_cmd = cmd
            continue

        if cmd in ("V", "v"):
            while i < len(toks) and not is_cmd(toks[i]):
                y = read_num()
                p = np.array([cur[0], y], dtype=np.float64)
                if cmd == "v":
                    p = np.array([cur[0], cur[1] + y], dtype=np.float64)
                seg = _sample_line(cur, p, max_step=max_step)
                points.extend(seg.tolist())
                cur = p
            last_ctrl_cubic = None
            last_ctrl_quad = None
            prev_cmd = cmd
            continue

        if cmd in ("C", "c"):
            while i < len(toks) and not is_cmd(toks[i]):
                x1 = read_num()
                y1 = read_num()
                x2 = read_num()
                y2 = read_num()
                x = read_num()
                y = read_num()
                p1 = np.array([x1, y1], dtype=np.float64)
                p2 = np.array([x2, y2], dtype=np.float64)
                p3 = np.array([x, y], dtype=np.float64)
                if cmd == "c":
                    p1 = cur + p1
                    p2 = cur + p2
                    p3 = cur + p3
                seg = _sample_cubic(cur, p1, p2, p3, max_step=max_step)
                points.extend(seg.tolist())
                cur = p3
                last_ctrl_cubic = p2.copy()
                last_ctrl_quad = None
            prev_cmd = cmd
            continue

        if cmd in ("S", "s"):
            while i < len(toks) and not is_cmd(toks[i]):
                x2 = read_num()
                y2 = read_num()
                x = read_num()
                y = read_num()
                p2 = np.array([x2, y2], dtype=np.float64)
                p3 = np.array([x, y], dtype=np.float64)
                if cmd == "s":
                    p2 = cur + p2
                    p3 = cur + p3
                if prev_cmd in ("C", "c", "S", "s") and last_ctrl_cubic is not None:
                    p1 = 2.0 * cur - last_ctrl_cubic
                else:
                    p1 = cur.copy()
                seg = _sample_cubic(cur, p1, p2, p3, max_step=max_step)
                points.extend(seg.tolist())
                cur = p3
                last_ctrl_cubic = p2.copy()
                last_ctrl_quad = None
            prev_cmd = cmd
            continue

        if cmd in ("Q", "q"):
            while i < len(toks) and not is_cmd(toks[i]):
                x1 = read_num()
                y1 = read_num()
                x = read_num()
                y = read_num()
                p1 = np.array([x1, y1], dtype=np.float64)
                p2 = np.array([x, y], dtype=np.float64)
                if cmd == "q":
                    p1 = cur + p1
                    p2 = cur + p2
                seg = _sample_quadratic(cur, p1, p2, max_step=max_step)
                points.extend(seg.tolist())
                cur = p2
                last_ctrl_quad = p1.copy()
                last_ctrl_cubic = None
            prev_cmd = cmd
            continue

        if cmd in ("T", "t"):
            while i < len(toks) and not is_cmd(toks[i]):
                x = read_num()
                y = read_num()
                p2 = np.array([x, y], dtype=np.float64)
                if cmd == "t":
                    p2 = cur + p2
                if prev_cmd in ("Q", "q", "T", "t") and last_ctrl_quad is not None:
                    p1 = 2.0 * cur - last_ctrl_quad
                else:
                    p1 = cur.copy()
                seg = _sample_quadratic(cur, p1, p2, max_step=max_step)
                points.extend(seg.tolist())
                cur = p2
                last_ctrl_quad = p1.copy()
                last_ctrl_cubic = None
            prev_cmd = cmd
            continue

        if cmd in ("A", "a"):
            raise ValueError("Arc command (A/a) is not supported in this script yet.")

        if cmd in ("Z", "z"):
            if start is not None:
                seg = _sample_line(cur, start, max_step=max_step)
                points.extend(seg.tolist())
                cur = start.copy()
            last_ctrl_cubic = None
            last_ctrl_quad = None
            prev_cmd = cmd
            continue

        raise ValueError(f"Unsupported path command: {cmd}")

    arr = np.asarray(points, dtype=np.float64)
    if len(arr) < 3:
        raise ValueError("Path produced too few points.")
    return arr


def polygon_area2(poly: np.ndarray) -> float:
    x = poly[:, 0]
    y = poly[:, 1]
    return float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def ensure_ccw(poly: np.ndarray) -> np.ndarray:
    return poly if polygon_area2(poly) > 0.0 else poly[::-1].copy()


def dedupe_points(poly: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    if len(poly) == 0:
        return poly
    out = [poly[0]]
    for p in poly[1:]:
        if float(np.linalg.norm(p - out[-1])) > eps:
            out.append(p)
    arr = np.asarray(out, dtype=np.float64)
    if len(arr) > 1 and float(np.linalg.norm(arr[0] - arr[-1])) <= eps:
        arr = arr[:-1]
    return arr


def segment_intersect(p1, p2, q1, q2, eps: float = 1e-12) -> bool:
    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def on_seg(a, b, c):
        return (
            min(a[0], b[0]) - eps <= c[0] <= max(a[0], b[0]) + eps
            and min(a[1], b[1]) - eps <= c[1] <= max(a[1], b[1]) + eps
        )

    o1 = orient(p1, p2, q1)
    o2 = orient(p1, p2, q2)
    o3 = orient(q1, q2, p1)
    o4 = orient(q1, q2, p2)

    if (o1 * o2 < -eps) and (o3 * o4 < -eps):
        return True
    if abs(o1) <= eps and on_seg(p1, p2, q1):
        return True
    if abs(o2) <= eps and on_seg(p1, p2, q2):
        return True
    if abs(o3) <= eps and on_seg(q1, q2, p1):
        return True
    if abs(o4) <= eps and on_seg(q1, q2, p2):
        return True
    return False


def has_self_intersection(poly: np.ndarray) -> bool:
    n = len(poly)
    for i in range(n):
        a1 = poly[i]
        a2 = poly[(i + 1) % n]
        for j in range(i + 1, n):
            if abs(i - j) <= 1:
                continue
            if i == 0 and j == n - 1:
                continue
            b1 = poly[j]
            b2 = poly[(j + 1) % n]
            if segment_intersect(a1, a2, b1, b2):
                return True
    return False


def polygon_centroid(poly: np.ndarray) -> np.ndarray:
    a2 = polygon_area2(poly)
    if abs(a2) < 1e-18:
        return np.mean(poly, axis=0)
    x = poly[:, 0]
    y = poly[:, 1]
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    cx = np.sum((x + np.roll(x, -1)) * cross) / (3.0 * a2)
    cy = np.sum((y + np.roll(y, -1)) * cross) / (3.0 * a2)
    return np.array([cx, cy], dtype=np.float64)


def point_in_tri(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
    # Barycentric sign test (with boundary treated as inside).
    def sign(p1, p2, p3):
        return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])

    d1 = sign(p, a, b)
    d2 = sign(p, b, c)
    d3 = sign(p, c, a)
    has_neg = (d1 < -1e-12) or (d2 < -1e-12) or (d3 < -1e-12)
    has_pos = (d1 > 1e-12) or (d2 > 1e-12) or (d3 > 1e-12)
    return not (has_neg and has_pos)


def triangulate_earclip(poly: np.ndarray) -> list[tuple[int, int, int]]:
    n = len(poly)
    if n < 3:
        raise ValueError("Polygon has fewer than 3 vertices.")
    idx = list(range(n))
    tris: list[tuple[int, int, int]] = []
    max_loops = 50 * n
    loops = 0
    while len(idx) > 3 and loops < max_loops:
        loops += 1
        cut = False
        m = len(idx)
        for i in range(m):
            ia = idx[(i - 1) % m]
            ib = idx[i]
            ic = idx[(i + 1) % m]
            a = poly[ia]
            b = poly[ib]
            c = poly[ic]
            area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if area <= 1e-15:
                continue
            is_ear = True
            for j in idx:
                if j in (ia, ib, ic):
                    continue
                if point_in_tri(poly[j], a, b, c):
                    is_ear = False
                    break
            if is_ear:
                tris.append((ia, ib, ic))
                idx.pop(i)
                cut = True
                break
        if not cut:
            # Fallback: remove the most collinear vertex then continue.
            best_i = None
            best_abs_area = None
            m = len(idx)
            for i in range(m):
                ia = idx[(i - 1) % m]
                ib = idx[i]
                ic = idx[(i + 1) % m]
                a = poly[ia]
                b = poly[ib]
                c = poly[ic]
                area = abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
                if best_abs_area is None or area < best_abs_area:
                    best_abs_area = area
                    best_i = i
            if best_i is None:
                break
            idx.pop(best_i)
    if len(idx) == 3:
        tris.append((idx[0], idx[1], idx[2]))
    if len(tris) == 0:
        raise ValueError("Ear clipping failed.")
    return tris


def convex_hull_2d(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) <= 3:
        return ensure_ccw(pts.copy())
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    p = pts[order]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for x in p:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], x) <= 0:
            lower.pop()
        lower.append(x)
    upper = []
    for x in p[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], x) <= 0:
            upper.pop()
        upper.append(x)
    hull = np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)
    return ensure_ccw(hull)


def build_extruded_mesh(poly_xy_m: np.ndarray, thickness_m: float) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    poly = ensure_ccw(np.asarray(poly_xy_m, dtype=np.float64))
    poly = dedupe_points(poly, eps=1e-14)
    if len(poly) < 3:
        raise ValueError("Polygon invalid after dedupe.")

    tris2d = triangulate_earclip(poly)
    n = len(poly)
    z0 = -0.5 * thickness_m
    z1 = 0.5 * thickness_m
    v_bottom = np.column_stack([poly[:, 0], poly[:, 1], np.full(n, z0)])
    v_top = np.column_stack([poly[:, 0], poly[:, 1], np.full(n, z1)])
    vertices = np.vstack([v_bottom, v_top])

    faces: list[tuple[int, int, int]] = []
    # bottom faces (reverse winding)
    for a, b, c in tris2d:
        faces.append((c, b, a))
    # top faces
    for a, b, c in tris2d:
        faces.append((a + n, b + n, c + n))
    # side faces
    for i in range(n):
        j = (i + 1) % n
        b0, b1 = i, j
        t0, t1 = i + n, j + n
        faces.append((b0, b1, t1))
        faces.append((b0, t1, t0))
    return vertices, faces


def build_box_mesh(size_x: float, size_y: float, size_z: float) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    hx, hy, hz = 0.5 * size_x, 0.5 * size_y, 0.5 * size_z
    v = np.array(
        [
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [hx, hy, -hz],
            [-hx, hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, hy, hz],
            [-hx, hy, hz],
        ],
        dtype=np.float64,
    )
    f = [
        (0, 2, 1),
        (0, 3, 2),
        (4, 5, 6),
        (4, 6, 7),
        (0, 1, 5),
        (0, 5, 4),
        (1, 2, 6),
        (1, 6, 5),
        (2, 3, 7),
        (2, 7, 6),
        (3, 0, 4),
        (3, 4, 7),
    ]
    return v, f


def write_obj(path: Path, vertices: np.ndarray, faces: Iterable[tuple[int, int, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write("# Generated by svg_to_mujoco_models.py\n")
        for x, y, z in vertices:
            f.write(f"v {x:.9f} {y:.9f} {z:.9f}\n")
        for a, b, c in faces:
            f.write(f"f {a + 1} {b + 1} {c + 1}\n")


def compute_mm_per_unit(root: ET.Element, viewbox: tuple[float, float, float, float]) -> float:
    _, _, vb_w, vb_h = viewbox
    w_mm = parse_length_to_mm(root.attrib.get("width"))
    h_mm = parse_length_to_mm(root.attrib.get("height"))
    scales = []
    if w_mm is not None and vb_w > 0:
        scales.append(w_mm / vb_w)
    if h_mm is not None and vb_h > 0:
        scales.append(h_mm / vb_h)
    if scales:
        return float(sum(scales) / len(scales))
    # Fallback: assume 1 SVG unit == 1 mm.
    return 1.0


def process_one_svg(
    svg_path: Path,
    out_vis_dir: Path,
    out_col_dir: Path,
    thickness_mm: float,
    sample_step_mm: float,
    collision_model: str,
    check_self_intersection: bool,
) -> dict:
    root = ET.parse(str(svg_path)).getroot()
    viewbox = parse_viewbox(root)
    if viewbox is None:
        raise ValueError("SVG missing valid viewBox.")
    mm_per_unit = compute_mm_per_unit(root, viewbox)
    step_unit = sample_step_mm / max(1e-12, mm_per_unit)
    d = pick_main_path_d(root)
    poly_u = parse_svg_path_points(d, max_step=step_unit)
    poly_u = dedupe_points(poly_u)
    if len(poly_u) < 3:
        raise ValueError("Path contour has fewer than 3 points.")
    poly_u = ensure_ccw(poly_u)

    if check_self_intersection and has_self_intersection(poly_u):
        raise ValueError("Contour has self-intersections.")

    # Convert to meters, then center at polygon centroid for stable mesh origin.
    poly_mm = poly_u * mm_per_unit
    poly_m = poly_mm / 1000.0
    ctr = polygon_centroid(poly_m)
    poly_m = poly_m - ctr[None, :]

    thickness_m = thickness_mm / 1000.0
    vis_v, vis_f = build_extruded_mesh(poly_m, thickness_m=thickness_m)
    if collision_model == "hull":
        hull = convex_hull_2d(poly_m)
        col_v, col_f = build_extruded_mesh(hull, thickness_m=thickness_m)
    else:
        mn = np.min(poly_m, axis=0)
        mx = np.max(poly_m, axis=0)
        sx, sy = float(mx[0] - mn[0]), float(mx[1] - mn[1])
        col_v, col_f = build_box_mesh(max(1e-6, sx), max(1e-6, sy), thickness_m)

    stem = svg_path.stem
    vis_path = out_vis_dir / f"{stem}.obj"
    col_path = out_col_dir / f"{stem}.obj"
    write_obj(vis_path, vis_v, vis_f)
    write_obj(col_path, col_v, col_f)

    mn = np.min(poly_m, axis=0)
    mx = np.max(poly_m, axis=0)
    return {
        "piece_id": stem,
        "svg_path": str(svg_path.resolve()),
        "visual_obj": str(Path("visual_objs") / f"{stem}.obj"),
        "collision_obj": str(Path("collision_objs") / f"{stem}.obj"),
        "collision_model": collision_model,
        "num_contour_points": int(len(poly_m)),
        "thickness_m": float(thickness_m),
        "mm_per_svg_unit": float(mm_per_unit),
        "bbox_xy_size_m": [float(mx[0] - mn[0]), float(mx[1] - mn[1])],
        "centroid_shift_m": [float(ctr[0]), float(ctr[1])],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert puzzle SVGs to MuJoCo OBJ meshes.")
    parser.add_argument(
        "--input-svg-dir",
        default=r"puzzle_sources\shuffled_svg\puzzle_pieces_experimental_set_svg",
        help="Directory with source SVG files.",
    )
    parser.add_argument(
        "--output-root",
        default=r"simulation\assets\piece_model",
        help="Output root for generated mesh assets.",
    )
    parser.add_argument("--thickness-mm", type=float, default=5.0, help="Extrusion thickness in mm.")
    parser.add_argument(
        "--sample-step-mm",
        type=float,
        default=0.8,
        help="Polyline sampling step along SVG paths in mm.",
    )
    parser.add_argument(
        "--collision-model",
        choices=("hull", "box"),
        default="hull",
        help="Simplified collision model type.",
    )
    parser.add_argument("--limit", type=int, default=0, help="Process only first N SVGs if > 0.")
    parser.add_argument(
        "--no-self-intersection-check",
        action="store_true",
        help="Skip contour self-intersection validation.",
    )
    args = parser.parse_args()

    input_dir = resolve_repo_path(args.input_svg_dir).resolve()
    out_root = resolve_repo_path(args.output_root).resolve()
    out_vis_dir = out_root / "visual_objs"
    out_col_dir = out_root / "collision_objs"
    out_root.mkdir(parents=True, exist_ok=True)
    out_vis_dir.mkdir(parents=True, exist_ok=True)
    out_col_dir.mkdir(parents=True, exist_ok=True)

    if not input_dir.exists():
        print(f"[ERROR] input dir not found: {input_dir}")
        return 2

    svgs = sorted(input_dir.glob("*.svg"))
    if not svgs:
        print(f"[ERROR] no SVG files found in: {input_dir}")
        return 2
    if args.limit > 0:
        svgs = svgs[: int(args.limit)]

    results = []
    fails = []
    total = len(svgs)
    for i, svg in enumerate(svgs, start=1):
        try:
            rec = process_one_svg(
                svg_path=svg,
                out_vis_dir=out_vis_dir,
                out_col_dir=out_col_dir,
                thickness_mm=float(args.thickness_mm),
                sample_step_mm=float(args.sample_step_mm),
                collision_model=str(args.collision_model),
                check_self_intersection=not bool(args.no_self_intersection_check),
            )
            results.append(rec)
            print(f"[{i}/{total}] OK   {svg.name}")
        except Exception as e:
            fails.append({"svg": str(svg.resolve()), "reason": str(e)})
            print(f"[{i}/{total}] FAIL {svg.name}  reason={e}")

    manifest = {
        "created_by": "svg_to_mujoco_models.py",
        "input_svg_dir": str(input_dir),
        "output_root": str(out_root),
        "thickness_mm": float(args.thickness_mm),
        "sample_step_mm": float(args.sample_step_mm),
        "collision_model": str(args.collision_model),
        "num_total": int(total),
        "num_success": int(len(results)),
        "num_fail": int(len(fails)),
        "items": results,
        "fails": fails,
    }

    manifest_path = out_root / "piece_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("\nDone.")
    print(f"Manifest: {manifest_path}")
    print(f"Success: {len(results)} / {total}")
    if fails:
        print(f"Failures: {len(fails)} (see manifest fails)")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
