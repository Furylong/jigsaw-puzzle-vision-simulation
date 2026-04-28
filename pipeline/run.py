import json
import itertools
import re
import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2 as cv
import joblib
import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent


def resolve_repo_path(path: Path | str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def repo_path(path: Path | str) -> str:
    p = resolve_repo_path(path).resolve()
    try:
        return p.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(p)


def prepare_sklearn_unpickle_env() -> None:
    # Current local pandas/pyarrow wheels are not compatible with NumPy 2.x.
    # The persisted corner model can still be unpickled by stubbing these optional imports.
    if "pandas" not in sys.modules:
        pandas_stub = types.ModuleType("pandas")
        pandas_stub.__version__ = "0.0"

        class _StubDataFrame:
            pass

        class _StubSeries:
            pass

        class _StubIndex:
            pass

        class _StubMultiIndex(_StubIndex):
            pass

        pandas_stub.DataFrame = _StubDataFrame
        pandas_stub.Series = _StubSeries
        pandas_stub.Index = _StubIndex
        pandas_stub.MultiIndex = _StubMultiIndex
        sys.modules["pandas"] = pandas_stub

    if "pyarrow" not in sys.modules:
        pyarrow_stub = types.ModuleType("pyarrow")
        pyarrow_stub.__version__ = "0.0"
        sys.modules["pyarrow"] = pyarrow_stub


def ensure_ccw(contour_xy: np.ndarray) -> np.ndarray:
    c = np.asarray(contour_xy, dtype=np.float64)
    x = c[:, 0]
    y = c[:, 1]
    area2 = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return c if area2 > 0.0 else c[::-1].copy()


def load_image_any(image_path: Path) -> np.ndarray:
    ext = image_path.suffix.lower()
    if ext == ".svg":
        raise RuntimeError("SVG should be handled by preprocess_svg_to_contour().")

    img = cv.imread(str(image_path), cv.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {image_path}")
    return img


def _sample_line(p0: np.ndarray, p1: np.ndarray, max_step: float = 1.0) -> np.ndarray:
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    dist = float(np.linalg.norm(p1 - p0))
    n = max(2, int(np.ceil(dist / max_step)) + 1)
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)[1:]
    return p0[None, :] * (1.0 - t[:, None]) + p1[None, :] * t[:, None]


def _sample_cubic(
    p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, max_step: float = 1.0
) -> np.ndarray:
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)
    p3 = np.asarray(p3, dtype=np.float64)
    chord = float(np.linalg.norm(p3 - p0))
    n = max(12, int(np.ceil(chord / max_step)) * 3 + 1)
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)[1:]
    omt = 1.0 - t
    pts = (
        (omt**3)[:, None] * p0[None, :]
        + (3.0 * (omt**2) * t)[:, None] * p1[None, :]
        + (3.0 * omt * (t**2))[:, None] * p2[None, :]
        + (t**3)[:, None] * p3[None, :]
    )
    return pts


def _sample_quadratic(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, max_step: float = 1.0) -> np.ndarray:
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)
    chord = float(np.linalg.norm(p2 - p0))
    n = max(10, int(np.ceil(chord / max_step)) * 2 + 1)
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)[1:]
    omt = 1.0 - t
    pts = (omt**2)[:, None] * p0[None, :] + (2.0 * omt * t)[:, None] * p1[None, :] + (t**2)[:, None] * p2[None, :]
    return pts


def _tokenize_svg_path(d: str) -> list[str]:
    ds = d.replace(",", " ")
    return re.findall(r"[MmLlHhVvCcQqZz]|[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", ds)


def _parse_svg_path_points(d: str) -> np.ndarray:
    tokens = _tokenize_svg_path(d)
    if not tokens:
        raise ValueError("Empty SVG path data.")
    i = 0
    cmd = None
    cur = np.array([0.0, 0.0], dtype=np.float64)
    start = None
    points = []

    def is_cmd(tok: str) -> bool:
        return bool(re.fullmatch(r"[MmLlHhVvCcQqZz]", tok))

    def read_num() -> float:
        nonlocal i
        if i >= len(tokens):
            raise ValueError("Unexpected end of SVG path data.")
        v = float(tokens[i])
        i += 1
        return v

    while i < len(tokens):
        tok = tokens[i]
        if is_cmd(tok):
            cmd = tok
            i += 1
        elif cmd is None:
            raise ValueError("SVG path starts without command.")

        if cmd in ("M", "m"):
            first = True
            while i < len(tokens) and not is_cmd(tokens[i]):
                x = read_num()
                y = read_num()
                p = np.array([x, y], dtype=np.float64)
                if cmd == "m":
                    p = cur + p
                if first:
                    cur = p
                    start = p.copy()
                    points.append(cur.copy())
                    first = False
                else:
                    seg = _sample_line(cur, p)
                    points.extend(seg.tolist())
                    cur = p
            cmd = "L" if cmd == "M" else "l"
            continue

        if cmd in ("L", "l"):
            while i < len(tokens) and not is_cmd(tokens[i]):
                x = read_num()
                y = read_num()
                p = np.array([x, y], dtype=np.float64)
                if cmd == "l":
                    p = cur + p
                seg = _sample_line(cur, p)
                points.extend(seg.tolist())
                cur = p
            continue

        if cmd in ("H", "h"):
            while i < len(tokens) and not is_cmd(tokens[i]):
                x = read_num()
                p = np.array([x, cur[1]], dtype=np.float64)
                if cmd == "h":
                    p = np.array([cur[0] + x, cur[1]], dtype=np.float64)
                seg = _sample_line(cur, p)
                points.extend(seg.tolist())
                cur = p
            continue

        if cmd in ("V", "v"):
            while i < len(tokens) and not is_cmd(tokens[i]):
                y = read_num()
                p = np.array([cur[0], y], dtype=np.float64)
                if cmd == "v":
                    p = np.array([cur[0], cur[1] + y], dtype=np.float64)
                seg = _sample_line(cur, p)
                points.extend(seg.tolist())
                cur = p
            continue

        if cmd in ("C", "c"):
            while i < len(tokens) and not is_cmd(tokens[i]):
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
                seg = _sample_cubic(cur, p1, p2, p3)
                points.extend(seg.tolist())
                cur = p3
            continue

        if cmd in ("Q", "q"):
            while i < len(tokens) and not is_cmd(tokens[i]):
                x1 = read_num()
                y1 = read_num()
                x = read_num()
                y = read_num()
                p1 = np.array([x1, y1], dtype=np.float64)
                p2 = np.array([x, y], dtype=np.float64)
                if cmd == "q":
                    p1 = cur + p1
                    p2 = cur + p2
                seg = _sample_quadratic(cur, p1, p2)
                points.extend(seg.tolist())
                cur = p2
            continue

        if cmd in ("Z", "z"):
            if start is not None:
                seg = _sample_line(cur, start)
                points.extend(seg.tolist())
                cur = start.copy()
            continue

    if len(points) < 20:
        raise ValueError("Parsed SVG contour is too short.")
    pts = np.asarray(points, dtype=np.float64)
    if np.linalg.norm(pts[0] - pts[-1]) < 1e-9:
        pts = pts[:-1]
    return pts


def preprocess_svg_to_contour(image_path: Path) -> tuple[np.ndarray, np.ndarray]:
    tree = ET.parse(str(image_path))
    root = tree.getroot()
    path_nodes = [n for n in root.iter() if n.tag.lower().endswith("path")]
    if not path_nodes:
        raise RuntimeError(f"No <path> found in SVG: {image_path}")

    # Prefer stroked path (outline), fallback to the longest path string.
    chosen_d = None
    chosen_len = -1
    for n in path_nodes:
        d = n.attrib.get("d", "")
        if not d:
            continue
        stroke = n.attrib.get("stroke")
        score = len(d) + (100000 if stroke else 0)
        if score > chosen_len:
            chosen_len = score
            chosen_d = d
    if not chosen_d:
        raise RuntimeError(f"No valid path data in SVG: {image_path}")

    contour = ensure_ccw(_parse_svg_path_points(chosen_d))
    mn = np.min(contour, axis=0)
    mx = np.max(contour, axis=0)
    span = np.maximum(mx - mn, 1e-6)
    long_side = float(np.max(span))
    scale = 1.0 if long_side <= 0.0 else float(np.clip(1000.0 / long_side, 8.0, 30.0))
    margin = 30.0
    contour = (contour - mn[None, :]) * scale + margin

    w = int(np.ceil(span[0] * scale + 2.0 * margin))
    h = int(np.ceil(span[1] * scale + 2.0 * margin))
    w = max(220, w)
    h = max(220, h)
    img = np.full((h, w, 3), 230, dtype=np.uint8)

    poly = np.round(contour).astype(np.int32).reshape(-1, 1, 2)
    cv.fillPoly(img, [poly], (238, 238, 238), lineType=cv.LINE_AA)
    cv.polylines(img, [poly], isClosed=True, color=(0, 0, 0), thickness=5, lineType=cv.LINE_AA)
    return img, contour


def preprocess_to_contour(image_path: Path) -> tuple[np.ndarray, np.ndarray]:
    if image_path.suffix.lower() == ".svg":
        return preprocess_svg_to_contour(image_path)

    img = load_image_any(image_path)
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    blur = cv.GaussianBlur(gray, (5, 5), 0)
    _, th = cv.threshold(blur, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    m1 = th
    m2 = cv.bitwise_not(th)
    fg1 = gray[m1 == 255]
    fg2 = gray[m2 == 255]
    mean1 = float(fg1.mean()) if fg1.size else 255.0
    mean2 = float(fg2.mean()) if fg2.size else 255.0
    mask = m2 if mean2 < mean1 else m1
    k = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, k, iterations=1)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, k, iterations=1)
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    if not contours:
        raise RuntimeError(f"No contour found for image: {image_path}")
    c = max(contours, key=cv.contourArea)
    contour = ensure_ccw(c[:, 0, :].astype(np.float64))
    return img, contour


def wide_turning_angle(curve: np.ndarray, w: int) -> np.ndarray:
    prev = np.roll(curve, int(w), axis=0)
    nxt = np.roll(curve, -int(w), axis=0)
    v1 = curve - prev
    v2 = nxt - curve
    cross = np.abs(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0])
    dot = np.sum(v1 * v2, axis=1)
    return np.arctan2(cross, dot)


def signed_curvature(curve: np.ndarray, w: int = 1) -> np.ndarray:
    c = np.asarray(curve, dtype=np.float64)
    p0 = np.roll(c, int(w), axis=0)
    p1 = c
    p2 = np.roll(c, -int(w), axis=0)
    v1 = p1 - p0
    v2 = p2 - p1
    cross = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
    dot = np.sum(v1 * v2, axis=1)
    return np.arctan2(cross, dot)


def unit_tangent(curve: np.ndarray, w: int) -> np.ndarray:
    c = np.asarray(curve, dtype=np.float64)
    v = np.roll(c, -int(w), axis=0) - np.roll(c, int(w), axis=0)
    n = np.linalg.norm(v, axis=1, keepdims=True) + 1e-12
    return v / n


def contour_features(contour: np.ndarray) -> np.ndarray:
    c = ensure_ccw(np.asarray(contour, dtype=np.float64))
    n = len(c)
    if n < 20:
        raise ValueError("Contour too short for feature extraction.")

    mn = np.min(c, axis=0)
    mx = np.max(c, axis=0)
    ctr = 0.5 * (mn + mx)
    diag = float(np.linalg.norm(mx - mn)) + 1e-9
    xy = (c - ctr[None, :]) / diag

    centroid = np.mean(c, axis=0)
    radial = np.linalg.norm(c - centroid[None, :], axis=1) / diag

    t1 = unit_tangent(c, 1)
    t4 = unit_tangent(c, max(2, int(0.01 * n)))

    k1 = signed_curvature(c, 1)
    k4 = signed_curvature(c, max(2, int(0.01 * n)))
    k1_abs = np.abs(k1)
    k4_abs = np.abs(k4)

    turn_w = int(np.clip(0.04 * n, 8, 80))
    turn = wide_turning_angle(c, turn_w)
    turn_norm = turn / (float(np.max(turn)) + 1e-12)

    c32 = c.astype(np.float32).reshape(-1, 1, 2)
    rect = cv.minAreaRect(c32)
    box = cv.boxPoints(rect).astype(np.float64)
    e1 = box[1] - box[0]
    e2 = box[2] - box[1]
    if np.linalg.norm(e1) < 1e-9 or np.linalg.norm(e2) < 1e-9:
        du = np.array([1.0, 0.0], dtype=np.float64)
        dv = np.array([0.0, 1.0], dtype=np.float64)
    else:
        du = e1 / (np.linalg.norm(e1) + 1e-12)
        dv = e2 / (np.linalg.norm(e2) + 1e-12)
    proj = c - np.mean(c, axis=0)[None, :]
    # Avoid matrix-multiply here (can trigger native BLAS crashes in some envs).
    u = (proj[:, 0] * du[0] + proj[:, 1] * du[1]) / diag
    v = (proj[:, 0] * dv[0] + proj[:, 1] * dv[1]) / diag

    feat = np.column_stack(
        [
            xy[:, 0],
            xy[:, 1],
            np.abs(xy[:, 0]),
            np.abs(xy[:, 1]),
            radial,
            t1[:, 0],
            t1[:, 1],
            t4[:, 0],
            t4[:, 1],
            k1,
            k4,
            k1_abs,
            k4_abs,
            turn_norm,
            u,
            v,
            np.abs(u),
            np.abs(v),
        ]
    ).astype(np.float32)
    return feat


def corner_gaps(idx4: list[int], n: int) -> np.ndarray:
    idx = sorted([int(i) % n for i in idx4])
    g = []
    for a, b in zip(idx, idx[1:] + [idx[0] + n]):
        g.append(int(b - a))
    return np.asarray(g, dtype=np.float64)


def local_maxima_1d(scores: np.ndarray, radius: int) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64)
    keep = np.ones(len(s), dtype=bool)
    for r in range(1, int(radius) + 1):
        keep &= s >= np.roll(s, r)
        keep &= s >= np.roll(s, -r)
    return np.where(keep)[0]


def fallback_corners_by_min_area_rect(contour: np.ndarray) -> list[int]:
    c = ensure_ccw(np.asarray(contour, dtype=np.float64))
    rect = cv.minAreaRect(c.astype(np.float32).reshape(-1, 1, 2))
    box = cv.boxPoints(rect).astype(np.float64)
    idx = []
    used = set()
    for b in box:
        d2 = np.sum((c - b[None, :]) ** 2, axis=1)
        for j in np.argsort(d2):
            jj = int(j)
            if jj not in used:
                idx.append(jj)
                used.add(jj)
                break
    return sorted(idx)


def decode_four_corners(contour: np.ndarray, prob: np.ndarray) -> list[int]:
    c = ensure_ccw(np.asarray(contour, dtype=np.float64))
    p = np.asarray(prob, dtype=np.float64).reshape(-1)
    n = len(c)
    if len(p) != n:
        raise ValueError("Probability length must match contour length.")

    turn = wide_turning_angle(c, int(np.clip(0.04 * n, 8, 80)))
    turn_norm = turn / (float(np.max(turn)) + 1e-12)
    score_pt = 0.80 * p + 0.20 * turn_norm

    cand = local_maxima_1d(score_pt, radius=max(6, int(0.012 * n)))
    if len(cand) < 12:
        cand = np.argsort(score_pt)[::-1][: min(40, n)]
    else:
        cand = cand[np.argsort(score_pt[cand])[::-1]]
    cand = cand[: min(32, len(cand))]

    target = float(n) / 4.0
    min_gap = max(8, int(0.08 * n))

    best = None
    best_sc = -1e18
    for comb in itertools.combinations([int(i) for i in cand], 4):
        gaps = corner_gaps(list(comb), n)
        if np.any(gaps < min_gap):
            continue
        gap_dev = float(np.mean(np.abs(gaps - target)) / (target + 1e-9))
        gap_cv = float(np.std(gaps) / (target + 1e-9))
        pp = np.asarray(comb, dtype=np.int32)
        p_sc = float(np.mean(np.log(np.clip(p[pp], 1e-6, 1.0))))
        t_sc = float(np.mean(turn_norm[pp]))
        sc = 2.3 * p_sc + 0.9 * t_sc - 1.4 * gap_dev - 0.8 * gap_cv
        if sc > best_sc:
            best_sc = sc
            best = list(comb)

    if best is None:
        return fallback_corners_by_min_area_rect(c)
    return sorted([int(i) % n for i in best])


def draw_result(
    img_bgr: np.ndarray,
    contour: np.ndarray,
    corner_idx: list[int],
    prob: np.ndarray,
) -> np.ndarray:
    canvas = img_bgr.copy()
    c_int = np.round(contour).astype(np.int32).reshape(-1, 1, 2)
    cv.polylines(canvas, [c_int], isClosed=True, color=(255, 220, 0), thickness=2, lineType=cv.LINE_AA)

    # Optional: top confidence points for debugging.
    top = np.argsort(prob)[::-1][:12]
    for j in top:
        x, y = contour[int(j)]
        cv.circle(canvas, (int(round(x)), int(round(y))), 2, (255, 120, 120), -1, lineType=cv.LINE_AA)

    for k, idx in enumerate(corner_idx):
        x, y = contour[int(idx)]
        p = (int(round(float(x))), int(round(float(y))))
        cv.circle(canvas, p, 10, (0, 255, 255), -1, lineType=cv.LINE_AA)
        cv.circle(canvas, p, 10, (0, 0, 0), 2, lineType=cv.LINE_AA)
        cv.putText(canvas, str(k), (p[0] + 5, p[1] - 6), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv.LINE_AA)

    cv.putText(canvas, "ML Corner Detection", (14, 28), cv.FONT_HERSHEY_SIMPLEX, 0.9, (230, 230, 230), 2, cv.LINE_AA)
    return canvas


def list_input_images(path: Path):
    if path.is_file():
        return [path]
    if path.is_dir():
        # Prefer explicit puzzle order from metadata.json if present.
        meta = path / "metadata.json"
        if meta.exists():
            try:
                with open(meta, "r", encoding="utf-8") as f:
                    meta_obj = json.load(f)
                pieces = meta_obj.get("pieces", [])
                ordered = []
                for piece in pieces:
                    rel = piece.get("fileName")
                    if not rel:
                        continue
                    p = (path / rel).resolve()
                    if p.exists() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".svg"}:
                        ordered.append(p)
                if ordered:
                    return ordered
            except Exception:
                pass

        files = []
        patterns = ("*.jpg", "*.jpeg", "*.JPG", "*.JPEG", "*.png", "*.PNG", "*.svg", "*.SVG")
        for pat in patterns:
            files.extend(list(path.glob(pat)))
        # If there are no jpg images at the folder root, search recursively.
        if not files:
            for pat in patterns:
                files.extend(list(path.rglob(pat)))
        if not files:
            raise FileNotFoundError(f"No supported images found in folder (or subfolders): {path}")
        uniq = {}
        for p in files:
            k = str(p.resolve()).lower()
            if k not in uniq:
                uniq[k] = p

        def natural_key(p: Path):
            parts = re.split(r"(\d+)", p.stem.lower())
            out = []
            for t in parts:
                out.append(int(t) if t.isdigit() else t)
            return out, p.suffix.lower()

        return sorted(uniq.values(), key=natural_key)
    raise FileNotFoundError(f"Input does not exist: {path}")


def main():
    # ===== Editable config =====
    MODEL_PATH = "models/corner_model_640.pkl"
    INPUT_PATH = "puzzle_sources/raster_pieces/puzzle_pieces_experimental_set"  # Can be a single image path or a folder path.
    OUTPUT_DIR = "results/puzzle_cutting"
    # ===========================

    model_path = resolve_repo_path(MODEL_PATH)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    prepare_sklearn_unpickle_env()
    bundle = joblib.load(str(model_path))
    model = bundle["model"]

    input_path = resolve_repo_path(INPUT_PATH)
    images = list_input_images(input_path)
    out_root = resolve_repo_path(OUTPUT_DIR)
    vis_dir = out_root / "piece_visualizations"
    json_dir = out_root / "piece_corners_json"
    out_root.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)

    ordered_summary = []

    ok = 0
    fail = 0
    for i, image_path in enumerate(images, start=1):
        try:
            img, contour = preprocess_to_contour(image_path)
            X = contour_features(contour)
            prob = model.predict_proba(X)[:, 1]
            corner_idx = decode_four_corners(contour, prob)
            corner_pts = contour[np.asarray(corner_idx, dtype=np.int32)]

            vis = draw_result(img, contour, corner_idx, prob)
            out_img = vis_dir / f"{i:04d}_{image_path.stem}_corner.png"
            if not cv.imwrite(str(out_img), vis):
                raise IOError(f"Failed to save image: {out_img}")

            payload = {
                "piece_order": int(i),
                "image_path": repo_path(image_path),
                "image_name": image_path.name,
                "num_contour_points": int(len(contour)),
                "contour_points_xy": [[float(x), float(y)] for x, y in contour],
                "corner_indices_pred": [int(x) for x in corner_idx],
                "corner_points_xy_pred": [[float(x), float(y)] for x, y in corner_pts],
                "model_path": repo_path(model_path),
            }
            out_json = json_dir / f"{i:04d}_{image_path.stem}_corner.json"
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)

            ordered_summary.append(
                {
                    "piece_order": int(i),
                    "image_name": image_path.name,
                    "image_path": repo_path(image_path),
                    "corner_indices_pred": [int(x) for x in corner_idx],
                    "corner_points_xy_pred": [[float(x), float(y)] for x, y in corner_pts],
                    "piece_json_path": repo_path(out_json),
                    "piece_vis_path": repo_path(out_img),
                }
            )

            ok += 1
            print(f"[{i}/{len(images)}] OK  {image_path.name} -> {out_img.name}")
        except Exception as e:
            fail += 1
            print(f"[{i}/{len(images)}] FAIL {image_path.name}  reason={e}")

    ordered_payload = {
        "input_path": repo_path(input_path),
        "model_path": repo_path(model_path),
        "num_images_total": int(len(images)),
        "num_success": int(ok),
        "num_fail": int(fail),
        "items": ordered_summary,
    }
    ordered_json_path = json_dir / "all_pieces_corner_summary.json"
    with open(ordered_json_path, "w", encoding="utf-8") as f:
        json.dump(ordered_payload, f, indent=2)

    print(f"Done. success={ok}, fail={fail}, output_root='{out_root.resolve()}'")
    print(f"Visualizations: {vis_dir.resolve()}")
    print(f"Corner JSON: {json_dir.resolve()}")
    print(f"Ordered summary: {ordered_json_path.resolve()}")


if __name__ == "__main__":
    main()
