import argparse
import os
from pathlib import Path

import cairosvg
import cv2
import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parent.parent


def resolve_repo_path(path: str | os.PathLike) -> str:
    p = Path(path)
    return str(p if p.is_absolute() else REPO_ROOT / p)


# Edit these defaults directly if you do not want to pass CLI arguments.
# SVG_PATH can be a single SVG file or a directory containing many piece SVG files.
SVG_PATH = r"puzzle_sources\raw_svg\puzzle_set1\pieces"
# Use puzzle_sources/corner_training/puzzle_pieces_training_set when exporting a new annotation set.
OUTPUT_DIR = r"puzzle_sources\raster_pieces\puzzle_pieces_experimental_set"


# Optional processing settings.
RENDER_SCALE = 8.0
THRESHOLD = 254
LINE_THICKNESS = 1
MIN_AREA_RATIO = 0.0001
PADDING = 8
EXPECTED_PIECES = 0
START_INDEX = 1


def render_svg_to_rgb(svg_path: str, scale: float) -> np.ndarray:
    with open(svg_path, "rb") as f:
        svg_data = f.read()

    png_bytes = cairosvg.svg2png(bytestring=svg_data, scale=scale)
    png_array = np.frombuffer(png_bytes, dtype=np.uint8)
    image_bgra = cv2.imdecode(png_array, cv2.IMREAD_UNCHANGED)

    if image_bgra is None:
        raise RuntimeError("Failed to render SVG to PNG.")

    if len(image_bgra.shape) == 2:
        image_rgb = cv2.cvtColor(image_bgra, cv2.COLOR_GRAY2RGB)
    elif image_bgra.shape[2] == 4:
        # Composite transparent pixels onto white background before thresholding.
        bgr = image_bgra[:, :, :3].astype(np.float32)
        alpha = (image_bgra[:, :, 3:4].astype(np.float32) / 255.0)
        white = np.full_like(bgr, 255.0)
        bgr_white_bg = bgr * alpha + white * (1.0 - alpha)
        image_rgb = cv2.cvtColor(bgr_white_bg.astype(np.uint8), cv2.COLOR_BGR2RGB)
    else:
        image_rgb = cv2.cvtColor(image_bgra, cv2.COLOR_BGR2RGB)

    return image_rgb


def render_svg_to_rgba(svg_path: str, scale: float) -> np.ndarray:
    with open(svg_path, "rb") as f:
        svg_data = f.read()

    png_bytes = cairosvg.svg2png(bytestring=svg_data, scale=scale)
    png_array = np.frombuffer(png_bytes, dtype=np.uint8)
    image_bgra = cv2.imdecode(png_array, cv2.IMREAD_UNCHANGED)

    if image_bgra is None:
        raise RuntimeError(f"Failed to render SVG to PNG: {svg_path}")

    if len(image_bgra.shape) == 2:
        gray = image_bgra
        alpha = np.full_like(gray, 255, dtype=np.uint8)
        return np.stack([gray, gray, gray, alpha], axis=-1)

    if image_bgra.shape[2] == 3:
        rgb = cv2.cvtColor(image_bgra, cv2.COLOR_BGR2RGB)
        alpha = np.full((rgb.shape[0], rgb.shape[1], 1), 255, dtype=np.uint8)
        return np.concatenate([rgb, alpha], axis=2)

    return cv2.cvtColor(image_bgra, cv2.COLOR_BGRA2RGBA)


def _find_non_background_mask(rgba: np.ndarray) -> np.ndarray:
    alpha_mask = rgba[:, :, 3] > 0
    if np.any(alpha_mask):
        return alpha_mask

    rgb = rgba[:, :, :3]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return gray < 250


def export_piece_svgs_from_directory(
    pieces_dir: str,
    output_dir: str,
    scale: float,
    padding: int = 8,
    start_index: int = 1,
) -> int:
    if not os.path.isdir(pieces_dir):
        raise FileNotFoundError(f"Input directory not found: {pieces_dir}")

    os.makedirs(output_dir, exist_ok=True)

    svg_files = sorted(
        [
            os.path.join(pieces_dir, name)
            for name in os.listdir(pieces_dir)
            if name.lower().endswith(".svg")
        ]
    )
    if not svg_files:
        raise RuntimeError(f"No SVG files found in: {pieces_dir}")

    piece_infos = []
    max_h = 0
    max_w = 0
    pad = max(0, int(padding))

    for svg_file in svg_files:
        rgba = render_svg_to_rgba(svg_file, scale)
        mask = _find_non_background_mask(rgba)
        ys, xs = np.where(mask)
        if ys.size == 0 or xs.size == 0:
            continue

        y0 = max(int(ys.min()) - pad, 0)
        y1 = min(int(ys.max()) + 1 + pad, rgba.shape[0])
        x0 = max(int(xs.min()) - pad, 0)
        x1 = min(int(xs.max()) + 1 + pad, rgba.shape[1])

        crop_rgba = rgba[y0:y1, x0:x1]
        piece_h, piece_w = crop_rgba.shape[:2]
        max_h = max(max_h, piece_h)
        max_w = max(max_w, piece_w)
        piece_infos.append((svg_file, crop_rgba))

    exported = 0
    for idx, (_, crop_rgba) in enumerate(piece_infos, start=start_index):
        piece_h, piece_w = crop_rgba.shape[:2]
        canvas = np.full((max_h, max_w, 3), 255, dtype=np.uint8)
        oy = (max_h - piece_h) // 2
        ox = (max_w - piece_w) // 2

        src_rgb = crop_rgba[:, :, :3].astype(np.float32)
        src_a = (crop_rgba[:, :, 3:4].astype(np.float32) / 255.0)
        roi = canvas[oy : oy + piece_h, ox : ox + piece_w].astype(np.float32)
        blended = src_rgb * src_a + roi * (1.0 - src_a)
        canvas[oy : oy + piece_h, ox : ox + piece_w] = blended.astype(np.uint8)

        out_path = os.path.join(output_dir, f"piece_{idx:03d}.jpg")
        Image.fromarray(canvas).save(out_path, format="JPEG", quality=95)
        exported += 1

    return exported


def find_piece_components(
    image_rgb: np.ndarray,
    threshold_value: int = THRESHOLD,
    dilate_kernel: int = LINE_THICKNESS,
    dilate_iterations: int = 1,
    min_area_ratio: float = 0.0001,
):
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    # Black cutting lines become white (255) in line_mask.
    _, line_mask_raw = cv2.threshold(gray, threshold_value, 255, cv2.THRESH_BINARY_INV)

    # Keep original detected line width for separation; do NOT dilate black lines.
    _ = dilate_kernel
    _ = dilate_iterations
    line_mask_for_split = line_mask_raw

    # Non-line regions (potential puzzle pieces/background).
    free_space = cv2.bitwise_not(line_mask_for_split)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(free_space, connectivity=8)

    h, w = gray.shape
    min_area = max(200, int(h * w * min_area_ratio))

    valid_labels = []
    for label_id in range(1, num_labels):
        x, y, bw, bh, area = stats[label_id]

        touches_border = x <= 0 or y <= 0 or (x + bw) >= w or (y + bh) >= h
        if touches_border:
            continue

        if area < min_area:
            continue

        valid_labels.append((y, x, label_id))

    valid_labels.sort()

    return labels, line_mask_raw, [label_id for _, _, label_id in valid_labels]


def export_pieces(
    image_rgb: np.ndarray,
    labels: np.ndarray,
    line_mask: np.ndarray,
    label_ids,
    output_dir: str,
    padding: int = 8,
    start_index: int = 1,
):
    os.makedirs(output_dir, exist_ok=True)

    line_mask_u8 = (line_mask > 0).astype(np.uint8) * 255
    if np.any(line_mask_u8):
        # Estimate half-line-width in pixels from the rendered line mask.
        # Using a high percentile avoids outliers at joins/corners.
        dt = cv2.distanceTransform(line_mask_u8, cv2.DIST_L2, 5)
        line_radius = int(np.ceil(np.percentile(dt[line_mask_u8 > 0], 95)))
    else:
        line_radius = 1
    line_radius = max(1, line_radius)
    edge_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * line_radius + 1, 2 * line_radius + 1)
    )
    piece_infos = []
    max_w = 0
    max_h = 0

    for label_id in label_ids:
        piece_mask = labels == label_id
        if not np.any(piece_mask):
            continue

        # Keep original stroke pixels that are directly adjacent to this piece.
        piece_mask_u8 = piece_mask.astype(np.uint8) * 255
        neighbor_line = cv2.bitwise_and(
            cv2.dilate(piece_mask_u8, edge_kernel, iterations=1),
            line_mask_u8,
        ) > 0
        final_mask = np.logical_or(piece_mask, neighbor_line)

        ys, xs = np.where(final_mask)
        if ys.size == 0 or xs.size == 0:
            continue

        y0 = max(int(ys.min()) - padding, 0)
        y1 = min(int(ys.max()) + 1 + padding, image_rgb.shape[0])
        x0 = max(int(xs.min()) - padding, 0)
        x1 = min(int(xs.max()) + 1 + padding, image_rgb.shape[1])

        crop_mask = final_mask[y0:y1, x0:x1]
        crop_src = image_rgb[y0:y1, x0:x1]
        piece_h = y1 - y0
        piece_w = x1 - x0

        max_h = max(max_h, piece_h)
        max_w = max(max_w, piece_w)
        piece_infos.append((crop_mask, crop_src, piece_h, piece_w))

    exported = 0
    for idx, (crop_mask, crop_src, piece_h, piece_w) in enumerate(piece_infos, start=start_index):
        patch = np.full((piece_h, piece_w, 3), 255, dtype=np.uint8)
        patch[crop_mask] = crop_src[crop_mask]
        canvas = np.full((max_h, max_w, 3), 255, dtype=np.uint8)
        oy = (max_h - piece_h) // 2
        ox = (max_w - piece_w) // 2

        roi = canvas[oy : oy + piece_h, ox : ox + piece_w]
        roi[:, :] = patch

        out_name = f"piece_{idx:03d}.jpg"
        out_path = os.path.join(output_dir, out_name)
        Image.fromarray(canvas).save(out_path, format="JPEG", quality=95)
        exported += 1

    return exported


def save_debug_visualizations(
    image_rgb: np.ndarray,
    labels: np.ndarray,
    line_mask: np.ndarray,
    label_ids,
    debug_dir: str,
):
    os.makedirs(debug_dir, exist_ok=True)

    # 2) Binary line mask visualization (black lines on white canvas).
    line_vis = np.full_like(image_rgb, 255, dtype=np.uint8)
    line_vis[line_mask > 0] = (0, 0, 0)
    Image.fromarray(line_vis).save(os.path.join(debug_dir, "02_line_mask.png"))

    # 3) Line mask overlay on the rendered image.
    line_overlay = image_rgb.copy()
    line_overlay[line_mask > 0] = (255, 0, 0)
    Image.fromarray(line_overlay).save(os.path.join(debug_dir, "03_line_overlay.png"))


def main():
    parser = argparse.ArgumentParser(
        description="Export centered, uniform-size JPG puzzle pieces from a whole SVG or a directory of piece SVGs."
    )
    parser.add_argument(
        "svg_path",
        nargs="?",
        default=SVG_PATH,
        help="Path to input SVG file OR directory that contains many piece SVG files.",
    )
    parser.add_argument(
        "--output-dir",
        default=OUTPUT_DIR,
        help="Output folder. Defaults to OUTPUT_DIR in this script.",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=RENDER_SCALE,
        help="SVG render scale factor, should be >= 8.",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=THRESHOLD,
        help="Grayscale threshold for line detection.",
    )
    parser.add_argument(
        "--line-thickness",
        type=int,
        default=LINE_THICKNESS,
        help="Reserved compatibility parameter (black line dilation is disabled).",
    )
    parser.add_argument(
        "--min-area-ratio",
        type=float,
        default=MIN_AREA_RATIO,
        help="Minimum component area as ratio of full image area.",
    )
    parser.add_argument(
        "--padding",
        type=int,
        default=PADDING,
        help="Padding pixels around each cropped piece.",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=START_INDEX,
        help="Starting ID used in exported JPG names, e.g. 161 -> piece_161.jpg.",
    )
    parser.add_argument(
        "--expected-pieces",
        type=int,
        default=EXPECTED_PIECES,
        help="Expected piece count for whole-SVG split mode; set 0 to disable count constraint.",
    )
    parser.add_argument(
        "--debug-visualize",
        action="store_true",
        help="Export whole-puzzle edge/region debug visualizations.",
    )
    parser.add_argument(
        "--debug-dir",
        default=None,
        help="Directory for debug visualization outputs (defaults to <output-dir>/debug_visualization).",
    )
    parser.add_argument(
        "--visualize-only",
        action="store_true",
        help="Only export debug visualizations and skip piece JPG export.",
    )
    args = parser.parse_args()
    args.svg_path = resolve_repo_path(args.svg_path)
    args.output_dir = resolve_repo_path(args.output_dir)
    if args.debug_dir is not None:
        args.debug_dir = resolve_repo_path(args.debug_dir)

    if args.scale < 8:
        raise ValueError("Scale must be >= 8 to preserve high resolution.")
    if args.start_index < 1:
        raise ValueError("start-index must be >= 1.")

    if os.path.isdir(args.svg_path):
        piece_count = export_piece_svgs_from_directory(
            pieces_dir=args.svg_path,
            output_dir=args.output_dir,
            scale=args.scale,
            padding=max(0, args.padding),
            start_index=args.start_index,
        )
        print(f"Exported {piece_count} puzzle pieces to '{args.output_dir}'.")
        return

    image_rgb = render_svg_to_rgb(args.svg_path, args.scale)
    labels, line_mask, label_ids = find_piece_components(
        image_rgb=image_rgb,
        threshold_value=args.threshold,
        dilate_kernel=max(1, args.line_thickness),
        dilate_iterations=1,
        min_area_ratio=args.min_area_ratio,
    )

    if args.expected_pieces > 0:
        if len(label_ids) < args.expected_pieces:
            raise RuntimeError(
                f"Detected only {len(label_ids)} pieces, but expected {args.expected_pieces}. "
                "Try increasing --threshold or lowering --min-area-ratio."
            )
        if len(label_ids) > args.expected_pieces:
            label_ids = label_ids[: args.expected_pieces]

    if args.debug_visualize or args.visualize_only:
        debug_dir = args.debug_dir or os.path.join(args.output_dir, "debug_visualization")
        save_debug_visualizations(
            image_rgb=image_rgb,
            labels=labels,
            line_mask=line_mask,
            label_ids=label_ids,
            debug_dir=debug_dir,
        )
        print(f"Saved debug visualizations to '{debug_dir}'.")

    if args.visualize_only:
        return

    piece_count = export_pieces(
        image_rgb=image_rgb,
        labels=labels,
        line_mask=line_mask,
        label_ids=label_ids,
        output_dir=args.output_dir,
        padding=max(0, args.padding),
        start_index=args.start_index,
    )

    print(f"Exported {piece_count} puzzle pieces to '{args.output_dir}'.")


if __name__ == "__main__":
    main()
