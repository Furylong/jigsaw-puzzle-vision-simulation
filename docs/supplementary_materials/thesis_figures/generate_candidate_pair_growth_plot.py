from __future__ import annotations

import math
from pathlib import Path

import cairosvg


DATA = [
    {"N": 28, "P_total": 6216, "P_scored": 1972},
    {"N": 60, "P_total": 28680, "P_scored": 10682},
    {"N": 84, "P_total": 56280, "P_scored": 22004},
    {"N": 308, "P_total": 758296, "P_scored": 335582},
    {"N": 680, "P_total": 3697840, "P_scored": 1703756},
]


WIDTH = 1400
HEIGHT = 900
MARGIN_LEFT = 130
MARGIN_RIGHT = 70
MARGIN_TOP = 95
MARGIN_BOTTOM = 120
PLOT_WIDTH = WIDTH - MARGIN_LEFT - MARGIN_RIGHT
PLOT_HEIGHT = HEIGHT - MARGIN_TOP - MARGIN_BOTTOM

BG = "#ffffff"
AXIS = "#222222"
GRID = "#d9d9d9"
TOTAL = "#2f4b7c"
SCORED = "#c44e52"
TEXT = "#1e1e1e"
ANNOT = "#5a5a5a"

FONT_SERIF = "Times New Roman, Cambria, Georgia, serif"
FONT_MATH = "Cambria Math, Times New Roman, Georgia, serif"


def x_scale(x: float, xmin: float, xmax: float) -> float:
    return MARGIN_LEFT + (x - xmin) / (xmax - xmin) * PLOT_WIDTH


def y_scale_log(y: float, ymin: float, ymax: float) -> float:
    log_min = math.log10(ymin)
    log_max = math.log10(ymax)
    return MARGIN_TOP + (log_max - math.log10(y)) / (log_max - log_min) * PLOT_HEIGHT


def polyline(points: list[tuple[float, float]], color: str) -> str:
    coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    return (
        f'<polyline points="{coords}" fill="none" stroke="{color}" '
        f'stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>'
    )


def circle(x: float, y: float, r: float, color: str, fill: str = "white") -> str:
    return (
        f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}" '
        f'fill="{fill}" stroke="{color}" stroke-width="3"/>'
    )


def math_label(x: float, y: float, subscript: str, color: str) -> str:
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" font-family="{FONT_MATH}" '
        f'font-size="27" fill="{color}" font-style="italic">'
        f'P'
        f'<tspan font-size="17" baseline-shift="sub" font-style="normal">{subscript}</tspan>'
        f"</text>"
    )


def build_svg() -> str:
    xs = [row["N"] for row in DATA]
    y_total = [row["P_total"] for row in DATA]
    y_scored = [row["P_scored"] for row in DATA]

    xmin, xmax = min(xs), max(xs)
    ymin = min(y_scored) * 0.7
    ymax = max(y_total) * 1.4

    total_pts = [(x_scale(x, xmin, xmax), y_scale_log(y, ymin, ymax)) for x, y in zip(xs, y_total)]
    scored_pts = [(x_scale(x, xmin, xmax), y_scale_log(y, ymin, ymax)) for x, y in zip(xs, y_scored)]

    y_ticks = [1e3, 1e4, 1e5, 1e6, 1e7]
    y_ticks = [tick for tick in y_ticks if ymin <= tick <= ymax]

    parts: list[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}">'
    )
    parts.append(f'<rect width="{WIDTH}" height="{HEIGHT}" fill="{BG}"/>')

    # Grid
    for tick in y_ticks:
        y = y_scale_log(tick, ymin, ymax)
        parts.append(
            f'<line x1="{MARGIN_LEFT}" y1="{y:.2f}" x2="{WIDTH - MARGIN_RIGHT}" y2="{y:.2f}" '
            f'stroke="{GRID}" stroke-width="1.2" stroke-dasharray="5 6"/>'
        )
        exp = int(round(math.log10(tick)))
        parts.append(
            f'<text x="{MARGIN_LEFT - 18}" y="{y + 6:.2f}" text-anchor="end" '
            f'font-family="{FONT_MATH}" font-size="24" fill="{TEXT}">'
            f'10<tspan font-size="15" baseline-shift="super">{exp}</tspan></text>'
        )

    for x in xs:
        px = x_scale(x, xmin, xmax)
        parts.append(
            f'<line x1="{px:.2f}" y1="{MARGIN_TOP}" x2="{px:.2f}" y2="{HEIGHT - MARGIN_BOTTOM}" '
            f'stroke="#efefef" stroke-width="1"/>'
        )

    # Axes
    parts.append(
        f'<line x1="{MARGIN_LEFT}" y1="{HEIGHT - MARGIN_BOTTOM}" '
        f'x2="{WIDTH - MARGIN_RIGHT}" y2="{HEIGHT - MARGIN_BOTTOM}" stroke="{AXIS}" stroke-width="2.2"/>'
    )
    parts.append(
        f'<line x1="{MARGIN_LEFT}" y1="{MARGIN_TOP}" x2="{MARGIN_LEFT}" '
        f'y2="{HEIGHT - MARGIN_BOTTOM}" stroke="{AXIS}" stroke-width="2.2"/>'
    )

    # Curves
    parts.append(polyline(total_pts, TOTAL))
    parts.append(polyline(scored_pts, SCORED))

    # Markers + annotations
    for i, row in enumerate(DATA):
        xt, yt = total_pts[i]
        xs_, ys_ = scored_pts[i]
        parts.append(circle(xt, yt, 6.5, TOTAL))
        parts.append(circle(xs_, ys_, 6.5, SCORED))
        parts.append(
            f'<text x="{xt:.2f}" y="{yt - 16:.2f}" text-anchor="middle" '
            f'font-family="{FONT_SERIF}" font-size="19" fill="{ANNOT}">{row["P_total"]:,}</text>'
        )
        parts.append(
            f'<text x="{xs_:.2f}" y="{ys_ + 28:.2f}" text-anchor="middle" '
            f'font-family="{FONT_SERIF}" font-size="19" fill="{ANNOT}">{row["P_scored"]:,}</text>'
        )

    # X ticks
    for x in xs:
        px = x_scale(x, xmin, xmax)
        parts.append(
            f'<line x1="{px:.2f}" y1="{HEIGHT - MARGIN_BOTTOM}" x2="{px:.2f}" y2="{HEIGHT - MARGIN_BOTTOM + 8}" '
            f'stroke="{AXIS}" stroke-width="2"/>'
        )
        parts.append(
            f'<text x="{px:.2f}" y="{HEIGHT - MARGIN_BOTTOM + 40}" text-anchor="middle" '
            f'font-family="{FONT_SERIF}" font-size="24" fill="{TEXT}">{x}</text>'
        )

    # Title
    parts.append(
        f'<text x="{WIDTH/2:.2f}" y="48" text-anchor="middle" font-family="{FONT_SERIF}" '
        f'font-size="32" font-weight="bold" fill="{TEXT}">'
        "Candidate Pair Growth Before and After Pruning</text>"
    )
    parts.append(
        f'<text x="{WIDTH/2:.2f}" y="78" text-anchor="middle" font-family="{FONT_SERIF}" '
        f'font-size="21" fill="{ANNOT}">Additional puzzle sizes selected for scalability analysis</text>'
    )

    # Axis labels
    parts.append(
        f'<text x="{WIDTH/2:.2f}" y="{HEIGHT - 34}" text-anchor="middle" font-family="{FONT_SERIF}" '
        f'font-size="27" fill="{TEXT}">Number of Puzzle Pieces N</text>'
    )
    parts.append(
        f'<text transform="translate(44 {HEIGHT/2:.2f}) rotate(-90)" text-anchor="middle" '
        f'font-family="{FONT_SERIF}" font-size="27" fill="{TEXT}">Candidate Pair Count (log scale)</text>'
    )

    # Legend
    lx = WIDTH - 395
    ly = 118
    parts.append(
        f'<rect x="{lx}" y="{ly}" width="300" height="92" rx="10" ry="10" '
        f'fill="#fbfbfb" stroke="#dddddd" stroke-width="1.2"/>'
    )
    parts.append(f'<line x1="{lx+20}" y1="{ly+28}" x2="{lx+75}" y2="{ly+28}" stroke="{TOTAL}" stroke-width="3.5"/>')
    parts.append(circle(lx + 47.5, ly + 28, 6.5, TOTAL))
    parts.append(math_label(lx + 95, ly + 36, "total", TEXT))
    parts.append(f'<line x1="{lx+20}" y1="{ly+62}" x2="{lx+75}" y2="{ly+62}" stroke="{SCORED}" stroke-width="3.5"/>')
    parts.append(circle(lx + 47.5, ly + 62, 6.5, SCORED))
    parts.append(math_label(lx + 95, ly + 70, "scored", TEXT))

    # Note
    parts.append(
        f'<text x="{MARGIN_LEFT}" y="{HEIGHT - 80}" font-family="{FONT_SERIF}" '
        f'font-size="19" fill="{ANNOT}">'
        "Note: log-scaled y-axis highlights the widening gap between raw and pruned candidate sets."
        "</text>"
    )

    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    svg_path = out_dir / "candidate_pair_growth_before_after_pruning.svg"
    pdf_path = out_dir / "candidate_pair_growth_before_after_pruning.pdf"

    svg = build_svg()
    svg_path.write_text(svg, encoding="utf-8")
    cairosvg.svg2pdf(bytestring=svg.encode("utf-8"), write_to=str(pdf_path))
    print(svg_path)
    print(pdf_path)


if __name__ == "__main__":
    main()
