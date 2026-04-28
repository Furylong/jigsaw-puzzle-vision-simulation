#!/usr/bin/env python3
import argparse
import random
import shutil
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent


def resolve_repo_path(path: Path | str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def deranged_shuffle(items: list[Path], rng: random.Random) -> list[Path]:
    if len(items) < 2:
        return items[:]

    shuffled = items[:]
    for _ in range(10000):
        rng.shuffle(shuffled)
        if all(a != b for a, b in zip(items, shuffled)):
            return shuffled

    # Fallback: resolve any fixed points by swapping with the next index.
    for i in range(len(items)):
        if items[i] == shuffled[i]:
            j = (i + 1) % len(items)
            shuffled[i], shuffled[j] = shuffled[j], shuffled[i]
    return shuffled


def shuffle_svg_dir(
    input_dir: Path,
    output_dir: Path,
    seed: int = 42,
    allow_fixed_points: bool = False,
) -> Path:
    input_dir = resolve_repo_path(input_dir).resolve()
    output_dir = resolve_repo_path(output_dir).resolve()

    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    svg_files = sorted(input_dir.glob("*.svg"))
    if not svg_files:
        raise FileNotFoundError(f"No .svg files found in: {input_dir}")

    rng = random.Random(int(seed))
    sources = svg_files[:]
    if allow_fixed_points:
        rng.shuffle(sources)
    else:
        sources = deranged_shuffle(svg_files, rng)

    output_dir.mkdir(parents=True, exist_ok=True)
    mapping_path = output_dir / "shuffle_mapping.csv"

    with mapping_path.open("w", encoding="utf-8") as f:
        f.write("output_filename,source_filename\n")
        for target, source in zip(svg_files, sources):
            dest = output_dir / target.name
            shutil.copy2(source, dest)
            f.write(f"{target.name},{source.name}\n")

    print(f"Input dir : {input_dir}")
    print(f"Output dir: {output_dir}")
    print(f"SVG count: {len(svg_files)}")
    print(f"Seed: {seed}")
    print(f"Mapping file: {mapping_path}")
    return mapping_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Shuffle a directory of puzzle SVGs.")
    parser.add_argument(
        "input_dir",
        nargs="?",
        default="puzzle_sources/raw_svg/puzzle_set1/pieces",
        help="Directory containing source SVG files.",
    )
    parser.add_argument(
        "--output-dir",
        default="puzzle_sources/shuffled_svg/puzzle_pieces_experimental_set_svg",
        help="Directory where shuffled SVGs will be written.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for shuffling.",
    )
    parser.add_argument(
        "--allow-fixed-points",
        action="store_true",
        help="Allow a source SVG to stay at the same output filename.",
    )
    args = parser.parse_args()

    shuffle_svg_dir(
        input_dir=Path(args.input_dir),
        output_dir=Path(args.output_dir),
        seed=int(args.seed),
        allow_fixed_points=bool(args.allow_fixed_points),
    )


if __name__ == "__main__":
    main()
