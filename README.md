# Jigsaw Puzzle Vision, Matching, and Simulation Pipeline

This repository contains a jigsaw puzzle workflow that starts from SVG puzzle
pieces, converts them into raster pieces, detects corners, builds edge
descriptors, scores edge matches, assembles the puzzle layout, and connects the
result to a MuJoCo-based simulation pipeline.

## Repository Layout

| Path | Purpose |
| --- | --- |
| `pipeline/` | Active Python code for SVG processing, cutting, corner detection, edge matching, and puzzle assembly. |
| `models/` | Trained model artifacts, including `models/corner_model_640.pkl`. |
| `puzzle_sources/` | Puzzle input data, including raw SVGs, shuffled SVGs, rasterized pieces, and corner training data. |
| `results/` | Generated workflow outputs for different puzzle sizes. |
| `simulation/` | MuJoCo simulation code, robot/piece assets, and simulation workflow notes. |
| `docs/` | Paper-facing descriptions, supplementary materials, and algorithm notes. |
| `archive/` | Legacy vision workflow and experiment code kept for reference. |
| `.venv_workflow/` | Existing local Python virtual environment. It is included in the folder, but a fresh environment can also be created from `requirements.txt`. |

## Environment

The current local environment uses Python 3.12.4.

For a fresh core pipeline environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For simulation work, install the additional MuJoCo dependencies:

```powershell
pip install -r requirements-simulation.txt
```

## Main Workflow

Run commands from the repository root so all relative paths resolve correctly.

End-to-end SVG to matching and assembly workflow:

```powershell
python pipeline/batch_svg_full_workflow.py --datasets 3x5 5x9 9x16 11x18 17x29 24x41
```

This workflow uses:

- Input SVGs from `puzzle_sources/raw_svg/`
- Shuffled SVG outputs under `puzzle_sources/shuffled_svg/`
- Raster piece outputs under `puzzle_sources/raster_pieces/`
- Corner model from `models/corner_model_640.pkl`
- Final generated outputs under `results/puzzle_cutting_<rows>x<cols>/`

The default script also supports additional dataset names configured inside
`pipeline/batch_svg_full_workflow.py`.

## Pipeline Modules

- `pipeline/shuffle_puzzle_svg.py`: shuffle SVG piece filenames and positions.
- `pipeline/puzzle_cutting.py`: convert SVG puzzle pieces into normalized raster images.
- `pipeline/data_annotate.py`: interactive corner annotation utility.
- `pipeline/train.py`: train the corner detection model.
- `pipeline/run.py`: run corner detection on raster puzzle pieces.
- `pipeline/prepare_edge_json.py`: convert corner outputs into edge JSON records.
- `pipeline/match_edge_scores.py`: compute candidate edge match scores.
- `pipeline/global_assembly.py`: assemble smaller or standard puzzle layouts.
- `pipeline/global_assembly_large.py`: optimized runner for large puzzle layouts.
- `pipeline/rerun_existing_workflow_assemblies.py`: rerun assembly on existing workflow outputs.
- `pipeline/audit_edge_quality.py`: inspect edge quality and matching issues.

## Simulation

Simulation code and assets are in `simulation/`. The main goal is to convert
the puzzle assembly output into pick-and-place behavior in MuJoCo.

Useful entry points:

```powershell
python simulation/svg_to_mujoco_models.py
python simulation/test_mujoco_piece_models.py
python simulation/test_mujoco_pick_and_place_demo.py
```

See `simulation/SIMULATION_PIPELINE_PLAN.md` for the simulation design notes.

## Data and Results

This repository intentionally keeps puzzle sources and generated results in the
working tree so the full SVG-to-assembly record can be uploaded together.

Important result folders:

- `results/puzzle_cutting/`: default workflow output.
- `results/puzzle_cutting_3x5/`, `results/puzzle_cutting_5x9/`, etc.: per-size workflow outputs.
- `results/batch_svg_full_workflow_summary.json`: batch workflow summary.

## Notes for GitHub Upload

The repository currently has no `.gitignore`, so Git will include every tracked
file that is added, including generated results and the local virtual
environment. This matches the current goal of preserving the complete project
state, but it may make the GitHub repository large.

Before publishing publicly, choose a license if needed. No license file is
included yet because that decision affects reuse rights.
