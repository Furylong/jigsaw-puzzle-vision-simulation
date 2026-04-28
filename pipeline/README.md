# Pipeline Code

This folder contains the active Python workflow code for the jigsaw puzzle
project. Run scripts from the repository root so paths resolve consistently.

Main workflow:

```powershell
python pipeline/batch_svg_full_workflow.py
```

Path convention:

- Puzzle source assets are under `puzzle_sources/`.
- Generated workflow outputs are under `results/`.
- Trained models are under `models/`.
- Scripts resolve relative paths from the repository root, not from the current
  Python file location.

Script groups:

- `pipeline/shuffle_puzzle_svg.py`, `pipeline/puzzle_cutting.py`: prepare
  shuffled SVGs and raster puzzle pieces.
- `pipeline/data_annotate.py`, `pipeline/train.py`, `pipeline/run.py`:
  annotate, train, and run corner detection.
- `pipeline/prepare_edge_json.py`, `pipeline/match_edge_scores.py`: convert
  corner detections into edge descriptions and compute edge match scores.
- `pipeline/global_assembly.py`, `pipeline/global_assembly_large.py`: assemble
  puzzle layouts.
- `pipeline/batch_svg_full_workflow.py`: end-to-end batch workflow from SVG
  sources to matching and assembly outputs.
- `pipeline/rerun_existing_workflow_assemblies.py`,
  `pipeline/audit_edge_quality.py`, `pipeline/test_paper_frame.py`: rerun,
  audit, and diagnostic utilities.
