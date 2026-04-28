# Models

This folder stores trained model artifacts used by the active puzzle pipeline.

- `models/corner_model_640.pkl`: trained corner prediction model used by
  `pipeline/run.py` and `pipeline/batch_svg_full_workflow.py`.

The default training output path in `pipeline/train.py` is
`models/corner_model_640.pkl`. Corner training data and annotation artifacts are
kept under `puzzle_sources/corner_training/`.
