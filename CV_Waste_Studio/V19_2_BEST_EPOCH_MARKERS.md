# CV Waste Studio v19.2: best-epoch markers on the live training graphs

Based on the close_mosaic update.

## What changed

- Each live training graph (training losses, validation losses,
  precision/recall, detection mAP) shows a dashed vertical line at the
  current best epoch of each checkpoint:
  - `best.pt` (Ultralytics fitness, red line).
  - Each selected extra best checkpoint (`best_<metric>.pt`, from
    "Extra best checkpoints…"), each in its own colour.
- The curve points at that epoch get a ring in the same colour.
- A label on the line gives the checkpoint and the epoch number, for
  example `best.pt · 25` or `mAP50 · 28`. The enlarged chart shows the full
  file name: `Best: best_mAP50.pt · epoch 28`.
- When two or more checkpoints have the same best epoch, they share one line
  and one label (`best.pt, F1 · 12`).
- The markers move as training runs, when a checkpoint gets a new best epoch.
  They are cleared when a new job starts.
- When you point at a best epoch in an enlarged chart, the value box also
  shows "Best for best.pt, …".

## How it works

- best.pt: the existing `BestEpochTracker` (native Ultralytics
  `fitness == best_fitness`) also sends its epoch to the graph.
- best_<metric>.pt: the worker already writes
  `Extra best | epoch=N | best_<metric>.pt saved, score=…` when the file is
  updated. `best_model_metric.saved_line()` now makes this line and
  `best_model_metric.parse_saved_line()` reads it in the GUI. The line is
  still shown in the activity log.
- Training, best.pt and the extra checkpoint files are not changed.

## Changed files

- `training_charts.py`: markers, labels, colours, `mark_best()`.
- `greenplast_launcher.py`: sends best epochs to the graph; header hint.
- `best_model_metric.py`: `saved_line()` / `parse_saved_line()`.
- `tests/test_best_epoch_markers.py` (new, 12 tests).

## Verification

342 tests run under Xvfb. 341 pass. One test
(`test_recall_exported_engines…real_worker_round_trip`) fails in the test
container only, because its child Python has no numpy; it fails in the same
way without this change. No real GPU training was done in the test container.
