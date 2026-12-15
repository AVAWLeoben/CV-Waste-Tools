# CV Waste Studio v19.4: per-class values during training

Based on the defaults_always_shown update.

## What changed

- After each validation, Studio reads the per-class values from the
  Ultralytics validator: precision, recall, mAP50, mAP50-95 and the number of
  validation labels of each class. Ultralytics results.csv has only the mean.
- This works for any number of classes and any class names. The names come
  from the dataset (validator / data.yaml).
- Training monitor: a new table "PER CLASS · validation" below the best-epoch
  box. One row per class. "Values of" selects the latest epoch or the best.pt
  epoch. Click a column heading to sort (click again to reverse). With more
  than 4 classes the table scrolls.
- Live training curves: a "Series" menu selects the lines of the
  "Precision / recall" and "Detection mAP" charts:
  "Mean over all classes", "Show all classes", "Hide all classes", and one
  item for each class. Each class has its own colour; recall and mAP50-95
  lines of a class are dashed. The best-epoch markers and the epoch values
  box of the enlarged chart also show the class lines.
  With 3 classes or fewer, all classes are shown at start. With more classes,
  only the mean is shown at start (select classes in the menu).
- Activity log: a "Validation per class | epoch=N/M | Cu: P=… R=… mAP50=…
  mAP50-95=… | Fe: …" line after each epoch (compact progress mode).
- Run folder: `per_class_results.csv` next to results.csv. One row per epoch,
  and for each class: precision, recall, mAP50, mAP50-95, instances. Studio
  writes the file again after each epoch, so it is complete when training
  stops early. On resume, the earlier epochs are kept. The final best.pt
  evaluation is not added as an epoch.

## What did not change

Training, best.pt, early stopping, results.csv and the extra best
checkpoints (best_<metric>.pt) are not changed.

## Changed files

- `training_log.py`: `class_metrics_from_trainer()`, "classes" in the epoch
  event, `PerClassResults` (CSV callback), `format_class_validation()`,
  `BestEpochTracker.class_display()`.
- `training_charts.py`: class series, `SeriesMenu`, `ClassMetricsTable`,
  legend that wraps and measures text width.
- `greenplast_launcher.py`: table and series menu in the training monitor.
- `train_and_split_tool_GUI.py`: CSV callback and per-class log line.
- `tests/test_per_class_metrics.py` (new, 13 tests).

## Verification

372 tests run under Xvfb (Python 3.12). All pass (2 skipped, as before).
No real GPU training was done in the test container; the per-class values
are read with the Ultralytics 8.4 API (`metrics.box.class_result(i)`,
`ap_class_index`, `nt_per_class`), with a fallback to `p`, `r`, `ap50`, `ap`.
