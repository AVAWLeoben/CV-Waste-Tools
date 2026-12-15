# CV Waste Studio v19.3: settings fields always show a value

Based on the best-epoch markers update.

## What changed

- No number field in the settings windows is blank now. A field that you do
  not change shows the Ultralytics default value.
- Augmentation / close mosaic window: all 11 fields show their value (for
  example mosaic 1, scale 0.5, close_mosaic 10). The default is also shown at
  the right. New button "Reset to Ultralytics defaults". The "Library
  defaults" and "Gentle handheld" presets fill every field.
- Hyperparameters window: no visible change (it already showed the defaults).
  The defaults now come from the installed Ultralytics.
- Hyperparameter tuning: the "Close mosaic" field shows 10.
- Model export: "ONNX opset" and "TensorRT workspace (GiB)" show `auto`.
  Ultralytics has no number default for these (null): it picks the value.

## How the default values still act as defaults

- Only values that are different from the default go to training. A field
  that shows the default gives the same result as the old blank field.
- Augmentation: values equal to the default are removed on Apply and on YAML
  import. The summary and the automatic run name show only real changes.
- Tuning: close_mosaic 10 (the default) is not fixed. You can tick
  close_mosaic in the search space, or use "Full native", while the field
  shows 10. A different value (for example 5) is fixed for each trial, as
  before, and it still cannot be tuned at the same time.
- Tuning resume: old runs without close_mosaic, and runs saved with 10, resume
  with the field at 10.
- Export: `auto` and a blank field both send nothing, so Ultralytics picks the
  value. A number is sent as before.
- Old saved settings with blank values still load and work.

## Source of the default values

`ultralytics_defaults.py` reads `ultralytics/cfg/default.yaml` of the
installed Ultralytics. It reads the file only; it does not import Ultralytics
(torch does not load when a window opens). When Ultralytics is not found, the
built-in values (Ultralytics 8.4) are used.

## Changed files

- `ultralytics_defaults.py` (new).
- `augmentation_options.py`, `training_hyperparameters.py`,
  `hyperparameter_tuning.py`, `hyperparameter_tuning_ui.py`,
  `model_export.py`, `model_export_ui.py`, `train_and_split_tool_GUI.py`.
- `tests/test_defaults_always_shown.py` (new, 17 tests).
