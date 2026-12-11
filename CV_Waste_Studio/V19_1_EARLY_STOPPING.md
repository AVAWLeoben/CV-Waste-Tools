# CV Waste Studio v19.1 — Early stopping

Training and Model Comparison now expose **Early stopping (patience)** immediately below Training duration. The setting is shared by YOLO and RT-DETR and is forwarded directly to native Ultralytics `model.train(patience=...)`. No custom stopping logic or dependencies have been added.

- Default: **100** epochs (the documented Ultralytics default, preserving the previous normal behavior).
- A positive integer is the number of epochs without improvement in native validation fitness before stopping. Improvements reset the native counter. `0` disables early stopping; negative values and fractional values are rejected. There is no additional upper bound imposed by Studio.
- Available with epoch-based and hour-based duration settings. Native time/epoch limits still apply. The patience unit is always epochs, not hours. Regular validation must be enabled for meaningful early stopping; a YAML import that explicitly sets `val: false` retains that advanced setting.
- Model Comparison applies the same patience to each queued model independently, including OOM retries. An early-finished successful training run is evaluated using its `best.pt` and the queue continues. The comparison settings JSON records the value.
- Training YAML import now displays `patience` in the visible-field preview and sets the editable field. Subsequent GUI edits take precedence. Existing headless jobs with legacy `training_overrides: {patience: ...}` remain supported when no explicit patience is supplied. Old standalone jobs omitting patience retain library defaults; old comparison jobs omitting it use 100.
- No changes to HPT, inference, export, model selection, or dependencies.

## Verification

252 tests and 91 subtests passed under Xvfb, including seven new early-stopping tests covering GUI submission, YAML import, invalid values, native argument forwarding for both model types and duration modes, legacy overrides, and continuation of a mixed-architecture comparison queue after simulated early completion. No actual model training was performed; native behavior was verified against Ultralytics documentation and tested with mocked training calls.

References: https://docs.ultralytics.com/modes/train/ and https://docs.ultralytics.com/reference/engine/trainer/.
