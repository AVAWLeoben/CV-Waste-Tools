# CV Waste Studio v19.5: seed and deterministic settings

Based on the per_class_values update.

## What changed

- Hyperparameters window: new group "Repeatability (seed)" at the bottom.
  - "Random seed (seed)": a whole number from 0 to 2147483647. The field
    shows the Ultralytics default 0.
  - "Deterministic (deterministic)": a tick box. The default is on.
  - "Reset to Ultralytics defaults" sets seed 0 and deterministic on.
- Only changed values go to `model.train()`, as for the other fields. Seed 0
  and deterministic on are not passed (Ultralytics uses them anyway).
- The summary on the training form shows the change, for example
  "Custom: seed=3".
- Automatic run name: `seed_3` is added for a changed seed, and `nondet`
  when deterministic is off. Example: `YOLO11s_640_seed_3`. Thus runs that
  differ only in the seed get different, readable folder names.
- Training YAML import: `seed` and `deterministic` from args.yaml now go to
  the Hyperparameters window (before, they were hidden "advanced" settings).
  Seed 0 and deterministic true are the defaults and are not passed.
- Works for YOLO and RT-DETR.

## How to measure the noise between runs

1. Train a run with the default seed 0.
2. Open "Hyperparameters…", set the seed to 1, Apply, and train again with
   no other change. Do this again with seed 2, 3, ...
3. Compare the runs (for example with Model comparison). The spread of the
   results is the run-to-run noise. A change of a setting is only real when
   it is larger than this spread.

A different seed changes the weight initialisation of the new layers, the
order of the training images and the random augmentation.

## Limits

- With the same seed and deterministic on, results on a GPU can still differ
  a little. Some CUDA operations have no deterministic version; Ultralytics
  then only gives a warning.
- Deterministic off can make training faster, but runs with the same seed
  can then differ more.
- Hyperparameter tuning has no seed field. All trials use the Ultralytics
  default seed 0, so the trials differ only in the tuned values (and in GPU
  noise).

## Changed files

- `training_hyperparameters.py`: `seed`, `deterministic`, `validate_seed()`,
  new group in the window, summary and reset.
- `run_naming.py`: `det` / `nondet` in the run name.
- `tests/test_training_hyperparameters.py`: the seed field is now the last
  spin box (index of the cls field in the test changed).
- `tests/test_seed_deterministic.py` (new, 15 tests).

## Verification

387 tests run under Xvfb (Python 3.12). All pass (3 skipped: the tests that
compare with an installed Ultralytics). No real GPU training was done in the
test container. The tests check with a fake YOLO that `seed` and
`deterministic` reach `model.train()`.
