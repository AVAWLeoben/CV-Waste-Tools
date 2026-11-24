# CV Waste Studio v18.4.4 — Editable HPT ranges

## Why this update exists

Previous versions incorrectly interpreted the suggested ranges in `RANGES`
(including `cls: 0.1–4.0`) as hard upper and lower limits. This affected
Bayesian TPE + ASHA, native genetic search, and refinement of saved runs.

## Changes

- Suggested presets remain the same but **are no longer hard limits**.
- User-defined `cls` ranges such as `2–10`, and wider `box`, `dfl`, `lr0`,
  and `weight_decay` ranges, pass Studio validation.
- Applies to native and Bayesian tuning. It does NOT change the Ultralytics
  training algorithm, Optuna searcher, installed packages, or CUDA environment.
- Still requires finite numeric bounds and `min < max`; rejects negative
  nonnegative parameters, zero `lr0`, momentum outside [0,1), and true
  probabilities and HSV factors outside [0,1]. `close_mosaic` is integer.
- When editing the table, ranges outside the defaults show a nonblocking
  "Beyond preset — allowed" message.
- Saved best-hyperparameters YAMLs and refinement can handle valid winners
  outside the old ranges. Original resume safety checks remain intact.

## Example

In 06 Hyperparameter Tuning, select Bayesian TPE + ASHA, enable `cls`, and
set Minimum `2.0`, Maximum `10.0`. Start a new run. A prior Ray run may only
be resumed with its original search space; use Refine for changed bounds.

> A wider range may be unproductive or lead to training instability; it is a
> user-controlled experiment, not a guarantee of effective hyperparameters.

## Verification

`xvfb-run -a python -m unittest discover -s tests -q` passed (232 tests).
No real Ray Tune or model training was run with expanded ranges in this test
runtime. Test actual training in the target environment.

## Install

Close Studio, back up the installation, then extract the small patch over the
CV-Waste-Tools repository root. It only replaces HPT files and adds tests/docs.
