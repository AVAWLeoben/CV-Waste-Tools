# CV Waste Studio v19 — YOLO & RT-DETR Support

## Installation and launch

Extract the full release into a new folder. Keep your previous Studio installation, datasets, model weights, training runs and external Python environments. Launch with the existing `START_GREENPLAST.bat` (Windows) or `START_GREENPLAST.sh` (Linux). If needed, regenerate desktop shortcuts using the supplied shortcut tools rather than relying on old absolute paths. The original source archive was not modified. Runtime logs, cached Python bytecode and previous generated evaluation outputs are not bundled in this clean release.

## What's new

- Training: one model-type choice, YOLO or RT-DETR. RT-DETR offers L and X pretrained weights; existing `.pt` checkpoints can also be selected. The YOLO generation control and YOLO-specific classification loss weight are disabled for RT-DETR. Existing augmentation, dataset splitting, duration, batch, cache, workers, device and output controls are retained.
- Audit, pre-annotation and model-based dataset sanitisation: use the same model selection and native prediction interfaces. Dataset labels remain in the YOLO text format regardless of model family.
- Precision/Recall: the same confidence sweep, matching IoU, metrics, cancellation, cached predictions and reports. RT-DETR is NMS-free: prediction NMS IoU and class-agnostic NMS are not used; evaluation matching IoU remains meaningful. RT-DETR caches are isolated from YOLO; the previous YOLO cache keys are preserved.
- Comparison: add RT-DETR-L/X or custom checkpoints alongside the existing YOLO entries, with the same screening and evaluation workflows.
- HPT: the existing editable ranges, native tuner and optional Ray integration are used. RT-DETR omits the YOLO-specific box, cls and dfl loss gains. Its Full native option supplies the compatible subset of Studio's existing suggested ranges to Ultralytics, rather than passing the unfiltered YOLO default space. Suggested values are not hard limits. Existing physical/value-domain validation remains. The algorithms are still Ultralytics' native tuning methods.
- Export: same formats, selected Python/WSL environment, custom names, export summary and compatibility verification. NMS export is disabled for RT-DETR. The native backend decides which format/options are actually supported; not every combination is guaranteed on every Ultralytics release or runtime.
- Monitoring: native RT-DETR GIoU and bounding-box loss values can appear in the existing training charts and results. YOLO loss parsing is retained.

## Architecture routing

`model_architecture.py` centralises native `ultralytics.YOLO` / `ultralytics.RTDETR` loading, architecture identification and argument filtering. PyTorch ZIP checkpoint identification examines pickle opcodes without executing them. Native export metadata is examined where available; existing Studio export summaries and recognisable model basenames are fallbacks. If identification fails, the GUI asks whether the model is RT-DETR, YOLO or should be cancelled. No new user-maintained metadata files are needed. As with the prior app, only load trusted model files into Ultralytics.

RT-DETR-specific training defaults disable AMP and deterministic mode unless explicitly overridden in advanced settings, because Ultralytics documents potential instability or incompatibility. YOLO-only loss weights, rectangular batching and multi-scale arguments are removed for RT-DETR. NMS-specific prediction arguments are removed. Native Ultralytics code performs training, prediction, validation, tuning and export; Studio retains its existing evaluation, data-management and orchestration code. The RT-DETR loader disables automatic Ultralytics dependency installation, and existing explicit environment-management workflows remain intact.

## Verification performed

- Python source compilation: passed.
- `xvfb-run -a python -m pytest -vv tests --disable-warnings`: **245 passed, 72 subtests passed** (13.19 seconds). This includes 10 new architecture regression tests and the existing GUI suite. Three existing recall GUI tests that deliberately substitute fake model names were adapted to mock the new architecture prompt; their original workflow assertions are preserved.
- Tests use mocks or local fixtures where model/runtime access is required. Actual pretrained model training, GPU inference, export and hardware compatibility were not run in this environment. Ultralytics was not installed here and a package retrieval attempt failed. No live model or target-machine compatibility claim is made.

## Suggested acceptance checks on your machine

1. Start Studio in your existing environment. Confirm YOLO training behaves as before and RT-DETR exposes only L/X. Run a short RT-DETR-L training job with a small trusted dataset; confirm checkpoint generation and loss curves.
2. Rename the resulting checkpoint to `best.pt`. Select it in Audit, Pre-annotation, Sanitise and Precision/Recall. Check architecture detection, native prediction, preview safety, metrics, cache reuse and reports.
3. Run a small model comparison with one YOLO model and RT-DETR-L. Run a short native HPT job and, if already available, a small Ray job. Confirm editable ranges and generated best-parameter output.
4. Export to ONNX in the selected environment; run compatibility verification and Precision/Recall on the exported artifact. Test TensorRT, LiteRT/WSL and other existing formats only on appropriate configured runtimes. In particular, older Ultralytics releases may not support native RT-DETR exported-model loading; use an explicitly selected compatible environment if required. Studio does not automatically upgrade external environments.
5. Confirm an ambiguous file triggers the architecture prompt, and Cancel aborts the job.

## Native API references

- https://docs.ultralytics.com/models/rtdetr/
- https://docs.ultralytics.com/reference/models/rtdetr/train/
- https://docs.ultralytics.com/reference/models/rtdetr/predict/
- https://docs.ultralytics.com/reference/models/rtdetr/model/
- https://docs.ultralytics.com/guides/hyperparameter-tuning/

## Scope and implementation decisions

The supplied v19 specification, current source archive and included release notes are the basis for this implementation. A search of separately available Project Context returned no additional content. No independent earlier-chat material was available. Existing labels, UI structure and output formats are kept wherever possible. The clean release is source code, not a bundled Python environment or an installer. External runtime testing is still needed before treating this as a hardware-validated release.
