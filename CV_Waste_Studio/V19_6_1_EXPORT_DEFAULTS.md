# CV Waste Studio v19.6.1: Export page defaults

## Changes
* **Exported model name**: when you select a model checkpoint (.pt), the
  name field gets the file name of the .pt file without the extension.
  For example, `Waste_YOLO11L_1280.pt` gives `Waste_YOLO11L_1280`.
* **Export root folder**: the default is the folder of the .pt file. Each
  export still gets its own dated subfolder there
  (`export_<time>_<format>`). The source checkpoint is not changed.
* If you type your own name or folder, Studio keeps it when you select a
  different .pt file. Studio replaces only values that it filled in itself,
  or empty fields.
* If the export folder is empty, the exporter also uses the folder of the
  .pt file.
* **INT8 calibration settings** (data.yaml, fraction, note) show only when
  the precision is `int8`. For `fp32` and `fp16` they are hidden.

## Files
* `model_export_ui.py`, `model_export.py`
* `tests/test_model_export_ui.py`: 3 new tests.
* `version.json`: 19.6.1
