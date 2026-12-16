"""Readable training run names: model, image size and the settings that differ from the defaults.

Example: YOLOv8s_1024_clspw_1_box_5  (yolov8s.pt, imgsz 1024, cls_pw 1, box 5)
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import re

AUTO = "auto"
DEFAULT_CLS = 0.5
# Short keys for long parameter names; anything else drops its underscores (cls_pw -> clspw).
SHORT = {"weight_decay": "wd", "warmup_epochs": "warmup", "warmup_momentum": "wumom",
         "warmup_bias_lr": "wubiaslr", "momentum": "mom", "close_mosaic": "closemosaic"}
MAX_LENGTH = 100


def is_auto(run_name):
    return not str(run_name or "").strip() or str(run_name).strip().lower() == AUTO


def model_label(model_file):
    """yolov8s.pt -> YOLOv8s, yolo11m.pt -> YOLO11m, rtdetr-l.pt -> RTDETR-l, runs/x/weights/best.pt -> ft-x."""
    path = Path(str(model_file))
    stem = path.stem
    if stem.lower() in ("best", "last") or stem.lower().startswith("best_"):
        run = path.parent.parent.name if path.parent.name.lower() == "weights" else path.parent.name
        return "ft-" + (run or stem)
    match = re.fullmatch(r"yolov?(\d+)([nsmlx])(.*)", stem, re.IGNORECASE)
    if match:
        number = int(match[1])
        prefix = "YOLOv" if number <= 10 else "YOLO"  # Ultralytics: YOLOv5/v8, YOLO11/26
        return f"{prefix}{number}{match[2].lower()}{match[3]}"
    match = re.fullmatch(r"rt-?detr-?([a-z]+)(.*)", stem, re.IGNORECASE)
    if match:
        return f"RTDETR-{match[1].lower()}{match[2]}"
    return stem


def _value(value):
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, (int, float)):
        return f"{value:g}"
    return str(value)


def _key(key):
    return SHORT.get(key, str(key).replace("_", ""))


def _differs(value, default):
    if default is None:
        return True
    try:
        return not math.isclose(float(value), float(default), rel_tol=1e-9, abs_tol=1e-12)
    except (TypeError, ValueError):
        return str(value) != str(default)


def auto_run_name(model_file, imgsz, *, cls_weight=DEFAULT_CLS, overrides=None, augmentation=None,
                  augmentation_defaults=None, oversample=None, class_names=None, rtdetr=False):
    """Run name such as YOLOv8s_1024_clspw_1. Only changed settings are listed."""
    parts = [model_label(model_file), str(imgsz)]
    if not rtdetr and cls_weight is not None and _differs(cls_weight, DEFAULT_CLS):
        parts += ["cls", _value(cls_weight)]
    for key, value in sorted((overrides or {}).items()):
        if key == "optimizer":
            parts.append(str(value))
        elif key == "cos_lr":
            parts.append("coslr" if value else "nocoslr")
        elif key == "deterministic":
            parts.append("det" if value else "nondet")
        else:
            parts += [_key(key), _value(value)]
    defaults = augmentation_defaults or {}
    for key, value in sorted((augmentation or {}).items()):
        if _differs(value, defaults.get(key)):
            parts += [_key(key), _value(value)]
    if oversample:
        cls = oversample.get("class")
        names = class_names or {}
        if isinstance(names, list):
            names = dict(enumerate(names))
        name = names.get(cls, names.get(str(cls), cls)) if isinstance(names, dict) else cls
        parts += ["os", f"{name}x{oversample.get('factor')}"]
    name = "_".join(re.sub(r"[^A-Za-z0-9.+-]+", "-", str(p)).strip("-") for p in parts if str(p))
    if len(name) > MAX_LENGTH:
        digest = hashlib.sha1(name.encode("utf-8")).hexdigest()[:8]
        name = name[:MAX_LENGTH - 9].rstrip("_-.") + "_" + digest
    return name


def unique_run_name(project_dir, name):
    """Avoid Ultralytics' own numbering, which would turn ..._clspw_1 into ..._clspw_12."""
    project_dir = Path(project_dir)
    if not (project_dir / name).exists():
        return name
    number = 2
    while (project_dir / f"{name}_run{number}").exists():
        number += 1
    return f"{name}_run{number}"
