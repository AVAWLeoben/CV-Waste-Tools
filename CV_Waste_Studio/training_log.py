"""Readable epoch logging without depending on PyTorch or Tk."""
import logging
import json
import math
import re

ANSI = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')

def readable_line(message):
    text = ANSI.sub('', str(message))
    if re.search(r'\bEpoch\s+GPU_mem\s+box_loss\s+cls_loss', text):
        return 'Training epoch started — losses will be reported at epoch end.'
    parts = text.split()
    if len(parts) == 7 and parts[0] == 'all':
        try:
            nums = [float(x) for x in parts[1:]]
            if not all(math.isfinite(x) for x in nums): return text
            if not nums[0].is_integer() or not nums[1].is_integer(): return text
        except ValueError:
            return text
        names = ['images','objects','precision','recall','mAP50','mAP50–95']
        return 'Validation | ' + ' | '.join(f'{k}={v}' for k,v in zip(names, parts[1:]))
    return text

# A machine-readable line emitted by Ultralytics training callbacks.  The GUI
# consumes it to update the in-epoch progress bar without appending every tick
# to the visible activity log.
BATCH_PROGRESS_PREFIX = "STUDIO_TRAIN_PROGRESS"
BATCH_PROGRESS_PATTERN = re.compile(
    r"^STUDIO_TRAIN_PROGRESS epoch=(\d+) epochs=(\d+) iteration=(\d+) iterations=(\d+)$"
)


def format_iteration_progress(epoch, epochs, iteration, iterations):
    return (f"{BATCH_PROGRESS_PREFIX} epoch={epoch} epochs={epochs} "
            f"iteration={iteration} iterations={iterations}")


def parse_iteration_progress(line):
    match = BATCH_PROGRESS_PATTERN.fullmatch(ANSI.sub("", str(line)).strip())
    if match is None:
        return None
    epoch, epochs, iteration, iterations = map(int, match.groups())
    if epochs < 1 or epoch < 1 or epoch > epochs or iterations < 1 or not 0 <= iteration <= iterations:
        return None
    return epoch, epochs, iteration, iterations


# Emit one structured event per completed epoch. Kept in the ordinary job log
# for troubleshooting, but consumed silently by the application's live graph.
EPOCH_METRICS_PREFIX = "STUDIO_TRAIN_METRICS "
EPOCH_METRIC_KEYS = frozenset((
    "train/box_loss", "train/cls_loss", "train/dfl_loss", "train/giou_loss", "train/bbox_loss",
    "val/box_loss", "val/cls_loss", "val/dfl_loss", "val/giou_loss", "val/bbox_loss",
    "metrics/precision(B)", "metrics/recall(B)",
    "metrics/mAP50(B)", "metrics/mAP50-95(B)",
))


def epoch_metrics_from_trainer(trainer):
    """Snapshot native Ultralytics losses and validation metrics, without tensors."""
    epoch = int(trainer.epoch) + 1
    total = int(trainer.epochs)
    result = {}
    losses = getattr(trainer, "tloss", None)
    if losses is not None:
        if isinstance(losses, dict):
            loss_items = losses.items()
        else:
            if hasattr(losses, "detach"):
                losses = losses.detach().cpu()
            if hasattr(losses, "tolist"):
                losses = losses.tolist()
            if not isinstance(losses, (tuple, list)):
                losses = [losses]
            names = getattr(trainer, "loss_names", ())
            if isinstance(names, str):
                names = [names]
            loss_items = zip(names, losses)
        for name, value in loss_items:
            key = "train/" + str(name).removeprefix("train/")
            if key in EPOCH_METRIC_KEYS:
                try:
                    number = float(value)
                    if math.isfinite(number):
                        result[key] = number
                except (ValueError, TypeError, OverflowError):
                    continue
    metrics = getattr(trainer, "metrics", None)
    if isinstance(metrics, dict):
        for key, value in metrics.items():
            if key in EPOCH_METRIC_KEYS:
                try:
                    number = float(value)
                    if math.isfinite(number):
                        result[key] = number
                except (ValueError, TypeError, OverflowError):
                    continue
    event = {"epoch": epoch, "epochs": total, "metrics": result}
    classes = class_metrics_from_trainer(trainer)
    if classes:
        event["classes"] = classes
    # Match the fitness used by Ultralytics to choose best.pt, rather than
    # assuming that the lowest training loss selects the checkpoint.
    try:
        fitness = float(getattr(trainer, "fitness", None))
        best_fitness = float(getattr(trainer, "best_fitness", None))
        if math.isfinite(fitness) and math.isfinite(best_fitness):
            event["fitness"] = fitness
            event["checkpoint_best"] = fitness == best_fitness
    except (ValueError, TypeError, OverflowError):
        pass
    return event


def format_epoch_metrics(event):
    return EPOCH_METRICS_PREFIX + json.dumps(event, separators=(",", ":"), allow_nan=False)


def parse_epoch_metrics(line):
    clean = ANSI.sub("", str(line)).strip()
    if not clean.startswith(EPOCH_METRICS_PREFIX):
        return None
    try:
        event = json.loads(clean[len(EPOCH_METRICS_PREFIX):])
        epoch, epochs = event["epoch"], event["epochs"]
        metrics = event["metrics"]
        if (type(epoch) is not int or type(epochs) is not int or not 1 <= epoch <= epochs
                or not isinstance(metrics, dict)):
            return None
        checked = {}
        for key, value in metrics.items():
            if key not in EPOCH_METRIC_KEYS or type(value) not in (int, float):
                return None
            number = float(value)
            if not math.isfinite(number):
                return None
            checked[key] = number
        parsed = {"epoch": epoch, "epochs": epochs, "metrics": checked}
        if "fitness" in event or "checkpoint_best" in event:
            fitness = event.get("fitness")
            is_best = event.get("checkpoint_best")
            if (type(fitness) not in (int, float) or not math.isfinite(fitness)
                    or type(is_best) is not bool):
                return None
            parsed["fitness"] = float(fitness)
            parsed["checkpoint_best"] = is_best
        if "classes" in event:
            classes = _checked_classes(event["classes"])
            if classes is None:
                return None
            parsed["classes"] = classes
        return parsed
    except (ValueError, TypeError, KeyError, OverflowError):
        return None


# Per-class validation values. Ultralytics results.csv has only the mean over
# classes; the validator keeps the per-class values after each validation.
CLASS_METRICS = (("precision", "P"), ("recall", "R"), ("mAP50", "mAP50"), ("mAP50-95", "mAP50–95"))


def _finite(value):
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _class_names(trainer, validator, metrics):
    for source in (getattr(metrics, "names", None), getattr(validator, "names", None),
                   (getattr(trainer, "data", None) or {}).get("names")
                   if isinstance(getattr(trainer, "data", None), dict) else None):
        if isinstance(source, dict) and source:
            return {int(k): str(v) for k, v in source.items()}
        if isinstance(source, (list, tuple)) and source:
            return {i: str(v) for i, v in enumerate(source)}
    return {}


def class_metrics_from_trainer(trainer):
    """Per-class precision, recall, mAP50 and mAP50-95 of the last validation.

    Returns a list of dicts sorted by class id: id, name, instances (if known)
    and the four values. Classes without labels in the validation set are not
    in the list (Ultralytics does not compute values for them). The list is
    empty when no validation result is available. Works for any class count.
    """
    if not getattr(trainer, "metrics", None):
        return []
    validator = getattr(trainer, "validator", None)
    metrics = getattr(validator, "metrics", None)
    box = getattr(metrics, "box", None)
    index = getattr(box, "ap_class_index", None)
    if box is None or index is None:
        return []
    try:
        index = [int(c) for c in index]
    except (TypeError, ValueError):
        return []
    names = _class_names(trainer, validator, metrics)
    counts = getattr(metrics, "nt_per_class", None)
    if counts is None:
        counts = getattr(validator, "nt_per_class", None)
    rows = []
    for i, cls in enumerate(index):
        try:
            values = box.class_result(i) if hasattr(box, "class_result") else (
                box.p[i], box.r[i], box.ap50[i], box.ap[i])
        except (IndexError, TypeError, AttributeError):
            continue
        row = {"id": cls, "name": names.get(cls, f"class {cls}")}
        for (key, _), value in zip(CLASS_METRICS, values):
            number = _finite(value)
            if number is not None:
                row[key] = number
        if len(row) == 2:
            continue
        try:
            if counts is not None:
                row["instances"] = int(counts[cls])
        except (IndexError, TypeError, ValueError):
            pass
        rows.append(row)
    return sorted(rows, key=lambda row: row["id"])


def _checked_classes(classes):
    if not isinstance(classes, list):
        return None
    checked = []
    for row in classes:
        if not isinstance(row, dict) or type(row.get("id")) is not int or row["id"] < 0:
            return None
        if not isinstance(row.get("name"), str):
            return None
        clean = {"id": row["id"], "name": row["name"]}
        for key, value in row.items():
            if key in ("id", "name"):
                continue
            if key == "instances":
                if type(value) is not int or value < 0:
                    return None
                clean[key] = value
            elif key in dict(CLASS_METRICS):
                if type(value) not in (int, float) or not math.isfinite(value):
                    return None
                clean[key] = float(value)
            else:
                return None
        checked.append(clean)
    return checked


def class_values_text(row, percent=True):
    """'P 81.2% · R 70.4% · mAP50 78.0% · mAP50–95 51.9%' for one class row."""
    parts = []
    for key, label in CLASS_METRICS:
        if key in row:
            parts.append(f"{label} {row[key] * 100:.1f}%" if percent else f"{label}={row[key]:.4f}")
    return (" · " if percent else " ").join(parts)


def format_class_validation(event):
    """One activity-log line with the per-class values of an epoch, or None."""
    classes = event.get("classes")
    if not classes:
        return None
    body = " | ".join(f"{row['name']}: {class_values_text(row, percent=False)}" for row in classes)
    return f"Validation per class | epoch={event['epoch']}/{event['epochs']} | {body}"


PER_CLASS_CSV = "per_class_results.csv"


def per_class_columns(class_names):
    """CSV columns: epoch, then 5 columns for each class in id order."""
    columns = ["epoch"]
    for cls in sorted(class_names):
        name = class_names[cls]
        columns += [f"{name} {key}" for key, _ in CLASS_METRICS] + [f"{name} instances"]
    return columns


class PerClassResults:
    """Ultralytics callback: write per-class values of each epoch to the run folder.

    The file is ``<run>/per_class_results.csv``, next to results.csv, with one
    row per epoch and P, R, mAP50, mAP50-95 and instances for every class.
    Classes without validation labels have empty cells. The file is written
    again after each epoch, so it is complete when training stops early.
    """

    def __init__(self, class_names=None):
        names = class_names or {}
        if isinstance(names, (list, tuple)):
            names = dict(enumerate(names))
        self.class_names = {int(k): str(v) for k, v in names.items()}
        self.rows = {}
        self.path = None
        self._loaded = False

    def callbacks(self):
        return (("on_fit_epoch_end", self.on_fit_epoch_end),)

    def on_fit_epoch_end(self, trainer):
        epoch, total = int(trainer.epoch) + 1, int(trainer.epochs)
        if epoch > total:  # final evaluation of best.pt, not a training epoch
            return
        classes = class_metrics_from_trainer(trainer)
        if not classes:
            return
        save_dir = getattr(trainer, "save_dir", None)
        if save_dir is None:
            return
        from pathlib import Path
        self.path = Path(save_dir) / PER_CLASS_CSV
        if not self._loaded:
            self._loaded = True
            self._load_previous(epoch)  # resumed training: keep the earlier epochs
        for row in classes:
            self.class_names.setdefault(row["id"], row["name"])
        self.rows[epoch] = {row["id"]: row for row in classes}
        try:
            self.write()
        except OSError as exc:
            print(f"WARNING: Could not write {self.path}: {exc}", flush=True)

    def _load_previous(self, first_epoch):
        import csv
        if not self.path.is_file():
            return
        try:
            with self.path.open(newline="", encoding="utf-8") as stream:
                for line in csv.DictReader(stream):
                    epoch = int(line.get("epoch") or 0)
                    if not 1 <= epoch < first_epoch:
                        continue
                    self.rows[epoch] = {("old", key): value for key, value in line.items()
                                        if key != "epoch"}
        except (OSError, ValueError, csv.Error):
            self.rows = {}

    def write(self):
        import csv
        columns = per_class_columns(self.class_names)
        with self.path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(columns)
            for epoch in sorted(self.rows):
                values = self.rows[epoch]
                old = {key[1]: value for key, value in values.items()
                       if isinstance(key, tuple) and key[0] == "old"}
                line = [epoch]
                for cls in sorted(self.class_names):
                    name = self.class_names[cls]
                    row = values.get(cls, {})
                    for key, _ in CLASS_METRICS:
                        line.append(f"{row[key]:.5f}" if key in row else old.get(f"{name} {key}", ""))
                    line.append(row.get("instances", old.get(f"{name} instances", "")))
                writer.writerow(line)


class ReadableTrainingFilter(logging.Filter):
    def filter(self, record):
        # Preserve exceptions, warnings, and all messages not matching known tables.
        if record.levelno < logging.WARNING:
            record.msg = readable_line(record.getMessage())
            record.args = ()
        return True

def loss_summary(trainer):
    losses = getattr(trainer, 'tloss', None)
    if losses is None: return 'losses unavailable'
    if isinstance(losses, dict):
        pairs = losses.items()
    else:
        if hasattr(losses, 'detach'): losses = losses.detach().cpu()
        if hasattr(losses, 'tolist'): losses = losses.tolist()
        if not isinstance(losses, (list,tuple)): losses = [losses]
        names = getattr(trainer, 'loss_names', ())
        if isinstance(names,str): names = [names]
        pairs = [(names[i] if i<len(names) else f'loss_{i+1}',v) for i,v in enumerate(losses)]
    output=[]
    for name,value in pairs:
        try: output.append(f'{name}={float(value):.4f}')
        except (ValueError,TypeError): continue
    return ' | '.join(output) or 'losses unavailable'

# Exact native Ultralytics run directory, including name auto-increment suffixes.
# Printed by the worker after model.train() returns, then consumed by Studio.
TRAIN_RUN_DIR_PREFIX = "STUDIO_TRAIN_RUN_DIR "

def format_training_run_dir(folder):
    return TRAIN_RUN_DIR_PREFIX + json.dumps(str(folder), ensure_ascii=False)

def parse_training_run_dir(line):
    clean = ANSI.sub("", str(line)).strip()
    if not clean.startswith(TRAIN_RUN_DIR_PREFIX):
        return None
    try:
        path = json.loads(clean[len(TRAIN_RUN_DIR_PREFIX):])
        return path if isinstance(path, str) and path.strip() else None
    except (ValueError, TypeError):
        return None


class BestEpochTracker:
    """Track the current best checkpoint with its *own epoch's* validation metrics.

    Native on_fit_epoch_end events indicate if Ultralytics selected the epoch
    for best.pt. Older structured events fall back to detection mAP50-95.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.best = None
        self.score = None
        self.criterion = None

    def record(self, event):
        if not 1 <= event["epoch"] <= event["epochs"]:
            return False
        metrics = event["metrics"]
        native = "checkpoint_best" in event
        if native:
            if not event["checkpoint_best"]:
                return False
            score = event["fitness"]
            criterion = "Ultralytics fitness (best.pt)"
        else:
            # Backward-compatible fallback for logs lacking native fitness.
            key = "metrics/mAP50-95(B)"
            if key not in metrics:
                return False
            score = metrics[key]
            criterion = "peak validation mAP50–95"
            if self.best is not None and self.criterion == criterion and score < self.score:
                return False
        if self.best is not None and self.best["epoch"] == event["epoch"] and self.best == event:
            return False
        self.best = event
        self.score = score
        self.criterion = criterion
        return True

    def display(self):
        if self.best is None:
            return ("BEST EPOCH SO FAR  ·  Waiting for validation",
                    "Ultralytics best.pt is selected using validation fitness.", "")
        event, m = self.best, self.best["metrics"]
        heading = (f"BEST EPOCH SO FAR  ·  {event['epoch']}/{event['epochs']}  ·  "
                   f"{self.criterion}: {self.score:.4f}")
        key_pairs = (("metrics/precision(B)", "Precision"),
                     ("metrics/recall(B)", "Recall"),
                     ("metrics/mAP50(B)", "mAP50"),
                     ("metrics/mAP50-95(B)", "mAP50–95"))
        validation = "     ·     ".join(f"{label} {m[key] * 100:.1f}%"
                                     for key, label in key_pairs if key in m)
        loss_pairs = (("train/box_loss", "Train box"),
                      ("train/cls_loss", "Train cls"),
                      ("train/dfl_loss", "Train DFL"),
                      ("val/box_loss", "Val box"),
                      ("val/cls_loss", "Val cls"),
                      ("val/dfl_loss", "Val DFL"), ("train/giou_loss", "Train GIoU"),
                      ("train/bbox_loss", "Train bbox"), ("val/giou_loss", "Val GIoU"),
                      ("val/bbox_loss", "Val bbox"))
        losses = "     ·     ".join(f"{label} {m[key]:.3f}"
                                 for key, label in loss_pairs if key in m)
        return heading, validation or "Validation metrics pending", losses

    def class_display(self):
        """Per-class values of the best epoch: [(name, text)], empty when not known."""
        if self.best is None:
            return []
        return [(row["name"], class_values_text(row)) for row in self.best.get("classes", [])]
