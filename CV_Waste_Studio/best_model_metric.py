"""Keep extra best checkpoints, one per chosen validation metric.

Ultralytics' own best.pt (fitness = mAP50-95) and early stopping are left
exactly as they are. For each extra metric the user picks, Studio watches the
validation results after every epoch and copies that epoch's checkpoint to
weights/best_<metric>.pt whenever the metric improves. At the end the extra
files are finalised like best.pt (optimizer removed) and weights/best_summary.csv
lists every file with its epoch and score, and which files hold the same epoch.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

ULTRALYTICS = "map50-95"  # what Ultralytics best.pt already uses

# key: (label shown in the GUI, needs a class, parameter name or None)
METRICS = {
    "map50": ("mAP50", False, None),
    "precision": ("Precision (mean over classes)", False, None),
    "recall": ("Recall (mean over classes)", False, None),
    "f1": ("F1 of mean precision and recall", False, None),
    "class_ap50": ("AP50 of one class", True, None),
    "class_ap50-95": ("AP50-95 of one class", True, None),
    "class_recall_at_precision": ("Recall of one class at a minimum precision", True, "min_precision"),
    "class_cost": ("Cost score of one class (1 miss = N false positives)", True, "cost"),
}
SHORT = {"map50-95": "mAP50-95", "map50": "mAP50", "precision": "precision", "recall": "recall",
         "f1": "F1", "class_ap50": "AP50", "class_ap50-95": "AP50-95",
         "class_recall_at_precision": "recall@precision", "class_cost": "cost score"}
LABEL_TO_KEY = {label: key for key, (label, _, _) in METRICS.items()}
PARAMETERS = {
    # name: (label, default, minimum, maximum, help)
    "min_precision": ("Minimum precision", 0.9, 0.0, 1.0,
                      "Highest recall of the class at any confidence where its precision is at least this."),
    "cost": ("False positives per missed object (N)", 5.0, 0.01, 10000.0,
             "1 missed object costs as much as N false detections of this class."),
}


def _number(value, label):
    try:
        number = float(str(value).strip().replace(",", "."))
    except (TypeError, ValueError):
        raise ValueError(f"{label}: enter a number.") from None
    if not math.isfinite(number):
        raise ValueError(f"{label}: enter a finite number.")
    return number


def validate_best_metric(settings, class_names=None):
    """Return one normalised metric settings dict.

    ``settings`` is None, a metric key, or a dict with ``metric`` and, for
    class metrics, ``class`` (id or name) plus the metric's parameter.
    ``class_names`` (dict or list) resolves names and checks ids when given.
    """
    if isinstance(settings, str):
        settings = {"metric": settings}
    if not isinstance(settings, dict):
        raise ValueError("Best model metric must be a settings object.")
    metric = str(settings.get("metric") or "").strip()
    metric = LABEL_TO_KEY.get(metric, metric)
    if metric == ULTRALYTICS:
        raise ValueError("mAP50-95 is what best.pt already uses; choose a different metric.")
    if metric not in METRICS:
        raise ValueError(f"Unknown best model metric: {metric}")
    result = {"metric": metric}
    label, needs_class, parameter = METRICS[metric]
    if needs_class:
        result["class"] = _resolve_class(settings.get("class"), class_names)
    if parameter:
        p_label, default, low, high, _ = PARAMETERS[parameter]
        value = settings.get(parameter, default)
        number = _number(default if value is None or str(value).strip() == "" else value, p_label)
        if not low <= number <= high or (parameter == "cost" and number <= 0):
            raise ValueError(f"{p_label}: use a value from {low:g} to {high:g}.")
        result[parameter] = number
    return result


def _names_dict(class_names):
    if isinstance(class_names, dict):
        return {int(k): str(v) for k, v in class_names.items()}
    if isinstance(class_names, (list, tuple)):
        return dict(enumerate(str(n) for n in class_names))
    return None


def _resolve_class(value, class_names=None):
    names = _names_dict(class_names)
    if value is None or str(value).strip() == "":
        raise ValueError("Choose the class the best model metric should judge.")
    text = str(value).strip()
    # Accept "3", 3, or "3: copper" as shown in the GUI list.
    head = text.split(":", 1)[0].strip()
    if head.lstrip("-").isdigit():
        index = int(head)
        if index < 0:
            raise ValueError("Class id must be 0 or higher.")
        if names is not None and index not in names:
            raise ValueError(f"Class id {index} is not in the dataset (ids {min(names)}–{max(names)}).")
        return index
    if names is None:
        raise ValueError(f"Enter the class id for '{text}' (class names are not known yet).")
    matches = [i for i, n in names.items() if n.casefold() == text.casefold()]
    if not matches:
        raise ValueError(f"Class '{text}' is not in the dataset.")
    return matches[0]


def describe(settings, class_names=None):
    """One line for logs and the training form."""
    label, needs_class, parameter = METRICS[settings["metric"]]
    text = label
    if needs_class:
        names = _names_dict(class_names) or {}
        cls = settings["class"]
        text += f" | class {cls}" + (f" ({names[cls]})" if cls in names else "")
    if parameter == "min_precision":
        text += f" | min precision {settings['min_precision']:g}"
    elif parameter == "cost":
        text += f" | 1 miss = {settings['cost']:g} false positives"
    return text


def score(box, settings):
    """Return (fitness, details) from an Ultralytics box Metric object.

    details is a dict for logging (conf/precision/recall where relevant) and
    contains ``missing`` when the class has no labels in the validation set.
    """
    import numpy as np

    metric = settings["metric"]
    if metric == "map50":
        return float(box.map50), {}
    if metric == "precision":
        return float(box.mp), {}
    if metric == "recall":
        return float(box.mr), {}
    if metric == "f1":
        p, r = float(box.mp), float(box.mr)
        return (2 * p * r / (p + r) if p + r > 0 else 0.0), {"precision": p, "recall": r}
    index_list = [int(c) for c in getattr(box, "ap_class_index", [])]
    target = settings["class"]
    if target not in index_list:
        return 0.0, {"missing": True}
    i = index_list.index(target)
    if metric == "class_ap50":
        return float(box.ap50[i]), {}
    if metric == "class_ap50-95":
        return float(box.ap[i]), {}
    p = np.asarray(box.p_curve[i], dtype=float)
    r = np.asarray(box.r_curve[i], dtype=float)
    px = np.asarray(box.px, dtype=float)
    if metric == "class_recall_at_precision":
        ok = p >= settings["min_precision"] - 1e-12
        if not ok.any():
            return 0.0, {}
        j = np.flatnonzero(ok)[np.argmax(r[ok])]
        return float(r[j]), {"conf": float(px[j]), "precision": float(p[j]), "recall": float(r[j])}
    if metric == "class_cost":
        # Per real object: cost = misses + false positives / N, with FP = TP (1-p)/p.
        # Score = 1 - cost = r - r(1-p)/(p N); the best confidence threshold is used.
        with np.errstate(divide="ignore", invalid="ignore"):
            fp_per_object = np.where(p > 0, r * (1 - p) / p, np.where(r > 0, np.inf, 0.0))
        s = r - fp_per_object / settings["cost"]
        j = int(np.argmax(s))
        value = max(float(s[j]), 0.0)
        return value, {"conf": float(px[j]), "precision": float(p[j]), "recall": float(r[j])}
    raise ValueError(f"Unknown best model metric: {metric}")




def validate_best_metrics(items, class_names=None):
    """Validate a list of extra metrics; duplicates are dropped, order kept."""
    if not items:
        return []
    if isinstance(items, (str, dict)):
        items = [items]
    result = []
    for item in items:
        settings = validate_best_metric(item, class_names)
        if settings not in result:
            result.append(settings)
    return result


def _safe(text):
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", str(text)).strip("-.")
    return cleaned or "class"


def file_name(settings, class_names=None):
    """best_<metric>.pt, e.g. best_mAP50.pt or best_cost5_copper.pt."""
    metric = settings["metric"]
    stem = {"map50": "mAP50", "precision": "precision", "recall": "recall", "f1": "F1",
            "class_ap50": "AP50", "class_ap50-95": "AP50-95",
            "class_recall_at_precision": f"recall_at_P{settings.get('min_precision', 0):g}",
            "class_cost": f"cost{settings.get('cost', 0):g}"}[metric]
    if "class" in settings:
        names = _names_dict(class_names) or {}
        stem += "_" + _safe(names.get(settings["class"], f"class{settings['class']}"))
    return f"best_{stem}.pt"


def summary_text(items, class_names=None):
    """Short text for the training form."""
    if not items:
        return "None (only Ultralytics best.pt)"
    return ", ".join(file_name(s, class_names) for s in items)


_SAVED_LINE = re.compile(r"Extra best \| epoch=(\d+) \| (best_[^\s|]+\.pt) saved, "
                         r"score=(-?\d+(?:\.\d+)?)")


def saved_line(epoch, name, value, details=None):
    """Log line written when best_<metric>.pt gets a new epoch (also read by the live graphs)."""
    details = details or {}
    extra = ""
    if "conf" in details:
        extra = (f" (conf={details['conf']:.3f} precision={details['precision']:.3f}"
                 f" recall={details['recall']:.3f})")
    return f"Extra best | epoch={epoch} | {name} saved, score={value:.4f}{extra}"


def parse_saved_line(line):
    """Return (epoch, file name, score) from a saved_line() log line, else None."""
    match = _SAVED_LINE.search(str(line))
    if match is None:
        return None
    epoch = int(match.group(1))
    if epoch < 1:
        return None
    return epoch, match.group(2), float(match.group(3))


class ExtraBestCheckpoints:
    """Ultralytics callbacks that keep best_<metric>.pt next to best.pt.

    Nothing in the trainer is changed: after Ultralytics saves last.pt for an
    epoch ("on_model_save"), the chosen metrics are read from that epoch's
    validation and last.pt is copied for each metric that improved.
    """

    def __init__(self, items, class_names=None):
        self.items = list(items)
        self.class_names = class_names
        self.names = [file_name(s, class_names) for s in self.items]
        self.best = {name: None for name in self.names}   # name -> (score, epoch, details)
        self.ultralytics_best = None                       # (fitness, epoch)
        self.weights_dir = None
        self._warned = set()

    def callbacks(self):
        return (("on_model_save", self.on_model_save), ("on_train_end", self.on_train_end))

    def on_model_save(self, trainer):
        import shutil
        epoch = int(trainer.epoch) + 1
        last = Path(trainer.last)
        self.weights_dir = last.parent
        fitness = getattr(trainer, "fitness", None)
        if fitness is not None and trainer.best_fitness == fitness:
            self.ultralytics_best = (float(fitness), epoch)
        box = getattr(getattr(getattr(trainer, "validator", None), "metrics", None), "box", None)
        if box is None or not getattr(trainer, "metrics", None) or not last.is_file():
            return
        for settings, name in zip(self.items, self.names):
            value, details = score(box, settings)
            if not math.isfinite(value):
                value = 0.0
            if details.get("missing") and name not in self._warned:
                self._warned.add(name)
                print(f"Extra best | {name}: class {settings['class']} has no labels in the "
                      "validation set; its score is 0.", flush=True)
            previous = self.best[name]
            if previous is None or value > previous[0]:
                self.best[name] = (value, epoch, details)
                shutil.copyfile(last, last.parent / name)
                print(saved_line(epoch, name, value, details), flush=True)

    def on_train_end(self, trainer):
        if self.weights_dir is None:
            return
        try:
            from ultralytics.utils.torch_utils import strip_optimizer
        except ImportError:
            strip_optimizer = None
        for name in self.names:
            path = self.weights_dir / name
            if strip_optimizer is not None and path.is_file():
                strip_optimizer(path)  # same finalising as Ultralytics does for best.pt
        rows = self.summary_rows()
        write_summary(self.weights_dir / "best_summary.csv", rows)
        print(f"Extra best | summary written to {self.weights_dir / 'best_summary.csv'}", flush=True)
        for row in rows:
            same = f" (same epoch as {row['same_epoch_as']})" if row["same_epoch_as"] else ""
            print(f"Extra best | {row['file']}: epoch {row['epoch']}, {row['metric']} = {row['score']}{same}",
                  flush=True)

    def summary_rows(self):
        rows = []
        if self.ultralytics_best is not None:
            rows.append({"file": "best.pt", "metric": "mAP50-95 (Ultralytics fitness)", "class": "",
                         "epoch": self.ultralytics_best[1], "score": f"{self.ultralytics_best[0]:.5f}",
                         "conf": "", "precision": "", "recall": ""})
        names = _names_dict(self.class_names) or {}
        for settings, name in zip(self.items, self.names):
            best = self.best[name]
            if best is None:
                continue
            value, epoch, details = best
            cls = settings.get("class")
            metric = SHORT[settings["metric"]]
            if "min_precision" in settings:
                metric += f" (min precision {settings['min_precision']:g})"
            elif "cost" in settings:
                metric += f" (1 miss = {settings['cost']:g} false positives)"
            rows.append({"file": name, "metric": metric,
                         "class": "" if cls is None else f"{cls}: {names.get(cls, '')}".rstrip(": "),
                         "epoch": epoch, "score": f"{value:.5f}",
                         "conf": f"{details['conf']:.4f}" if "conf" in details else "",
                         "precision": f"{details['precision']:.4f}" if "precision" in details else "",
                         "recall": f"{details['recall']:.4f}" if "recall" in details else ""})
        for row in rows:
            row["same_epoch_as"] = " ".join(other["file"] for other in rows
                                            if other is not row and other["epoch"] == row["epoch"])
        return rows


SUMMARY_COLUMNS = ("file", "metric", "class", "epoch", "score", "conf", "precision", "recall", "same_epoch_as")


def write_summary(path, rows):
    import csv
    with Path(path).open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


OVERALL = ("map50", "precision", "recall", "f1")
PER_CLASS = ("class_ap50", "class_ap50-95", "class_recall_at_precision", "class_cost")


def edit_extra_metrics(parent, current, on_apply, class_names=None):
    """Window to pick extra best checkpoints. on_apply(list) runs on Apply.

    ``class_names`` is a callable returning {id: name} (or None) when the
    class list is opened, so it follows the dataset chosen in the form.
    """
    import tkinter as tk
    from tkinter import ttk, messagebox

    names_of = class_names if callable(class_names) else (lambda: class_names)
    dialog = tk.Toplevel(parent)
    dialog.title("Extra best checkpoints")
    dialog.transient(parent.winfo_toplevel())
    dialog.minsize(640, 520)
    frame = ttk.Frame(dialog, padding=16)
    frame.pack(fill="both", expand=True)
    frame.columnconfigure(0, weight=1)
    frame.rowconfigure(3, weight=1)
    ttk.Label(frame, text="Extra best checkpoints", font=("", 14, "bold")).grid(row=0, column=0, sticky="w")
    ttk.Label(frame, wraplength=600, text=(
        "best.pt and early stopping stay exactly as in Ultralytics (mAP50-95). For each metric ticked "
        "here, the epoch with the highest score is also kept as weights/best_<metric>.pt, and "
        "weights/best_summary.csv lists every file with its epoch and score.")).grid(
        row=1, column=0, sticky="w", pady=(4, 10))

    overall = ttk.LabelFrame(frame, text="Whole model", padding=10)
    overall.grid(row=2, column=0, sticky="ew", pady=(0, 10))
    ticks = {}
    current_keys = {item["metric"] for item in current if "class" not in item}
    for column, key in enumerate(OVERALL):
        ticks[key] = tk.BooleanVar(value=key in current_keys)
        ttk.Checkbutton(overall, text=METRICS[key][0], variable=ticks[key]).grid(
            row=column // 2, column=column % 2, sticky="w", padx=(0, 30), pady=3)

    per_class = ttk.LabelFrame(frame, text="One class", padding=10)
    per_class.grid(row=3, column=0, sticky="nsew")
    per_class.columnconfigure(0, weight=1)
    per_class.rowconfigure(2, weight=1)
    adder = ttk.Frame(per_class)
    adder.grid(row=0, column=0, sticky="w")
    kind = tk.StringVar(value=METRICS[PER_CLASS[0]][0])
    ttk.Combobox(adder, textvariable=kind, state="readonly", width=48,
                 values=[METRICS[k][0] for k in PER_CLASS]).pack(side="top", anchor="w")
    line = ttk.Frame(adder)  # class, parameter and Add on a second line
    line.pack(side="top", anchor="w", pady=(6, 0))
    ttk.Label(line, text="Class").pack(side="left", padx=(0, 4))
    chosen_class = tk.StringVar()

    def fill_classes():
        names = _names_dict(names_of()) or {}
        class_box.configure(values=[f"{i}: {n}" for i, n in sorted(names.items())])
    class_box = ttk.Combobox(line, textvariable=chosen_class, width=18, postcommand=fill_classes)
    class_box.pack(side="left")
    param_label = tk.StringVar()
    param_value = tk.StringVar()
    param_slot = ttk.Frame(line)  # keeps the parameter before the Add button
    param_slot.pack(side="left")
    param_caption = ttk.Label(param_slot, textvariable=param_label)
    param_entry = ttk.Entry(param_slot, textvariable=param_value, width=8)
    hint = tk.StringVar()
    ttk.Label(per_class, textvariable=hint, foreground="#555555", wraplength=600).grid(
        row=1, column=0, sticky="w", pady=(4, 6))
    rows = [dict(item) for item in current if "class" in item]
    listing = tk.Listbox(per_class, height=6, activestyle="none")
    listing.grid(row=2, column=0, sticky="nsew")

    def refresh_list():
        listing.delete(0, "end")
        for item in rows:
            details = describe(item, names_of()).split(" | ", 1)[1]
            listing.insert("end", f"{file_name(item, names_of())}   ·   {details}")

    def kind_changed(*_):
        key = LABEL_TO_KEY[kind.get()]
        parameter = METRICS[key][2]
        if parameter:
            p_label, default, _, _, help_text = PARAMETERS[parameter]
            param_label.set(p_label)
            param_value.set(f"{default:g}")
            param_caption.pack(side="left", padx=(12, 4))
            param_entry.pack(side="left")
            hint.set(help_text)
        else:
            param_caption.pack_forget()
            param_entry.pack_forget()
            hint.set("Pick the class from the list or type its id.")
    kind.trace_add("write", kind_changed)
    kind_changed()

    def add():
        key = LABEL_TO_KEY[kind.get()]
        item = {"metric": key, "class": chosen_class.get()}
        if METRICS[key][2]:
            item[METRICS[key][2]] = param_value.get()
        try:
            item = validate_best_metric(item, names_of())
        except ValueError as exc:
            messagebox.showerror("Extra best checkpoints", str(exc), parent=dialog)
            return
        if item not in rows:
            rows.append(item)
        refresh_list()

    def remove():
        for index in reversed(listing.curselection()):
            del rows[index]
        refresh_list()

    buttons_row = ttk.Frame(line)
    buttons_row.pack(side="left", padx=(12, 0))
    ttk.Button(buttons_row, text="Add", command=add).pack(side="left")
    ttk.Button(per_class, text="Remove selected", command=remove).grid(row=3, column=0, sticky="w", pady=(6, 0))
    refresh_list()

    def selection():
        return [{"metric": key} for key in OVERALL if ticks[key].get()] + rows

    def apply():
        try:
            result = validate_best_metrics(selection(), names_of())
        except ValueError as exc:
            messagebox.showerror("Extra best checkpoints", str(exc), parent=dialog)
            return
        on_apply(result)
        dialog.destroy()

    def clear():
        for var in ticks.values():
            var.set(False)
        rows.clear()
        refresh_list()

    bottom = ttk.Frame(frame)
    bottom.grid(row=4, column=0, sticky="ew", pady=(12, 0))
    ttk.Button(bottom, text="None", command=clear).pack(side="left")
    ttk.Button(bottom, text="Cancel", command=dialog.destroy).pack(side="right")
    ttk.Button(bottom, text="Apply", command=apply).pack(side="right", padx=8)
    dialog.bind("<Escape>", lambda _e: dialog.destroy())
    dialog.dialog_parts = {"ticks": ticks, "kind": kind, "class": chosen_class, "param": param_value,
                           "add": add, "remove": remove, "apply": apply, "rows": rows, "listing": listing}
    dialog.grab_set()
    return dialog
