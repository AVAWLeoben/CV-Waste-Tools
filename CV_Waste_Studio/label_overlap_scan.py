"""Report YOLO label files where boxes overlap on the same object (read-only).

Finds pairs of boxes in one label file that overlap strongly:
  * different classes (e.g. Cu and Fe on one object), IoU >= --iou (default 0.5)
  * same class (near-duplicate boxes), IoU >= --same-iou (default 0.7)
Ultralytics only drops label lines that are exact copies, so these pairs stay
in training. Nothing is changed: the result is a CSV report and a summary.

Usage:
  python label_overlap_scan.py <labels_or_dataset_folder> [--iou 0.5] [--same-iou 0.7] [--csv report.csv]
  python label_overlap_scan.py            (opens a small window)
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path
import sys

CSV_FIELDS = ("label_file", "kind", "line_a", "class_a", "line_b", "class_b", "iou")


def _read_boxes(path):
    """Return [(line_number, class_id, x1, y1, x2, y2)] for valid YOLO box lines."""
    boxes = []
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    for number, line in enumerate(text.splitlines(), 1):
        parts = line.split()
        if len(parts) != 5:  # polygons / other formats are skipped
            continue
        try:
            cls = int(float(parts[0]))
            x, y, w, h = (float(v) for v in parts[1:])
        except ValueError:
            continue
        if w <= 0 or h <= 0:
            continue
        boxes.append((number, cls, x - w / 2, y - h / 2, x + w / 2, y + h / 2))
    return boxes


def box_iou(a, b):
    w = min(a[4], b[4]) - max(a[2], b[2])
    h = min(a[5], b[5]) - max(a[3], b[3])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    union = (a[4] - a[2]) * (a[5] - a[3]) + (b[4] - b[2]) * (b[5] - b[3]) - inter
    return inter / union if union > 0 else 0.0


def label_files(folder):
    """YOLO label .txt files under folder; split lists and class files are ignored."""
    root = Path(folder).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Folder not found: {root}")
    skip = {"train.txt", "val.txt", "test.txt", "classes.txt",
            "autosplit_train.txt", "autosplit_val.txt", "autosplit_test.txt"}
    return sorted(p for p in root.rglob("*.txt") if p.name.lower() not in skip)


def overlaps_in_file(path, iou=0.5, same_iou=0.7):
    """Overlapping box pairs in one label file (without the label_file key).

    box_a / box_b are the normalised [x1, y1, x2, y2] corners of each box."""
    boxes = _read_boxes(Path(path))
    found = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            overlap = box_iou(a, b)
            same = a[1] == b[1]
            if overlap >= (same_iou if same else iou):
                found.append({"kind": "same class" if same else "different classes",
                              "line_a": a[0], "class_a": a[1], "line_b": b[0], "class_b": b[1],
                              "iou": round(overlap, 4),
                              "box_a": [round(v, 6) for v in a[2:]],
                              "box_b": [round(v, 6) for v in b[2:]]})
    return found


def scan_label_overlaps(folder, iou=0.5, same_iou=0.7):
    """Return (findings, files_scanned, files_with_findings)."""
    if not (0 < iou <= 1 and 0 < same_iou <= 1):
        raise ValueError("IoU thresholds must be between 0 and 1.")
    root = Path(folder).expanduser().resolve()
    findings, files, flagged = [], 0, 0
    for path in label_files(root):
        files += 1
        hits = overlaps_in_file(path, iou, same_iou)
        findings.extend({"label_file": str(path.relative_to(root)), **hit} for hit in hits)
        flagged += bool(hits)
    return findings, files, flagged


def write_report(findings, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(findings)
    return destination


def summary_text(findings, files, flagged):
    different = sum(f["kind"] == "different classes" for f in findings)
    same = len(findings) - different
    return (f"Scanned {files} label files. {flagged} file(s) contain overlapping boxes: "
            f"{different} pair(s) with different classes, {same} near-duplicate pair(s) "
            f"with the same class.")


def run(folder, iou=0.5, same_iou=0.7, csv_path=None):
    findings, files, flagged = scan_label_overlaps(folder, iou, same_iou)
    if csv_path is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = Path(folder).expanduser().resolve() / f"overlapping_labels_{stamp}.csv"
    report = write_report(findings, csv_path)
    return summary_text(findings, files, flagged), report


def _gui():
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    import studio_paths
    studio_paths.install_dialog_defaults()
    root = tk.Tk()
    root.title("Scan labels for overlapping boxes")
    frame = ttk.Frame(root, padding=16)
    frame.pack(fill="both", expand=True)
    folder = tk.StringVar()
    iou = tk.StringVar(value="0.5")
    same_iou = tk.StringVar(value="0.7")
    result = tk.StringVar(value="Read-only: label files are not changed.")
    ttk.Label(frame, text="Labels or dataset folder").grid(row=0, column=0, sticky="w")
    ttk.Entry(frame, textvariable=folder, width=60).grid(row=0, column=1, sticky="ew", padx=8)
    ttk.Button(frame, text="Browse…", command=lambda: folder.set(
        filedialog.askdirectory(parent=root) or folder.get())).grid(row=0, column=2)
    ttk.Label(frame, text="IoU, different classes").grid(row=1, column=0, sticky="w", pady=6)
    ttk.Entry(frame, textvariable=iou, width=8).grid(row=1, column=1, sticky="w", padx=8)
    ttk.Label(frame, text="IoU, same class").grid(row=2, column=0, sticky="w")
    ttk.Entry(frame, textvariable=same_iou, width=8).grid(row=2, column=1, sticky="w", padx=8)

    def start():
        try:
            text, report = run(folder.get().strip().strip('"'), float(iou.get().replace(",", ".")),
                               float(same_iou.get().replace(",", ".")))
        except (ValueError, OSError) as exc:
            messagebox.showerror("Scan failed", str(exc), parent=root)
            return
        result.set(f"{text}\nReport: {report}")

    ttk.Button(frame, text="Scan", command=start).grid(row=3, column=0, sticky="w", pady=10)
    ttk.Label(frame, textvariable=result, wraplength=620).grid(row=4, column=0, columnspan=3, sticky="w")
    frame.columnconfigure(1, weight=1)
    root.mainloop()


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if not args:
        _gui()
        return
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder")
    parser.add_argument("--iou", type=float, default=0.5, help="IoU threshold for different-class pairs")
    parser.add_argument("--same-iou", type=float, default=0.7, help="IoU threshold for same-class pairs")
    parser.add_argument("--csv", help="Report path (default: overlapping_labels_<time>.csv in the folder)")
    ns = parser.parse_args(args)
    text, report = run(ns.folder, ns.iou, ns.same_iou, ns.csv)
    print(text)
    print(f"Report: {report}")


if __name__ == "__main__":
    main()
