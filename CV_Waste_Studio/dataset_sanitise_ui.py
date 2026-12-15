"""Dataset sanitisation tab: preview first, explicit opt-in for deletion."""
from __future__ import annotations

from datetime import datetime
import csv
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
import studio_paths
studio_paths.install_dialog_defaults()

from dataset_sanitiser import load_plan, validate_settings

# Plain ASCII: many Linux Tk fonts lack ballot-box glyphs and print their escape code instead.
CHECKED = "[x]"
UNCHECKED = "[ ]"


class DatasetSanitisePanel(ttk.Frame):
    def __init__(self, parent, *, env_python=None, export_python=None,
                 process_env=None, logs_dir=None, on_log=None, can_start=None):
        super().__init__(parent, padding=18)
        self.env_python = env_python or (lambda: sys.executable)
        self.export_python = export_python or self.env_python
        self.process_env = process_env or (lambda: dict(os.environ))
        self.logs_dir = Path(logs_dir or (Path(__file__).parent / "logs"))
        self.on_log = on_log or (lambda message: None)
        self.can_start = can_start or (lambda: True)
        self.job = None
        self.plan_path = None
        self.preview_settings = None
        self.summary = None
        self.busy = False
        self.changed_during_scan = False
        self.method = tk.StringVar(value="labels")
        self.action = tk.StringVar(value="copy")
        self.source = tk.StringVar()
        self.output = tk.StringVar()
        self.model = tk.StringVar()
        self.conf = tk.StringVar(value="0.25")
        self.imgsz = tk.StringVar(value="640")
        self.batch = tk.StringVar(value="1")
        self.device = tk.StringVar(value="auto")
        self.include_missing = tk.BooleanVar(value=False)
        self.min_boxes = tk.StringVar(value="1")
        self.overlap_iou = tk.StringVar(value="0.5")
        self.same_iou = tk.StringVar(value="0.7")
        self.status = tk.StringVar(value="Select a dataset and scan to preview any removals.")
        self.columnconfigure(1, weight=1)
        self.rowconfigure(12, weight=1)
        ttk.Label(self, text="Sanitise Datasets", font=("Segoe UI", 12, "bold")).grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 5))
        ttk.Label(self, text="Preview all candidates before making changes. Source files are unchanged during scanning.",
                  wraplength=730, foreground="#60718A").grid(row=1, column=0, columnspan=3, sticky="w", pady=(0, 11))

        def caption(row, text):
            label = ttk.Label(self, text=text)
            label.grid(row=row, column=0, sticky="w", pady=4, padx=(0, 10))
            return label

        caption(2, "Dataset folder")
        ttk.Entry(self, textvariable=self.source).grid(row=2, column=1, sticky="ew", pady=4)
        ttk.Button(self, text="Browse…", command=self._choose_source).grid(row=2, column=2, padx=(9, 0))

        caption(3, "What to look for")
        methods = ttk.Frame(self)
        methods.grid(row=3, column=1, columnspan=2, sticky="w")
        ttk.Radiobutton(methods, text="Boxes in .txt labels", variable=self.method, value="labels").pack(side="left", padx=(0, 18))
        ttk.Radiobutton(methods, text="Boxes found by model", variable=self.method, value="model").pack(side="left", padx=(0, 18))
        ttk.Radiobutton(methods, text="Overlapping labels (e.g. Cu and Fe on one object)",
                        variable=self.method, value="overlap").pack(side="left")

        model_caption = caption(4, "Model (.pt / .engine / .onnx)")
        self.model_entry = ttk.Entry(self, textvariable=self.model)
        self.model_entry.grid(row=4, column=1, sticky="ew", pady=4)
        self.model_browse = ttk.Button(self, text="Browse…", command=self._choose_model)
        self.model_browse.grid(row=4, column=2, padx=(9, 0))
        options_caption = caption(5, "Inference options")
        controls = ttk.Frame(self)
        controls.grid(row=5, column=1, columnspan=2, sticky="w")
        # Shown only when boxes are counted with a model; grid_remove keeps their layout.
        self.model_rows = [model_caption, self.model_entry, self.model_browse, options_caption, controls]
        self.model_controls = []
        for label, variable, width in (("Conf", self.conf, 6), ("Size", self.imgsz, 7), ("Batch", self.batch, 5)):
            child = ttk.Label(controls, text=label)
            child.pack(side="left", padx=(0, 4))
            field = ttk.Entry(controls, textvariable=variable, width=width)
            field.pack(side="left", padx=(0, 12))
            self.model_controls.append((child, field))
        self.device_label = ttk.Label(controls, text="Device")
        self.device_label.pack(side="left", padx=(0, 4))
        self.device_combo = ttk.Combobox(controls, values=("auto", "0", "cpu"),
                                         textvariable=self.device, width=6, state="readonly")
        self.device_combo.pack(side="left")
        overlap_caption = caption(5, "Overlap thresholds")
        overlap_controls = ttk.Frame(self)
        overlap_controls.grid(row=5, column=1, columnspan=2, sticky="w", pady=4)
        ttk.Label(overlap_controls, text="Different classes IoU >=").pack(side="left", padx=(0, 4))
        ttk.Entry(overlap_controls, textvariable=self.overlap_iou, width=6).pack(side="left", padx=(0, 14))
        ttk.Label(overlap_controls, text="Same class IoU >=").pack(side="left", padx=(0, 4))
        ttk.Entry(overlap_controls, textvariable=self.same_iou, width=6).pack(side="left", padx=(0, 10))
        ttk.Label(overlap_controls, text="Lists images to check; nothing is ticked for removal by default.",
                  foreground="#60718A").pack(side="left")
        self.overlap_rows = [overlap_caption, overlap_controls]
        min_caption = caption(6, "Minimum boxes per image")
        filters = ttk.Frame(self)
        filters.grid(row=6, column=1, columnspan=2, sticky="w", pady=(4, 10))
        threshold = ttk.Frame(filters)
        threshold.pack(side="top", anchor="w")
        ttk.Label(threshold, text="Remove images with fewer than").pack(side="left", padx=(0, 5))
        self.min_boxes_spin = ttk.Spinbox(threshold, from_=1, to=10000, increment=1, width=6,
                                          textvariable=self.min_boxes)
        self.min_boxes_spin.pack(side="left", padx=(0, 5))
        ttk.Label(threshold, text="boxes  (1 = remove only empty images)",
                  foreground="#60718A").pack(side="left")
        self.missing_toggle = ttk.Checkbutton(
            filters, text="Also remove images with missing .txt labels (normally only existing .txt files are counted)",
            variable=self.include_missing)
        self.missing_toggle.pack(side="top", anchor="w", pady=(4, 0))
        self.count_rows = [min_caption, filters]

        caption(7, "Output behaviour")
        destinations = ttk.Frame(self)
        destinations.grid(row=7, column=1, columnspan=2, sticky="w")
        ttk.Radiobutton(destinations, text="Create cleaned copy (recommended)",
                        variable=self.action, value="copy").pack(side="left", padx=(0, 16))
        ttk.Radiobutton(destinations, text="Delete from original dataset", variable=self.action,
                        value="inplace").pack(side="left")
        caption(8, "New dataset folder")
        self.output_entry = ttk.Entry(self, textvariable=self.output)
        self.output_entry.grid(row=8, column=1, sticky="ew", pady=4)
        self.output_browse = ttk.Button(self, text="Choose…", command=self._choose_output)
        self.output_browse.grid(row=8, column=2, padx=(9, 0))
        self.danger_label = ttk.Label(self, text="In-place mode permanently deletes selected images and paired labels. "
            "No automatic undo. Preview and a typed confirmation are required.",
            foreground="#B53A43", wraplength=770)
        self.danger_label.grid(row=9, column=0, columnspan=3, sticky="w", pady=(5, 9))

        actions = ttk.Frame(self)
        actions.grid(row=10, column=0, columnspan=3, sticky="ew", pady=(1, 6))
        self.scan_btn = ttk.Button(actions, text="1. Scan / preview", command=self.start_scan)
        self.scan_btn.pack(side="left")
        self.apply_btn = ttk.Button(actions, text="2. Apply sanitisation", command=self.apply, state="disabled")
        self.apply_btn.pack(side="left", padx=(10, 0))
        self.review_btn = ttk.Button(actions, text="Review candidates…", command=self.open_review, state="disabled")
        self.review_btn.pack(side="left", padx=(10, 0))
        self.preview_btn = ttk.Button(actions, text="Save candidate list…", command=self.save_candidates, state="disabled")
        self.preview_btn.pack(side="left", padx=(10, 0))
        self.stop_btn = ttk.Button(actions, text="Stop scan", command=self.stop, state="disabled")
        self.stop_btn.pack(side="left", padx=(10, 0))
        self.progress = ttk.Progressbar(actions, mode="indeterminate", length=95)
        self.progress.pack(side="right", padx=(12, 0))
        ttk.Label(self, textvariable=self.status, foreground="#405DE6", wraplength=780).grid(
            row=11, column=0, columnspan=3, sticky="w", pady=(0, 5))
        # The candidate list lives in its own resizable window (see open_review).
        self.selection_text = tk.StringVar(value="")
        self.checked = set()
        self.candidates_loaded = False
        self.review_win = None
        self.preview_win = None
        self.tree = None
        self.select_all_btn = self.select_none_btn = self.open_image_btn = None
        self.review_apply_btn = None
        results = ttk.Frame(self)
        results.grid(row=12, column=0, columnspan=3, sticky="nsew")
        results.columnconfigure(0, weight=1)
        results.rowconfigure(0, weight=1)
        self.preview = tk.Text(results, height=7, wrap="word", state="disabled",
                               font=("Consolas", 9), bg="#F8FAFD", fg="#19263B",
                               highlightthickness=1, highlightbackground="#DAE2EF")
        self.preview.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(results, orient="vertical", command=self.preview.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.preview.configure(yscrollcommand=scrollbar.set)
        self._write("Preview will list candidate image/label removals and progress.\n")
        for var in (self.method, self.action, self.source, self.output, self.model,
                    self.conf, self.imgsz, self.batch, self.device, self.include_missing, self.min_boxes,
                    self.overlap_iou, self.same_iou):
            var.trace_add("write", self._invalidate)
        self._refresh_method()
        self.method.trace_add("write", lambda *_: self._refresh_method())
        self.action.trace_add("write", lambda *_: self._refresh_action())
        self._refresh_action()

    def _write(self, line):
        self.preview.configure(state="normal")
        self.preview.insert("end", str(line).rstrip("\n") + "\n")
        if int(self.preview.index("end-1c").split(".")[0]) > 350:
            self.preview.delete("1.0", "75.0")
        self.preview.see("end")
        self.preview.configure(state="disabled")

    # ---- candidate review window -------------------------------------------
    def _fill_candidates(self, records):
        """New preview: tick every candidate and open the review window."""
        # Overlap findings are things to check, so nothing starts ticked for removal.
        overlap = bool(self.summary and self.summary["settings"].get("method") == "overlap")
        self.checked = set() if overlap else {str(index) for index in range(len(records))}
        self.candidates_loaded = True
        self.review_btn.configure(state="normal" if records else "disabled")
        self._update_selection_text()
        if records:
            self.open_review()

    def _clear_candidates(self):
        self.checked = set()
        self.candidates_loaded = False
        self.review_btn.configure(state="disabled")
        self.selection_text.set("")
        self._close_review()

    def open_review(self):
        if not self.summary or not self.candidates_loaded:
            return
        if self.review_win is not None and self.review_win.winfo_exists():
            self.review_win.deiconify()
            self.review_win.lift()
            self.review_win.focus_set()
            return
        win = tk.Toplevel(self)
        win.title("Sanitise Datasets – review candidates")
        win.geometry("1100x720")
        win.minsize(700, 380)
        win.protocol("WM_DELETE_WINDOW", self._close_review)
        self.review_win = win
        body = ttk.Frame(win, padding=14)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(2, weight=1)
        ttk.Label(body, textvariable=self.status, foreground="#405DE6", wraplength=1000).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))
        picker = ttk.Frame(body)
        picker.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        self.select_all_btn = ttk.Button(picker, text="Select all", command=lambda: self._select_all(True))
        self.select_all_btn.pack(side="left")
        self.select_none_btn = ttk.Button(picker, text="Select none", command=lambda: self._select_all(False))
        self.select_none_btn.pack(side="left", padx=(8, 0))
        overlap_mode = self.summary["settings"].get("method") == "overlap"
        self.open_image_btn = ttk.Button(picker, text="Show boxes" if overlap_mode else "Open image",
                                         command=self._open_focused)
        self.open_image_btn.pack(side="left", padx=(8, 0))
        ttk.Button(picker, text="Open label", command=lambda: self._open_focused(label=True)).pack(
            side="left", padx=(8, 0))
        ttk.Label(picker, textvariable=self.selection_text, foreground="#60718A").pack(side="left", padx=(14, 0))
        tree = ttk.Treeview(body, columns=("remove", "boxes", "image", "label", "note"),
                            show="headings", selectmode="extended")
        for column, title, width, stretch, anchor in (("remove", "Remove", 70, False, "center"),
                                                      ("boxes", "Boxes", 60, False, "center"),
                                                      ("image", "Image", 380, True, "w"),
                                                      ("label", "Label", 300, True, "w"),
                                                      ("note", "Overlap", 360, True, "w")):
            tree.heading(column, text=title)
            tree.column(column, width=width, stretch=stretch, anchor=anchor)
        tree.heading("remove", text="Remove", command=self._toggle_all_heading)
        tree.grid(row=2, column=0, sticky="nsew")
        tree_scroll = ttk.Scrollbar(body, orient="vertical", command=tree.yview)
        tree_scroll.grid(row=2, column=1, sticky="ns")
        tree.configure(yscrollcommand=tree_scroll.set)
        tree.bind("<Button-1>", self._tree_click)
        tree.bind("<space>", lambda _e: self._toggle(tree.selection()) or "break")
        tree.bind("<Double-1>", self._tree_double_click)
        self.tree = tree
        for index, record in enumerate(self.summary["remove"]):
            iid = str(index)
            boxes = record.get("boxes")
            tree.insert("", "end", iid=iid, values=(CHECKED if iid in self.checked else UNCHECKED,
                                                    "" if boxes is None else boxes,
                                                    record["image"], record["label"] or "(no label)",
                                                    record.get("note", "")))
        bottom = ttk.Frame(body)
        bottom.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        destination = ("Delete ticked images from the original dataset" if self.preview_settings and
                       self.preview_settings.get("action") == "inplace" else
                       "Create cleaned copy without the ticked images")
        ttk.Label(bottom, text=destination, foreground="#60718A").pack(side="left")
        ttk.Button(bottom, text="Close", command=self._close_review).pack(side="right")
        overlap = self.summary["settings"].get("method") == "overlap"
        ttk.Button(bottom, text="Save list for CV-Waste-Web…" if overlap else "Save list…",
                   command=self.save_candidates).pack(side="right", padx=(0, 8))
        self.review_apply_btn = ttk.Button(bottom, text="Apply to ticked images", command=self.apply)
        self.review_apply_btn.pack(side="right", padx=(0, 8))
        self._update_selection_text()
        tree.focus_set()

    def _close_review(self):
        preview, self.preview_win = self.preview_win, None
        if preview is not None and preview.winfo_exists():
            preview.destroy()
        win, self.review_win = self.review_win, None
        self.tree = None
        self.select_all_btn = self.select_none_btn = self.open_image_btn = None
        self.review_apply_btn = None
        if win is not None and win.winfo_exists():
            win.destroy()

    def _set_checked(self, iid, value):
        if value:
            self.checked.add(iid)
        else:
            self.checked.discard(iid)
        if self.tree is not None:
            self.tree.set(iid, "remove", CHECKED if value else UNCHECKED)

    def _toggle(self, iids):
        iids = list(iids)
        if not iids or self.busy:
            return
        # Toggle a multi-row selection together: tick all unless all are already ticked.
        value = not all(iid in self.checked for iid in iids)
        for iid in iids:
            self._set_checked(iid, value)
        self._update_selection_text()

    def _all_iids(self):
        return [str(index) for index in range(len(self.summary["remove"]))] if self.summary else []

    def _select_all(self, value):
        if self.busy:
            return
        for iid in self._all_iids():
            self._set_checked(iid, value)
        self._update_selection_text()

    def _toggle_all_heading(self):
        self._select_all(not all(iid in self.checked for iid in self._all_iids()))

    def _tree_click(self, event):
        if self.tree.identify_region(event.x, event.y) != "cell":
            return None
        if self.tree.identify_column(event.x) != "#1":
            return None
        iid = self.tree.identify_row(event.y)
        if iid:
            selection = self.tree.selection()
            self._toggle(selection if iid in selection and len(selection) > 1 else [iid])
            return "break"
        return None

    def _tree_double_click(self, event):
        if self.tree.identify_column(event.x) == "#1":
            # Tk reports a quick second click as a double-click; treat it as another toggle.
            return self._tree_click(event) or "break"
        iid = self.tree.identify_row(event.y)
        if iid:
            self._open_image(iid)
        return "break"

    def _open_focused(self, label=False):
        if self.tree is None:
            return
        iid = self.tree.focus() or next(iter(self.tree.selection()), "")
        if iid:
            self._open_image(iid, label=label)

    def _open_image(self, iid, label=False):
        if not self.summary:
            return
        record = self.summary["remove"][int(iid)]
        if label and not record["label"]:
            return
        if not label and self.summary["settings"].get("method") == "overlap":
            return self._preview_overlap(int(iid))
        path = Path(self.summary["settings"]["source"]) / (record["label"] if label else record["image"])
        try:
            if os.name == "nt":
                os.startfile(str(path))  # type: ignore[attr-defined]
            else:
                opener = "open" if sys.platform == "darwin" else "xdg-open"
                subprocess.Popen([opener, str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as exc:
            messagebox.showerror("Cannot open image", str(exc), parent=self.review_win or self)

    def _preview_overlap(self, index):
        """Show the image with its boxes, the overlapping pair highlighted."""
        from overlap_preview import OverlapPreview
        if self.preview_win is not None and self.preview_win.winfo_exists():
            self.preview_win.show(index)
            self.preview_win.lift()
            return self.preview_win

        def follow(i):
            if self.tree is not None and self.tree.exists(str(i)):
                self.tree.selection_set(str(i))
                self.tree.focus(str(i))
                self.tree.see(str(i))
        self.preview_win = OverlapPreview(self._dialog_parent(), self.summary["settings"]["source"],
                                          self.summary["remove"], index,
                                          class_names=self.summary.get("class_names"), on_show=follow)
        return self.preview_win

    def _dialog_parent(self):
        """Keep dialogs on top of the review window when it is open."""
        return self.review_win if self.review_win is not None and self.review_win.winfo_exists() else self

    def selected_images(self):
        """Relative image paths of the ticked candidates, in preview order."""
        if not self.summary:
            return []
        return [record["image"] for index, record in enumerate(self.summary["remove"])
                if str(index) in self.checked]

    def _update_selection_text(self):
        if self.summary is None:
            return
        total = len(self.summary["remove"])
        chosen = len(self.checked)
        self.selection_text.set(f"{chosen} of {total} ticked for removal. "
                                "Click the Remove column or press Space to toggle; double-click a row to view.")
        ready = not self.busy and self.plan_path is not None and chosen > 0
        self.apply_btn.configure(state="normal" if ready else "disabled")
        if self.review_apply_btn is not None:
            self.review_apply_btn.configure(state="normal" if ready else "disabled")

    def _invalidate(self, *_):
        if self.busy and self.job and self.job["phase"] == "scan":
            self.changed_during_scan = True
            self.status.set("Settings changed during scan; re-scan when it finishes.")
        if self.preview_settings is not None and not self.busy:
            self.plan_path = None
            self.preview_settings = None
            self.summary = None
            self.apply_btn.configure(state="disabled")
            self.preview_btn.configure(state="disabled")
            self._clear_candidates()
            self.status.set("Settings changed. Scan again before applying changes.")

    def _refresh_method(self):
        model_mode = self.method.get() == "model"
        overlap_mode = self.method.get() == "overlap"
        for widget in self.overlap_rows:
            widget.grid() if overlap_mode else widget.grid_remove()
        for widget in self.count_rows:
            widget.grid_remove() if overlap_mode else widget.grid()
        self.model_entry.configure(state="normal" if model_mode else "disabled")
        self.model_browse.configure(state="normal" if model_mode else "disabled")
        for label, field in self.model_controls:
            field.configure(state="normal" if model_mode else "disabled")
        self.device_combo.configure(state="readonly" if model_mode else "disabled")
        self.missing_toggle.configure(state="disabled" if model_mode else "normal")
        # Missing .txt files only matter when counting label boxes.
        if model_mode:
            self.missing_toggle.pack_forget()
        elif not self.missing_toggle.winfo_manager():
            self.missing_toggle.pack(side="top", anchor="w", pady=(4, 0))
        for widget in self.model_rows:
            if model_mode:
                widget.grid()
            else:
                widget.grid_remove()

    def _refresh_action(self):
        copy = self.action.get() == "copy"
        self.output_entry.configure(state="normal" if copy else "disabled")
        self.output_browse.configure(state="normal" if copy else "disabled")

    def _choose_source(self):
        folder = filedialog.askdirectory(parent=self, title="Select YOLO dataset root or images folder")
        if folder:
            from dataset_sanitiser import _root
            root = _root(folder)
            self.source.set(folder)
            if not self.output.get():
                self.output.set(str(root.parent / (root.name + "_sanitised")))

    def _choose_model(self):
        name = filedialog.askopenfilename(parent=self, title="Choose model",
            filetypes=[("Ultralytics models", "*.pt *.engine *.onnx"), ("All files", "*.*")])
        if name:
            self.model.set(name)

    def _choose_output(self):
        # Tk askdirectory returns an existing directory. Choose its parent and append
        # a NEW folder name, so existing datasets are never overwritten.
        folder = filedialog.askdirectory(parent=self, title="Select parent folder for cleaned dataset")
        if folder:
            src = Path(self.source.get().strip())
            name = src.name if src.name else "dataset"
            self.output.set(str(Path(folder) / (name + "_sanitised")))

    def _settings(self):
        from model_architecture import choose_architecture
        settings = validate_settings({"source": self.source.get(), "method": self.method.get(),
            "action": self.action.get(), "output": self.output.get(), "model": self.model.get(),
            "conf": self.conf.get(), "imgsz": self.imgsz.get(), "batch": self.batch.get(),
            "device": self.device.get(), "include_missing": self.include_missing.get(),
            "iou": self.overlap_iou.get(), "same_iou": self.same_iou.get(),
            "min_boxes": self.min_boxes.get()})
        if settings["method"] == "model":
            architecture = None
            if self.preview_settings and self.preview_settings.get("model") == settings["model"]:
                architecture = self.preview_settings.get("architecture")
            settings["architecture"] = architecture or choose_architecture(settings["model"], self)
        return settings

    def _launch(self, phase, *, settings=None, selected=None):
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        job_file = self.logs_dir / f"sanitise_{phase}_{stamp}_settings.json"
        log_file = self.logs_dir / f"sanitise_{phase}_{stamp}.log"
        if phase == "scan":
            self.plan_path = self.logs_dir / f"sanitise_{stamp}_preview.json"
        job = {"phase": phase, "plan": str(self.plan_path)}
        if settings is not None:
            job["settings"] = settings
        if selected is not None:
            job["selected"] = selected
        job_file.write_text(json.dumps(job, indent=2), encoding="utf-8")
        python = str(self.env_python())
        env = dict(self.process_env())
        if phase == "scan" and settings and settings["method"] == "model" and Path(settings["model"]).suffix.lower() in {".engine", ".onnx"}:
            from export_environment import make_export_process_env
            python = str(self.export_python())
            env = make_export_process_env(env, python, str(self.env_python()))
        env["YOLO_AUTOINSTALL"] = "False"
        command = [python, "-u", str(Path(__file__).with_name("run_dataset_sanitiser.py")), str(job_file)]
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        with log_file.open("w", encoding="utf-8") as out:
            proc = subprocess.Popen(command, cwd=str(Path(__file__).parent), env=env,
                stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                creationflags=flags, start_new_session=os.name != "nt")
        self.job = {"process": proc, "phase": phase, "log": log_file, "offset": 0}
        self.busy = True
        self.changed_during_scan = False
        self.scan_btn.configure(state="disabled")
        self.apply_btn.configure(state="disabled")
        self.preview_btn.configure(state="disabled")
        if self.review_apply_btn is not None:
            self.review_apply_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal" if phase == "scan" else "disabled")
        self.progress.start(13)
        self.status.set(("Scanning" if phase == "scan" else "Applying") + " dataset…")
        self._write(f"{phase.upper()} started with Python: {python}\nLog: {log_file}")
        self.on_log(f"Sanitisation {phase} started. Log: {log_file}")

    def start_scan(self):
        if self.busy:
            return
        if not self.can_start():
            messagebox.showwarning("Another job is active", "Finish the active training, evaluation or export job first.", parent=self)
            return
        try:
            settings = self._settings()
            self.preview_settings = None
            self.summary = None
            self._clear_candidates()
            self.apply_btn.configure(state="disabled")
            self.preview_btn.configure(state="disabled")
            self._launch("scan", settings=settings)
            self.preview_settings = settings
        except (OSError, ValueError) as exc:
            self.status.set("Cannot scan: " + str(exc))
            messagebox.showerror("Sanitise Datasets", str(exc), parent=self)

    def save_candidates(self):
        if not self.summary or not self.plan_path:
            return
        if self.summary.get("settings", {}).get("method") == "overlap":
            return self.save_overlap_review()
        target = filedialog.asksaveasfilename(parent=self._dialog_parent(), title="Save sanitisation candidate list",
            defaultextension=".csv", initialfile="sanitise_candidates.csv",
            filetypes=[("CSV list", "*.csv")])
        if not target:
            return
        try:
            with Path(target).open("w", newline="", encoding="utf-8-sig") as out:
                writer = csv.writer(out)
                writer.writerow(["image_to_remove", "paired_label_to_remove", "boxes", "ticked", "note"])
                ticked = set(self.selected_images()) if self.candidates_loaded else None
                for record in self.summary["remove"]:
                    boxes = record.get("boxes")
                    writer.writerow([record["image"], record["label"] or "",
                                     "" if boxes is None else boxes,
                                     "" if ticked is None else ("yes" if record["image"] in ticked else "no"),
                                     record.get("note", "")])
            self._write("Candidate list saved: " + target)
        except OSError as exc:
            messagebox.showerror("Cannot save preview", str(exc), parent=self._dialog_parent())

    def save_overlap_review(self):
        """Save the overlap findings as JSON (for CV-Waste-Web) plus a CSV with the same rows."""
        target = filedialog.asksaveasfilename(parent=self._dialog_parent(),
            title="Save overlap review list for CV-Waste-Web", defaultextension=".json",
            initialfile="overlap_review.json", filetypes=[("Overlap review list", "*.json")])
        if not target:
            return
        try:
            json_path, csv_path = write_overlap_review(self.summary, target)
            self._write(f"Overlap review list saved: {json_path} (and {csv_path.name}). "
                        "Open the dataset folder in CV-Waste-Web, then use Load overlap list.")
        except OSError as exc:
            messagebox.showerror("Cannot save overlap list", str(exc), parent=self._dialog_parent())

    def apply(self):
        if self.busy or self.plan_path is None or not self.summary:
            return
        if not self.can_start():
            messagebox.showwarning("Another job is active", "Finish the current job first.", parent=self._dialog_parent())
            return
        try:
            current = self._settings()
            if current != self.preview_settings:
                raise ValueError("Settings changed since preview; scan the dataset again.")
            # Preflight validation and snapshots are checked again by the worker.
            selected = self.selected_images()
            n = len(selected)
            if not n:
                messagebox.showinfo("Nothing selected", "Tick at least one image to remove.", parent=self._dialog_parent())
                return
            if current["action"] == "inplace":
                answer = simpledialog.askstring("Confirm permanent deletion",
                    f"Permanently delete {n} images and any paired labels from:\n\n"
                    f"{current['source']}\n\nThis cannot be undone.\nType DELETE to confirm:", parent=self._dialog_parent())
                if answer != "DELETE":
                    return
            else:
                if not messagebox.askyesno("Create cleaned dataset",
                    f"Copy {self.summary['total']-n} retained images to:\n{current['output']}\n\n"
                    f"The original dataset remains unchanged. Continue?", parent=self._dialog_parent()):
                    return
            self._launch("apply", selected=selected)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Cannot sanitise dataset", str(exc), parent=self._dialog_parent())

    def stop(self):
        if not self.job or self.job["phase"] != "scan" or not self.busy:
            return
        if not messagebox.askyesno("Stop scan?", "Stop scanning? No dataset files have been modified.", parent=self):
            return
        proc = self.job["process"]
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                               capture_output=True, timeout=15, check=False,
                               creationflags=subprocess.CREATE_NO_WINDOW)
            else:
                os.killpg(proc.pid, signal.SIGTERM)
        except (OSError, ProcessLookupError, subprocess.TimeoutExpired):
            proc.terminate()
        self.status.set("Stopping scan…")
        self.stop_btn.configure(state="disabled")

    def poll(self):
        if not self.job:
            return
        job = self.job
        try:
            with job["log"].open("r", encoding="utf-8", errors="replace") as stream:
                stream.seek(job["offset"])
                text = stream.read()
                job["offset"] = stream.tell()
            if text:
                lines = text.rstrip().splitlines()
                for line in lines[-15:]:
                    self._write(line)
        except OSError:
            pass
        rc = job["process"].poll()
        if rc is None:
            return
        self.job = None
        self.busy = False
        self.progress.stop()
        self.stop_btn.configure(state="disabled")
        self.scan_btn.configure(state="normal")
        if rc:
            self.plan_path = None
            self.summary = None
            self.preview_settings = None
            self.status.set(f"{job['phase'].capitalize()} failed (exit {rc}). See log for details.")
            self.on_log("Sanitisation failed; see " + str(job["log"]))
            return
        if job["phase"] == "scan":
            if self.changed_during_scan:
                self.plan_path = None
                self.preview_settings = None
                self.summary = None
                self.status.set("Settings changed during scan; run Scan / preview again.")
                return
            try:
                self.summary = load_plan(self.plan_path)
                n = len(self.summary["remove"])
                if self.summary["settings"].get("method") == "overlap":
                    self.status.set(f"{n} images have overlapping labels. Check them (Open image / Open label); "
                                    "tick only images you want removed. No files changed.")
                else:
                    self.status.set(f"Preview ready: {n} candidate images found, "
                                    f"{self.summary['total'] - n} retained. Untick any you want to keep, "
                                    "then press Apply. No files changed yet.")
                self._fill_candidates(self.summary["remove"])
                self._write(f"PREVIEW: {n} candidates opened in the review window; full plan in {self.plan_path}")
                self.preview_btn.configure(state="normal")
                self._update_selection_text()
            except (OSError, ValueError, KeyError) as exc:
                self.status.set("Preview could not be loaded: " + str(exc))
                self.plan_path = None
        else:
            self.status.set("Sanitisation complete. See log for destination and summary.")
            self._clear_candidates()
            self.apply_btn.configure(state="disabled")
            self.preview_btn.configure(state="disabled")
            self.plan_path = None
            self.summary = None
            self.preview_settings = None
        self.on_log(self.status.get())


OVERLAP_REVIEW_FORMAT = "cv-waste-overlap-review-v1"
OVERLAP_CSV_FIELDS = ("image", "label", "kind", "iou", "line_a", "class_a", "name_a", "box_a",
                      "line_b", "class_b", "name_b", "box_b")


def overlap_review(summary):
    """The overlap scan as a review list: one entry per image, each finding with both boxes."""
    settings = summary.get("settings", {})
    names = summary.get("class_names") or {}
    name = lambda c: names.get(str(c), str(c))
    images = []
    for record in summary.get("remove", []):
        findings = []
        for hit in record.get("overlaps", []):
            findings.append({"kind": hit["kind"], "iou": hit["iou"],
                "a": {"line": hit["line_a"], "class": hit["class_a"], "name": name(hit["class_a"]),
                      "box": hit.get("box_a")},
                "b": {"line": hit["line_b"], "class": hit["class_b"], "name": name(hit["class_b"]),
                      "box": hit.get("box_b")}})
        images.append({"image": record["image"].replace("\\", "/"),
                       "label": (record.get("label") or "").replace("\\", "/"), "findings": findings})
    return {"format": OVERLAP_REVIEW_FORMAT, "dataset": str(settings.get("source", "")),
            "iou": settings.get("iou"), "same_iou": settings.get("same_iou"),
            "box_format": "normalised x1 y1 x2 y2", "class_names": names,
            "created": datetime.now().isoformat(timespec="seconds"), "images": images}


def write_overlap_review(summary, target):
    """Write <target>.json and a sibling .csv; return both paths."""
    data = overlap_review(summary)
    json_path = Path(target).with_suffix(".json")
    csv_path = json_path.with_suffix(".csv")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8-sig") as out:
        writer = csv.writer(out)
        writer.writerow(OVERLAP_CSV_FIELDS)
        for entry in data["images"]:
            for f in entry["findings"]:
                box = lambda b: "" if b is None else " ".join(f"{v:.6f}" for v in b)
                writer.writerow([entry["image"], entry["label"], f["kind"], f["iou"],
                                 f["a"]["line"], f["a"]["class"], f["a"]["name"], box(f["a"]["box"]),
                                 f["b"]["line"], f["b"]["class"], f["b"]["name"], box(f["b"]["box"])])
    return json_path, csv_path
