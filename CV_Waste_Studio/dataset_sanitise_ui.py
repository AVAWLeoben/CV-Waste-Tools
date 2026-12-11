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
        self.status = tk.StringVar(value="Select a dataset and scan to preview any removals.")
        self.columnconfigure(1, weight=1)
        self.rowconfigure(12, weight=3)
        self.rowconfigure(13, weight=1)
        ttk.Label(self, text="Sanitise Datasets", font=("Segoe UI", 12, "bold")).grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 5))
        ttk.Label(self, text="Preview all candidates before making changes. Source files are unchanged during scanning.",
                  wraplength=730, foreground="#60718A").grid(row=1, column=0, columnspan=3, sticky="w", pady=(0, 11))

        def caption(row, text):
            ttk.Label(self, text=text).grid(row=row, column=0, sticky="w", pady=4, padx=(0, 10))

        caption(2, "Dataset folder")
        ttk.Entry(self, textvariable=self.source).grid(row=2, column=1, sticky="ew", pady=4)
        ttk.Button(self, text="Browse…", command=self._choose_source).grid(row=2, column=2, padx=(9, 0))

        caption(3, "How to count boxes")
        methods = ttk.Frame(self)
        methods.grid(row=3, column=1, columnspan=2, sticky="w")
        ttk.Radiobutton(methods, text="Boxes in .txt labels", variable=self.method, value="labels").pack(side="left", padx=(0, 18))
        ttk.Radiobutton(methods, text="Boxes found by model", variable=self.method, value="model").pack(side="left")

        caption(4, "Model (.pt / .engine / .onnx)")
        self.model_entry = ttk.Entry(self, textvariable=self.model)
        self.model_entry.grid(row=4, column=1, sticky="ew", pady=4)
        self.model_browse = ttk.Button(self, text="Browse…", command=self._choose_model)
        self.model_browse.grid(row=4, column=2, padx=(9, 0))
        caption(5, "Inference options")
        controls = ttk.Frame(self)
        controls.grid(row=5, column=1, columnspan=2, sticky="w")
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
        caption(6, "Minimum boxes per image")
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
        self.preview_btn = ttk.Button(actions, text="Save candidate list…", command=self.save_candidates, state="disabled")
        self.preview_btn.pack(side="left", padx=(10, 0))
        self.stop_btn = ttk.Button(actions, text="Stop scan", command=self.stop, state="disabled")
        self.stop_btn.pack(side="left", padx=(10, 0))
        self.progress = ttk.Progressbar(actions, mode="indeterminate", length=95)
        self.progress.pack(side="right", padx=(12, 0))
        ttk.Label(self, textvariable=self.status, foreground="#405DE6", wraplength=780).grid(
            row=11, column=0, columnspan=3, sticky="w", pady=(0, 5))
        candidates = ttk.Frame(self)
        candidates.grid(row=12, column=0, columnspan=3, sticky="nsew", pady=(0, 6))
        candidates.columnconfigure(0, weight=1)
        candidates.rowconfigure(1, weight=1)
        picker = ttk.Frame(candidates)
        picker.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 3))
        self.select_all_btn = ttk.Button(picker, text="Select all", command=lambda: self._select_all(True), state="disabled")
        self.select_all_btn.pack(side="left")
        self.select_none_btn = ttk.Button(picker, text="Select none", command=lambda: self._select_all(False), state="disabled")
        self.select_none_btn.pack(side="left", padx=(8, 0))
        self.open_image_btn = ttk.Button(picker, text="Open image", command=self._open_focused, state="disabled")
        self.open_image_btn.pack(side="left", padx=(8, 0))
        self.selection_text = tk.StringVar(value="Candidates appear here after a scan. Tick the images to remove.")
        ttk.Label(picker, textvariable=self.selection_text, foreground="#60718A").pack(side="left", padx=(12, 0))
        self.tree = ttk.Treeview(candidates, columns=("remove", "boxes", "image", "label"),
                                 show="headings", height=9, selectmode="extended")
        for column, title, width, stretch, anchor in (("remove", "Remove", 70, False, "center"),
                                                      ("boxes", "Boxes", 60, False, "center"),
                                                      ("image", "Image", 380, True, "w"),
                                                      ("label", "Label", 300, True, "w")):
            self.tree.heading(column, text=title)
            self.tree.column(column, width=width, stretch=stretch, anchor=anchor)
        self.tree.heading("remove", text="Remove", command=self._toggle_all_heading)
        self.tree.grid(row=1, column=0, sticky="nsew")
        tree_scroll = ttk.Scrollbar(candidates, orient="vertical", command=self.tree.yview)
        tree_scroll.grid(row=1, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=tree_scroll.set)
        self.tree.bind("<Button-1>", self._tree_click)
        self.tree.bind("<space>", lambda _e: self._toggle(self.tree.selection()) or "break")
        self.tree.bind("<Double-1>", self._tree_double_click)
        self.checked = set()
        results = ttk.Frame(self)
        results.grid(row=13, column=0, columnspan=3, sticky="nsew")
        results.columnconfigure(0, weight=1)
        results.rowconfigure(0, weight=1)
        self.preview = tk.Text(results, height=5, wrap="word", state="disabled",
                               font=("Consolas", 9), bg="#F8FAFD", fg="#19263B",
                               highlightthickness=1, highlightbackground="#DAE2EF")
        self.preview.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(results, orient="vertical", command=self.preview.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.preview.configure(yscrollcommand=scrollbar.set)
        self._write("Preview will list candidate image/label removals and progress.\n")
        for var in (self.method, self.action, self.source, self.output, self.model,
                    self.conf, self.imgsz, self.batch, self.device, self.include_missing, self.min_boxes):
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

    # ---- candidate picker -------------------------------------------------
    def _fill_candidates(self, records):
        self.tree.delete(*self.tree.get_children())
        self.checked = set()
        for index, record in enumerate(records):
            iid = str(index)
            boxes = record.get("boxes")
            self.tree.insert("", "end", iid=iid, values=("\u2611", "" if boxes is None else boxes,
                                                         record["image"], record["label"] or "(no label)"))
            self.checked.add(iid)
        state = "normal" if records else "disabled"
        for button in (self.select_all_btn, self.select_none_btn, self.open_image_btn):
            button.configure(state=state)
        self._update_selection_text()

    def _clear_candidates(self):
        self.tree.delete(*self.tree.get_children())
        self.checked = set()
        for button in (self.select_all_btn, self.select_none_btn, self.open_image_btn):
            button.configure(state="disabled")
        self.selection_text.set("Candidates appear here after a scan. Tick the images to remove.")

    def _set_checked(self, iid, value):
        if value:
            self.checked.add(iid)
        else:
            self.checked.discard(iid)
        self.tree.set(iid, "remove", "\u2611" if value else "\u2610")

    def _toggle(self, iids):
        iids = list(iids)
        if not iids or self.busy:
            return
        # Toggle a multi-row selection together: tick all unless all are already ticked.
        value = not all(iid in self.checked for iid in iids)
        for iid in iids:
            self._set_checked(iid, value)
        self._update_selection_text()

    def _select_all(self, value):
        if self.busy:
            return
        for iid in self.tree.get_children():
            self._set_checked(iid, value)
        self._update_selection_text()

    def _toggle_all_heading(self):
        children = self.tree.get_children()
        self._select_all(not all(iid in self.checked for iid in children))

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

    def _open_focused(self):
        iid = self.tree.focus() or next(iter(self.tree.selection()), "")
        if iid:
            self._open_image(iid)

    def _open_image(self, iid):
        if not self.summary:
            return
        path = Path(self.summary["settings"]["source"]) / self.summary["remove"][int(iid)]["image"]
        try:
            if os.name == "nt":
                os.startfile(str(path))  # type: ignore[attr-defined]
            else:
                opener = "open" if sys.platform == "darwin" else "xdg-open"
                subprocess.Popen([opener, str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as exc:
            messagebox.showerror("Cannot open image", str(exc), parent=self)

    def selected_images(self):
        """Relative image paths of the ticked candidates, in preview order."""
        if not self.summary:
            return []
        return [record["image"] for index, record in enumerate(self.summary["remove"])
                if str(index) in self.checked]

    def _update_selection_text(self):
        total = len(self.tree.get_children())
        chosen = len(self.checked)
        if self.summary is None:
            return
        self.selection_text.set(f"{chosen} of {total} ticked for removal. "
                                "Click \u2611 or press Space to toggle; double-click a row to view.")
        if not self.busy and self.plan_path is not None:
            self.apply_btn.configure(state="normal" if chosen else "disabled")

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
        self.model_entry.configure(state="normal" if model_mode else "disabled")
        self.model_browse.configure(state="normal" if model_mode else "disabled")
        for label, field in self.model_controls:
            field.configure(state="normal" if model_mode else "disabled")
        self.device_combo.configure(state="readonly" if model_mode else "disabled")
        self.missing_toggle.configure(state="disabled" if model_mode else "normal")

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
        target = filedialog.asksaveasfilename(parent=self, title="Save sanitisation candidate list",
            defaultextension=".csv", initialfile="sanitise_candidates.csv",
            filetypes=[("CSV list", "*.csv")])
        if not target:
            return
        try:
            with Path(target).open("w", newline="", encoding="utf-8-sig") as out:
                writer = csv.writer(out)
                writer.writerow(["image_to_remove", "paired_label_to_remove", "boxes", "ticked"])
                ticked = set(self.selected_images()) if self.tree.get_children() else None
                for record in self.summary["remove"]:
                    boxes = record.get("boxes")
                    writer.writerow([record["image"], record["label"] or "",
                                     "" if boxes is None else boxes,
                                     "" if ticked is None else ("yes" if record["image"] in ticked else "no")])
            self._write("Candidate list saved: " + target)
        except OSError as exc:
            messagebox.showerror("Cannot save preview", str(exc), parent=self)

    def apply(self):
        if self.busy or self.plan_path is None or not self.summary:
            return
        if not self.can_start():
            messagebox.showwarning("Another job is active", "Finish the current job first.", parent=self)
            return
        try:
            current = self._settings()
            if current != self.preview_settings:
                raise ValueError("Settings changed since preview; scan the dataset again.")
            # Preflight validation and snapshots are checked again by the worker.
            selected = self.selected_images()
            n = len(selected)
            if not n:
                messagebox.showinfo("Nothing selected", "Tick at least one image to remove.", parent=self)
                return
            if current["action"] == "inplace":
                answer = simpledialog.askstring("Confirm permanent deletion",
                    f"Permanently delete {n} images and any paired labels from:\n\n"
                    f"{current['source']}\n\nThis cannot be undone.\nType DELETE to confirm:", parent=self)
                if answer != "DELETE":
                    return
            else:
                if not messagebox.askyesno("Create cleaned dataset",
                    f"Copy {self.summary['total']-n} retained images to:\n{current['output']}\n\n"
                    f"The original dataset remains unchanged. Continue?", parent=self):
                    return
            self._launch("apply", selected=selected)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Cannot sanitise dataset", str(exc), parent=self)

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
                self.status.set(f"Preview ready: {n} candidate images found, "
                                f"{self.summary['total'] - n} retained. Untick any you want to keep, "
                                "then press 2. Apply sanitisation. No files changed yet.")
                self._fill_candidates(self.summary["remove"])
                self._write(f"PREVIEW: {n} candidates listed above; full plan in {self.plan_path}")
                self.apply_btn.configure(state="normal" if n else "disabled")
                self.preview_btn.configure(state="normal")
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
