"""Embedded, asynchronous label-class replacement panel."""
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import studio_paths
studio_paths.install_dialog_defaults()
from class_replacement import scan, replace, class_id


class ReplaceClassesPanel(ttk.Frame):
    def __init__(self, parent, *, can_start=None, on_log=None):
        super().__init__(parent, padding=18)
        self.can_start = can_start or (lambda: True)
        self.on_log = on_log or (lambda _: None)
        self.busy = False
        self.plan = None
        self.messages = queue.Queue()
        self.folder = tk.StringVar()
        self.recursive = tk.BooleanVar(value=False)
        self.source = tk.StringVar()
        self.target = tk.StringVar()
        self.status = tk.StringVar(value='Choose a folder containing YOLO .txt labels.')
        self.preview = tk.StringVar(value='Scan labels to see available classes.')
        self.columnconfigure(1, weight=1)
        self.rowconfigure(5, weight=1)
        ttk.Label(self, text='Replace Classes', font=('Segoe UI', 12, 'bold')).grid(row=0, columnspan=3, sticky='w')
        ttk.Label(self, text='Replace only the class ID at the start of each YOLO annotation. Images and coordinates are unchanged.',
                  foreground='#60718A', wraplength=700).grid(row=1, columnspan=3, sticky='w', pady=(4, 12))
        ttk.Label(self, text='Label folder').grid(row=2, column=0, sticky='w', padx=(0, 10))
        self.folder_entry = ttk.Entry(self, textvariable=self.folder)
        self.folder_entry.grid(row=2, column=1, sticky='ew')
        self.browse = ttk.Button(self, text='Browse…', command=self.choose)
        self.browse.grid(row=2, column=2, padx=(8, 0))
        self.recurse = ttk.Checkbutton(self, text='Include subfolders', variable=self.recursive)
        self.recurse.grid(row=3, column=1, sticky='w', pady=6)
        self.scan_btn = ttk.Button(self, text='Scan labels', command=self.start_scan)
        self.scan_btn.grid(row=4, column=0, sticky='w', pady=5)
        ttk.Label(self, textvariable=self.status, wraplength=590).grid(row=4, column=1, columnspan=2, sticky='w', padx=(8, 0))
        holder = ttk.Frame(self)
        holder.grid(row=5, columnspan=3, sticky='nsew', pady=(4, 10))
        holder.columnconfigure(0, weight=1)
        holder.rowconfigure(0, weight=1)
        self.table = ttk.Treeview(holder, columns=('id', 'count', 'files'), show='headings', height=4, selectmode='browse')
        for col, label in [('id', 'Class ID'), ('count', 'Annotations'), ('files', 'Label files')]:
            self.table.heading(col, text=label)
            self.table.column(col, width=120, anchor='center')
        self.table.grid(row=0, column=0, sticky='nsew')
        sb = ttk.Scrollbar(holder, orient='vertical', command=self.table.yview)
        sb.grid(row=0, column=1, sticky='ns')
        self.table.configure(yscrollcommand=sb.set)
        self.table.bind('<<TreeviewSelect>>', self.select_class)
        controls = ttk.Frame(self)
        controls.grid(row=6, columnspan=3, sticky='w')
        ttk.Label(controls, text='Replace class').pack(side='left', padx=(0, 6))
        self.source_combo = ttk.Combobox(controls, textvariable=self.source, width=9, state='disabled')
        self.source_combo.pack(side='left', padx=(0, 12))
        ttk.Label(controls, text='with class').pack(side='left', padx=(0, 6))
        self.target_combo = ttk.Combobox(controls, textvariable=self.target, width=9, state='disabled')
        self.target_combo.pack(side='left', padx=(0, 12))
        self.apply_btn = ttk.Button(controls, text='Replace classes', command=self.apply, state='disabled')
        self.apply_btn.pack(side='left')
        ttk.Label(self, textvariable=self.preview, foreground='#405DE6', wraplength=700).grid(row=7, columnspan=3, sticky='w', pady=(8, 3))
        ttk.Label(self, text='Edits original label files. Changed files are backed up in .cv_waste_class_backups. Dataset YAML / class names are not changed.',
                  foreground='#60718A', wraplength=700).grid(row=8, columnspan=3, sticky='w')
        for var in (self.folder, self.recursive):
            var.trace_add('write', self.invalidate)
        for var in (self.source, self.target):
            var.trace_add('write', self.update_preview)
        self.after(100, self.poll)

    def choose(self):
        selected = filedialog.askdirectory(parent=self, initialdir=self.folder.get() or None)
        if selected:
            self.folder.set(selected)
            self.start_scan()

    def invalidate(self, *_):
        self.plan = None
        self.table.delete(*self.table.get_children())
        self.source_combo.configure(values=(), state='disabled')
        self.target_combo.configure(values=(), state='disabled')
        self.source.set('')
        self.target.set('')
        self.status.set('Scan the selected folder to list class IDs.')
        self.update_preview()

    def select_class(self, _=None):
        selected = self.table.selection()
        if selected and not self.busy and self.plan:
            self.source.set(str(self.table.item(selected[0], 'values')[0]))

    def update_preview(self, *_):
        self.apply_btn.configure(state='disabled')
        if not self.plan:
            self.preview.set('Scan labels to see available classes.')
            return
        try:
            source, target = class_id(self.source.get()), class_id(self.target.get())
            if source == target or source not in self.plan.counts:
                raise ValueError()
        except ValueError:
            self.preview.set('Choose an existing source and a different nonnegative target class ID.')
            return
        files, rows = self.plan.affected(source)
        self.preview.set(f'Class {source} → {target}: {rows:,} annotations in {files:,} files will change.')
        if not self.busy:
            self.apply_btn.configure(state='normal')

    def _allowed(self):
        if self.busy:
            return False
        if not self.can_start():
            messagebox.showwarning('Job in progress', 'Finish the active Studio job before editing labels.', parent=self)
            return False
        return True

    def _launch(self, kind, work):
        self.busy = True
        for w in (self.folder_entry, self.browse, self.recurse, self.scan_btn, self.source_combo, self.target_combo, self.apply_btn):
            w.configure(state='disabled')
        self.status.set('Scanning labels…' if kind == 'scan' else 'Backing up and replacing classes…')
        def worker():
            try:
                self.messages.put((kind, work(), None))
            except Exception as exc:
                self.messages.put((kind, None, str(exc)))
        threading.Thread(target=worker, daemon=False).start()

    def start_scan(self):
        if not self._allowed():
            return
        folder = self.folder.get().strip().strip('"')
        recursive = self.recursive.get()
        self.invalidate()
        self._launch('scan', lambda: scan(folder, recursive))

    def apply(self):
        if not self.plan or not self._allowed():
            return
        try:
            source, target = class_id(self.source.get()), class_id(self.target.get())
            if source == target or source not in self.plan.counts:
                raise ValueError('Choose different source and target classes.')
        except ValueError as exc:
            messagebox.showerror('Invalid classes', str(exc), parent=self)
            return
        files, rows = self.plan.affected(source)
        if not messagebox.askyesno('Replace classes?', f'Replace class {source} with {target} in {rows:,} annotations across {files:,} label files?\n\nOriginal label files will be edited. Backups will be saved first.', parent=self):
            return
        plan = self.plan
        self._launch('replace', lambda: replace(plan, source, target))

    def poll(self):
        try:
            kind, result, error = self.messages.get_nowait()
        except queue.Empty:
            self.after(100, self.poll)
            return
        self.busy = False
        for w in (self.folder_entry, self.browse, self.recurse, self.scan_btn):
            w.configure(state='normal')
        if error:
            self.invalidate()
            self.status.set('Failed: ' + error)
            self.on_log('ERROR: ' + error)
            messagebox.showerror('Replace Classes', error, parent=self)
        elif kind == 'scan':
            self.plan = result
            ids = sorted(result.counts)
            for i in ids:
                n, count = result.affected(i)
                self.table.insert('', 'end', values=(i, count, n))
            self.source_combo.configure(values=ids, state='readonly' if ids else 'disabled')
            self.target_combo.configure(values=ids, state='normal' if ids else 'disabled')
            if ids:
                self.source.set(str(ids[-1]))
                self.target.set(str(ids[0]) if len(ids) > 1 else '')
            text = f'{len(result.files):,} label files · {len(ids)} classes · {sum(result.counts.values()):,} annotations · {len(result.skipped)} skipped'
            self.status.set(text)
            self.on_log(text)
            self.update_preview()
        else:
            files, rows, backup = result
            self.on_log(f'Replaced {rows:,} annotations in {files:,} files. Backup: {backup}')
            self.start_scan()
            messagebox.showinfo('Replacement complete', f'Replaced {rows:,} annotations in {files:,} label files.\n\nBackup: {backup}', parent=self)
        self.after(100, self.poll)
