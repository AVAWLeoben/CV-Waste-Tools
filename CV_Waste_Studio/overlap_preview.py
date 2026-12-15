"""Image preview for Sanitise review lists: draws the YOLO boxes and highlights overlapping pairs.

The label file is re-read every time an image is shown, so edits made elsewhere
(e.g. in CV-Waste-Web) are reflected after Reload or navigation.
"""
from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import ttk

from label_overlap_scan import _read_boxes

HIGHLIGHT = ("#FF2BD6", "#FF8A00")  # box A, box B of an overlapping pair
PALETTE = ("#38BDF8", "#4ADE80", "#FACC15", "#F87171", "#A78BFA", "#2DD4BF", "#FB923C", "#E879F9")


def load_image(path):
    """Return a PIL image with EXIF orientation applied (as Ultralytics sees it), or None."""
    try:
        from PIL import Image, ImageOps
    except ImportError:
        return None
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        return image.convert("RGB")


def _photo(image, master):
    """Tk image from a PIL image; works without Pillow's optional ImageTk module."""
    try:
        from PIL import ImageTk
        return ImageTk.PhotoImage(image, master=master)
    except ImportError:
        header = f"P6 {image.width} {image.height} 255\n".encode("ascii")
        return tk.PhotoImage(master=master, data=header + image.tobytes(), format="PPM")


def highlighted_lines(record):
    """{label line: (colour, caption)} for the boxes that take part in an overlap."""
    marks = {}
    for number, hit in enumerate(record.get("overlaps") or [], 1):
        for side, colour in (("a", HIGHLIGHT[0]), ("b", HIGHLIGHT[1])):
            marks.setdefault(hit[f"line_{side}"], (colour, []))[1].append(f"#{number} IoU {hit['iou']:.2f}")
    return {line: (colour, ", ".join(text)) for line, (colour, text) in marks.items()}


class OverlapPreview(tk.Toplevel):
    def __init__(self, parent, source, records, index=0, class_names=None, on_show=None):
        super().__init__(parent)
        self.source = Path(source)
        self.records = records
        self.index = index
        self.class_names = class_names or {}
        self.on_show = on_show
        self.photo = None
        self.image = None
        self.geometry("1100x800")
        self.minsize(520, 380)
        top = ttk.Frame(self, padding=(10, 8))
        top.pack(fill="x")
        ttk.Button(top, text="◀ Previous", command=lambda: self.step(-1)).pack(side="left")
        ttk.Button(top, text="Next ▶", command=lambda: self.step(1)).pack(side="left", padx=(6, 0))
        ttk.Button(top, text="Reload", command=self.show).pack(side="left", padx=(6, 0))
        self.show_all = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="Show other boxes", variable=self.show_all, command=self.redraw).pack(
            side="left", padx=(12, 0))
        self.caption = tk.StringVar()
        ttk.Label(top, textvariable=self.caption).pack(side="left", padx=(12, 0))
        self.details = tk.StringVar()
        ttk.Label(self, textvariable=self.details, padding=(10, 0, 10, 6), foreground="#60718A",
                  wraplength=1060, justify="left").pack(fill="x")
        self.canvas = tk.Canvas(self, background="#0B0F14", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _e: self.redraw())
        for key, step in (("<Left>", -1), ("<Right>", 1), ("<Prior>", -1), ("<Next>", 1)):
            self.bind(key, lambda _e, s=step: self.step(s))
        self.bind("<Escape>", lambda _e: self.destroy())
        self.show()

    def name(self, cls):
        return str(self.class_names.get(str(cls), self.class_names.get(cls, cls)))

    def step(self, delta):
        new = self.index + delta
        if 0 <= new < len(self.records):
            self.index = new
            self.show()

    def show(self, index=None):
        if index is not None:
            self.index = index
        record = self.records[self.index]
        self.title(f"Overlap preview – {record['image']} ({self.index + 1}/{len(self.records)})")
        self.caption.set(f"{self.index + 1} / {len(self.records)}   {record['image']}")
        self.image, error = None, ""
        try:
            self.image = load_image(self.source / record["image"])
            if self.image is None:
                error = "Pillow is not installed in this Python, so the image cannot be shown."
        except OSError as exc:
            error = f"Cannot open image: {exc}"
        label = self.source / record["label"] if record.get("label") else None
        try:
            self.boxes = _read_boxes(label) if label and label.is_file() else []
        except OSError:
            self.boxes = []
        self.marks = highlighted_lines(record)
        present = {box[0] for box in self.boxes}
        pairs = []
        for number, hit in enumerate(record.get("overlaps") or [], 1):
            gone = not {hit["line_a"], hit["line_b"]} <= present
            pairs.append(f"#{number}: {self.name(hit['class_a'])} (line {hit['line_a']}, magenta) / "
                         f"{self.name(hit['class_b'])} (line {hit['line_b']}, orange)  IoU {hit['iou']:.2f}"
                         + ("  – label changed since the scan" if gone else ""))
        self.details.set(error or ("   ".join(pairs) if pairs else record.get("note", "")))
        if self.on_show:
            self.on_show(self.index)
        self.redraw()
        self.focus_set()

    def redraw(self):
        canvas = self.canvas
        canvas.delete("all")
        width, height = max(canvas.winfo_width(), 50), max(canvas.winfo_height(), 50)
        if self.image is None:
            canvas.create_text(width / 2, height / 2, text=self.details.get() or "No image", fill="#E5E7EB")
            return
        iw, ih = self.image.size
        scale = min(width / iw, height / ih)
        dw, dh = max(1, int(iw * scale)), max(1, int(ih * scale))
        ox, oy = (width - dw) // 2, (height - dh) // 2
        self.photo = _photo(self.image.resize((dw, dh)), self)
        canvas.create_image(ox, oy, image=self.photo, anchor="nw")
        to_xy = lambda x, y: (ox + x * dw, oy + y * dh)
        # Ordinary boxes first (thin), then the overlapping pair on top (thick, offset outlines).
        for line, cls, x1, y1, x2, y2 in self.boxes:
            if line in self.marks or not self.show_all.get():
                continue
            colour = PALETTE[cls % len(PALETTE)]
            canvas.create_rectangle(*to_xy(x1, y1), *to_xy(x2, y2), outline=colour, width=1)
        for offset, want in ((3, HIGHLIGHT[0]), (7, HIGHLIGHT[1])):
            for line, cls, x1, y1, x2, y2 in self.boxes:
                mark = self.marks.get(line)
                if not mark or mark[0] != want:
                    continue
                (ax, ay), (bx, by) = to_xy(x1, y1), to_xy(x2, y2)
                dash = (8, 4) if want == HIGHLIGHT[0] else (3, 3)
                canvas.create_rectangle(ax - offset, ay - offset, bx + offset, by + offset,
                                        outline=want, width=3, dash=dash)
                text = f"{self.name(cls)} · line {line} · {mark[1]}"
                ty = ay - offset - 2 if want == HIGHLIGHT[0] else by + offset + 2
                anchor = "sw" if want == HIGHLIGHT[0] else "nw"
                item = canvas.create_text(ax - offset, ty, text=text, fill=want, anchor=anchor,
                                          font=("TkDefaultFont", 10, "bold"))
                bbox = canvas.bbox(item)
                if bbox:
                    canvas.tag_lower(canvas.create_rectangle(*bbox, fill="#000000", outline=""), item)
