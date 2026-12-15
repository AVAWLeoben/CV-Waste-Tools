"""Small Tkinter charts for live Ultralytics epoch metrics (no plotting dependency)."""
from __future__ import annotations

import math
import time
import tkinter as tk
from tkinter import ttk

PLOTS = (
    ("Training losses", (("train/box_loss", "box", "#3C70D7"),
                         ("train/cls_loss", "cls", "#E68C3A"),
                         ("train/dfl_loss", "dfl", "#27A28C"), ("train/giou_loss", "giou", "#7F60B5"), ("train/bbox_loss", "bbox", "#3C70D7")), False),
    ("Validation losses", (("val/box_loss", "box", "#3C70D7"),
                           ("val/cls_loss", "cls", "#E68C3A"),
                           ("val/dfl_loss", "dfl", "#27A28C"), ("val/giou_loss", "giou", "#7F60B5"), ("val/bbox_loss", "bbox", "#3C70D7")), False),
    ("Precision / recall", (("metrics/precision(B)", "precision", "#3C70D7"),
                            ("metrics/recall(B)", "recall", "#E68C3A")), True),
    ("Detection mAP", (("metrics/mAP50(B)", "mAP50", "#3C70D7"),
                       ("metrics/mAP50-95(B)", "mAP50–95", "#E68C3A")), True),
)


# Per-class series (from the "classes" part of an epoch event). The two
# validation charts can show them next to, or in place of, the mean.
CLASS_PLOTS = {2: (("precision", "precision"), ("recall", "recall")),
               3: (("mAP50", "mAP50"), ("mAP50-95", "mAP50–95"))}
CLASS_COLORS = ("#0F9D8A", "#8E44AD", "#5D4037", "#00838F", "#AD1457", "#6D8C00",
                "#283593", "#BF360C", "#4E6E81", "#9E7A00")
SECOND_METRIC_DASH = (6, 3)  # recall and mAP50-95 lines of a class are dashed
AUTO_CLASS_LIMIT = 3  # up to this many classes are shown at start, else only the mean


def class_metric_key(class_id, metric):
    return f"class/{int(class_id)}/{metric}"


def class_color(position):
    return CLASS_COLORS[position % len(CLASS_COLORS)]


def flatten_class_metrics(event):
    """Return (metrics with class/<id>/<metric> keys added, {id: name})."""
    metrics = dict(event.get("metrics", {}))
    names = {}
    for row in event.get("classes", ()) or ():
        names[row["id"]] = row["name"]
        for key, _ in CLASS_PLOTS[2] + CLASS_PLOTS[3]:
            if key in row:
                metrics[class_metric_key(row["id"], key)] = row[key]
    return metrics, names


BEST_PT = "best.pt"
BEST_PT_COLOR = "#D0344F"
# Extra best_<metric>.pt markers, in the order they first appear.
EXTRA_BEST_COLORS = ("#B07800", "#6D4C41", "#C2185B", "#455A64", "#2E7D32", "#7B1FA2")


def best_marker_name(name, short=False):
    """best.pt stays as it is; best_mAP50.pt becomes mAP50 in the small charts."""
    if short and name != BEST_PT and name.startswith("best_") and name.endswith(".pt"):
        return name[len("best_"):-len(".pt")]
    return name


def best_marker_groups(marks):
    """Group checkpoint names by their best epoch.

    ``marks`` maps file name to epoch (best.pt first, then extras in order).
    Returns [(epoch, [names], colour)] sorted by epoch; a shared epoch gets
    one line in the colour of its first checkpoint.
    """
    colors = {}
    extras = 0
    for name in marks:
        if name == BEST_PT:
            colors[name] = BEST_PT_COLOR
        else:
            colors[name] = EXTRA_BEST_COLORS[extras % len(EXTRA_BEST_COLORS)]
            extras += 1
    grouped = {}
    for name, epoch in marks.items():
        grouped.setdefault(epoch, []).append(name)
    return [(epoch, names, colors[names[0]]) for epoch, names in sorted(grouped.items())]


def best_marker_label(epoch, names, enlarged=False):
    """Text next to a best-epoch line, e.g. 'best.pt · 12' or 'best.pt, mAP50 · 12'."""
    if enlarged:
        return f"Best: {', '.join(names)} · epoch {epoch}"
    shown = [best_marker_name(name, short=True) for name in names]
    text = shown[0] if len(shown) == 1 else (
        ", ".join(shown) if len(shown) == 2 else f"{shown[0]} +{len(shown) - 1}")
    return f"{text} · {epoch}"


def epoch_ticks(first, last, max_ticks=7):
    """Readable integer epoch ticks, including the first and latest epoch."""
    if first >= last:
        return [first]
    span = last - first
    target_step = span / max(1, max_ticks - 1)
    power = 10 ** math.floor(math.log10(max(1, target_step)))
    candidates = sorted({max(1, int(multiple * power * factor))
                         for factor in (0.1, 1, 10)
                         for multiple in (1, 2, 5, 10)})
    step = min(candidates, key=lambda candidate: abs(math.log(candidate / target_step)))
    ticks = [first]
    ticks.extend(epoch for epoch in range(((first // step) + 1) * step, last, step)
                 if epoch > first)
    ticks.append(last)
    return ticks


class EpochHistory:
    """Store epoch-indexed measurements; an updated final epoch replaces its old value."""

    def __init__(self):
        self.epochs = {}
        self.total = 0

    def reset(self):
        self.epochs.clear()
        self.total = 0

    def add(self, event):
        epoch = event["epoch"]
        self.total = max(self.total, event["epochs"])
        old = self.epochs.get(epoch, {})
        merged = dict(old)
        merged.update(event["metrics"])
        if old == merged:
            return False
        self.epochs[epoch] = merged
        return True

    def series(self, key):
        return [(epoch, values[key]) for epoch, values in sorted(self.epochs.items())
                if key in values and math.isfinite(values[key])]


class LiveMetricsGraph(tk.Canvas):
    """Clickable four-chart activity view, with an animated single-chart zoom."""

    ANIMATION_SECONDS = 0.22

    def __init__(self, parent, **kwargs):
        super().__init__(parent, height=240, background="#F8FAFD", bd=0,
                         highlightthickness=1, highlightbackground="#E1E7F1", **kwargs)
        self.history = EpochHistory()
        self.class_names = {}       # class id -> name, as seen in the epoch events
        self.show_mean = True
        self.shown_classes = None   # None: automatic (all if few classes, else none)
        self._class_listeners = []
        self.best_marks = {}  # checkpoint file -> current best epoch (best.pt first)
        self.expanded = None  # Plot index; None means 2 × 2 overview.
        self.hovered = None
        self.close_hovered = False
        self.inspected_epoch = None
        self._transition = None
        self._animation_job = None
        self.bind("<Configure>", lambda _event: self.redraw())
        self.bind("<Motion>", self._on_motion)
        self.bind("<Leave>", self._on_leave)
        self.bind("<Button-1>", self._on_click)
        self.bind("<Escape>", lambda _event: self.collapse())

    def reset(self):
        self._stop_animation()
        self.expanded = self.hovered = None
        self.close_hovered = False
        self.inspected_epoch = None
        self.configure(cursor="")
        self.history.reset()
        self.best_marks.clear()
        self.class_names = {}
        self.show_mean = True
        self.shown_classes = None
        self._notify_classes()
        self.redraw()

    def record(self, event):
        metrics, names = flatten_class_metrics(event)
        new_classes = any(self.class_names.get(cls) != name for cls, name in names.items())
        if new_classes:
            self.class_names = dict(sorted({**self.class_names, **names}.items()))
            self._notify_classes()
        if self.history.add({**event, "metrics": metrics}) or new_classes:
            self.redraw()

    # -- per-class series --------------------------------------------------
    def add_classes_listener(self, callback):
        """Call ``callback()`` when the class list or the shown series change."""
        self._class_listeners.append(callback)

    def _notify_classes(self):
        for callback in list(self._class_listeners):
            callback()

    def visible_classes(self):
        """Class ids drawn in the validation charts, in id order."""
        if self.shown_classes is None:
            return list(self.class_names) if len(self.class_names) <= AUTO_CLASS_LIMIT else []
        return [cls for cls in self.class_names if cls in self.shown_classes]

    def set_series(self, show_mean=None, classes=None):
        """Choose the series: the mean over classes and/or class ids."""
        if show_mean is not None:
            self.show_mean = bool(show_mean)
        if classes is not None:
            self.shown_classes = {int(cls) for cls in classes}
        self._notify_classes()
        self.redraw()

    def traces(self, index):
        """[(key, label, colour, dash)] for one chart; dash is () for a solid line."""
        _, base, _ = PLOTS[index]
        if index not in CLASS_PLOTS:
            return [(key, label, color, ()) for key, label, color in base]
        shown = self.visible_classes()
        result = []
        if self.show_mean:
            result += [(key, f"{label} (mean)" if shown else label, color, ())
                       for key, label, color in base]
        positions = {cls: i for i, cls in enumerate(self.class_names)}
        for cls in shown:
            for n, (metric, label) in enumerate(CLASS_PLOTS[index]):
                result.append((class_metric_key(cls, metric), f"{self.class_names[cls]} {label}",
                               class_color(positions[cls]), SECOND_METRIC_DASH if n else ()))
        return result

    def series_text(self):
        """Short text for the series menu button."""
        shown = self.visible_classes()
        parts = (["mean"] if self.show_mean else []) + (
            [self.class_names[c] for c in shown] if len(shown) <= 2 else [f"{len(shown)} classes"])
        return "Series: " + (" + ".join(parts) if parts else "none")

    def mark_best(self, name, epoch):
        """Show ``epoch`` as the current best epoch of checkpoint ``name`` on every chart."""
        if self.best_marks.get(name) == epoch:
            return False
        self.best_marks[name] = epoch
        if name == BEST_PT:  # keep best.pt first, so it always has the same colour
            self.best_marks = {BEST_PT: epoch, **{key: value for key, value
                                                 in self.best_marks.items() if key != BEST_PT}}
        self.redraw()
        return True

    def _legend_width(self, label):
        """Pixel width of a legend text (measured, so long class names do not overlap)."""
        cache = self.__dict__.setdefault("_legend_widths", {})
        if label not in cache:
            item = self.create_text(-1000, -1000, text=label, anchor="w", font=("Segoe UI", 8))
            x0, _, x1, _ = self.bbox(item)
            self.delete(item)
            cache[label] = x1 - x0
        return cache[label]

    def _tile(self, index, width, height):
        return ((index % 2) * width / 2, (index // 2) * height / 2,
                width / 2, height / 2)

    @staticmethod
    def _close_bounds(width):
        return width - 38, 10, width - 11, 35

    def _hit_tile(self, x, y):
        width, height = self.winfo_width(), self.winfo_height()
        if x < 0 or y < 0 or x >= width or y >= height:
            return None
        return int(x >= width / 2) + 2 * int(y >= height / 2)

    def _on_motion(self, event):
        if self._transition is not None:
            return
        if self.expanded is None:
            hover = self._hit_tile(event.x, event.y)
            if hover != self.hovered:
                self.hovered = hover
                self.configure(cursor="hand2" if hover is not None else "")
                self.redraw()
        else:
            x0, y0, x1, y1 = self._close_bounds(self.winfo_width())
            hovering = x0 <= event.x <= x1 and y0 <= event.y <= y1
            selected = None
            if not hovering and self.history.epochs:
                left, right = 49, max(50, self.winfo_width() - 18)
                if left <= event.x <= right:
                    lo, hi = min(self.history.epochs), max(self.history.epochs)
                    target = lo if lo == hi else lo + (hi - lo) * (event.x - left) / (right - left)
                    selected = min(self.history.epochs, key=lambda epoch: abs(epoch - target))
            if hovering != self.close_hovered or selected != self.inspected_epoch:
                self.close_hovered = hovering
                self.inspected_epoch = selected
                self.configure(cursor="hand2" if hovering else "")
                self.redraw()

    def _on_leave(self, _event):
        if self.hovered is not None or self.close_hovered or self.inspected_epoch is not None:
            self.hovered = None
            self.close_hovered = False
            self.inspected_epoch = None
            if self._transition is None:
                self.redraw()
        self.configure(cursor="")

    def _on_click(self, event):
        if self._transition is not None:
            return
        self.focus_set()
        if self.expanded is None:
            index = self._hit_tile(event.x, event.y)
            if index is not None:
                self._animate(index, opening=True)
        else:
            x0, y0, x1, y1 = self._close_bounds(self.winfo_width())
            if x0 <= event.x <= x1 and y0 <= event.y <= y1:
                self.collapse()

    def collapse(self):
        if self.expanded is not None and self._transition is None:
            self._animate(self.expanded, opening=False)

    def _stop_animation(self):
        if self._animation_job is not None:
            try:
                self.after_cancel(self._animation_job)
            except tk.TclError:
                pass
        self._animation_job = None
        self._transition = None

    def _animate(self, index, opening):
        self._stop_animation()
        self.hovered = None
        self.close_hovered = False
        self.inspected_epoch = None
        self.configure(cursor="")
        self._transition = {"index": index, "opening": opening,
                            "start": time.monotonic(), "progress": 0.0}
        self._animation_frame()

    def _animation_frame(self):
        transition = self._transition
        if transition is None:
            return
        t = min(1.0, (time.monotonic() - transition["start"]) / self.ANIMATION_SECONDS)
        transition["progress"] = t * t * (3 - 2 * t)  # ease-in-out
        if t >= 1.0:
            self.expanded = transition["index"] if transition["opening"] else None
            self._transition = None
            self._animation_job = None
            self.redraw()
        else:
            self.redraw()
            self._animation_job = self.after(16, self._animation_frame)

    def redraw(self):
        self.delete("all")
        width, height = self.winfo_width(), self.winfo_height()
        if width < 100 or height < 120:
            return
        if self._transition is not None:
            transition = self._transition
            index = transition["index"]
            for i in range(len(PLOTS)):
                if i != index:
                    self._draw_plot(*self._tile(i, width, height), i, animated=True)
            start = self._tile(index, width, height)
            full = (0, 0, width, height)
            progress = transition["progress"]
            if not transition["opening"]:
                progress = 1 - progress
            position = tuple(a + (b - a) * progress for a, b in zip(start, full))
            self._draw_plot(*position, index, animated=True)
        elif self.expanded is not None:
            self._draw_plot(0, 0, width, height, self.expanded, enlarged=True)
            if self.inspected_epoch is not None:
                self._draw_epoch_inspector(width, height, self.expanded, self.inspected_epoch)
            self._draw_close(width)
        else:
            for i in range(len(PLOTS)):
                self._draw_plot(*self._tile(i, width, height), i, hovered=i == self.hovered)

    def _draw_epoch_inspector(self, width, height, plot_index, epoch):
        """Show recorded (not interpolated) values under the cursor."""
        data = self.history.epochs.get(epoch)
        if not data:
            return
        traces = self.traces(plot_index)
        rows = [(label, data[key], color) for key, label, color, _ in traces if key in data]
        if not rows:
            return
        best_for = [name for name, best_epoch in self.best_marks.items() if best_epoch == epoch]
        lines = len(rows) + bool(best_for)
        left, top = max(8, width - 233), max(75, height - 45 - lines * 20)
        self.create_rectangle(left, top, width - 13, top + 31 + lines * 20,
                              fill="#F9FBFF", outline="#89B6F3", width=2)
        self.create_text(left + 12, top + 15, text=f"Epoch {epoch}", anchor="w",
                         fill="#20334D", font=("Segoe UI", 10, "bold"))
        for i, (label, value, color) in enumerate(rows):
            y = top + 37 + i * 20
            self.create_oval(left + 12, y - 3, left + 19, y + 4,
                             fill=color, outline=color)
            self.create_text(left + 28, y, text=f"{label}: {value:.4f}", anchor="w",
                             fill="#34455E", font=("Segoe UI", 9))
        if best_for:
            groups = best_marker_groups(self.best_marks)
            color = next(group_color for group_epoch, _, group_color in groups if group_epoch == epoch)
            self.create_text(left + 12, top + 37 + len(rows) * 20,
                             text="Best for " + ", ".join(best_for), anchor="w",
                             width=width - left - 30, fill=color, font=("Segoe UI", 9, "bold"))

    def _draw_close(self, width):
        x0, y0, x1, y1 = self._close_bounds(width)
        self.create_rectangle(x0, y0, x1, y1, outline="#7FA8E7" if self.close_hovered
                              else "#CAD7E8", fill="#DFEBFF" if self.close_hovered
                              else "#F4F7FC", width=1)
        self.create_text((x0 + x1) / 2, (y0 + y1) / 2, text="×",
                         fill="#1F4A8E", font=("Segoe UI", 13, "bold"))

    def _draw_plot(self, x0, y0, width, height, index, hovered=False, enlarged=False,
                   animated=False):
        title, _, normalized = PLOTS[index]
        traces = self.traces(index)
        if hovered:
            # Soft blue focus halo: visual indication that the tile is clickable.
            for inset, shade, thickness in ((1, "#CFE3FF", 3), (3, "#91BEFF", 2),
                                            (5, "#438CF5", 1)):
                self.create_rectangle(x0 + inset, y0 + inset,
                                      x0 + width - inset, y0 + height - inset,
                                      outline=shade, width=thickness)
        self.create_rectangle(x0 + 7, y0 + 7, x0 + width - 7, y0 + height - 7,
                              outline="#89B6F3" if hovered else "#E5EBF5", fill="#FFFFFF",
                              width=1)
        self.create_text(x0 + 14, y0 + 18 if enlarged else y0 + 14,
                         text=title, anchor="w", fill="#20334D",
                         font=("Segoe UI", 11 if enlarged else 9, "bold"))
        if hovered and width > 210:
            self.create_text(x0 + width - 16, y0 + 15, text="Click to expand",
                             anchor="e", fill="#3676D7", font=("Segoe UI", 8))
        xlegend = x0 + 14
        legend_y = y0 + (43 if enlarged else 34)
        legend_rows = 0
        for key, label, color, dash in traces:
            step = 26 + self._legend_width(label)
            if xlegend > x0 + 14 and xlegend + step > x0 + width - 12:
                # Many series: wrap the legend to a new row.
                xlegend, legend_y, legend_rows = x0 + 14, legend_y + 13, legend_rows + 1
            self.create_line(xlegend, legend_y, xlegend + 11, legend_y,
                             fill=color, width=2, dash=dash or None)
            self.create_oval(xlegend + 4, legend_y - 3, xlegend + 10, legend_y + 3,
                             fill=color, outline="white")
            self.create_text(xlegend + 15, legend_y, text=label,
                             anchor="w", fill="#53657A", font=("Segoe UI", 8))
            xlegend += step
        px0, px1 = x0 + 49, x0 + width - 18
        py0, py1 = y0 + (59 if enlarged else 49) + 13 * legend_rows, y0 + height - 27
        if py1 <= py0 or px1 <= px0:
            return
        points = {key: self.history.series(key) for key, _, _, _ in traces}
        values = [v for line in points.values() for _, v in line]
        if not values:
            self.create_text((px0 + px1) / 2, (py0 + py1) / 2,
                             text="Waiting for epoch metrics" if traces or not self.history.epochs
                             else "No series selected", fill="#8392A7",
                             font=("Segoe UI", 9))
            return
        if normalized:
            low, high = 0.0, 1.0
        else:
            low, high = min(values), max(values)
            spread = high - low
            pad = max(spread * 0.12, abs(high) * 0.04, 0.01)
            low, high = max(0.0, low - pad), high + pad
            if high <= low:
                high = low + 1
        for fraction in (0.0, 0.5, 1.0):
            y = py1 - (py1 - py0) * fraction
            self.create_line(px0, y, px1, y, fill="#E8EDF4", dash=(2, 3))
            self.create_text(px0 - 6, y,
                             text=f"{low + (high - low) * fraction:.2f}",
                             anchor="e", fill="#71849C", font=("Segoe UI", 8 if enlarged else 7))
        x_min, x_max = min(self.history.epochs), max(self.history.epochs)

        def xy(epoch, value):
            xx = (px0 + px1) / 2 if x_min == x_max else (
                px0 + (px1 - px0) * (epoch - x_min) / (x_max - x_min))
            yy = py1 - (py1 - py0) * (value - low) / (high - low)
            return xx, max(py0, min(py1, yy))

        ticks = epoch_ticks(x_min, x_max, 11 if enlarged else 6)
        previous_x = -100.0
        for epoch in ticks:
            x = xy(epoch, low)[0]
            # Always show the first and latest epoch; avoid cramped middle ticks.
            if epoch not in (x_min, x_max) and (
                    x - previous_x < 25 or px1 - x < 24):
                continue
            self.create_line(x, py0, x, py1, fill="#F1F4F9", dash=(2, 4))
            self.create_line(x, py1, x, py1 + 4, fill="#8C9DB3")
            self.create_text(x, py1 + 14, text=str(epoch), anchor="center",
                             fill="#60748E", font=("Segoe UI", 8 if enlarged else 7))
            previous_x = x

        # Best-epoch lines lie behind the curves; rings and labels go on top.
        markers = [(epoch, names, color) for epoch, names, color
                   in best_marker_groups(self.best_marks) if x_min <= epoch <= x_max]
        for epoch, _, color in markers:
            x = xy(epoch, low)[0]
            self.create_line(x, py0, x, py1, fill=color, width=1.5, dash=(5, 3))

        # Mark the actual epoch measurements; straight lines only interpolate
        # between those recorded epochs, never inventing data points.
        for key, _, color, dash in traces:
            line = points[key]
            coords = [position for epoch, value in line for position in xy(epoch, value)]
            if len(coords) >= 4:
                self.create_line(*coords, fill=color, width=2 if enlarged else 1.8,
                                 smooth=False, dash=dash or None)
            stride = max(1, math.ceil(len(line) / 120)) if animated else 1
            radius = 2.7 if enlarged else (2.2 if len(line) < 100 else 1.4)
            for point_index in range(0, len(coords), 2 * stride):
                xx, yy = coords[point_index:point_index + 2]
                self.create_oval(xx - radius, yy - radius, xx + radius, yy + radius,
                                 fill=color, outline="white" if radius > 2 else color,
                                 width=0.8)
        self._draw_best_markers(markers, traces, xy, px1, py0, enlarged)

    def _draw_best_markers(self, markers, traces, xy, px1, py0, enlarged):
        """Ring each curve point of a best epoch and label the line with the epoch number."""
        font = ("Segoe UI", 8 if enlarged else 7, "bold")
        for row, (epoch, names, color) in enumerate(markers):
            data = self.history.epochs.get(epoch, {})
            for key, *_ in traces:
                value = data.get(key)
                if value is None or not math.isfinite(value):
                    continue
                xx, yy = xy(epoch, value)
                radius = 5.5 if enlarged else 4.5
                self.create_oval(xx - radius, yy - radius, xx + radius, yy + radius,
                                 outline=color, width=2)
            x = xy(epoch, 0.0)[0]
            y = py0 + 2 + (row % 3) * (15 if enlarged else 12)
            label = self.create_text(x + 4, y, text=best_marker_label(epoch, names, enlarged),
                                     anchor="nw", fill=color, font=font)
            x0, y0, x1, y1 = self.bbox(label)
            if x1 > px1:  # near the right edge: put the label left of the line
                self.move(label, -(x1 - x0) - 8, 0)
                x0, y0, x1, y1 = self.bbox(label)
            box = self.create_rectangle(x0 - 2, y0, x1 + 2, y1, fill="#FFFFFF", outline=color)
            self.tag_raise(label, box)


class SeriesMenu(ttk.Menubutton):
    """Menu button to choose the series of the precision/recall and mAP charts.

    Works for any number of classes: "Mean over all classes", "Show all
    classes", "Hide all classes", then one check item per class.
    """

    def __init__(self, parent, graph, **kwargs):
        super().__init__(parent, **kwargs)
        self.graph = graph
        self.menu = tk.Menu(self, tearoff=False)
        self.configure(menu=self.menu)
        self._mean = tk.BooleanVar(self, value=True)
        self._class_vars = {}
        graph.add_classes_listener(self.refresh)
        self.refresh()

    def refresh(self):
        graph = self.graph
        self.configure(text=graph.series_text() + " ▾")
        self._mean.set(graph.show_mean)
        shown = set(graph.visible_classes())
        self.menu.delete(0, "end")
        self.menu.add_checkbutton(label="Mean over all classes", variable=self._mean,
                                  command=lambda: graph.set_series(show_mean=self._mean.get()))
        if not graph.class_names:
            self.menu.add_command(label="(per-class values appear after the first validation)",
                                  state="disabled")
            return
        self.menu.add_separator()
        self.menu.add_command(label="Show all classes",
                              command=lambda: graph.set_series(classes=graph.class_names))
        self.menu.add_command(label="Hide all classes", command=lambda: graph.set_series(classes=()))
        self.menu.add_separator()
        self._class_vars = {}
        for position, (cls, name) in enumerate(graph.class_names.items()):
            variable = tk.BooleanVar(self, value=cls in shown)
            self._class_vars[cls] = variable
            self.menu.add_checkbutton(label=f"{cls}: {name}", variable=variable,
                                      foreground=class_color(position),
                                      command=self._apply_classes)

    def _apply_classes(self):
        self.graph.set_series(classes=[cls for cls, variable in self._class_vars.items()
                                       if variable.get()])


TABLE_COLUMNS = (("name", "Class", 150, "w"), ("instances", "Val labels", 80, "e"),
                 ("precision", "Precision", 85, "e"), ("recall", "Recall", 85, "e"),
                 ("mAP50", "mAP50", 85, "e"), ("mAP50-95", "mAP50–95", 85, "e"))


class ClassMetricsTable(tk.Frame):
    """Scrollable per-class table: latest epoch or the best.pt epoch.

    One row per class, for any number of classes. Click a column heading to
    sort; click it again to reverse the order.
    """

    MAX_ROWS = 4

    def __init__(self, parent, background="#FFFFFF", **kwargs):
        super().__init__(parent, bg=background, **kwargs)
        head = tk.Frame(self, bg=background)
        head.pack(fill="x", pady=(2, 3))
        tk.Label(head, text="PER CLASS · validation", bg=background, fg="#62728A",
                 font=("Segoe UI", 8, "bold")).pack(side="left")
        self.caption = tk.StringVar(value="")
        tk.Label(head, textvariable=self.caption, bg=background, fg="#62728A",
                 font=("Segoe UI", 8)).pack(side="left", padx=(8, 0))
        self.view = tk.StringVar(value="Latest epoch")
        self.chooser = ttk.Combobox(head, textvariable=self.view, state="readonly", width=15,
                                    values=("Latest epoch", "best.pt epoch"))
        self.chooser.pack(side="right")
        self.chooser.bind("<<ComboboxSelected>>", lambda _e: self.show())
        tk.Label(head, text="Values of:", bg=background, fg="#62728A",
                 font=("Segoe UI", 8)).pack(side="right", padx=(0, 5))
        body = tk.Frame(self, bg=background)
        body.pack(fill="x")
        self.tree = ttk.Treeview(body, columns=[c[0] for c in TABLE_COLUMNS], show="headings",
                                 height=1, selectmode="browse")
        for key, title, width, anchor in TABLE_COLUMNS:
            self.tree.heading(key, text=title, command=lambda k=key: self.sort_by(k))
            self.tree.column(key, width=width, anchor=anchor, stretch=key == "name")
        self.tree.pack(side="left", fill="x", expand=True)
        self.scroll = ttk.Scrollbar(body, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=self.scroll.set)
        self.latest = None
        self.best = None
        self.sort_key = None
        self.sort_reverse = False

    def reset(self):
        self.latest = self.best = None
        self.show()

    def update_events(self, latest=None, best=None):
        if latest is not None:
            self.latest = latest
        if best is not None:
            self.best = best
        self.show()

    def has_classes(self):
        return bool(self.latest and self.latest.get("classes"))

    def current_event(self):
        return self.best if self.view.get().startswith("best") else self.latest

    def sort_by(self, key):
        self.sort_reverse = not self.sort_reverse if self.sort_key == key else key != "name"
        self.sort_key = key
        self.show()

    def rows(self):
        event = self.current_event()
        rows = list((event or {}).get("classes", ()))
        if self.sort_key is not None:
            def value(row):
                item = row.get(self.sort_key)
                if self.sort_key == "name":
                    return (0, str(item).casefold())
                return (0, item) if item is not None else (1, 0)
            present = [r for r in rows if r.get(self.sort_key) is not None]
            missing = [r for r in rows if r.get(self.sort_key) is None]
            rows = sorted(present, key=value, reverse=self.sort_reverse) + missing
        return rows

    def show(self):
        event = self.current_event()
        self.tree.delete(*self.tree.get_children())
        rows = self.rows()
        for row in rows:
            cells = []
            for key, _, _, _ in TABLE_COLUMNS:
                item = row.get(key)
                if key == "name":
                    cells.append(f"{row['id']}: {item}")
                elif key == "instances":
                    cells.append("" if item is None else str(item))
                else:
                    cells.append("–" if item is None else f"{item * 100:.1f}%")
            self.tree.insert("", "end", iid=str(row["id"]), values=cells)
        self.tree.configure(height=max(1, min(len(rows), self.MAX_ROWS)))
        if len(rows) > self.MAX_ROWS:
            self.scroll.pack(side="right", fill="y")
        else:
            self.scroll.pack_forget()
        if event is None:
            self.caption.set("best.pt epoch not known yet" if self.view.get().startswith("best")
                             else "waiting for validation")
        else:
            self.caption.set(f"epoch {event['epoch']}/{event['epochs']} · {len(rows)} classes"
                             " · click a heading to sort")
