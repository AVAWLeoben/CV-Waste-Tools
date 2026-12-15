"""Per-class validation values during training: protocol, CSV, charts, table."""
from pathlib import Path
import csv
import io
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
import tkinter as tk

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training_log import (PER_CLASS_CSV, BestEpochTracker, PerClassResults,
                          class_metrics_from_trainer, epoch_metrics_from_trainer,
                          format_class_validation, format_epoch_metrics, parse_epoch_metrics,
                          per_class_columns)
from training_charts import (AUTO_CLASS_LIMIT, ClassMetricsTable, LiveMetricsGraph, SeriesMenu,
                             class_metric_key)
from greenplast_launcher import Studio
import train_and_split_tool_GUI as backend


def fake_trainer(epoch=0, epochs=10, n_classes=2, missing=(), names=None, offset=0.0):
    """Trainer with an Ultralytics-like validator.metrics.box (numpy arrays)."""
    present = [c for c in range(n_classes) if c not in missing]
    k = len(present)
    box = types.SimpleNamespace(
        ap_class_index=np.array(present),
        p=np.linspace(.6, .9, k) + offset, r=np.linspace(.5, .8, k) + offset,
        ap50=np.linspace(.55, .85, k) + offset, ap=np.linspace(.3, .6, k) + offset)
    box.class_result = lambda i: (box.p[i], box.r[i], box.ap50[i], box.ap[i])
    names = names or {i: f"class_{i}" for i in range(n_classes)}
    counts = np.array([0 if c in missing else 10 + c for c in range(n_classes)])
    metrics = types.SimpleNamespace(box=box, names=names, nt_per_class=counts)
    return types.SimpleNamespace(
        epoch=epoch, epochs=epochs, metrics={"metrics/mAP50-95(B)": .4},
        fitness=.4, best_fitness=.4, validator=types.SimpleNamespace(metrics=metrics),
        save_dir=None, data={"names": names})


def class_event(epoch, n_classes, epochs=20, best=True):
    classes = [{"id": c, "name": f"class_{c}", "precision": .5 + epoch / 100 + c / 50,
                "recall": .4 + epoch / 100, "mAP50": .45 + epoch / 100,
                "mAP50-95": .3 + epoch / 100, "instances": 10 + c} for c in range(n_classes)]
    return {"epoch": epoch, "epochs": epochs, "fitness": .3 + epoch / 100, "checkpoint_best": best,
            "metrics": {"metrics/precision(B)": .6, "metrics/recall(B)": .5,
                        "metrics/mAP50(B)": .55, "metrics/mAP50-95(B)": .3 + epoch / 100},
            "classes": classes}


class ProtocolTests(unittest.TestCase):
    def test_values_for_any_class_count_and_names(self):
        names = {0: "Cu", 1: "Fe", 2: "Al", 3: "PET bottle", 4: "Glas/grün"}
        rows = class_metrics_from_trainer(fake_trainer(n_classes=5, missing=(3,), names=names))
        self.assertEqual([r["id"] for r in rows], [0, 1, 2, 4])
        self.assertEqual(rows[0]["name"], "Cu")
        self.assertEqual(rows[-1]["name"], "Glas/grün")
        self.assertEqual(rows[1]["instances"], 11)
        self.assertAlmostEqual(rows[0]["precision"], .6)
        self.assertEqual(set(rows[0]), {"id", "name", "precision", "recall", "mAP50",
                                        "mAP50-95", "instances"})

    def test_no_validation_gives_no_classes(self):
        self.assertEqual(class_metrics_from_trainer(types.SimpleNamespace(metrics={})), [])
        self.assertEqual(class_metrics_from_trainer(
            types.SimpleNamespace(metrics={"x": 1}, validator=None)), [])
        # Events without classes stay as before.
        trainer = types.SimpleNamespace(epoch=0, epochs=3, metrics={"metrics/mAP50(B)": .5})
        self.assertNotIn("classes", epoch_metrics_from_trainer(trainer))

    def test_event_round_trip_and_bad_class_data(self):
        event = epoch_metrics_from_trainer(fake_trainer(n_classes=40))
        self.assertEqual(len(event["classes"]), 40)
        self.assertEqual(parse_epoch_metrics(format_epoch_metrics(event)), event)
        for bad in ([{"id": -1, "name": "x"}], [{"id": 0, "name": 3}],
                    [{"id": 0, "name": "x", "precision": "high"}],
                    [{"id": 0, "name": "x", "unknown": .1}], {"id": 0}):
            line = format_epoch_metrics({"epoch": 1, "epochs": 2, "metrics": {}, "classes": bad})
            self.assertIsNone(parse_epoch_metrics(line), bad)

    def test_log_line_and_best_epoch_values(self):
        event = class_event(3, 2)
        line = format_class_validation(event)
        self.assertTrue(line.startswith("Validation per class | epoch=3/20 | class_0: P=0.5300"))
        self.assertIn("class_1: P=0.5500", line)
        self.assertIsNone(format_class_validation({"epoch": 1, "epochs": 2, "metrics": {}}))
        tracker = BestEpochTracker()
        self.assertEqual(tracker.class_display(), [])
        tracker.record(event)
        self.assertEqual(tracker.class_display()[0],
                         ("class_0", "P 53.0% · R 43.0% · mAP50 48.0% · mAP50–95 33.0%"))

    def test_worker_prints_per_class_line(self):
        class Model:
            def __init__(self):
                self.callbacks = {"on_train_epoch_start": [], "on_train_batch_end": [],
                                  "on_fit_epoch_end": []}
            def add_callback(self, name, fn):
                self.callbacks[name].append(fn)
            def train(self, **kwargs):
                for callback in self.callbacks["on_fit_epoch_end"]:
                    callback(fake_trainer(n_classes=3))
                return kwargs
        import logging
        from unittest.mock import patch
        engine = types.ModuleType("ultralytics.engine")
        fake = {"ultralytics": types.ModuleType("ultralytics"), "ultralytics.engine": engine,
                "ultralytics.engine.trainer": types.ModuleType("ultralytics.engine.trainer"),
                "ultralytics.engine.validator": types.ModuleType("ultralytics.engine.validator"),
                "ultralytics.utils": types.ModuleType("ultralytics.utils")}
        fake["ultralytics.utils"].LOGGER = logging.getLogger("fake_ultralytics")
        engine.trainer, engine.validator = fake["ultralytics.engine.trainer"], fake["ultralytics.engine.validator"]
        fake["ultralytics"].engine = engine
        out = io.StringIO()
        with patch.dict(sys.modules, fake), redirect_stdout(out):
            backend._train_with_compact_progress(Model(), {}, True)
        lines = out.getvalue().splitlines()
        self.assertTrue(any(line.startswith("Validation per class | epoch=1/10 | class_0:")
                            for line in lines))
        event = next(parse_epoch_metrics(l) for l in lines if parse_epoch_metrics(l))
        self.assertEqual(len(event["classes"]), 3)


class CsvTests(unittest.TestCase):
    def read(self, path):
        with Path(path).open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    def test_one_row_per_epoch_for_every_class(self):
        names = {0: "Cu", 1: "Fe", 2: "Al"}
        with tempfile.TemporaryDirectory() as folder:
            log = PerClassResults(names)
            for epoch in range(3):
                trainer = fake_trainer(epoch, 3, 3, missing=(2,) if epoch == 0 else (), names=names)
                trainer.save_dir = folder
                log.on_fit_epoch_end(trainer)
            final = fake_trainer(3, 3, 3, names=names)  # final best.pt evaluation
            final.save_dir = folder
            log.on_fit_epoch_end(final)
            rows = self.read(Path(folder) / PER_CLASS_CSV)
        self.assertEqual([r["epoch"] for r in rows], ["1", "2", "3"])
        self.assertEqual(list(rows[0])[:6], ["epoch", "Cu precision", "Cu recall", "Cu mAP50",
                                             "Cu mAP50-95", "Cu instances"])
        self.assertEqual(rows[0]["Al precision"], "")  # no Al labels in epoch 1
        self.assertEqual(rows[1]["Cu precision"], "0.60000")
        self.assertEqual(rows[1]["Al instances"], "12")

    def test_resume_keeps_earlier_epochs(self):
        names = ["Cu", "Fe"]
        with tempfile.TemporaryDirectory() as folder:
            first = PerClassResults(names)
            for epoch in range(2):
                trainer = fake_trainer(epoch, 5, names={0: "Cu", 1: "Fe"})
                trainer.save_dir = folder
                first.on_fit_epoch_end(trainer)
            resumed = PerClassResults(names)
            trainer = fake_trainer(2, 5, names={0: "Cu", 1: "Fe"}, offset=.05)
            trainer.save_dir = folder
            resumed.on_fit_epoch_end(trainer)
            rows = self.read(Path(folder) / PER_CLASS_CSV)
        self.assertEqual([r["epoch"] for r in rows], ["1", "2", "3"])
        self.assertEqual(rows[0]["Fe recall"], "0.80000")
        self.assertEqual(rows[2]["Cu precision"], "0.65000")

    def test_columns_follow_class_ids(self):
        self.assertEqual(per_class_columns({1: "b", 0: "a"})[1], "a precision")
        self.assertEqual(len(per_class_columns({i: str(i) for i in range(50)})), 1 + 50 * 5)


class TkCase(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError:
            self.skipTest("Tk display unavailable")
        self.root.geometry("1000x480")

    def tearDown(self):
        self.root.destroy()


class GraphTests(TkCase):
    def make_graph(self, n_classes, epochs=6):
        graph = LiveMetricsGraph(self.root)
        graph.pack(fill="both", expand=True)
        self.root.update()
        for epoch in range(1, epochs + 1):
            graph.record(class_event(epoch, n_classes))
        return graph

    def labels(self, graph, index):
        return [label for _, label, _, _ in graph.traces(index)]

    def test_few_classes_are_shown_at_start(self):
        graph = self.make_graph(2)
        self.assertEqual(graph.visible_classes(), [0, 1])
        self.assertEqual(self.labels(graph, 2), ["precision (mean)", "recall (mean)",
                                                 "class_0 precision", "class_0 recall",
                                                 "class_1 precision", "class_1 recall"])
        self.assertEqual(graph.history.series(class_metric_key(1, "mAP50"))[0], (1, .46))
        dashed = [dash for key, _, _, dash in graph.traces(3) if key.endswith("mAP50-95")
                  and key.startswith("class/")]
        self.assertTrue(all(dashed))
        self.assertEqual(len(graph.traces(0)), 5)  # loss charts are unchanged

    def test_many_classes_start_with_mean_and_can_be_chosen(self):
        graph = self.make_graph(AUTO_CLASS_LIMIT + 9)
        self.assertEqual(graph.visible_classes(), [])
        self.assertEqual(self.labels(graph, 2), ["precision", "recall"])
        graph.set_series(show_mean=False, classes=[4, 7])
        self.assertEqual(self.labels(graph, 3), ["class_4 mAP50", "class_4 mAP50–95",
                                                 "class_7 mAP50", "class_7 mAP50–95"])
        self.assertEqual(graph.series_text(), "Series: class_4 + class_7")
        graph.set_series(show_mean=True, classes=range(12))
        self.assertEqual(graph.series_text(), "Series: mean + 12 classes")
        # Many legend entries wrap; the enlarged chart and inspector draw.
        graph.expanded, graph.inspected_epoch = 2, 4
        graph.redraw()
        texts = [graph.itemcget(i, "text") for i in graph.find_all() if graph.type(i) == "text"]
        self.assertIn("class_11 recall", texts)
        self.assertTrue(any(t.startswith("class_11 recall: ") for t in texts))
        graph.set_series(show_mean=False, classes=())
        texts = [graph.itemcget(i, "text") for i in graph.find_all() if graph.type(i) == "text"]
        self.assertIn("No series selected", texts)

    def test_reset_and_menu(self):
        graph = self.make_graph(12)
        menu = SeriesMenu(self.root, graph)
        # Mean + separator + all/none + separator + 12 classes
        self.assertEqual(menu.menu.index("end") + 1, 17)
        self.assertIn("Series: mean", menu.cget("text"))
        menu._class_vars[3].set(True)
        menu._apply_classes()
        self.assertEqual(graph.visible_classes(), [3])
        menu.menu.invoke(2)  # Show all classes
        self.assertEqual(len(graph.visible_classes()), 12)
        graph.reset()
        self.assertEqual(graph.class_names, {})
        self.assertEqual(menu.menu.index("end"), 1)


class TableTests(TkCase):
    def test_rows_sort_scroll_and_best_view(self):
        table = ClassMetricsTable(self.root)
        table.pack(fill="both")
        table.update_events(class_event(5, 20), class_event(2, 20))
        self.assertEqual(len(table.tree.get_children()), 20)
        self.assertEqual(table.tree.set("0", "precision"), "55.0%")
        self.assertTrue(table.scroll.winfo_manager())  # more rows than MAX_ROWS
        table.sort_by("precision")  # numbers: highest first
        self.assertEqual(table.tree.get_children()[0], "19")
        table.sort_by("precision")
        self.assertEqual(table.tree.get_children()[0], "0")
        table.view.set("best.pt epoch")
        table.show()
        self.assertEqual(table.tree.set("0", "precision"), "52.0%")
        self.assertIn("epoch 2/20", table.caption.get())
        table.reset()
        self.assertEqual(table.tree.get_children(), ())

    def test_studio_fills_table_with_latest_and_best(self):
        class SimpleVar:
            def set(self, value): self.value = value

        root = self.root

        class Dummy:
            best_epoch_tracker = BestEpochTracker()
            best_heading = best_scores = best_losses = SimpleVar()
            _refresh_best_epoch = Studio._refresh_best_epoch
            def __init__(self):
                self.training_graph = LiveMetricsGraph(root)
                self.best_epoch_banner = tk.Frame(root)
                self.best_epoch_banner.pack()
                self.class_table = ClassMetricsTable(root)
                self.lines = []
            def log_line(self, key, text): self.lines.append(text)

        view = Dummy()
        Studio._training_output_line(view, format_epoch_metrics(class_event(1, 2)))
        Studio._training_output_line(view, format_epoch_metrics(class_event(2, 2, best=False)))
        self.assertEqual(view.class_table.latest["epoch"], 2)
        self.assertEqual(view.class_table.best["epoch"], 1)
        self.assertTrue(view.class_table.winfo_manager())
        self.assertEqual(view.training_graph.class_names, {0: "class_0", 1: "class_1"})


if __name__ == "__main__":
    unittest.main()
