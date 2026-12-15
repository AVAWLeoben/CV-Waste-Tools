"""Best-epoch markers (best.pt and best_<metric>.pt) on the live training charts."""
from pathlib import Path
import sys
import unittest
import tkinter as tk
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import best_model_metric
from best_model_metric import parse_saved_line, saved_line
from training_charts import (BEST_PT_COLOR, EXTRA_BEST_COLORS, LiveMetricsGraph,
                             best_marker_groups, best_marker_label)
from training_log import BestEpochTracker, format_epoch_metrics
from greenplast_launcher import Studio


def event(epoch, fitness, is_best=True):
    return {"epoch": epoch, "epochs": 20, "fitness": fitness, "checkpoint_best": is_best,
            "metrics": {"train/box_loss": 1.0 - epoch / 40, "val/box_loss": 1.1 - epoch / 40,
                        "metrics/precision(B)": .5 + epoch / 50, "metrics/recall(B)": .4 + epoch / 50,
                        "metrics/mAP50(B)": .5 + epoch / 60, "metrics/mAP50-95(B)": fitness}}


class SavedLineTests(unittest.TestCase):
    def test_round_trip_with_and_without_details(self):
        self.assertEqual(parse_saved_line(saved_line(7, "best_mAP50.pt", 0.81234)),
                         (7, "best_mAP50.pt", 0.8123))
        line = saved_line(12, "best_recall_at_P0.95_copper.pt", 0.5,
                          {"conf": .3, "precision": .95, "recall": .5})
        self.assertEqual(parse_saved_line(line)[:2], (12, "best_recall_at_P0.95_copper.pt"))
        # The worker log may add a time stamp or colour codes in front.
        self.assertEqual(parse_saved_line("12:00:01 " + saved_line(3, "best_F1.pt", 0.7))[0], 3)

    def test_other_lines_are_ignored(self):
        for line in ("Extra best | summary written to x/best_summary.csv",
                     "Extra best | best_F1.pt: epoch 4, F1 = 0.7",
                     "Extra best | epoch=0 | best_F1.pt saved, score=0.1000",
                     "Epoch 3/20 done", ""):
            self.assertIsNone(parse_saved_line(line), line)

    def test_checkpoint_callback_prints_parseable_line(self):
        import io
        import tempfile
        import types
        from contextlib import redirect_stdout
        with tempfile.TemporaryDirectory() as folder:
            last = Path(folder) / "last.pt"
            last.write_bytes(b"weights")
            box = types.SimpleNamespace(map50=0.66, mp=0.7, mr=0.6)
            trainer = types.SimpleNamespace(
                epoch=4, last=str(last), fitness=0.4, best_fitness=0.5, metrics={"x": 1},
                validator=types.SimpleNamespace(metrics=types.SimpleNamespace(box=box)))
            tracker = best_model_metric.ExtraBestCheckpoints([{"metric": "map50"}])
            out = io.StringIO()
            with redirect_stdout(out):
                tracker.on_model_save(trainer)
        parsed = [parse_saved_line(line) for line in out.getvalue().splitlines()]
        self.assertIn((5, "best_mAP50.pt", 0.66), parsed)


class MarkerLayoutTests(unittest.TestCase):
    def test_groups_share_epoch_and_keep_colours(self):
        marks = {"best.pt": 9, "best_mAP50.pt": 4, "best_F1.pt": 9, "best_recall.pt": 12}
        groups = best_marker_groups(marks)
        self.assertEqual([g[0] for g in groups], [4, 9, 12])
        self.assertEqual(groups[1][1], ["best.pt", "best_F1.pt"])
        self.assertEqual(groups[1][2], BEST_PT_COLOR)
        self.assertEqual(groups[0][2], EXTRA_BEST_COLORS[0])
        self.assertEqual(groups[2][2], EXTRA_BEST_COLORS[2])
        self.assertEqual(best_marker_groups({}), [])

    def test_labels(self):
        self.assertEqual(best_marker_label(9, ["best.pt"]), "best.pt · 9")
        self.assertEqual(best_marker_label(9, ["best.pt", "best_F1.pt"]), "best.pt, F1 · 9")
        self.assertEqual(best_marker_label(9, ["best_F1.pt", "best_mAP50.pt", "best_recall.pt"]),
                         "F1 +2 · 9")
        self.assertEqual(best_marker_label(9, ["best.pt", "best_F1.pt"], enlarged=True),
                         "Best: best.pt, best_F1.pt · epoch 9")


class StudioRoutingTests(unittest.TestCase):
    def test_best_pt_and_extra_lines_reach_the_graph(self):
        class Graph:
            def __init__(self): self.marks = []
            def record(self, value): pass
            def mark_best(self, name, epoch): self.marks.append((name, epoch))

        class SimpleVar:
            def set(self, value): self.value = value

        class Dummy:
            best_epoch_tracker = BestEpochTracker()
            best_heading = best_scores = best_losses = SimpleVar()
            _refresh_best_epoch = Studio._refresh_best_epoch
            def __init__(self):
                self.training_graph = Graph()
                self.lines = []
            def log_line(self, key, text): self.lines.append(text)

        view = Dummy()
        Studio._training_output_line(view, format_epoch_metrics(event(1, .40)))
        Studio._training_output_line(view, saved_line(2, "best_mAP50.pt", .7))
        Studio._training_output_line(view, format_epoch_metrics(event(2, .38, is_best=False)))
        Studio._training_output_line(view, format_epoch_metrics(event(3, .45)))
        self.assertEqual(view.training_graph.marks,
                         [("best.pt", 1), ("best_mAP50.pt", 2), ("best.pt", 3)])
        # The extra-best line stays in the activity log.
        self.assertTrue(any(line.startswith("Extra best | epoch=2") for line in view.lines))

    def test_graph_without_markers_still_works(self):
        class Dummy:
            def __init__(self): self.lines = []
            def log_line(self, key, text): self.lines.append(text)
        view = Dummy()
        Studio._training_output_line(view, saved_line(2, "best_F1.pt", .7))
        self.assertEqual(len(view.lines), 1)


class GraphDrawingTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError:
            self.skipTest("Tk display unavailable")
        self.root.geometry("900x420")
        self.graph = LiveMetricsGraph(self.root)
        self.graph.pack(fill="both", expand=True)
        self.root.update()

    def tearDown(self):
        self.root.destroy()

    def texts(self):
        return [self.graph.itemcget(item, "text") for item in self.graph.find_all()
                if self.graph.type(item) == "text"]

    def lines_in(self, color):
        return [item for item in self.graph.find_all()
                if self.graph.type(item) == "line" and self.graph.itemcget(item, "fill") == color
                and self.graph.itemcget(item, "dash")]

    def test_marker_on_every_chart_and_updates(self):
        for epoch in range(1, 9):
            self.graph.record(event(epoch, .3 + epoch / 100))
        self.assertTrue(self.graph.mark_best("best.pt", 5))
        self.assertFalse(self.graph.mark_best("best.pt", 5))
        self.root.update()
        self.assertEqual(len(self.lines_in(BEST_PT_COLOR)), 4)  # one per chart
        self.assertEqual(self.texts().count("best.pt · 5"), 4)
        rings = [item for item in self.graph.find_all() if self.graph.type(item) == "oval"
                 and self.graph.itemcget(item, "outline") == BEST_PT_COLOR]
        self.assertGreaterEqual(len(rings), 4)
        self.graph.mark_best("best.pt", 8)
        self.assertEqual(self.texts().count("best.pt · 8"), 4)
        self.assertNotIn("best.pt · 5", self.texts())

    def test_extra_marker_and_best_pt_stays_first(self):
        for epoch in range(1, 6):
            self.graph.record(event(epoch, .5))
        self.graph.mark_best("best_F1.pt", 2)
        self.graph.mark_best("best.pt", 4)
        self.assertEqual(list(self.graph.best_marks), ["best.pt", "best_F1.pt"])
        self.assertEqual(len(self.lines_in(EXTRA_BEST_COLORS[0])), 4)
        self.assertIn("F1 · 2", self.texts())

    def test_future_epoch_waits_for_its_metrics(self):
        self.graph.record(event(1, .5))
        self.graph.record(event(2, .5))
        self.graph.mark_best("best_F1.pt", 3)  # printed before the epoch 3 metrics arrive
        self.assertFalse(self.lines_in(EXTRA_BEST_COLORS[0]))
        self.graph.record(event(3, .5))
        self.assertEqual(len(self.lines_in(EXTRA_BEST_COLORS[0])), 4)

    def test_enlarged_chart_and_inspector(self):
        for epoch in range(1, 6):
            self.graph.record(event(epoch, .5))
        self.graph.mark_best("best.pt", 3)
        self.graph.mark_best("best_F1.pt", 3)
        self.graph.expanded = 3
        self.graph.inspected_epoch = 3
        self.graph.redraw()
        texts = self.texts()
        self.assertIn("Best: best.pt, best_F1.pt · epoch 3", texts)
        self.assertIn("Best for best.pt, best_F1.pt", texts)

    def test_reset_clears_markers(self):
        self.graph.record(event(1, .5))
        self.graph.mark_best("best.pt", 1)
        self.graph.reset()
        self.assertEqual(self.graph.best_marks, {})
        self.assertFalse(self.lines_in(BEST_PT_COLOR))


if __name__ == "__main__":
    unittest.main()
