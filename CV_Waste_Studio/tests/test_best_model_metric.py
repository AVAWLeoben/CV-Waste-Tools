"""Best-model metric: which score picks best.pt and drives early stopping."""
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import best_model_metric as bm


def fake_box():
    px = np.linspace(0, 1, 1000)
    # Class 0: precision rises and recall falls with confidence.
    p0 = np.clip(0.5 + 0.5 * px, 0, 1)
    r0 = np.clip(1.0 - px, 0, 1)
    p3 = np.full(1000, 0.8)
    r3 = np.full(1000, 0.4)
    return types.SimpleNamespace(
        map50=0.61, mp=0.7, mr=0.3, ap50=np.array([0.9, 0.2]), ap=np.array([0.6, 0.1]),
        ap_class_index=np.array([0, 3]), px=px, p_curve=np.stack([p0, p3]), r_curve=np.stack([r0, r3]))


class Validation(unittest.TestCase):
    def test_map50_95_is_already_best_pt(self):
        with self.assertRaisesRegex(ValueError, 'best.pt already'):
            bm.validate_best_metric('map50-95')
        self.assertEqual(bm.validate_best_metrics(None), [])
        self.assertEqual(bm.validate_best_metrics(['f1', {'metric': 'f1'}, 'map50']),
                         [{'metric': 'f1'}, {'metric': 'map50'}])

    def test_file_names(self):
        names = {0: 'steel', 1: 'copper bearing'}
        self.assertEqual(bm.file_name({'metric': 'map50'}), 'best_mAP50.pt')
        self.assertEqual(bm.file_name({'metric': 'f1'}), 'best_F1.pt')
        self.assertEqual(bm.file_name({'metric': 'class_cost', 'class': 1, 'cost': 5.0}, names),
                         'best_cost5_copper-bearing.pt')
        self.assertEqual(bm.file_name({'metric': 'class_recall_at_precision', 'class': 0,
                                       'min_precision': 0.95}, names), 'best_recall_at_P0.95_steel.pt')
        self.assertEqual(bm.file_name({'metric': 'class_ap50', 'class': 4}), 'best_AP50_class4.pt')

    def test_class_metrics_need_class_and_check_parameter(self):
        with self.assertRaisesRegex(ValueError, 'Choose the class'):
            bm.validate_best_metric({'metric': 'class_ap50'})
        self.assertEqual(bm.validate_best_metric({'metric': 'class_ap50', 'class': '2: car'}),
                         {'metric': 'class_ap50', 'class': 2})
        names = {0: 'steel', 1: 'copper'}
        self.assertEqual(bm.validate_best_metric({'metric': 'class_cost', 'class': 'Copper', 'cost': '7,5'}, names),
                         {'metric': 'class_cost', 'class': 1, 'cost': 7.5})
        self.assertEqual(bm.validate_best_metric({'metric': 'class_recall_at_precision', 'class': 1}, names)
                         ['min_precision'], 0.9)
        with self.assertRaisesRegex(ValueError, 'not in the dataset'):
            bm.validate_best_metric({'metric': 'class_ap50', 'class': 5}, names)
        with self.assertRaisesRegex(ValueError, 'not in the dataset'):
            bm.validate_best_metric({'metric': 'class_ap50', 'class': 'brass'}, names)
        for bad in ('0', '-1', 'x', '1e9'):
            with self.assertRaises(ValueError):
                bm.validate_best_metric({'metric': 'class_cost', 'class': 1, 'cost': bad}, names)
        with self.assertRaises(ValueError):
            bm.validate_best_metric({'metric': 'class_recall_at_precision', 'class': 1, 'min_precision': 1.5}, names)
        with self.assertRaisesRegex(ValueError, 'Unknown'):
            bm.validate_best_metric({'metric': 'speed'})


class Scores(unittest.TestCase):
    def test_overall_scores(self):
        box = fake_box()
        self.assertAlmostEqual(bm.score(box, {'metric': 'map50'})[0], 0.61)
        self.assertAlmostEqual(bm.score(box, {'metric': 'precision'})[0], 0.7)
        self.assertAlmostEqual(bm.score(box, {'metric': 'recall'})[0], 0.3)
        self.assertAlmostEqual(bm.score(box, {'metric': 'f1'})[0], 2 * .7 * .3 / 1.0)

    def test_class_scores_use_the_class_row(self):
        box = fake_box()
        self.assertAlmostEqual(bm.score(box, {'metric': 'class_ap50', 'class': 3})[0], 0.2)
        self.assertAlmostEqual(bm.score(box, {'metric': 'class_ap50-95', 'class': 0})[0], 0.6)
        value, details = bm.score(box, {'metric': 'class_ap50', 'class': 1})
        self.assertEqual((value, details), (0.0, {'missing': True}))

    def test_recall_at_precision(self):
        value, d = bm.score(fake_box(), {'metric': 'class_recall_at_precision', 'class': 0, 'min_precision': 0.9})
        # precision 0.5+0.5c >= 0.9 needs conf >= 0.8, where recall = 1 - conf.
        self.assertAlmostEqual(d['conf'], 0.8, places=2)
        self.assertAlmostEqual(value, 0.2, places=2)
        self.assertGreaterEqual(d['precision'], 0.9)
        value, _ = bm.score(fake_box(), {'metric': 'class_recall_at_precision', 'class': 3, 'min_precision': 0.95})
        self.assertEqual(value, 0.0)

    def test_cost_score_matches_brute_force(self):
        box = fake_box()
        for cost in (1.0, 5.0, 50.0):
            value, d = bm.score(box, {'metric': 'class_cost', 'class': 0, 'cost': cost})
            p, r = box.p_curve[0], box.r_curve[0]
            expected = max((r - r * (1 - p) / p / cost).max(), 0)
            self.assertAlmostEqual(value, expected, places=6)
        # Higher cost of false positives moves the best threshold up.
        low = bm.score(box, {'metric': 'class_cost', 'class': 0, 'cost': 50.0})[1]['conf']
        high = bm.score(box, {'metric': 'class_cost', 'class': 0, 'cost': 0.5})[1]['conf']
        self.assertLess(low, high)

    def test_cost_score_never_negative(self):
        box = fake_box()
        box.p_curve[0][:] = 0.0
        box.r_curve[0][:] = 0.5
        self.assertEqual(bm.score(box, {'metric': 'class_cost', 'class': 0, 'cost': 5})[0], 0.0)


class FakeTrainer:
    def __init__(self, folder):
        self.last = Path(folder) / 'weights' / 'last.pt'
        self.last.parent.mkdir(parents=True)
        self.best_fitness = None
        self.fitness = None
        self.epoch = -1
        self.metrics = {}
        self.validator = types.SimpleNamespace(metrics=None)

    def run_epoch(self, map50_95, box):
        """Ultralytics order: validate -> save last.pt (and best.pt) -> on_model_save."""
        self.epoch += 1
        self.fitness = map50_95
        self.metrics = {'metrics/mAP50-95(B)': map50_95}
        self.validator.metrics = types.SimpleNamespace(box=box)
        if self.best_fitness is None or self.best_fitness < map50_95:
            self.best_fitness = map50_95
        self.last.write_text(f'epoch {self.epoch + 1}')
        if self.best_fitness == self.fitness:
            (self.last.parent / 'best.pt').write_text(f'epoch {self.epoch + 1}')


class ExtraCheckpoints(unittest.TestCase):
    def test_extra_files_follow_their_metric_and_best_pt_is_untouched(self):
        import csv
        with tempfile.TemporaryDirectory() as d:
            trainer = FakeTrainer(d)
            tracker = bm.ExtraBestCheckpoints([{'metric': 'recall'}, {'metric': 'map50'},
                                               {'metric': 'class_ap50', 'class': 1}], {0: 'steel', 1: 'copper'})
            callbacks = dict(tracker.callbacks())
            epochs = [  # (mAP50-95, recall, mAP50, copper AP50)
                (0.40, 0.70, 0.60, 0.30), (0.50, 0.50, 0.70, 0.35), (0.45, 0.60, 0.65, 0.50)]
            for m, r, m50, ap in epochs:
                box = types.SimpleNamespace(mr=r, map50=m50, ap50=np.array([0.1, ap]), ap_class_index=[0, 1])
                trainer.run_epoch(m, box)
                callbacks['on_model_save'](trainer)
            callbacks['on_train_end'](trainer)
            weights = trainer.last.parent
            self.assertEqual((weights / 'best.pt').read_text(), 'epoch 2')
            self.assertEqual((weights / 'best_recall.pt').read_text(), 'epoch 1')
            self.assertEqual((weights / 'best_mAP50.pt').read_text(), 'epoch 2')
            self.assertEqual((weights / 'best_AP50_copper.pt').read_text(), 'epoch 3')
            with (weights / 'best_summary.csv').open(newline='', encoding='utf-8') as inp:
                rows = {row['file']: row for row in csv.DictReader(inp)}
            self.assertEqual(list(rows), ['best.pt', 'best_recall.pt', 'best_mAP50.pt', 'best_AP50_copper.pt'])
            self.assertEqual(rows['best.pt']['epoch'], '2')
            self.assertEqual(rows['best.pt']['same_epoch_as'], 'best_mAP50.pt')
            self.assertEqual(rows['best_mAP50.pt']['same_epoch_as'], 'best.pt')
            self.assertEqual(rows['best_recall.pt']['same_epoch_as'], '')
            self.assertEqual(rows['best_AP50_copper.pt']['class'], '1: copper')
            self.assertEqual(rows['best_AP50_copper.pt']['score'], '0.50000')

    def test_epochs_without_validation_are_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            trainer = FakeTrainer(d)
            tracker = bm.ExtraBestCheckpoints([{'metric': 'recall'}])
            trainer.run_epoch(0.1, None)
            trainer.validator.metrics = None
            tracker.on_model_save(trainer)
            self.assertFalse((trainer.last.parent / 'best_recall.pt').exists())


class BackendWiring(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.yaml = Path(self.tmp.name) / 'data.yaml'
        self.yaml.write_text('train: a\nval: b\nnames: {0: steel, 1: copper}\n', encoding='utf-8')

    def run_backend(self, extra):
        import train_and_split_tool_GUI as backend
        calls, registered = [], []

        class Model:
            callbacks = {}
            def add_callback(self, event, callback):
                registered.append(event)
            def train(self, **kwargs):
                calls.append(kwargs)
                return 'ok'
        with patch.object(backend, '_ensure_gpu_pytorch'), patch.object(backend, '_load_dependency'), \
                patch.object(backend, '_select_training_device', return_value='cpu'), \
                patch('model_architecture.load_model', return_value=Model()), \
                patch.dict(sys.modules, {'torch': types.ModuleType('torch')}):
            backend.autosplit_and_train_model(existing_data_yaml=str(self.yaml), model_path=None,
                                              version='11', size='n', epochs=1, compact_progress=False,
                                              project=self.tmp.name, extra_best_metrics=extra)
        return calls[0], registered

    def test_no_extra_metrics_trains_exactly_as_before(self):
        kwargs, registered = self.run_backend(None)
        self.assertNotIn('trainer', kwargs)
        self.assertNotIn('on_model_save', registered)

    def test_extra_metrics_only_add_callbacks(self):
        kwargs, registered = self.run_backend([{'metric': 'class_cost', 'class': 'copper', 'cost': 5}])
        self.assertNotIn('trainer', kwargs)
        self.assertIn('on_model_save', registered)
        self.assertIn('on_train_end', registered)

    def test_unknown_class_stops_before_training(self):
        with self.assertRaisesRegex(ValueError, 'not in the dataset'):
            self.run_backend([{'metric': 'class_ap50', 'class': 4}])


class FormTests(unittest.TestCase):
    def test_window_choices_reach_the_training_job(self):
        try:
            import tkinter as tk
            from tkinter import ttk
            root = tk.Tk()
        except Exception as exc:
            self.skipTest(str(exc))
        self.addCleanup(root.destroy)
        import train_and_split_tool_GUI as backend

        def descendants(widget):
            for child in widget.winfo_children():
                yield child
                yield from descendants(child)

        def button(parent, text):
            return next(w for w in descendants(parent) if isinstance(w, ttk.Button) and w.cget('text') == text)

        with tempfile.TemporaryDirectory() as d:
            data = Path(d) / 'data.yaml'
            data.write_text('train: a\nval: b\nnames: [steel, copper]\n', encoding='utf-8')
            root.geometry('1200x900')
            submit = Mock()
            _, launch = backend._all_in_one_gui(root, on_submit=submit)
            root.update()
            next(w for w in descendants(root) if isinstance(w, ttk.Radiobutton)
                 and w.cget('text') == 'Train existing split').invoke()
            with patch('tkinter.filedialog.askopenfilename', return_value=str(data)):
                button(root, 'Browse YAML…').invoke()
            with patch('tkinter.messagebox.showerror') as error:
                launch.invoke()
                error.assert_not_called()
            self.assertEqual(submit.call_args.args[0]['extra_best_metrics'], [])

            button(root, 'Extra best checkpoints…').invoke()
            root.update()
            dialog = [w for w in root.winfo_children() if isinstance(w, tk.Toplevel)][-1]
            parts = dialog.dialog_parts
            parts['ticks']['f1'].set(True)
            parts['kind'].set(bm.METRICS['class_cost'][0])
            root.update()
            self.assertEqual(parts['param'].get(), '5')
            parts['class'].set('1: copper')
            parts['param'].set('8')
            parts['add']()
            self.assertEqual(parts['listing'].size(), 1)
            parts['kind'].set(bm.METRICS['class_ap50'][0])
            parts['class'].set('steel')
            parts['add']()
            parts['listing'].selection_set(1)
            parts['remove']()
            button(dialog, 'Apply').invoke()
            root.update()
            labels = [w.cget('text') for w in descendants(root) if isinstance(w, ttk.Label)]
            with patch('tkinter.messagebox.showerror') as error:
                launch.invoke()
                error.assert_not_called()
            self.assertEqual(submit.call_args.args[0]['extra_best_metrics'],
                             [{'metric': 'f1'}, {'metric': 'class_cost', 'class': 1, 'cost': 8.0}])


if __name__ == '__main__':
    unittest.main()
