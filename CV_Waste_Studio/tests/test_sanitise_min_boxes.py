"""Minimum boxes per image in Sanitise Datasets."""
import json
from pathlib import Path
import sys
import tempfile
import tkinter as tk
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dataset_sanitiser as sanitise


class MinBoxesTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.root = self.home / 'dataset'
        (self.root / 'images').mkdir(parents=True)
        (self.root / 'labels').mkdir(parents=True)
        self.boxes = {'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'five': 5}
        for name, n in self.boxes.items():
            (self.root / 'images' / f'{name}.jpg').write_bytes(b'jpg_' + name.encode())
            lines = ''.join(f'{i % 2} 0.5 0.5 0.1 0.1\n' for i in range(n))
            (self.root / 'labels' / f'{name}.txt').write_text(lines + ('\n  \n' if n else ' \n'))
        (self.root / 'images' / 'missing.jpg').write_bytes(b'jpg_missing')
        (self.root / 'train.txt').write_text(''.join(
            str(self.root / 'images' / f'{n}.jpg') + '\n' for n in list(self.boxes) + ['missing']))
        self.plan = self.home / 'plan.json'
        self.copy = self.home / 'cleaned'
        self.settings = dict(source=str(self.root), method='labels', action='copy', output=str(self.copy))

    def removed(self, plan):
        return sorted(Path(r['image']).stem for r in plan['remove'])

    def test_default_is_one_and_keeps_old_behaviour(self):
        self.assertEqual(sanitise.validate_settings(self.settings)['min_boxes'], 1)
        plan = sanitise.scan_dataset(self.settings, self.plan)
        self.assertEqual(self.removed(plan), ['zero'])
        self.assertEqual(plan['remove'][0]['boxes'], 0)

    def test_removes_images_with_fewer_than_n_labelled_boxes(self):
        plan = sanitise.scan_dataset({**self.settings, 'min_boxes': '3'}, self.plan)
        self.assertEqual(self.removed(plan), ['one', 'two', 'zero'])
        self.assertEqual({Path(r['image']).stem: r['boxes'] for r in plan['remove']},
                         {'zero': 0, 'one': 1, 'two': 2})
        result = sanitise.apply_plan(self.plan)
        self.assertEqual(result['removed'], 3)
        for name in ('zero', 'one', 'two'):
            self.assertFalse((self.copy / 'images' / f'{name}.jpg').exists())
            self.assertFalse((self.copy / 'labels' / f'{name}.txt').exists())
            self.assertTrue((self.root / 'images' / f'{name}.jpg').exists())
        for name in ('three', 'five', 'missing'):
            self.assertTrue((self.copy / 'images' / f'{name}.jpg').exists())
        listed = (self.copy / 'train.txt').read_text()
        self.assertNotIn('two.jpg', listed)
        self.assertIn('three.jpg', listed)

    def test_missing_labels_still_follow_the_opt_in(self):
        plan = sanitise.scan_dataset({**self.settings, 'min_boxes': 2, 'include_missing': True}, self.plan)
        self.assertEqual(self.removed(plan), ['missing', 'one', 'zero'])
        missing = next(r for r in plan['remove'] if 'missing' in r['image'])
        self.assertIsNone(missing['boxes'])

    def test_inplace_deletes_pairs_below_threshold(self):
        settings = {**self.settings, 'action': 'inplace', 'min_boxes': 5}
        settings.pop('output')
        sanitise.scan_dataset(settings, self.plan)
        sanitise.apply_plan(self.plan)
        left = sorted(p.stem for p in (self.root / 'images').iterdir())
        self.assertEqual(left, ['five', 'missing'])
        self.assertEqual(sorted(p.stem for p in (self.root / 'labels').iterdir()), ['five'])

    def test_comments_and_blank_lines_are_not_boxes(self):
        label = self.root / 'labels' / 'two.txt'
        label.write_text('# note\n0 0.5 0.5 0.1 0.1\n\n1 0.2 0.2 0.3 0.3 0.4 0.4\n')
        self.assertEqual(sanitise.count_label_boxes(label), 2)

    def test_invalid_minimum_rejected(self):
        for bad in (0, -1, '1.5', 'abc', '', None):
            with self.assertRaisesRegex(ValueError, 'Minimum boxes'):
                sanitise.validate_settings({**self.settings, 'min_boxes': bad})
        self.assertEqual(sanitise.validate_settings({**self.settings, 'min_boxes': '4'})['min_boxes'], 4)

    def test_plan_without_min_boxes_still_applies(self):
        sanitise.scan_dataset(self.settings, self.plan)
        manifest = json.loads(self.plan.read_text())
        del manifest['settings']['min_boxes']
        self.plan.write_text(json.dumps(manifest))
        self.assertEqual(sanitise.apply_plan(self.plan)['removed'], 1)

    def test_model_counts_predicted_boxes(self):
        model = self.home / 'best.pt'
        model.write_bytes(b'fake')
        counts = self.boxes

        class YOLO:
            task = 'detect'
            def __init__(self, path): pass
            def predict(self, source, **kwargs):
                return [types.SimpleNamespace(boxes=[object()] * counts.get(Path(p).stem, 0))
                        for p in source]
        mod = types.ModuleType('ultralytics')
        mod.YOLO = YOLO
        settings = {**self.settings, 'method': 'model', 'model': str(model), 'batch': 2, 'min_boxes': 3}
        with patch.dict(sys.modules, {'ultralytics': mod}):
            plan = sanitise.scan_dataset(settings, self.plan)
        self.assertEqual(self.removed(plan), ['missing', 'one', 'two', 'zero'])


class MinBoxesUITests(unittest.TestCase):
    def test_panel_passes_minimum_and_invalidates_preview(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest('No graphical display: ' + str(exc))
        self.addCleanup(root.destroy)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        (base / 'ds' / 'images').mkdir(parents=True)
        (base / 'ds' / 'images' / 'a.jpg').write_bytes(b'x')
        from dataset_sanitise_ui import DatasetSanitisePanel
        panel = DatasetSanitisePanel(root, logs_dir=base / 'logs')
        panel.pack()
        panel.source.set(str(base / 'ds'))
        panel.output.set(str(base / 'out'))
        self.assertEqual(panel.min_boxes.get(), '1')
        self.assertEqual(panel._settings()['min_boxes'], 1)
        panel.min_boxes.set('4')
        self.assertEqual(panel._settings()['min_boxes'], 4)
        panel.preview_settings = panel._settings()
        panel.summary = {'remove': [], 'total': 1}
        panel.plan_path = base / 'plan.json'
        panel.apply_btn.configure(state='normal')
        panel.min_boxes.set('5')
        self.assertIsNone(panel.plan_path)
        self.assertEqual(str(panel.apply_btn['state']), 'disabled')
        panel.min_boxes.set('0')
        with self.assertRaisesRegex(ValueError, 'Minimum boxes'):
            panel._settings()


if __name__ == '__main__':
    unittest.main()
