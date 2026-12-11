"""cls_pw, oversampling a class in train.txt, and the Sanitise overlap mode."""
from pathlib import Path
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import training_hyperparameters as hp
import dataset_sanitiser as sanitise


class ClassBalancing(unittest.TestCase):
    def test_cls_pw_default_off_and_range(self):
        self.assertEqual(hp.FIELDS['cls_pw'][4], 0.0)
        self.assertEqual(hp.validate_hyperparameters({'cls_pw': '0'}), {})
        self.assertEqual(hp.validate_hyperparameters({'cls_pw': '0,5'}), {'cls_pw': 0.5})
        with self.assertRaises(ValueError):
            hp.validate_hyperparameters({'cls_pw': 1.5})
        self.assertIn('cls_pw', dict(hp.GROUPS)['Loss weights (YOLO only)'])

    def test_cls_pw_is_accepted_by_training_overrides(self):
        from training_yaml_import import validate_training_overrides
        self.assertEqual(validate_training_overrides({'cls_pw': 0.5}), {'cls_pw': 0.5})


class Oversampling(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / 'data'
        (self.root / 'images').mkdir(parents=True)
        (self.root / 'labels').mkdir(parents=True)
        (self.root / 'data.yaml').write_text('names: [Cu, Fe]\n')
        for i in range(30):
            (self.root / 'images' / f'{i:02d}.jpg').write_bytes(b'x')
            cls = '0' if i % 5 == 0 else '1'
            (self.root / 'labels' / f'{i:02d}.txt').write_text(f'{cls} 0.5 0.5 0.1 0.1\n1 0.2 0.2 0.1 0.1\n')
        self.out = Path(tmp.name) / 'out'

    def fake_autosplit(self, path, weights, annotated_only):
        images = sorted(Path(path).glob('*.jpg'))
        parent = Path(path).parent
        (parent / 'autosplit_train.txt').write_text(''.join(f'./images/{p.name}\n' for p in images[:20]))
        (parent / 'autosplit_val.txt').write_text(''.join(f'./images/{p.name}\n' for p in images[20:]))

    def split(self, oversample):
        import train_and_split_tool_GUI as backend
        split_mod = types.ModuleType('ultralytics.data.split')
        split_mod.autosplit = self.fake_autosplit
        utils_mod = types.ModuleType('ultralytics.data.utils')
        utils_mod.IMG_FORMATS = {'jpg'}
        utils_mod.img2label_paths = lambda paths: [p.replace('/images/', '/labels/').replace('.jpg', '.txt')
                                                    for p in paths]
        with patch.object(backend, '_load_dependency'), \
                patch.dict(sys.modules, {'ultralytics.data.split': split_mod, 'ultralytics.data.utils': utils_mod}):
            return backend.autosplit_dataset(dataset_paths=[str(self.root)], output_dir=str(self.out),
                                             weights=(0.7, 0.3, 0.0), oversample=oversample)

    def lines(self, name):
        return (self.out / name).read_text().splitlines()

    def test_off_by_default(self):
        result = self.split(None)
        self.assertEqual(len(self.lines('train.txt')), 20)
        self.assertNotIn('oversampled_images', result)
        self.split({'class': '0: Cu', 'factor': 1})
        self.assertEqual(len(self.lines('train.txt')), 20)

    def test_repeats_only_train_images_with_the_class(self):
        result = self.split({'class': 'Cu', 'factor': 3})
        train, val = self.lines('train.txt'), self.lines('val.txt')
        cu_train = [l for l in set(train) if int(Path(l).stem) % 5 == 0]
        self.assertEqual(len(cu_train), 4)  # 00 05 10 15
        for line in cu_train:
            self.assertEqual(train.count(line), 3)
        self.assertTrue(all(train.count(l) == 1 for l in set(train) if int(Path(l).stem) % 5))
        self.assertEqual(len(train), 20 + 8)
        self.assertEqual(len(val), 10)
        self.assertEqual(len(set(val)), 10)
        self.assertEqual(result['oversample_extra_entries'], 8)
        self.assertEqual(result['counts']['train'], 28)

    def test_validation(self):
        from train_and_split_tool_GUI import validate_oversample
        self.assertIsNone(validate_oversample({'class': '', 'factor': '1'}))
        with self.assertRaisesRegex(ValueError, 'choose the class'):
            validate_oversample({'class': '', 'factor': '3'})
        with self.assertRaises(ValueError):
            validate_oversample({'class': 0, 'factor': '50'})
        with self.assertRaisesRegex(ValueError, 'not in the dataset'):
            self.split({'class': 'Brass', 'factor': 2})


class OverlapMode(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.source = self.home / 'ds'
        (self.source / 'images').mkdir(parents=True)
        (self.source / 'labels').mkdir(parents=True)
        (self.source / 'data.yaml').write_text('names: [Cu, Fe]\n')
        labels = {'double': '0 0.5 0.5 0.2 0.2\n1 0.51 0.5 0.2 0.2\n',
                  'clean': '0 0.2 0.2 0.1 0.1\n1 0.7 0.7 0.1 0.1\n',
                  'dup': '1 0.5 0.5 0.2 0.2\n1 0.5 0.5 0.2 0.2\n',
                  'poly': '0 0.1 0.1 0.2 0.1 0.2 0.2\n1 0.1 0.1 0.2 0.1 0.2 0.2\n'}
        for name, text in labels.items():
            (self.source / 'images' / f'{name}.jpg').write_bytes(b'x' + name.encode())
            (self.source / 'labels' / f'{name}.txt').write_text(text)
        (self.source / 'images' / 'nolabel.jpg').write_bytes(b'n')
        self.plan = self.home / 'plan.json'

    def test_scan_lists_overlaps_with_names(self):
        plan = sanitise.scan_dataset({'source': str(self.source), 'method': 'overlap', 'action': 'inplace'}, self.plan)
        found = {Path(r['image']).stem: r for r in plan['remove']}
        self.assertEqual(sorted(found), ['double', 'dup'])
        self.assertIn('Cu/Fe IoU', found['double']['note'])
        self.assertIn('Fe/Fe IoU 1.00', found['dup']['note'])
        self.assertEqual(found['double']['boxes'], 2)
        self.assertEqual(plan['settings']['iou'], 0.5)
        # Nothing is deleted until applied, and only the chosen images then.
        sanitise.apply_plan(self.plan, ['images/dup.jpg'])
        self.assertFalse((self.source / 'images/dup.jpg').exists())
        self.assertTrue((self.source / 'images/double.jpg').exists())

    def test_overlap_review_export_for_web(self):
        import csv, json
        from dataset_sanitise_ui import write_overlap_review
        plan = sanitise.scan_dataset({'source': str(self.source), 'method': 'overlap', 'action': 'inplace'}, self.plan)
        self.assertEqual(plan['class_names'], {'0': 'Cu', '1': 'Fe'})
        json_path, csv_path = write_overlap_review(plan, self.home / 'out' / 'review.json')
        data = json.loads(json_path.read_text())
        self.assertEqual(data['format'], 'cv-waste-overlap-review-v1')
        self.assertEqual(data['iou'], 0.5)
        entries = {Path(e['image']).stem: e for e in data['images']}
        self.assertEqual(sorted(entries), ['double', 'dup'])
        self.assertEqual(entries['double']['label'], 'labels/double.txt')
        finding = entries['double']['findings'][0]
        self.assertEqual((finding['a']['line'], finding['a']['name'], finding['b']['line'], finding['b']['name']),
                         (1, 'Cu', 2, 'Fe'))
        for got, want in zip(finding['a']['box'], [0.4, 0.4, 0.6, 0.6]):
            self.assertAlmostEqual(got, want, places=5)
        self.assertGreater(finding['iou'], 0.8)
        with csv_path.open(encoding='utf-8-sig') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 2)
        self.assertEqual({r['name_a'] for r in rows}, {'Cu', 'Fe'})

    def test_thresholds(self):
        plan = sanitise.scan_dataset({'source': str(self.source), 'method': 'overlap', 'action': 'inplace',
                                      'iou': '0,95'}, self.plan)
        self.assertEqual([Path(r['image']).stem for r in plan['remove']], ['dup'])
        with self.assertRaises(ValueError):
            sanitise.validate_settings({'source': str(self.source), 'method': 'overlap',
                                        'action': 'inplace', 'iou': 0})

    def test_panel_overlap_mode(self):
        import tkinter as tk
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        self.addCleanup(root.destroy)
        from dataset_sanitise_ui import DatasetSanitisePanel
        panel = DatasetSanitisePanel(root, logs_dir=self.home / 'logs')
        panel.pack(fill='both', expand=True)
        root.geometry('1100x700')
        panel.source.set(str(self.source))
        panel.action.set('inplace')
        panel.method.set('overlap')
        root.update()
        self.assertTrue(all(w.winfo_ismapped() for w in panel.overlap_rows))
        self.assertFalse(any(w.winfo_ismapped() for w in panel.count_rows))
        self.assertFalse(any(w.winfo_ismapped() for w in panel.model_rows))
        panel.start_scan()
        deadline = time.monotonic() + 8
        while panel.busy and time.monotonic() < deadline:
            root.update(); panel.poll(); time.sleep(0.02)
        panel.poll(); root.update()
        self.assertIsNotNone(panel.review_win)
        self.assertEqual(panel.selected_images(), [])   # nothing pre-ticked
        self.assertEqual(str(panel.apply_btn['state']), 'disabled')
        notes = [panel.tree.set(i, 'note') for i in panel.tree.get_children()]
        self.assertTrue(any('Cu/Fe' in n for n in notes))
        panel.method.set('labels')
        root.update()
        self.assertFalse(any(w.winfo_ismapped() for w in panel.overlap_rows))
        self.assertTrue(all(w.winfo_ismapped() for w in panel.count_rows))


if __name__ == '__main__':
    unittest.main()
