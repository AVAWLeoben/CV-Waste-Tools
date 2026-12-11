"""Overlapping-box fixes: export NMS default, pre-annotation agnostic NMS, label scan."""
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_export import validate_export_settings, build_export_kwargs
import preannotate_dataset as annotate
import label_overlap_scan as scan


class ExportNmsDefault(unittest.TestCase):
    def test_nms_sent_only_when_ticked(self):
        with tempfile.TemporaryDirectory() as d:
            weights = Path(d) / 'best.pt'
            weights.write_bytes(b'x')
            cap = {'formats': {f: {'available': True, 'argument': f} for f in ('onnx', 'engine')}}
            for fmt in ('onnx', 'engine'):
                base = {'model': str(weights), 'imgsz': 640, 'format': fmt}
                self.assertNotIn('nms', build_export_kwargs(validate_export_settings(base, cap)))
                kwargs = build_export_kwargs(validate_export_settings({**base, 'nms': True}, cap))
                self.assertIs(kwargs['nms'], True)


class PreannotationAgnostic(unittest.TestCase):
    def run_with(self, **kwargs):
        calls = []
        class FakeYOLO:
            task = 'detect'; names = {0: 'Cu', 1: 'Fe'}
            def __init__(self, path): pass
            def predict(self, source, **kw):
                calls.append(kw)
                return iter([types.SimpleNamespace(boxes=[])])
        fake = types.ModuleType('ultralytics'); fake.YOLO = FakeYOLO
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / 'images').mkdir()
            (Path(d) / 'images' / 'a.jpg').write_bytes(b'x')
            with patch.dict(sys.modules, {'ultralytics': fake}):
                annotate.preannotate_dataset(d, 'yolo11n.pt', **kwargs)
        return calls[0]

    def test_default_on_and_switchable(self):
        self.assertIs(self.run_with()['agnostic_nms'], True)
        self.assertIs(self.run_with(agnostic_nms=False)['agnostic_nms'], False)

    def test_rtdetr_does_not_receive_it(self):
        from model_architecture import inference_arguments
        self.assertNotIn('agnostic_nms', inference_arguments({'agnostic_nms': True, 'conf': .2}, 'RT-DETR'))

    def test_gui_settings_validation_accepts_flag(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / 'images').mkdir()
            annotate._settings(d, 'yolo11n.pt', 0.25, 0.7, 300, 640, 'auto', None, False, agnostic_nms=True)
            with self.assertRaises(ValueError):
                annotate._settings(d, 'yolo11n.pt', 0.25, 0.7, 300, 640, 'auto', None, False, agnostic_nms='yes')


class LabelOverlapScan(unittest.TestCase):
    def test_finds_cross_class_and_near_duplicates_only(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'labels').mkdir()
            # Cu and Fe on the same object (IoU ~0.86), plus a separate box.
            (root / 'labels' / 'a.txt').write_text(
                '0 0.30 0.30 0.10 0.12\n1 0.30 0.305 0.105 0.12\n1 0.80 0.80 0.10 0.10\n')
            # Same-class near duplicate, and a polygon line that must be ignored.
            (root / 'labels' / 'b.txt').write_text(
                '1 0.5 0.5 0.2 0.2\n1 0.505 0.5 0.2 0.2\n0 0.1 0.1 0.2 0.1 0.2 0.2\n')
            (root / 'labels' / 'c.txt').write_text('0 0.2 0.2 0.1 0.1\n1 0.7 0.7 0.1 0.1\n')
            (root / 'train.txt').write_text('images/a.jpg\n')
            findings, files, flagged = scan.scan_label_overlaps(root)
            self.assertEqual((files, flagged), (3, 2))
            kinds = sorted((f['label_file'].replace('\\', '/'), f['kind']) for f in findings)
            self.assertEqual(kinds, [('labels/a.txt', 'different classes'), ('labels/b.txt', 'same class')])
            text, report = scan.run(root, csv_path=root / 'r.csv')
            self.assertIn('1 pair(s) with different classes', text)
            self.assertEqual(len(report.read_text().splitlines()), 3)
            self.assertEqual((root / 'labels' / 'a.txt').read_text().count('\n'), 3)  # unchanged


if __name__ == '__main__':
    unittest.main()
