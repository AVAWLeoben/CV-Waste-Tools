"""Offline regression coverage for v19's native architecture routing."""
import json
from pathlib import Path
import pickle
import struct
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch
import zipfile

from model_architecture import (RTDETR, YOLO, choose_architecture, identify_architecture,
                                inference_arguments, load_model, training_arguments)
from train_and_split_tool_GUI import _build_model_filename
from hyperparameter_tuning import validate_settings, tune_arguments
from model_export import validate_export_settings
from test_model_recall_at_precision import _cache_identity


class ArchitectureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_pretrained_choices_and_sizes(self):
        self.assertEqual(_build_model_filename('rtdetr', 'l'), 'rtdetr-l.pt')
        self.assertEqual(_build_model_filename('rtdetr', 'x'), 'rtdetr-x.pt')
        self.assertEqual(_build_model_filename('11', 'l'), 'yolo11l.pt')
        with self.assertRaises(ValueError):
            _build_model_filename('rtdetr', 's')

    def test_renamed_checkpoint_routing_without_unpickling(self):
        path = self.root / 'best.pt'
        with zipfile.ZipFile(path, 'w') as archive:
            archive.writestr('archive/data.pkl', pickle.dumps(['RTDETRDetectionModel', 'RTDETRDecoder']))
        self.assertEqual(identify_architecture(path), RTDETR)
        with zipfile.ZipFile(path, 'w') as archive:
            archive.writestr('archive/data.pkl', pickle.dumps(['DetectionModel', 'Detect']))
        self.assertEqual(identify_architecture(path), YOLO)

    def test_engine_head_metadata_precedes_filename(self):
        path = self.root / 'yolo11.engine'
        meta = json.dumps({'head': 'RTDETRDecoder', 'description': 'Ultralytics YOLO model'}).encode()
        path.write_bytes(struct.pack('<I', len(meta)) + meta + b'engine')
        self.assertEqual(identify_architecture(path), RTDETR)

    def test_existing_summary_for_custom_export_name(self):
        path = self.root / 'custom.engine'
        path.write_bytes(b'engine')
        (self.root / 'export_summary.json').write_text(json.dumps({'exported_model': str(path), 'settings': {'architecture': RTDETR}}))
        self.assertEqual(identify_architecture(path), RTDETR)

    def test_ambiguous_prompt_and_cancel(self):
        path = self.root / 'best.pt'
        path.touch()
        with patch('tkinter.messagebox.askyesnocancel', return_value=True) as prompt:
            self.assertEqual(choose_architecture(path), RTDETR)
            prompt.assert_called_once()
        with patch('tkinter.messagebox.askyesnocancel', return_value=False):
            self.assertEqual(choose_architecture(path), YOLO)
        with patch('tkinter.messagebox.askyesnocancel', return_value=None):
            with self.assertRaises(ValueError): choose_architecture(path)
        with patch('tkinter.messagebox.askyesnocancel') as prompt:
            self.assertEqual(choose_architecture('rtdetr-x.pt'), RTDETR)
            prompt.assert_not_called()

    def test_native_dispatch_and_no_automatic_upgrade(self):
        fake = types.SimpleNamespace(RTDETR=Mock(), YOLO=Mock())
        with patch.dict(sys.modules, {'ultralytics': fake}):
            load_model('rtdetr-x.pt')
            fake.RTDETR.assert_called_once_with('rtdetr-x.pt')
            fake.YOLO.assert_not_called()
            load_model('yolo11l.pt')
            fake.YOLO.assert_called_once_with('yolo11l.pt')
        with patch.dict(sys.modules, {'ultralytics': types.SimpleNamespace(YOLO=Mock())}):
            with self.assertRaisesRegex(RuntimeError, 'will not upgrade'):
                load_model('rtdetr-x.pt')

    def test_architecture_specific_arguments(self):
        args = {'cls': .5, 'box': 7.5, 'dfl': 1.5, 'lr0': .002, 'rect': True}
        self.assertEqual(training_arguments(args, YOLO), args)
        rt = training_arguments(args, RTDETR)
        self.assertEqual(rt, {'lr0': .002, 'amp': False, 'deterministic': False})
        self.assertEqual(inference_arguments({'conf': .1, 'iou': .7, 'agnostic_nms': True}, RTDETR), {'conf': .1})

    def test_tuning_filters_loss_weights_without_capping_user_bounds(self):
        data = self.root / 'data.yaml'
        data.write_text('train: train\nval: val\nnames: [plastic]\n')
        with patch('train_and_split_tool_GUI.resolve_existing_dataset_yaml', return_value={'yaml': data}):
            settings = validate_settings({'data': str(data), 'model': 'rtdetr-l.pt', 'space': {'lr0': [.0001, .2], 'dfl': [1, 2]}})
            self.assertEqual(settings['space'], {'lr0': (.0001, .2)})
            self.assertEqual(tune_arguments(settings, 'run')['space'], settings['space'])
            full = validate_settings({'data': str(data), 'model': 'rtdetr-l.pt'})
            self.assertNotIn('dfl', full['space'])

    def test_export_disables_nms_and_accepts_official_weights(self):
        settings = validate_export_settings({'model': 'rtdetr-l.pt', 'format': 'onnx', 'nms': True})
        self.assertEqual(settings['architecture'], RTDETR)
        self.assertFalse(settings['nms'])
        self.assertTrue(validate_export_settings({'model': 'yolo11l.pt', 'format': 'onnx', 'nms': True})['nms'])

    def test_cache_identity_isolates_rtdetr_and_ignores_nms(self):
        model = self.root / 'best.pt'; model.touch()
        image = self.root / 'one.jpg'; image.touch()
        base = {'model': str(model), 'imgsz': 640, 'nms_iou': .7, 'max_det': 300}
        yolo = _cache_identity(base, [image])
        self.assertEqual(yolo, _cache_identity(dict(base, architecture=YOLO), [image]))
        rt = _cache_identity(dict(base, architecture=RTDETR), [image])
        self.assertNotEqual(yolo, rt)
        self.assertEqual(rt, _cache_identity(dict(base, architecture=RTDETR, nms_iou=.3, agnostic_nms=True), [image]))
