"""Settings windows always show a value; a default value still acts as the default.

Run: python -m unittest discover -s tests -v (no GPU required).
"""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ultralytics_defaults
import augmentation_options as aug
import training_hyperparameters as thp
import hyperparameter_tuning as hpt
from model_export import validate_export_settings, build_export_kwargs


def _tk_root(test):
    try:
        import tkinter as tk
        root = tk.Tk()
    except Exception as exc:  # no Tk or no display
        test.skipTest(str(exc))
    test.addCleanup(root.destroy)
    return root


def _descendants(widget):
    for child in widget.winfo_children():
        yield child
        yield from _descendants(child)


def _button(parent, text):
    from tkinter import ttk
    return next(w for w in _descendants(parent) if isinstance(w, ttk.Button) and w.cget('text') == text)


class InstalledDefaultsTests(unittest.TestCase):
    def tearDown(self):
        ultralytics_defaults.installed_defaults.cache_clear()

    def test_reads_installed_default_yaml_without_import(self):
        data = ultralytics_defaults.installed_defaults()
        if not data:
            self.skipTest('Ultralytics not installed')
        self.assertEqual(data['close_mosaic'], aug.DEFAULTS['close_mosaic'])
        for key in aug.FIELDS:
            self.assertAlmostEqual(aug.DEFAULTS[key], data[key], msg=key)
        for key, spec in thp.FIELDS.items():
            if key in data:
                self.assertAlmostEqual(spec[4], data[key], msg=key)
        self.assertEqual(hpt.CLOSE_MOSAIC_DEFAULT, data['close_mosaic'])
        self.assertNotIn('torch', sys.modules)

    def test_builtin_values_when_ultralytics_is_missing(self):
        ultralytics_defaults.installed_defaults.cache_clear()
        with patch('importlib.util.find_spec', return_value=None):
            self.assertEqual(ultralytics_defaults.installed_defaults(), {})
            self.assertEqual(ultralytics_defaults.defaults(aug.BUILTIN_DEFAULTS), aug.BUILTIN_DEFAULTS)

    def test_installed_value_replaces_builtin_and_bad_values_are_ignored(self):
        fake = {'mosaic': 0.8, 'close_mosaic': 15, 'scale': 'big', 'mixup': None, 'fliplr': True}
        with patch.object(ultralytics_defaults, 'installed_defaults', return_value=fake):
            self.assertEqual(ultralytics_defaults.default('mosaic', 1.0), 0.8)
            self.assertEqual(ultralytics_defaults.default('close_mosaic', 10), 15)
            self.assertIsInstance(ultralytics_defaults.default('close_mosaic', 10), int)
            self.assertEqual(ultralytics_defaults.default('scale', 0.5), 0.5)
            self.assertEqual(ultralytics_defaults.default('mixup', 0.0), 0.0)
            self.assertEqual(ultralytics_defaults.default('fliplr', 0.5), 0.5)
            self.assertEqual(ultralytics_defaults.default('opset', 'auto'), 'auto')

    def test_number_text_is_plain(self):
        cases = {0.015: '0.015', 0.0005: '0.0005', 1e-05: '0.00001', 10: '10', 1.0: '1',
                 0.0: '0', 7.5: '7.5', 0.937: '0.937', 3.0: '3'}
        for value, text in cases.items():
            self.assertEqual(ultralytics_defaults.number_text(value), text, msg=value)


class AugmentationDefaultsTests(unittest.TestCase):
    def test_every_field_has_a_value(self):
        shown = aug.field_values({})
        self.assertEqual(set(shown), set(aug.FIELDS))
        for key, text in shown.items():
            self.assertTrue(text.strip(), key)
            self.assertAlmostEqual(float(text), aug.DEFAULTS[key], msg=key)
        self.assertEqual(aug.field_values({'mosaic': 0.3, 'degrees': ''})['mosaic'], '0.3')
        self.assertEqual(aug.field_values({'degrees': ''})['degrees'], '0')

    def test_default_values_are_not_passed(self):
        untouched = aug.field_values({})
        self.assertEqual(aug.only_changed(untouched), {})
        self.assertEqual(aug.only_changed({**untouched, 'mosaic': '0.3', 'close_mosaic': '5'}),
                         {'mosaic': 0.3, 'close_mosaic': 5})
        # Old saved settings with blank fields still work.
        self.assertEqual(aug.only_changed({'mosaic': '', 'mixup': None}), {})
        gentle = aug.only_changed(aug.GENTLE)
        self.assertNotIn('fliplr', gentle)  # 0.5 = default
        self.assertEqual(gentle['mosaic'], 0.3)
        with self.assertRaises(ValueError):
            aug.only_changed({**untouched, 'mosaic': '2'})

    def test_summary_ignores_default_values(self):
        self.assertEqual(aug.summary(aug.validate_augmentation(aug.field_values({}))),
                         f"Library defaults (close_mosaic {aug.DEFAULTS['close_mosaic']})")
        self.assertEqual(aug.summary({'mosaic': 0.3, 'fliplr': 0.5}), 'Custom: mosaic=0.3')

    def test_window_is_filled_and_untouched_apply_gives_defaults(self):
        root = _tk_root(self)
        applied = Mock()
        dialog = aug.edit_augmentation(root, {}, applied)
        root.update()
        for key, var in dialog.variables.items():
            self.assertTrue(var.get().strip(), key)
            self.assertAlmostEqual(float(var.get()), aug.DEFAULTS[key], msg=key)
        _button(dialog, 'Apply').invoke()
        applied.assert_called_once_with({})

    def test_window_shows_current_values_and_reset(self):
        root = _tk_root(self)
        applied = Mock()
        dialog = aug.edit_augmentation(root, {'mosaic': 0.3, 'close_mosaic': 5}, applied)
        root.update()
        self.assertEqual(dialog.variables['mosaic'].get(), '0.3')
        self.assertEqual(dialog.variables['close_mosaic'].get(), '5')
        self.assertEqual(dialog.variables['scale'].get(), '0.5')
        dialog.variables['degrees'].set('10')
        _button(dialog, 'Apply').invoke()
        applied.assert_called_once_with({'mosaic': 0.3, 'close_mosaic': 5, 'degrees': 10.0})

        applied = Mock()
        dialog = aug.edit_augmentation(root, {'mosaic': 0.3}, applied)
        _button(dialog, 'Reset to Ultralytics defaults').invoke()
        self.assertEqual(dialog.variables['mosaic'].get(), '1')
        _button(dialog, 'Apply').invoke()
        applied.assert_called_once_with({})


class HyperparameterWindowTests(unittest.TestCase):
    def test_every_number_field_has_a_value(self):
        root = _tk_root(self)
        applied = Mock()
        dialog = thp.edit_hyperparameters(root, {'cls': 1.2, 'box': ''}, applied)
        root.update()
        for key in thp.FIELDS:
            text = dialog.variables[key].get()
            self.assertTrue(text.strip(), key)
        self.assertEqual(dialog.variables['cls'].get(), '1.2')
        self.assertEqual(dialog.variables['box'].get(), '7.5')
        self.assertEqual(dialog.variables['weight_decay'].get(), '0.0005')
        _button(dialog, 'Apply').invoke()
        applied.assert_called_once_with({'cls': 1.2})


class TuningCloseMosaicTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.dataset = self.root / 'data.yaml'
        self.dataset.write_text('train: images/train\nval: images/val\nnc: 2\nnames: [a, b]\n')
        self.cfg = {'data': str(self.dataset), 'model': 'yolo11l.pt', 'iterations': 3, 'epochs': 2,
                    'batch': 4, 'imgsz': 640, 'workers': 8, 'cache': 'off', 'device': 'cpu',
                    'output_dir': str(self.root / 'results'), 'space': {'lr0': (1e-5, .005)}}
        self.default = str(hpt.CLOSE_MOSAIC_DEFAULT)

    def test_default_value_is_not_fixed(self):
        settings = hpt.validate_settings({**self.cfg, 'close_mosaic': self.default})
        self.assertNotIn('close_mosaic', settings)
        self.assertNotIn('close_mosaic', hpt.tune_arguments(settings, 'run'))

    def test_default_value_allows_tuning_close_mosaic(self):
        tuned = hpt.validate_settings({**self.cfg, 'close_mosaic': self.default,
                                       'space': {'close_mosaic': (0, 10)}})
        self.assertIn('close_mosaic', tuned['space'])
        self.assertNotIn('close_mosaic', tuned)
        full = hpt.validate_settings({**self.cfg, 'close_mosaic': self.default, 'space': None})
        self.assertIsNone(full['space'])
        with self.assertRaises(ValueError):
            hpt.validate_settings({**self.cfg, 'close_mosaic': '3', 'space': {'close_mosaic': (0, 10)}})

    def test_other_value_is_still_fixed(self):
        settings = hpt.validate_settings({**self.cfg, 'close_mosaic': '3'})
        self.assertEqual(hpt.tune_arguments(settings, 'run')['close_mosaic'], 3)

    def _resume(self, saved_close_mosaic, field):
        folder = self.root / 'results' / 'old'
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'tune_results.ndjson').write_text('{}\n')
        saved = {'engine': 'native'}
        if saved_close_mosaic is not None:
            saved['close_mosaic'] = saved_close_mosaic
        (folder / 'studio_tuning_settings.json').write_text(json.dumps(saved))
        return hpt.validate_settings({**self.cfg, 'resume': True, 'name': 'old', 'close_mosaic': field})

    def test_resume_old_runs_with_the_filled_field(self):
        self.assertTrue(self._resume(None, self.default)['resume'])
        self.assertTrue(self._resume(hpt.CLOSE_MOSAIC_DEFAULT, self.default)['resume'])
        self.assertTrue(self._resume(hpt.CLOSE_MOSAIC_DEFAULT, '')['resume'])
        self.assertEqual(self._resume(4, '4')['close_mosaic'], 4)
        with self.assertRaises(ValueError):
            self._resume(None, '4')

    def test_window_field_shows_default(self):
        root = _tk_root(self)
        import os
        from hyperparameter_tuning_ui import HyperparameterTuningPanel as Panel
        self.assertEqual(Panel._close_mosaic_text({}), self.default)
        self.assertEqual(Panel._close_mosaic_text({'close_mosaic': None}), self.default)
        self.assertEqual(Panel._close_mosaic_text({'close_mosaic': 4}), '4')
        root.withdraw()
        with patch.object(Panel, 'check_ray_compatibility', lambda self: None):
            panel = Panel(root, env_python=lambda: sys.executable,
                          process_env=lambda: os.environ.copy(), logs_dir=self.tmp.name)
        self.assertEqual(panel.close_mosaic.get(), self.default)
        panel._load_saved_config_to_form({'model': 'yolo11n.pt'})
        self.assertEqual(panel.close_mosaic.get(), self.default)


class ExportAutoFieldTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        weights = Path(self.tmp.name) / 'best.pt'
        weights.write_bytes(b'Fake weights for tests')
        self.cap = {'formats': {'onnx': {'available': True, 'argument': 'onnx'},
                                'engine': {'available': True, 'argument': 'engine'},
                                'litert': {'available': True, 'argument': 'litert'}}}
        self.opts = {'model': str(weights), 'output': str(Path(self.tmp.name) / 'exports'),
                     'imgsz': '640', 'batch': '1', 'precision': 'fp32', 'format': 'onnx'}

    def test_auto_means_ultralytics_default(self):
        for fmt in ('onnx', 'engine', 'litert'):
            opts = validate_export_settings({**self.opts, 'format': fmt, 'opset': 'auto',
                                             'workspace': 'Auto'}, self.cap)
            kwargs = build_export_kwargs(opts)
            self.assertNotIn('opset', kwargs, fmt)
            self.assertNotIn('workspace', kwargs, fmt)

    def test_numbers_are_still_passed(self):
        opts = validate_export_settings({**self.opts, 'format': 'engine', 'opset': '17',
                                         'workspace': '4'}, self.cap)
        kwargs = build_export_kwargs(opts)
        self.assertEqual((kwargs['opset'], kwargs['workspace']), (17, 4.0))
        with self.assertRaises(ValueError):
            validate_export_settings({**self.opts, 'opset': 'automatic'}, self.cap)


if __name__ == '__main__':
    unittest.main()
