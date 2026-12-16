"""Seed and deterministic settings in the Hyperparameters window.

Run: python -m unittest discover -s tests -v (no GPU required).
"""
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_naming as rn
import training_hyperparameters as thp
from training_hyperparameters import validate_hyperparameters, validate_seed, summary
from training_yaml_import import parse_training_yaml, validate_training_overrides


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


class SeedValidationTests(unittest.TestCase):
    def test_defaults_are_ultralytics_defaults(self):
        self.assertEqual(thp.SEED_DEFAULT, 0)
        self.assertIs(thp.DETERMINISTIC_DEFAULT, True)
        self.assertIn('seed', thp.KEYS)
        self.assertIn('deterministic', thp.KEYS)
        self.assertEqual(dict(thp.GROUPS)['Repeatability (seed)'], ('seed', 'deterministic'))

    def test_defaults_match_installed_ultralytics(self):
        try:
            from ultralytics.cfg import DEFAULT_CFG_DICT
        except ImportError:
            self.skipTest('Ultralytics not installed')
        self.assertEqual(thp.SEED_DEFAULT, DEFAULT_CFG_DICT['seed'])
        self.assertEqual(thp.DETERMINISTIC_DEFAULT, DEFAULT_CFG_DICT['deterministic'])

    def test_default_values_are_not_passed(self):
        self.assertEqual(validate_hyperparameters({'seed': '0', 'deterministic': True}), {})
        self.assertEqual(validate_hyperparameters({'seed': 0}), {})
        self.assertEqual(validate_hyperparameters({'seed': ''}), {})
        self.assertEqual(validate_hyperparameters({'seed': '  '}), {})

    def test_changed_values_are_passed_as_native_types(self):
        result = validate_hyperparameters({'seed': ' 7 ', 'deterministic': False})
        self.assertEqual(result, {'seed': 7, 'deterministic': False})
        self.assertIs(type(result['seed']), int)
        self.assertEqual(validate_hyperparameters({'seed': 3.0}), {'seed': 3})
        self.assertEqual(validate_seed(thp.SEED_MAXIMUM), thp.SEED_MAXIMUM)

    def test_bad_values_are_rejected(self):
        for bad in ({'seed': 'abc'}, {'seed': '1.5'}, {'seed': 1.5}, {'seed': -1},
                    {'seed': True}, {'seed': thp.SEED_MAXIMUM + 1},
                    {'deterministic': 'yes'}, {'deterministic': 1}):
            with self.assertRaises(ValueError, msg=bad):
                validate_hyperparameters(bad)

    def test_summary(self):
        self.assertEqual(summary({'seed': 0, 'deterministic': True}), 'Ultralytics defaults')
        self.assertEqual(summary({'seed': 3}), 'Custom: seed=3')
        self.assertEqual(summary({'lr0': 0.002, 'seed': 4, 'deterministic': False}),
                         'Custom: lr0=0.002, seed=4, deterministic=False')

    def test_values_pass_the_training_override_check(self):
        self.assertEqual(validate_training_overrides({'seed': 5, 'deterministic': False}),
                         {'seed': 5, 'deterministic': False})


class RunNameTests(unittest.TestCase):
    def test_seed_and_deterministic_in_run_name(self):
        self.assertEqual(rn.auto_run_name('yolo11s.pt', 640, overrides={'seed': 3}), 'YOLO11s_640_seed_3')
        self.assertEqual(rn.auto_run_name('yolo11s.pt', 640, overrides={'deterministic': False, 'seed': 1}),
                         'YOLO11s_640_nondet_seed_1')


class YamlImportTests(unittest.TestCase):
    def _parse(self, text):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'args.yaml'
            path.write_text(text, encoding='utf-8')
            return parse_training_yaml(path)

    def test_args_yaml_seed_goes_to_the_hyperparameters_window(self):
        info = self._parse('epochs: 50\nseed: 12\ndeterministic: false\nlr0: 0.01\n')
        self.assertEqual(info['advanced']['seed'], 12)
        self.assertIs(info['advanced']['deterministic'], False)
        # The training form moves every KEYS item to the Hyperparameters window.
        imported = {k: v for k, v in info['advanced'].items() if k in thp.KEYS}
        self.assertEqual(validate_hyperparameters(imported), {'seed': 12, 'deterministic': False})

    def test_default_seed_in_args_yaml_is_not_passed(self):
        info = self._parse('epochs: 50\nseed: 0\ndeterministic: true\n')
        imported = {k: v for k, v in info['advanced'].items() if k in thp.KEYS}
        self.assertEqual(validate_hyperparameters(imported), {})


class TrainingCallTests(unittest.TestCase):
    def test_backend_passes_seed_to_model_train(self):
        import train_and_split_tool_GUI as backend
        with tempfile.TemporaryDirectory() as d:
            yaml_file = Path(d) / 'data.yaml'
            yaml_file.write_text('train: a\nval: b\nnames: [x]\n', encoding='utf-8')
            calls = []

            class FakeYOLO:
                def __init__(self, model):
                    pass

                def train(self, **kw):
                    calls.append(kw)
                    return 'ok'
            fake = types.ModuleType('ultralytics')
            fake.YOLO = FakeYOLO
            with patch.object(backend, '_ensure_gpu_pytorch'), patch.object(backend, '_load_dependency'), \
                    patch.object(backend, '_select_training_device', return_value='cpu'), \
                    patch.dict(sys.modules, {'ultralytics': fake, 'torch': types.ModuleType('torch')}):
                backend.autosplit_and_train_model(
                    existing_data_yaml=str(yaml_file), size='n', compact_progress=False, project=d,
                    run_name='auto', training_overrides={'seed': 42, 'deterministic': False})
        self.assertEqual((calls[0]['seed'], calls[0]['deterministic']), (42, False))
        self.assertIn('seed_42', calls[0]['name'])


class HyperparameterWindowTests(unittest.TestCase):
    def test_window_shows_defaults_and_applies_changes(self):
        root = _tk_root(self)
        applied = Mock()
        dialog = thp.edit_hyperparameters(root, {}, applied)
        root.update()
        self.assertEqual(dialog.variables['seed'].get(), '0')
        self.assertIs(dialog.variables['deterministic'].get(), True)
        dialog.variables['seed'].set('5')
        dialog.variables['deterministic'].set(False)
        _button(dialog, 'Apply').invoke()
        applied.assert_called_once_with({'seed': 5, 'deterministic': False})

    def test_window_shows_current_values_and_resets(self):
        root = _tk_root(self)
        applied = Mock()
        dialog = thp.edit_hyperparameters(root, {'seed': 9, 'deterministic': False}, applied)
        root.update()
        self.assertEqual(dialog.variables['seed'].get(), '9')
        self.assertIs(dialog.variables['deterministic'].get(), False)
        _button(dialog, 'Reset to Ultralytics defaults').invoke()
        self.assertEqual(dialog.variables['seed'].get(), '0')
        self.assertIs(dialog.variables['deterministic'].get(), True)
        _button(dialog, 'Apply').invoke()
        applied.assert_called_once_with({})

    def test_bad_seed_shows_an_error(self):
        root = _tk_root(self)
        applied = Mock()
        dialog = thp.edit_hyperparameters(root, {}, applied)
        dialog.variables['seed'].set('-3')
        with patch('tkinter.messagebox.showerror') as error:
            _button(dialog, 'Apply').invoke()
        error.assert_called_once()
        self.assertIn('Seed', error.call_args.args[1])
        applied.assert_not_called()

    def test_seed_works_for_rtdetr(self):
        root = _tk_root(self)
        dialog = thp.edit_hyperparameters(root, {}, Mock(), rtdetr=True)
        root.update()
        from tkinter import ttk
        spins = [w for w in _descendants(dialog) if isinstance(w, ttk.Spinbox)]
        seed = next(s for s in spins if s.cget('textvariable') == str(dialog.variables['seed']))
        self.assertNotEqual(str(seed.cget('state')), 'disabled')


if __name__ == '__main__':
    unittest.main()
