"""Run: python -m unittest discover -s tests -v (no GPU required)."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training_hyperparameters import FIELDS, validate_hyperparameters, summary


class HyperparameterValidation(unittest.TestCase):
    def test_blank_means_ultralytics_default(self):
        blank = {key: '' for key in FIELDS}
        blank.update(optimizer='auto', cos_lr=False)
        self.assertEqual(validate_hyperparameters(blank), {})
        self.assertEqual(summary({}), 'Ultralytics defaults')

    def test_defaults_match_installed_ultralytics(self):
        try:
            from ultralytics.cfg import DEFAULT_CFG_DICT
        except ImportError:
            self.skipTest('Ultralytics not installed')
        for key, spec in FIELDS.items():
            self.assertAlmostEqual(spec[4], DEFAULT_CFG_DICT[key], msg=key)

    def test_values_and_comma_decimals(self):
        result = validate_hyperparameters({'lr0': '0,001', 'lrf': '0.1', 'cls': 1, 'optimizer': 'adamw',
                                           'cos_lr': True, 'box': ''})
        self.assertEqual(result, {'lr0': 0.001, 'lrf': 0.1, 'cls': 1.0, 'optimizer': 'AdamW', 'cos_lr': True})
        self.assertEqual(summary(result), 'Custom: lr0=0.001, lrf=0.1, cls=1, optimizer=AdamW, cos_lr=True')
        defaults = {key: f'{spec[4]:g}' for key, spec in FIELDS.items()}
        self.assertEqual(validate_hyperparameters({**defaults, 'optimizer': 'auto', 'cos_lr': False}), {})
        self.assertEqual(validate_hyperparameters({**defaults, 'cls': '0,8'}), {'cls': 0.8})
        self.assertEqual(summary({'cls': 0.5}), 'Ultralytics defaults')

    def test_rejects_bad_values(self):
        for bad in ({'lr0': 0}, {'lr0': 'x'}, {'cls': -1}, {'optimizer': 'Lion'},
                    {'cos_lr': 'yes'}, {'mosaic': 1.0}, {'lrf': True}):
            with self.assertRaises(ValueError, msg=bad):
                validate_hyperparameters(bad)


class TrainingCallReceivesHyperparameters(unittest.TestCase):
    def test_backend_passes_them_to_model_train(self):
        import tempfile, types
        import train_and_split_tool_GUI as backend
        with tempfile.TemporaryDirectory() as d:
            yaml_file = Path(d) / 'data.yaml'
            yaml_file.write_text('train: a\nval: b\nnames: [x]\n', encoding='utf-8')
            calls = []
            class FakeYOLO:
                def __init__(self, model): pass
                def train(self, **kw): calls.append(kw); return 'ok'
            fake = types.ModuleType('ultralytics'); fake.YOLO = FakeYOLO
            with patch.object(backend, '_ensure_gpu_pytorch'), patch.object(backend, '_load_dependency'), \
                 patch.object(backend, '_select_training_device', return_value='cpu'), \
                 patch.dict(sys.modules, {'ultralytics': fake, 'torch': types.ModuleType('torch')}):
                backend.autosplit_and_train_model(
                    existing_data_yaml=str(yaml_file), size='n', compact_progress=False, project=d,
                    cls_weight=1.5, training_overrides={'lr0': 0.002, 'lrf': 0.05, 'optimizer': 'SGD', 'box': 5.0})
        kw = calls[0]
        self.assertEqual((kw['cls'], kw['lr0'], kw['lrf'], kw['optimizer'], kw['box']),
                         (1.5, 0.002, 0.05, 'SGD', 5.0))
        self.assertNotIn('dfl', kw)
        self.assertEqual(kw['batch'], 16)



class TrainingFormWindow(unittest.TestCase):
    def test_window_values_reach_the_training_job(self):
        import tempfile
        from unittest.mock import Mock
        try:
            import tkinter as tk
            from tkinter import ttk
            root = tk.Tk()
        except (ImportError, Exception) as exc:  # no Tk or no display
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
            data.write_text('train: a\nval: b\nnames: [x]\n', encoding='utf-8')
            root.geometry('1200x850')
            submit = Mock()
            _, launch = backend._all_in_one_gui(root, on_submit=submit)
            root.update()
            labels = [w.cget('text') for w in descendants(root) if isinstance(w, ttk.Label)]
            self.assertNotIn('CLS loss weight', labels)
            next(w for w in descendants(root) if isinstance(w, ttk.Radiobutton)
                 and w.cget('text') == 'Train existing split').invoke()
            with patch('tkinter.filedialog.askopenfilename', return_value=str(data)):
                button(root, 'Browse YAML…').invoke()
            button(root, 'Hyperparameters…').invoke()
            root.update()
            dialog = [w for w in root.winfo_children() if isinstance(w, tk.Toplevel)][-1]
            next(w for w in descendants(dialog) if isinstance(w, ttk.Combobox)).set('AdamW')
            root.update()
            spins = [w for w in descendants(dialog) if isinstance(w, ttk.Spinbox)]
            self.assertEqual([s.get() for s in spins][:2], ['0.01', '0.01'])  # defaults shown
            for spin, value in ((spins[0], '0.001'), (spins[-4], '1.2')):   # lr0, cls (seed is last)
                spin.delete(0, 'end'); spin.insert(0, value)
            button(dialog, 'Apply').invoke()
            with patch('tkinter.messagebox.showerror') as error:
                launch.invoke()
                error.assert_not_called()
        settings = submit.call_args.args[0]
        self.assertEqual(settings['cls_weight'], 1.2)
        self.assertEqual(settings['training_overrides'], {'optimizer': 'AdamW', 'lr0': 0.001})
        self.assertEqual(settings['batch'], 16)


if __name__ == '__main__':
    unittest.main()
