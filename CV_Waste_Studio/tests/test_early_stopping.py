"""Early stopping is a shared native Ultralytics training setting."""
import json
from pathlib import Path
import sys
import tempfile
import tkinter as tk
from tkinter import ttk
import types
import unittest
from unittest.mock import Mock, patch

import train_and_split_tool_GUI as backend
from model_comparison_ui import ModelComparisonPanel
from model_comparison_worker import validate_settings, _train_config, run_comparison
from training_yaml_import import parse_training_yaml, validate_patience
import run_training_job


def descendants(widget):
    for child in widget.winfo_children():
        yield child
        yield from descendants(child)


def patience_entry(root):
    label = next(w for w in descendants(root) if isinstance(w, ttk.Label)
                 and w.cget('text') == 'Early stopping (patience)')
    row = label.grid_info()['row']
    return next(w for w in label.master.grid_slaves(row=row, column=1)
                if isinstance(w, ttk.Entry))


class EarlyStoppingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / 'data.yaml'
        self.data.write_text('train: train\nval: val\ntest: test\nnames: [plastic]\n')
        self.models = [{'version': '11', 'size': 'n'}, {'version': 'rtdetr', 'size': 'l'}]
        self.settings = {'existing_data_yaml': str(self.data), 'models': self.models,
                         'output_dir': str(self.root / 'comparisons'), 'cache': 'off'}

    def test_validation(self):
        for value in (0, 1, 100, '27', ' 0 '):
            with self.subTest(value=value):
                self.assertEqual(validate_patience(value), int(value))
        for value in (-1, '-1', 1.5, 2.0, '2.5', '', True, False, None, []):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'patience'):
                validate_patience(value)
            with self.assertRaisesRegex(ValueError, 'patience'):
                validate_settings(dict(self.settings, patience=value))

    def test_yaml_import_is_visible(self):
        source = self.root / 'args.yaml'
        for value in (0, 17):
            source.write_text(f'patience: {value}\nlr0: 0.001\n')
            info = parse_training_yaml(source)
            self.assertEqual(info['visible']['patience'], value)
            self.assertNotIn('patience', info['advanced'])
        source.write_text('patience: -1\n')
        with self.assertRaisesRegex(ValueError, 'patience'):
            parse_training_yaml(source)

    def test_native_worker_both_architectures_and_duration_modes(self):
        native = Mock()
        yolo, rtdetr = Mock(return_value=native), Mock(return_value=native)
        fake = types.SimpleNamespace(YOLO=yolo, RTDETR=rtdetr)
        for version, constructor in (('11', yolo), ('rtdetr', rtdetr)):
            for duration, patience in (({'epochs': 100}, 12), ({'time': 1.5}, 0)):
                with self.subTest(version=version, duration=duration):
                    job = dict(existing_data_yaml=str(self.data), version=version, size='l',
                               device='cpu', cache='off', compact_progress=False,
                               project=str(self.root / 'runs'), patience=patience,
                               training_overrides={'patience': 77}, **duration)
                    path = self.root / 'job.json'
                    path.write_text(json.dumps(job))
                    with patch.object(backend, '_ensure_gpu_pytorch'), \
                         patch.object(backend, '_load_dependency'), \
                         patch.object(backend, '_select_training_device', return_value='cpu'), \
                         patch.dict(sys.modules, {'ultralytics': fake, 'torch': types.ModuleType('torch')}):
                        run_training_job.main([str(path)])
                    self.assertTrue(constructor.called)
                    args = native.train.call_args.kwargs
                    self.assertEqual(args['patience'], patience)
                    for key, value in duration.items():
                        self.assertEqual(args[key], value)
                    constructor.reset_mock()

    def test_legacy_backend_advanced_override_and_default(self):
        native = Mock()
        with patch.object(backend, '_ensure_gpu_pytorch'), \
             patch.object(backend, '_load_dependency'), \
             patch.object(backend, '_select_training_device', return_value='cpu'), \
             patch.dict(sys.modules, {'ultralytics': types.SimpleNamespace(YOLO=Mock(return_value=native)),
                                      'torch': types.ModuleType('torch')}):
            common = dict(existing_data_yaml=str(self.data), cache='off', compact_progress=False)
            backend.autosplit_and_train_model(**common, training_overrides={'patience': 19})
            self.assertEqual(native.train.call_args.kwargs['patience'], 19)
            backend.autosplit_and_train_model(**common)
            self.assertNotIn('patience', native.train.call_args.kwargs)
        self.assertEqual(validate_settings(self.settings)['patience'], 100)

    def test_comparison_forwards_shared_setting_and_evaluates_early_finished_runs(self):
        received = []
        def child(command, logfile, update=None):
            cfg = json.loads(Path(command[3]).read_text())
            if command[2].endswith('run_training_job.py'):
                received.append((cfg['version'], cfg['patience']))
                run = Path(cfg['project']) / cfg['run_name']
                (run / 'weights').mkdir(parents=True)
                (run / 'weights' / 'best.pt').touch()
                (run / 'results.csv').write_text('epoch,metrics/mAP50-95(B)\n1,0.7\n')
                return 0, {'run_dir': str(run), 'oom': False}
            Path(cfg['result_json']).write_text(json.dumps(dict(precision=.8, recall=.7,
                 map50=.8, map50_95=.7, save_dir=str(self.root))))
            return 0, {'oom': False}
        with patch('model_comparison_worker._run_child', side_effect=child), \
             patch('model_comparison_worker.emit'):
            self.assertEqual(run_comparison(dict(self.settings, patience=8, epochs=100)), 'complete')
        self.assertEqual(received, [('11', 8), ('rtdetr', 8)])
        run = next((self.root / 'comparisons').glob('Comparison_*'))
        self.assertEqual(json.loads((run / 'settings.json').read_text())['patience'], 8)
        self.assertTrue(all(m['status'] == 'completed' for m in
                            json.loads((run / 'comparison.json').read_text())['models']))
        cfg = validate_settings(dict(self.settings, patience=0, time=2))
        for model in cfg['models']:
            job = _train_config(cfg, model, self.root, 'run', 4)
            self.assertEqual(job['patience'], 0)
            self.assertEqual(job['time'], 2)

    def make_tk(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        self.addCleanup(root.destroy)
        root.geometry('1200x850')
        return root

    def test_training_gui_yaml_import_edit_and_submit(self):
        root = self.make_tk()
        submit = Mock()
        _, launch = backend._all_in_one_gui(root, on_submit=submit)
        root.update()
        next(w for w in descendants(root) if isinstance(w, ttk.Radiobutton)
             and w.cget('text') == 'Train existing split').invoke()
        browse = next(w for w in descendants(root) if isinstance(w, ttk.Button)
                      and w.cget('text') == 'Browse YAML…')
        with patch('tkinter.filedialog.askopenfilename', return_value=str(self.data)):
            browse.invoke()
        entry = patience_entry(root)
        self.assertEqual(entry.get(), '100')
        args = self.root / 'args.yaml'
        args.write_text('patience: 14\n')
        button = next(w for w in descendants(root) if isinstance(w, ttk.Button)
                      and w.cget('text') == 'Browse / import…')
        with patch('tkinter.filedialog.askopenfilename', return_value=str(args)):
            button.invoke()
        next(w for w in descendants(root) if isinstance(w, ttk.Button)
             and w.cget('text') == 'Apply settings').invoke()
        self.assertEqual(entry.get(), '14')
        entry.delete(0, 'end'); entry.insert(0, '0')
        with patch('tkinter.messagebox.showerror') as error:
            launch.invoke()
            error.assert_not_called()
        self.assertEqual(submit.call_args.args[0]['patience'], 0)
        self.assertNotIn('patience', submit.call_args.args[0]['training_overrides'])

    def test_comparison_gui_settings(self):
        root = self.make_tk()
        panel = ModelComparisonPanel(root, lambda: sys.executable, lambda: {}, self.root)
        panel.pack(fill='both', expand=True)
        root.update()
        panel.yaml.set(str(self.data)); panel.models = self.models
        self.assertEqual(patience_entry(panel).get(), '100')
        panel.patience.set('23')
        self.assertEqual(panel.settings()['patience'], 23)
        panel.patience.set('-1')
        with self.assertRaisesRegex(ValueError, 'patience'):
            panel.settings()
