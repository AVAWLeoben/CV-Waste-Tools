"""Choosing which preview candidates Sanitise Datasets removes."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import time
import tkinter as tk
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dataset_sanitiser as sanitise


def make_dataset(base):
    source = base / 'dataset'
    (source / 'images').mkdir(parents=True)
    (source / 'labels').mkdir(parents=True)
    for name, boxes in (('a', 0), ('b', 0), ('c', 1), ('d', 3)):
        (source / 'images' / f'{name}.jpg').write_bytes(b'jpg_' + name.encode())
        (source / 'labels' / f'{name}.txt').write_text('0 0.5 0.5 0.1 0.1\n' * boxes)
    return source


class SelectionBackendTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.source = make_dataset(self.home)
        self.plan = self.home / 'plan.json'
        self.settings = dict(source=str(self.source), method='labels', action='inplace', min_boxes=2)

    def test_only_selected_candidates_are_deleted(self):
        plan = sanitise.scan_dataset(self.settings, self.plan)
        self.assertEqual([r['image'] for r in plan['remove']], ['images/a.jpg', 'images/b.jpg', 'images/c.jpg'])
        result = sanitise.apply_plan(self.plan, ['images/b.jpg'])
        self.assertEqual(result['removed'], 1)
        self.assertEqual(result['retained'], 3)
        self.assertFalse((self.source / 'images/b.jpg').exists())
        self.assertFalse((self.source / 'labels/b.txt').exists())
        for name in 'acd':
            self.assertTrue((self.source / f'images/{name}.jpg').exists())
            self.assertTrue((self.source / f'labels/{name}.txt').exists())

    def test_selection_in_copy_mode_keeps_unticked(self):
        settings = {**self.settings, 'action': 'copy', 'output': str(self.home / 'clean')}
        sanitise.scan_dataset(settings, self.plan)
        sanitise.apply_plan(self.plan, ['images/a.jpg', 'images/c.jpg'])
        copied = sorted(p.name for p in (self.home / 'clean' / 'images').iterdir())
        self.assertEqual(copied, ['b.jpg', 'd.jpg'])
        self.assertTrue((self.source / 'images/a.jpg').exists())

    def test_none_selected_means_all_and_empty_list_removes_nothing(self):
        sanitise.scan_dataset(self.settings, self.plan)
        self.assertEqual(sanitise.apply_plan(self.plan, [])['removed'], 0)
        self.assertEqual(len(list((self.source / 'images').iterdir())), 4)
        sanitise.scan_dataset(self.settings, self.plan)
        self.assertEqual(sanitise.apply_plan(self.plan)['removed'], 3)

    def test_unknown_selection_is_rejected(self):
        sanitise.scan_dataset(self.settings, self.plan)
        with self.assertRaisesRegex(ValueError, 'not in the preview plan'):
            sanitise.apply_plan(self.plan, ['images/d.jpg'])
        self.assertTrue((self.source / 'images/d.jpg').exists())

    def test_worker_passes_selection(self):
        import subprocess
        sanitise.scan_dataset(self.settings, self.plan)
        job = self.home / 'apply.json'
        job.write_text(json.dumps({'phase': 'apply', 'plan': str(self.plan), 'selected': ['images/a.jpg']}))
        worker = Path(sanitise.__file__).with_name('run_dataset_sanitiser.py')
        result = subprocess.run([sys.executable, str(worker), str(job)], capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse((self.source / 'images/a.jpg').exists())
        self.assertTrue((self.source / 'images/b.jpg').exists())


class SelectionUITests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest('No graphical display: ' + str(exc))
        self.addCleanup(self.root.destroy)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.source = make_dataset(self.home)
        from dataset_sanitise_ui import DatasetSanitisePanel
        self.panel = DatasetSanitisePanel(self.root, logs_dir=self.home / 'logs')
        self.panel.pack(fill='both', expand=True)
        self.root.geometry('1000x700')
        self.panel.source.set(str(self.source))
        self.panel.action.set('inplace')
        self.panel.min_boxes.set('2')
        self.root.update()

    def wait(self):
        deadline = time.monotonic() + 8
        while self.panel.busy and time.monotonic() < deadline:
            self.root.update()
            self.panel.poll()
            time.sleep(0.02)
        self.panel.poll()
        self.assertFalse(self.panel.busy)

    def scan(self):
        self.panel.start_scan()
        self.wait()
        self.root.update()

    def test_scan_lists_all_candidates_ticked(self):
        self.scan()
        tree = self.panel.tree
        rows = [tree.item(i, 'values') for i in tree.get_children()]
        self.assertEqual([r[2] for r in rows], ['images/a.jpg', 'images/b.jpg', 'images/c.jpg'])
        self.assertEqual([r[1] for r in rows], ['0', '0', '1'])
        self.assertEqual(self.panel.selected_images(), ['images/a.jpg', 'images/b.jpg', 'images/c.jpg'])
        self.assertIn('3 of 3 ticked', self.panel.selection_text.get())
        self.assertEqual(str(self.panel.apply_btn['state']), 'normal')

    def test_untick_then_apply_deletes_only_ticked(self):
        self.scan()
        self.panel._toggle(['1'])          # untick b
        self.panel._toggle(['2'])          # untick c
        self.assertEqual(self.panel.selected_images(), ['images/a.jpg'])
        self.assertEqual(self.panel.tree.set('1', 'remove'), '☐')
        with patch('dataset_sanitise_ui.simpledialog.askstring', return_value='DELETE') as ask:
            self.panel.apply()
        self.assertIn('delete 1 images', ask.call_args[0][1])
        self.wait()
        self.assertFalse((self.source / 'images/a.jpg').exists())
        self.assertTrue((self.source / 'images/b.jpg').exists())
        self.assertTrue((self.source / 'images/c.jpg').exists())
        self.assertIsNone(self.panel.review_win)

    def test_click_on_remove_column_toggles(self):
        self.scan()
        tree = self.panel.tree
        tree.update_idletasks()
        x, y, w, h = tree.bbox('0', 'remove')
        tree.event_generate('<Button-1>', x=x + w // 2, y=y + h // 2)
        self.root.update()
        self.assertNotIn('images/a.jpg', self.panel.selected_images())
        tree.event_generate('<Button-1>', x=x + w // 2, y=y + h // 2)
        self.root.update()
        self.assertIn('images/a.jpg', self.panel.selected_images())

    def test_select_none_disables_apply_and_select_all_restores(self):
        self.scan()
        self.panel.select_none_btn.invoke()
        self.assertEqual(self.panel.selected_images(), [])
        self.assertEqual(str(self.panel.apply_btn['state']), 'disabled')
        self.assertEqual(str(self.panel.review_apply_btn['state']), 'disabled')
        self.panel.select_all_btn.invoke()
        self.assertEqual(len(self.panel.selected_images()), 3)
        self.assertEqual(str(self.panel.apply_btn['state']), 'normal')
        self.assertEqual(str(self.panel.review_apply_btn['state']), 'normal')

    def test_ticks_survive_closing_and_reopening_window(self):
        self.scan()
        self.panel._toggle(['1'])
        self.panel._close_review()
        self.panel.open_review()
        self.root.update()
        self.assertEqual(self.panel.tree.set('1', 'remove'), '\u2610')
        self.assertEqual(self.panel.tree.set('0', 'remove'), '\u2611')
        self.assertEqual(self.panel.selected_images(), ['images/a.jpg', 'images/c.jpg'])

    def test_apply_button_in_review_window_uses_ticks(self):
        self.scan()
        self.panel._toggle(['0'])
        with patch('dataset_sanitise_ui.simpledialog.askstring', return_value='DELETE') as ask:
            self.panel.review_apply_btn.invoke()
        self.assertIs(ask.call_args[1]['parent'], self.panel.review_win)
        self.wait()
        self.assertTrue((self.source / 'images/a.jpg').exists())
        self.assertFalse((self.source / 'images/b.jpg').exists())
        self.assertFalse((self.source / 'images/c.jpg').exists())

    def test_settings_change_clears_list(self):
        self.scan()
        self.panel.min_boxes.set('5')
        self.assertIsNone(self.panel.review_win)
        self.assertEqual(str(self.panel.review_btn['state']), 'disabled')
        self.assertEqual(str(self.panel.apply_btn['state']), 'disabled')

    def test_model_settings_hidden_for_label_counting(self):
        self.panel.method.set('labels')
        self.root.update()
        for widget in self.panel.model_rows:
            self.assertFalse(widget.winfo_ismapped())
        self.panel.method.set('model')
        self.root.update()
        for widget in self.panel.model_rows:
            self.assertTrue(widget.winfo_ismapped())
        self.assertEqual(int(self.panel.model_entry.grid_info()['row']), 4)
        self.panel.method.set('labels')
        self.root.update()
        self.assertFalse(self.panel.model_entry.winfo_ismapped())
        self.assertTrue(self.panel.missing_toggle.winfo_ismapped())
        self.panel.method.set('model')
        self.root.update()
        self.assertFalse(self.panel.missing_toggle.winfo_ismapped())

    def test_csv_records_ticked_state(self):
        self.scan()
        self.panel._toggle(['0'])
        target = self.home / 'list.csv'
        with patch('dataset_sanitise_ui.filedialog.asksaveasfilename', return_value=str(target)):
            self.panel.save_candidates()
        with target.open(encoding='utf-8-sig', newline='') as inp:
            rows = list(csv.reader(inp))
        self.assertEqual([r[3] for r in rows[1:]], ['no', 'yes', 'yes'])


if __name__ == '__main__':
    unittest.main()
