"""Auto run names (YOLOv8s_1024_clspw_1) and the Sanitise overlap preview."""
from pathlib import Path
import tempfile
import tkinter as tk
import unittest

import run_naming as rn


class RunNames(unittest.TestCase):
    def test_example_from_request(self):
        self.assertEqual(rn.auto_run_name("yolov8s.pt", 1024, overrides={"cls_pw": 1.0}), "YOLOv8s_1024_clspw_1")

    def test_defaults_only_give_model_and_size(self):
        self.assertEqual(rn.auto_run_name("/x/yolo11m.pt", 640), "YOLO11m_640")
        self.assertEqual(rn.auto_run_name("rtdetr-l.pt", 640, cls_weight=1.0, rtdetr=True), "RTDETR-l_640")

    def test_changed_settings_are_listed(self):
        name = rn.auto_run_name("yolo26n.pt", 1024, cls_weight=1.0,
                                overrides={"box": 5.0, "optimizer": "AdamW", "weight_decay": 0.001},
                                augmentation={"mosaic": 1.0, "degrees": 10.0},
                                augmentation_defaults={"mosaic": 1.0, "degrees": 0.0},
                                oversample={"class": 0, "factor": 3}, class_names={0: "Cu", 1: "Fe"})
        self.assertEqual(name, "YOLO26n_1024_cls_1_box_5_AdamW_wd_0.001_degrees_10_os_Cux3")

    def test_fine_tune_uses_previous_run(self):
        self.assertEqual(rn.model_label("/r/YOLOv8s_1024/weights/best.pt"), "ft-YOLOv8s_1024")

    def test_auto_detection_and_unique_names(self):
        self.assertTrue(rn.is_auto("auto") and rn.is_auto("") and rn.is_auto(" AUTO "))
        self.assertFalse(rn.is_auto("train"))
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(rn.unique_run_name(tmp, "YOLOv8s_1024_clspw_1"), "YOLOv8s_1024_clspw_1")
            (Path(tmp) / "YOLOv8s_1024_clspw_1").mkdir()
            self.assertEqual(rn.unique_run_name(tmp, "YOLOv8s_1024_clspw_1"), "YOLOv8s_1024_clspw_1_run2")

    def test_long_names_are_shortened(self):
        name = rn.auto_run_name("yolov8s.pt", 640, overrides={f"k{i}_x": float(i) for i in range(40)})
        self.assertLessEqual(len(name), rn.MAX_LENGTH)

    def test_named_copy_of_best(self):
        import train_and_split_tool_GUI as gui
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "YOLOv8s_1024_clspw_1"
            (run / "weights").mkdir(parents=True)
            (run / "weights" / "best.pt").write_bytes(b"w")
            target = gui._named_best_copy(run)
            self.assertEqual(target.name, "YOLOv8s_1024_clspw_1.pt")
            self.assertEqual(target.read_bytes(), b"w")


class OverlapPreviewWindow(unittest.TestCase):
    def test_highlights_pair_and_reads_boxes(self):
        from PIL import Image
        from overlap_preview import OverlapPreview, highlighted_lines, HIGHLIGHT
        record = {"image": "a.png", "label": "a.txt", "overlaps": [
            {"kind": "different classes", "line_a": 1, "class_a": 0, "line_b": 2, "class_b": 1, "iou": 0.9}]}
        self.assertEqual(highlighted_lines(record)[1][0], HIGHLIGHT[0])
        self.assertEqual(highlighted_lines(record)[2][0], HIGHLIGHT[1])
        with tempfile.TemporaryDirectory() as tmp:
            Image.new("RGB", (64, 48)).save(Path(tmp) / "a.png")
            (Path(tmp) / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n1 0.51 0.5 0.2 0.2\n0 0.1 0.1 0.1 0.1\n")
            try:
                root = tk.Tk()
            except tk.TclError:
                self.skipTest("no display")
            root.withdraw()
            try:
                win = OverlapPreview(root, tmp, [record, dict(record)], 0, class_names={"0": "Cu", "1": "Fe"})
                win.update()
                self.assertEqual(len(win.boxes), 3)
                self.assertIn("Cu (line 1, magenta)", win.details.get())
                dashed = [i for i in win.canvas.find_all() if win.canvas.type(i) == "rectangle"
                          and win.canvas.itemcget(i, "outline") in HIGHLIGHT]
                self.assertEqual(len(dashed), 2)
                win.step(1)
                self.assertEqual(win.index, 1)
            finally:
                root.destroy()
