"""Run: python -m unittest discover -s tests -v (no GPU or tkinter required)."""
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
import zipfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_architecture import checkpoint_imgsz
import studio_paths


def _write_checkpoint(path, payload, protocol=2):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("best/data.pkl", pickle.dumps(payload, protocol=protocol))


class CheckpointImageSize(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_train_args_size_wins_like_ultralytics(self):
        for protocol in (2, 4):
            path = self.root / f"best_{protocol}.pt"
            _write_checkpoint(path, {"model": {"args": {"imgsz": 640, "batch": 16}},
                                     "train_args": {"batch": 16, "imgsz": 1024}}, protocol)
            self.assertEqual(checkpoint_imgsz(path), 1024)

    def test_rectangular_size(self):
        path = self.root / "rect.pt"
        _write_checkpoint(path, {"train_args": {"imgsz": [736, 1280]}})
        self.assertEqual(checkpoint_imgsz(path), (736, 1280))

    def test_model_args_only(self):
        path = self.root / "old.pt"
        _write_checkpoint(path, {"model": {"args": {"imgsz": 1280}}})
        self.assertEqual(checkpoint_imgsz(path), 1280)

    def test_missing_or_not_a_checkpoint(self):
        self.assertIsNone(checkpoint_imgsz(self.root / "absent.pt"))
        plain = self.root / "plain.pt"
        plain.write_bytes(b"not a zip")
        self.assertIsNone(checkpoint_imgsz(plain))
        _write_checkpoint(self.root / "none.pt", {"train_args": {"epochs": 100}})
        self.assertIsNone(checkpoint_imgsz(self.root / "none.pt"))
        self.assertIsNone(checkpoint_imgsz(self.root / "model.onnx"))


class DialogStartFolder(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        studio_paths.desktop_dir.cache_clear()

    def tearDown(self):
        self.tmp.cleanup()
        studio_paths.desktop_dir.cache_clear()

    def test_existing_folder_or_its_parent_is_kept(self):
        self.assertEqual(studio_paths.start_dir(self.root), str(self.root))
        self.assertEqual(studio_paths.start_dir(self.root / "missing.txt"), str(self.root))

    def test_otherwise_desktop(self):
        with patch.object(studio_paths, "desktop_dir", return_value="DESKTOP"):
            self.assertEqual(studio_paths.start_dir(None), "DESKTOP")
            self.assertEqual(studio_paths.start_dir("Z:/no/such/place/file.pt"), "DESKTOP")

    def test_desktop_falls_back_to_home(self):
        with patch.object(Path, "home", return_value=self.root), \
             patch.object(studio_paths, "_linux_desktop", return_value=None), \
             patch.object(studio_paths, "_windows_desktop", return_value=None), \
             patch.dict("os.environ", {"USERPROFILE": str(self.root)}):
            self.assertEqual(studio_paths.desktop_dir(), str(self.root))
            studio_paths.desktop_dir.cache_clear()
            (self.root / "Desktop").mkdir()
            self.assertEqual(studio_paths.desktop_dir(), str(self.root / "Desktop"))

    def test_dialog_wrapper_fills_initialdir(self):
        calls = []
        wrapped = studio_paths._with_desktop_default(lambda **kw: calls.append(kw))
        with patch.object(studio_paths, "desktop_dir", return_value="DESKTOP"):
            wrapped(title="a")
            wrapped(initialdir=str(self.root))
            wrapped(initialdir="Z:/no/such/place")
        self.assertEqual([c["initialdir"] for c in calls], ["DESKTOP", str(self.root), "DESKTOP"])
        self.assertIs(studio_paths._with_desktop_default(wrapped), wrapped)



class ModelImageSize(unittest.TestCase):
    def test_pt_and_onnx_summary(self):
        import json
        from model_architecture import model_imgsz
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _write_checkpoint(root / "best.pt", {"train_args": {"imgsz": 1024}})
            self.assertEqual(model_imgsz(root / "best.pt"), 1024)
            _write_checkpoint(root / "sq.pt", {"train_args": {"imgsz": [960, 960]}})
            self.assertEqual(model_imgsz(root / "sq.pt"), 960)
            onnx_file = root / "best.onnx"
            onnx_file.write_bytes(b"not parsed without the onnx package")
            (root / "export_summary.json").write_text(json.dumps(
                {"exported_model": str(onnx_file), "settings": {"imgsz": [736, 1280]}}), encoding="utf-8")
            self.assertEqual(model_imgsz(onnx_file), (736, 1280))
            self.assertIsNone(model_imgsz(root / "other.onnx"))


if __name__ == "__main__":
    unittest.main()
