"""Split by recording time (SensoRTC file-name timestamps)."""
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import time_group_split as tgs


def name(t0, seconds, prefix="aufnahme"):
    t = t0 + timedelta(seconds=seconds)
    return f"{prefix}_{t:%Y%m%d_%H%M%S}_{t.microsecond // 1000:03d}.jpg"


T0 = datetime(2026, 8, 12, 15, 28, 0)


class Timestamps(unittest.TestCase):
    def test_real_names(self):
        self.assertEqual(tgs.frame_time("aufnahme_20260812_152811_930.jpg"),
                         datetime(2026, 8, 12, 15, 28, 11, 930000))
        self.assertEqual(tgs.frame_time("/x/async_aufnahme_20261211_112354_253.jpg"),
                         datetime(2026, 12, 11, 11, 23, 54, 253000))
        self.assertIsNone(tgs.frame_time("IMG_1234.jpg"))
        self.assertIsNone(tgs.frame_time("aufnahme_20261399_112354.jpg"))

    def test_settings(self):
        self.assertIsNone(tgs.validate_settings(None))
        self.assertEqual(tgs.validate_settings({})["block_seconds"], 5.0)
        self.assertEqual(tgs.validate_settings({"guard_seconds": "0,5"})["guard_seconds"], 0.5)
        for bad in ({"mode": "x"}, {"block_seconds": 0}, {"guard_seconds": -1}, {"foo": 1}):
            with self.assertRaises(ValueError):
                tgs.validate_settings(bad)

    def test_blocks_and_runs(self):
        images = [name(T0, s / 4) for s in range(40)] + [name(T0, 86400 + s) for s in range(3)] + ["x.jpg"]
        groups, untimed, _ = tgs.group_by_time(images, {"mode": "block", "block_seconds": 5})
        self.assertEqual(untimed, 1)
        self.assertEqual(sorted(len(g) for g in groups), [1, 3, 20, 20])
        groups, untimed, _ = tgs.group_by_time(images, {"mode": "day"})
        self.assertEqual(sorted(len(g) for g in groups), [1, 3, 40])


class Assignment(unittest.TestCase):
    def test_groups_stay_together_guard_and_balance(self):
        # 10 fps for 200 s; class 0 (Cu) only in the first 100 s.
        images = [name(T0, i / 10) for i in range(2000)]
        counts = lambda img: Counter({0: 1} if tgs.frame_time(img) < T0 + timedelta(seconds=100) else {1: 1})
        combined, report = tgs.split_by_recording(images, (0.8, 0.2, 0), counts,
                                                  {"block_seconds": 5, "guard_seconds": 1})
        stamps = {i: tgs.frame_time(i) for i in images}
        block = lambda img: int((stamps[img] - T0).total_seconds() // 5)
        owner = {}
        for split, members in combined.items():
            for img in members:
                self.assertNotIn(block(img), {b for b, s in owner.items() if s != split})
                owner[block(img)] = split
        # No train frame within 1 s of a val frame.
        val_times = sorted(stamps[i] for i in combined["val"])
        for img in combined["train"]:
            self.assertTrue(all(abs(stamps[img] - v) >= timedelta(seconds=1) for v in val_times))
        self.assertGreater(report["guard_dropped"], 0)
        val_boxes = report["boxes"]["val"]
        self.assertAlmostEqual(val_boxes[0] / 1000, 0.2, delta=0.06)
        self.assertAlmostEqual(val_boxes[1] / 1000, 0.2, delta=0.06)
        self.assertEqual(len(combined["test"]), 0)
        self.assertTrue(any("Cu" in line for line in tgs.report_lines(report, combined, {0: "Cu", 1: "Fe"})))


class AutosplitIntegration(unittest.TestCase):
    def test_autosplit_uses_recording_groups(self):
        import train_and_split_tool_GUI as backend
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            root.mkdir()
            (root / "data.yaml").write_text("names: [Cu, Fe]\n")
            for i in range(300):
                img = root / name(T0, i / 5)
                img.write_bytes(b"x")
                img.with_suffix(".txt").write_text(f"{i % 2} 0.5 0.5 0.1 0.1\n")

            def fake_autosplit(path, weights, annotated_only):
                files = sorted(p.name for p in Path(path).glob("*.jpg"))
                (Path(path).parent / "autosplit_train.txt").write_text(
                    "".join(f"./{Path(path).name}/{n}\n" for n in files[::2]))
                (Path(path).parent / "autosplit_val.txt").write_text(
                    "".join(f"./{Path(path).name}/{n}\n" for n in files[1::2]))
            split_mod = types.ModuleType("ultralytics.data.split")
            split_mod.autosplit = fake_autosplit
            utils_mod = types.ModuleType("ultralytics.data.utils")
            utils_mod.IMG_FORMATS = {"jpg"}
            utils_mod.img2label_paths = lambda paths: [p[:-4] + ".txt" for p in paths]
            with patch.object(backend, "_load_dependency"), \
                    patch.dict(sys.modules, {"ultralytics.data.split": split_mod,
                                             "ultralytics.data.utils": utils_mod}):
                result = backend.autosplit_dataset(dataset_paths=[str(root)], output_dir=str(Path(tmp) / "out"),
                                                   weights=(0.8, 0.2, 0.0),
                                                   group_by_recording={"block_seconds": 5, "guard_seconds": 1})
            self.assertEqual(result["recording_groups"], 12)
            train = [tgs.frame_time(l) for l in (Path(tmp) / "out" / "train.txt").read_text().splitlines()]
            val = [tgs.frame_time(l) for l in (Path(tmp) / "out" / "val.txt").read_text().splitlines()]
            self.assertTrue(val and train)
            self.assertTrue(all(abs(t - v) >= timedelta(seconds=1) for t in train for v in val))
            self.assertEqual(len(train) + len(val) + result["guard_dropped"], 300)
