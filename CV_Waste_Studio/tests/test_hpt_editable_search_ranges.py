"""Regression coverage for independently editable HPT search domains."""
import math
from pathlib import Path
import tempfile
import unittest

from hyperparameter_tuning import validate_search_interval, validate_settings, RANGES
from tuning_refinement import load_tuning_source, propose_refinement


class EditableTuningRangesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        data = self.base / 'data.yaml'
        data.write_text('train: images/train\nval: images/val\nnc: 2\nnames: [x, y]\n')
        self.cfg = {'data': str(data), 'model': 'yolo11s.pt', 'iterations': 4, 'epochs': 12,
                    'batch': 4, 'imgsz': 640, 'workers': 0, 'cache': 'off',
                    'device': 'cpu', 'engine': 'ray', 'grace_period': 4,
                    'output_dir': str(self.base / 'tuning')}

    def test_cls_above_suggested_maximum_is_allowed_in_ray_and_native(self):
        self.assertEqual(RANGES['cls'], (.1, 4.))  # unchanged suggested defaults
        for mode in ('ray', 'native'):
            with self.subTest(engine=mode):
                result = validate_settings({**self.cfg, 'engine': mode,
                                            'space': {'cls': [2.0, 10.0]}})
                self.assertEqual(result['space']['cls'], (2.0, 10.0))

    def test_other_preset_bounds_are_not_mandatory(self):
        actual = validate_settings({**self.cfg,
            'space': {'box': (5, 35), 'dfl': (2, 24), 'lr0': (1e-7, .1),
                      'weight_decay': (0., .02), 'momentum': (.98, .995)}})
        self.assertEqual(actual['space']['box'], (5., 35.))
        self.assertEqual(actual['space']['momentum'], (.98, .995))

    def test_physical_domains_reject_invalid_intervals(self):
        invalid = {'cls': (-.1, 9), 'lr0': (0, .02), 'mosaic': (.2, 1.2),
                   'fliplr': (-.2, .8), 'momentum': (.7, 1.),
                   'close_mosaic': (0.3, 10), 'box': (4, math.inf),
                   'hsv_h': (0, 1.4), 'weight_decay': (2, 1)}
        for key, pair in invalid.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_search_interval(key, *pair)

    def test_refine_outside_old_soft_caps(self):
        self.assertEqual(validate_search_interval('cls', 7, 15), (7., 15.))
        result = propose_refinement({'cls': 12.0}, {'cls': [7.0, 15.0]}, width=.2)
        self.assertIn('cls', result)
        self.assertGreater(result['cls']['max'], 4.)
        self.assertGreater(result['cls']['min'], 4.)
        validate_search_interval('cls', result['cls']['min'], result['cls']['max'])

    def test_import_out_of_preset_winner_and_refine(self):
        source = self.base / 'best_hyperparameters.yaml'
        source.write_text('cls: 8.5\nbox: 28\nlr0: 0.05\n')
        loaded = load_tuning_source(source)
        self.assertEqual(loaded['hyperparameters']['cls'], 8.5)
        bounds = propose_refinement(loaded['hyperparameters'])
        self.assertGreater(bounds['cls']['max'], 4)
        self.assertGreater(bounds['box']['max'], 20)

    def test_integer_refinement_remains_integer(self):
        out = propose_refinement({'close_mosaic': 15}, {'close_mosaic': [10, 25]}, width=.2)
        lo, hi = out['close_mosaic']['min'], out['close_mosaic']['max']
        self.assertEqual(lo, math.floor(lo))
        self.assertEqual(hi, math.floor(hi))
        self.assertLess(lo, hi)
        self.assertGreater(hi, 10)


if __name__ == '__main__':
    unittest.main()
