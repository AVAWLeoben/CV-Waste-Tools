import unittest
from unittest import mock

from augmentation_options import DEFAULTS, FIELDS, summary, validate_augmentation
import hyperparameter_tuning as hpt


class CloseMosaicTests(unittest.TestCase):
    def test_augmentation_shows_defaults_for_every_field(self):
        self.assertEqual(set(DEFAULTS), set(FIELDS))
        self.assertEqual(DEFAULTS['close_mosaic'], 10)
        self.assertIn('close_mosaic', FIELDS['close_mosaic'][0])

    def test_augmentation_summary_names_close_mosaic(self):
        self.assertIn('close_mosaic 10', summary({}))
        text = summary(validate_augmentation({'close_mosaic': '5', 'mosaic': '0.3'}))
        self.assertIn('close_mosaic=5', text)
        self.assertIn('mosaic=0.3', text)

    def _settings(self, **extra):
        config = {'data': 'd.yaml', 'model': 'yolo11n.pt', 'space': {'lr0': (0.001, 0.01)}}
        config.update(extra)
        with mock.patch('train_and_split_tool_GUI.resolve_existing_dataset_yaml',
                        return_value={'yaml': '/tmp/d.yaml'}), \
             mock.patch('train_and_split_tool_GUI._normalize_device_choice', return_value='auto'):
            return hpt.validate_settings(config)

    def test_tuning_blank_close_mosaic_keeps_library_default(self):
        settings = self._settings(close_mosaic='')
        self.assertNotIn('close_mosaic', settings)
        self.assertNotIn('close_mosaic', hpt.tune_arguments(settings, 'run'))

    def test_tuning_fixed_close_mosaic_is_passed(self):
        settings = self._settings(close_mosaic='3')
        self.assertEqual(hpt.tune_arguments(settings, 'run')['close_mosaic'], 3)

    def test_tuning_fixed_close_mosaic_conflicts(self):
        for bad in ('1.5', '-1', 'x'):
            with self.assertRaises(ValueError):
                self._settings(close_mosaic=bad)
        with self.assertRaises(ValueError):
            self._settings(close_mosaic='3', space={'close_mosaic': (0, 10)})
        with self.assertRaises(ValueError):
            self._settings(close_mosaic='3', space=None)


if __name__ == '__main__':
    unittest.main()
