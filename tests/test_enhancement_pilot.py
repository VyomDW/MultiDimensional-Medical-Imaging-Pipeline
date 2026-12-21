"""Patient separation and train-only preprocessing regression checks."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np

spec = importlib.util.spec_from_file_location('pilot', Path(__file__).parents[1]/'scripts/enhancement_pilot.py')
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


class EnhancementSafetyTests(unittest.TestCase):
    def test_repeated_patient_scans_stay_together(self):
        groups = np.repeat(np.arange(30), 2)
        y = np.repeat(np.arange(30) % 2, 2)
        x = np.zeros((60, 2))
        for train, valid in pilot.checked_splits(x, y, groups, 5, 42):
            self.assertFalse(set(groups[train]) & set(groups[valid]))
            for it, iv in pilot.checked_splits(x[train], y[train], groups[train], 3, 100):
                self.assertFalse(set(groups[train][it]) & set(groups[train][iv]))

    def test_validation_outliers_do_not_change_scaler(self):
        model = pilot.pipeline().fit(np.array([[0.], [2.], [4.], [6.]]), [0, 0, 1, 1])
        model.predict_proba(np.array([[1000000.]]))
        self.assertEqual(model.named_steps['standardscaler'].mean_[0], 3.)

    def test_single_class_site_has_no_auroc(self):
        self.assertIsNone(pilot.scores(np.array([0, 0]), np.array([.1, .3]))['auroc'])


if __name__ == '__main__':
    unittest.main()
