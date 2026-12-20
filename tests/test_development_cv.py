import importlib.util
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
spec = importlib.util.spec_from_file_location('development_cv', ROOT/'scripts/development_cv.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class DevelopmentCVTests(unittest.TestCase):
    def test_each_site_stays_in_one_outer_fold(self):
        groups = np.repeat(np.arange(16), 8)
        y = np.tile([0, 1], 64)
        rng = np.random.default_rng(7)
        x = np.column_stack([y + rng.normal(0, .1, len(y)), rng.normal(size=len(y))])
        probabilities, folds, selections = module.nested_predictions(x, y, groups=groups)
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertEqual(len(selections), 4)
        for group in np.unique(groups):
            self.assertEqual(len(np.unique(folds[groups == group])), 1)


if __name__ == '__main__':
    unittest.main()
