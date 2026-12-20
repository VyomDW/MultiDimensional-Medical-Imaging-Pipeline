"""Software checks only: generated data are not MRI research results."""
import argparse
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('probe', ROOT / 'scripts/probe.py')
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class ProbeTests(unittest.TestCase):
    def test_pipeline_and_duplicate_split_rejection(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rng = np.random.default_rng(42)
            ids = [f'synthetic_{i:03d}' for i in range(120)]
            y = np.arange(120) % 2
            pd.DataFrame({'patient_id': ids, 'region': 'whole_tumor', 'sequence': 'T1c',
                          'feature_0': y*2 + rng.normal(size=120),
                          'feature_1': rng.normal(size=120)}).to_csv(root/'features.csv', index=False)
            labels = pd.DataFrame({'patient_id': ids, 'concept': 'synthetic', 'label': y.astype(str)})
            labels.loc[0, 'label'] = 'unknown'
            labels.to_csv(root/'labels.csv', index=False)
            splits = pd.DataFrame({'patient_id': ids,
                                   'split': ['train']*72 + ['val']*24 + ['test']*24})
            splits.to_csv(root/'splits.csv', index=False)
            args = argparse.Namespace(features=root/'features.csv', labels=root/'labels.csv',
                                      splits=root/'splits.csv', concept='synthetic',
                                      region='whole_tumor', sequence='T1c', seed=42,
                                      output=root/'result')
            probe.run(args)
            included = pd.read_csv(root/'result/included_patients.csv')
            self.assertEqual(len(included), 119)
            self.assertNotIn(ids[0], included.patient_id.tolist())
            self.assertEqual(len(pd.read_csv(root/'result/test_predictions.csv')), 24)
            pd.concat([splits, splits.iloc[:1]]).to_csv(root/'splits.csv', index=False)
            with self.assertRaisesRegex(ValueError, 'each patient once'):
                probe.run(args)

    def test_single_class_rejected(self):
        with self.assertRaises(ValueError):
            probe.evaluate(np.zeros(10), np.zeros(10))


if __name__ == '__main__':
    unittest.main()
