"""Check that tumor cropping retains context and unions all tumor labels."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import nibabel as nib
import numpy as np

spec = importlib.util.spec_from_file_location('extract', Path(__file__).parents[1]/'scripts/extract.py')
extract = importlib.util.module_from_spec(spec)
spec.loader.exec_module(extract)


class TumorCropTests(unittest.TestCase):
    def test_union_bbox_plus_margin_retains_image_context(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            # Different labels at opposite corners must both determine the box.
            array = np.arange(20**3, dtype=np.float32).reshape(20, 20, 20)+1
            mask = np.zeros_like(array)
            mask[7, 7, 7] = 1
            mask[10, 10, 10] = 3
            image_path, mask_path = folder/'image.nii.gz', folder/'mask.nii.gz'
            nib.save(nib.Nifti1Image(array, np.eye(4)), image_path)
            nib.save(nib.Nifti1Image(mask, np.eye(4)), mask_path)
            actual = extract.prepare(SimpleNamespace(image_path=image_path, mask_path=mask_path,
                region='whole_tumor', mask_labels='1|2|3'), margin_mm=2)
            # Inclusive tumor bounds 7..10 plus 2 mm at 1 mm spacing => [5:13].
            # Expected data retain every intensity inside the box, not only mask voxels.
            expected_path = folder/'expected.nii.gz'
            nib.save(nib.Nifti1Image(array[5:13, 5:13, 5:13], np.eye(4)), expected_path)
            expected = extract.prepare(SimpleNamespace(image_path=expected_path, region='whole_brain'), 0)
            np.testing.assert_allclose(actual.numpy(), expected.numpy(), atol=1e-6)


if __name__ == '__main__':
    unittest.main()
