"""Verify CNN slice inputs and reject unusable masks without dropping a patient."""
import sys
from pathlib import Path
import tempfile
import unittest

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]/'scripts'))
import enhancement_cnn as cnn


class CNNSliceTests(unittest.TestCase):
    def test_same_tumor_union_gives_same_inputs_regardless_of_subtype_codes(self):
        # Slice selection must use the full tumor extent, never label 3 alone.
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            image = np.arange(20**3, dtype=np.float32).reshape(20, 20, 20)+1
            mask = np.zeros_like(image)
            mask[5:15, 6:14, 4:16] = 1
            a, b = directory/'image.nii.gz', directory/'mask.nii.gz'
            nib.save(nib.Nifti1Image(image, np.eye(4)), a)
            nib.save(nib.Nifti1Image(mask, np.eye(4)), b)
            first = cnn.slices_from_volume(a, b)
            mask[mask != 0] = 3
            nib.save(nib.Nifti1Image(mask, np.eye(4)), b)
            second = cnn.slices_from_volume(a, b)
            self.assertEqual(tuple(first.shape), (5, 3, 224, 224))
            self.assertEqual(first.numpy().dtype, np.dtype('float32'))
            self.assertTrue(np.isfinite(first.numpy()).all())
            np.testing.assert_array_equal(first.numpy(), second.numpy())

    def test_empty_mask_is_an_error(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            a, b = directory/'image.nii.gz', directory/'mask.nii.gz'
            nib.save(nib.Nifti1Image(np.ones((10, 10, 10)), np.eye(4)), a)
            nib.save(nib.Nifti1Image(np.zeros((10, 10, 10)), np.eye(4)), b)
            with self.assertRaisesRegex(ValueError, 'Empty tumor mask'):
                cnn.slices_from_volume(a, b)


if __name__ == '__main__':
    unittest.main()
