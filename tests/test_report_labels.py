import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('prepare_phase1', Path(__file__).resolve().parents[1]/'scripts/prepare_phase1.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ReportLabelTests(unittest.TestCase):
    def test_negation_uncertainty_and_scope(self):
        cases = [
            ('Intratumoral cysts: absent.', 'cystic_component', '0'),
            ('No signs of hemorrhage or intratumoral cysts.', 'cystic_component', '0'),
            ('A suspected cystic component is present.', 'cystic_component', 'unknown'),
            ('No enhancement of the cyst wall.', 'cystic_component', 'unknown'),
            ('No cysts. A cystic cavity is also identified.', 'cystic_component', 'unknown'),
            ('Central necrosis is present.', 'necrosis', '1'),
            ('The lesion is hyperintense, without evidence of hemorrhage, and demonstrates central necrosis.', 'necrosis', '1'),
            ('No signs of necrosis.', 'necrosis', '0'),
            ('No definite necrosis is identified.', 'necrosis', 'unknown'),
            ('In the absence of clear intralesional necrosis.', 'necrosis', 'unknown'),
            ('A cystic-necrotic component is identified.', 'cystic_component', 'unknown'),
            ('Tumor does not cross the midline.', 'midline_shift', 'unknown'),
            ('Midline structures are aligned.', 'midline_shift', '0'),
            ('No significant midline shift.', 'midline_shift', 'unknown'),
            ('Leftward midline shift of 5 mm.', 'midline_shift', '1'),
            ('No signs of hemorrhage.', 'necrosis', 'unknown'),
        ]
        for text, concept, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(module.classify(text, concept)[0], expected)


if __name__ == '__main__':
    unittest.main()
