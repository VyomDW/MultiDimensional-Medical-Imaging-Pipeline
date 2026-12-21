"""Check that repeated reader scores do not become separate patients or negatives."""
import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('audit_vasari',
    Path(__file__).resolve().parents[1]/'scripts/audit_vasari.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class VasariAuditTests(unittest.TestCase):
    def test_votes_preserve_disagreement_and_missingness(self):
        examples=[
            (['positive','positive','negative'],('positive','unknown')),
            (['positive','negative','unknown'],('unknown','unknown')),
            (['negative','negative','unknown'],('negative','unknown')),
            (['positive']*3,('positive','positive')),
            (['unknown']*3,('unknown','unknown')),
        ]
        for values,expected in examples:
            with self.subTest(values=values):
                self.assertEqual(module.vote(values),expected)
        with self.assertRaises(ValueError):
            module.vote(['positive','positive'])

    def test_na_is_not_absence_and_targets_have_source_codes(self):
        _,positive,negative=module.TARGETS['necrosis_present']
        self.assertEqual(module.binary_label(1,positive,negative),'unknown')
        self.assertEqual(module.binary_label(9,positive,negative),'unknown')
        self.assertEqual(module.binary_label(2,positive,negative),'negative')
        self.assertEqual(module.binary_label(3,positive,negative),'positive')
        self.assertFalse(any(f in {'f11','f26','f27','f28'} for f,_,_ in module.TARGETS.values()))
        self.assertEqual(module.normalize_id('900_00_1234'),'900-00-1234')


if __name__=='__main__':
    unittest.main()
