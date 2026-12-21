"""Protect held-out identities and preserve explicit VASARI label semantics."""
import importlib.util
from pathlib import Path
import sys
import unittest

import pandas as pd

SCRIPTS=Path(__file__).resolve().parents[1]/'scripts'
sys.path.insert(0,str(SCRIPTS))
spec=importlib.util.spec_from_file_location('audit_tcga_vasari',SCRIPTS/'audit_tcga_vasari.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class TcgaVasariTests(unittest.TestCase):
    def test_decode_is_field_specific_and_rejects_unsupported_codes(self):
        self.assertEqual(module.decode('1',{2,3},{1}),('negative','explicit_source_code'))
        self.assertEqual(module.decode('1',set(range(3,9)),{2})[0],'unknown')
        for value in ('','n/a','only T2','0','9'):
            self.assertEqual(module.decode(value,{2,3},{1})[0],'unknown')
        self.assertEqual(module.decode('4',{2,3},{1}),('unknown','unsupported_source_code'))
        self.assertEqual(module.decode('2.0',{2,3},{1})[0],'positive')

    def test_exact_join_normalization_reserved_alias_and_ambiguity(self):
        mapping=pd.DataFrame([
            {'Local ID ':'tcga-aa-0001','BraTS2023':'BraTS-GLI-00100-000'},
            {'Local ID ':'TCGA-AA-0002','BraTS2023':'BraTS-GLI-00200-000'},
            {'Local ID ':'TCGA-AA-0003','BraTS2023':'BraTS-GLI-00300-000'},
            {'Local ID ':'TCGA-AA-0003','BraTS2023':'BraTS-GLI-00400-000'},
        ])
        registry=pd.DataFrame([
            dict(patient_group='BraTS-GLI-00100',split='locked_test'),
            dict(patient_group='BraTS-GLI-00200',split='development'),
        ])
        ids=['TCGA-AA-0001','TCGA-AA-0001A','tcga-aa-0002','TCGA-AA-0003','TCGA-AA-9999']
        links=module.build_links(ids,mapping,registry)
        self.assertEqual([x['link_status'] for x in links],
            ['excluded_reserved','excluded_reserved','exact_subject_match','quarantined_identity','unmatched'])
        self.assertEqual(links[2]['local_split'],'development')
        self.assertFalse(any(r['eligible_content_audit'] for r in links[:2]))
        self.assertEqual(links[3]['case_id'],'')


if __name__=='__main__':
    unittest.main()
