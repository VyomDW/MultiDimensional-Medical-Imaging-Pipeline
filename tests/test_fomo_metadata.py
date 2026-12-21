"""Keep patient/date evidence distinct from proof of exact image-series identity."""
import importlib.util
from pathlib import Path
import sys
import unittest

import pandas as pd

SCRIPTS=Path(__file__).resolve().parents[1]/'scripts'
sys.path.insert(0,str(SCRIPTS))
spec=importlib.util.spec_from_file_location('audit_fomo_metadata',SCRIPTS/'audit_fomo_metadata.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ExamEvidenceTests(unittest.TestCase):
    def test_dates_do_not_imply_exact_series_and_reserved_are_skipped(self):
        candidates=pd.DataFrame([
            dict(case_id='case-1',source_id='TCGA-AA-0001',local_split='development',link_status='exact_subject_match'),
            dict(case_id='case-2',source_id='TCGA-AA-0002',local_split='locked_test',link_status='excluded_reserved'),
        ])
        mapping=pd.DataFrame([dict(BraTS2023='case-1',BraTS2021='old-1')])
        crosswalk=pd.DataFrame([{'BraTS2021 ID':'old-1',
            'PatientID on TCIA Radiology Portal':'tcga-aa-0001',
            'Study date (m/d/yyyy) per PatientID':'2020-01-01'}])
        metadata=pd.DataFrame([{'Patient ID':'TCGA-AA-0001','Study Date':'2020-01-01',
            'Study Instance UID':'study-1'}])
        result=module.corroborate(candidates,mapping,crosswalk,metadata)
        self.assertEqual(len(result),1)
        self.assertTrue(result[0]['study_date_agrees'])
        self.assertFalse(result[0]['exact_series_verified'])
        duplicate=pd.concat([metadata,metadata.assign(**{'Study Instance UID':'study-2'})])
        result=module.corroborate(candidates,mapping,crosswalk,duplicate)
        self.assertEqual(result[0]['matching_study_identifiers'],2)
        self.assertIn('multiple_studies',result[0]['examination_status'])
        metadata['Study Date']='2020-01-02'
        self.assertFalse(module.corroborate(candidates,mapping,crosswalk,metadata)[0]['study_date_agrees'])
        metadata['Study Date']='2020-01-01'
        crosswalk['PatientID on TCIA Radiology Portal']='TCGA-AA-9999'
        self.assertFalse(module.corroborate(candidates,mapping,crosswalk,metadata)[0]['study_date_agrees'])


if __name__=='__main__':
    unittest.main()
