"""Guard unknown-label semantics, reserved exclusions, grouping and source integrity."""
import argparse
from contextlib import redirect_stdout
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

spec = importlib.util.spec_from_file_location('audit_radgenome',
    Path(__file__).resolve().parents[1]/'scripts/audit_radgenome.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class CoverageScreenTests(unittest.TestCase):
    def test_unknown_negation_and_conflicting_reports(self):
        for text, expected in [
            ('The tumor enhances.', 'unmentioned'),
            ('Surrounding edema is present.', 'unmentioned'),
            ('There is ring-like enhancement.', 'positive'),
            ('No ring enhancement is seen.', 'negative'),
            ('No definite ring enhancement is seen.', 'uncertain'),
            ('Possible ring enhancement.', 'uncertain'),
            ('No ring enhancement. Ring enhancement is seen.', 'conflict'),
        ]:
            with self.subTest(text=text):
                self.assertEqual(module.screen(text, 'ring_enhancement')[0], expected)

    def test_reserved_aliases_and_patient_stem_split_collisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root/'data'
            data.mkdir()
            members = dict(train=[],val=[],test=[])
            files = []
            for cohort in module.COHORTS:
                prefix = cohort.replace('_','-')
                ids = [prefix+'-001-000']
                if cohort == 'BraTS_GLI':
                    ids = ['OLD-GLI-001']
                if cohort == 'BraTS_MEN':
                    ids.append(prefix+'-001-001')
                reports = {c:'Ring enhancement is present.' for c in ids}
                modal = {c+'-'+s:t for c,t in reports.items()
                         for s in ('t1c','t1n','t2f','t2w')}
                folder = data/cohort
                folder.mkdir()
                for name, content in [('global_finding',reports),
                    ('modal_wise_finding',modal),('impression',{c:{'disease':['fake']} for c in ids})]:
                    path = folder/(name+'.json')
                    path.write_text(json.dumps(content))
                    files.append(dict(file=str(path.relative_to(data)),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
                for i,c in enumerate(ids):
                    split = 'test' if i else 'train'
                    members[split].extend(c+'-'+s for s in ('t1c','t1n','t2f','t2w'))
            path = data/'train_val_test_split.json'
            path.write_text(json.dumps(members))
            files.append(dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            (data/'provenance.json').write_text(json.dumps(dict(revision=module.REVISION,files=files)))
            patients = root/'patients.csv'
            pd.DataFrame([dict(patient_id='BraTS-GLI-001-000',patient_group='BraTS-GLI-001',split='locked_test')]).to_csv(patients,index=False)
            mapping = root/'mapping.xlsx'
            pd.DataFrame([{'BraTS2023':'BraTS-GLI-001-000','BraTS2021':'OLD-GLI-001',
                **{f'BraTS{y}':'' for y in (2020,2019,2018,2017)}}]).to_excel(mapping,index=False)
            args = argparse.Namespace(root=data,output=root/'out',patients=patients,
                mapping=mapping,mri=root/'mri',reportx=root/'reportx')
            with redirect_stdout(io.StringIO()):
                module.audit(args)
            summary = json.loads((args.output/'summary.json').read_text())
            self.assertEqual(summary['cohorts'][0]['excluded_locked_cases'],1)
            self.assertEqual(summary['cohorts'][1]['source_split_patient_stem_conflicts'],1)
            self.assertEqual(summary['source_split_sequence_counts']['BraTS_MEN']['train'],4)
            with (args.output/'evidence_candidates.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertTrue(rows)
            self.assertFalse(any(r['cohort']=='BraTS_GLI' for r in rows))
            self.assertFalse(any(r['source']=='impression' for r in rows))
            with (args.output/'ring_enhancement_feasibility_review.csv').open() as stream:
                pilot = list(csv.DictReader(stream))
            self.assertFalse(any(r['cohort']=='BraTS_GLI' for r in pilot))
            self.assertEqual(len(pilot), len({r['patient_group'] for r in pilot}))
            (data/'BraTS_MEN/global_finding.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'Changed source'):
                module.audit(args)


if __name__ == '__main__':
    unittest.main()
