import csv
import tempfile
import unittest
from pathlib import Path
from agentic_ad.imaging import identity, smri_events, fc_events
try:
    import numpy as np
except ImportError:
    np = None

class ImagingTests(unittest.TestCase):
    def test_identity(self):
        self.assertEqual(identity("sub-001S0001_ses-20200102"), ("001_S_0001", "2020-01-02"))
        with self.assertRaises(ValueError): identity("sub-001S0001_ses-20209999")

    def test_smri_uses_t1_date_and_excludes_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"freesurfer_session_global.csv").write_text("session_tag,Subject,T1_Study_Date,Diagnosis,Age,Days_Apart,eTIV\nsub-001S0001_ses-20200202,001_S_0001,2020-01-02,AD,90,31,1234\n")
            (root/"freesurfer_cortical_schaefer200.csv").write_text("session_tag,roi_index,ThickAvg\nsub-001S0001_ses-20200202,1,2.3\n")
            e=smri_events(root)[0]
            self.assertEqual(e.observed_at,"2020-01-02")
            self.assertEqual(e.values['roi.001.ThickAvg'],2.3)
            self.assertEqual(e.values['qc.regions_present'],1)
            self.assertFalse(any(k in str(e.values) for k in ('Diagnosis','Age','Days_Apart')))
            self.assertEqual(smri_events(root,{'002_S_9999'}),[])
            with (root/"freesurfer_cortical_schaefer200.csv").open('a') as f: f.write('sub-001S0001_ses-20200202,1,3.4\n')
            with self.assertRaises(ValueError): smri_events(root)

    @unittest.skipIf(np is None,'NumPy imaging extra required')
    def test_fc_valid_mask_and_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'destrieux148_subcort14';root.mkdir()
            n=162; matrix=np.eye(n);matrix[0,1]=matrix[1,0]=.4
            mask=np.zeros(n,dtype=bool);mask[:2]=True
            kwargs=dict(pearson_fc=matrix,partial_fc=matrix,valid_roi_mask=mask,
                        subject='sub-001S0001',session='ses-20200102',atlas=root.name,
                        roi_alff=np.ones(n),roi_falff=np.ones(n),roi_coverage=np.ones(n),
                        mean_fd=.1,max_fd=.3,pct_fd_gt_0_5mm=0,tr_s=3,n_volumes_clean=100)
            path=root/'sub-001S0001_ses-20200102.npz';np.savez(path,**kwargs)
            e=fc_events(root)[0]
            self.assertAlmostEqual(e.values['pearson_fc.mean'],.4)
            self.assertFalse(any(k.startswith('roi.003.') for k in e.values))
            kwargs['subject']='sub-002S9999';np.savez(path,**kwargs)
            with self.assertRaises(ValueError): fc_events(root)
            kwargs['subject']='sub-001S0001';matrix[0,1]=float('nan');np.savez(path,**kwargs)
            with self.assertRaises(ValueError): fc_events(root)
