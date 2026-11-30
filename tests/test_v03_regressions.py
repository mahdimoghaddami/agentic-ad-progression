import copy
import json
import tempfile
import unittest
from pathlib import Path
from agentic_ad.contracts import Event
from agentic_ad.tools import ToolContext, CognitiveTrajectory, CrossModalityConcordance, DtiChangeMap, DtiRegionalProfile, StructuralAtrophy, FcSummary, InspectRegion
from agentic_ad.norms import Norms, build_norms
from agentic_ad.context import bounded_context
from agentic_ad.derived import derive
from agentic_ad.regions import LABELS
from agentic_ad.planning import EvidenceAudit
from agentic_ad.cli import config_default
from agentic_ad.engine import replay
from agentic_ad.store import read_log
from agentic_ad.evaluation import evaluate

def ev(i, day, modality, values, available=None, kind="assessment"):
    return Event("p",i,day,available or day,modality,kind,values,"test")

class RegressionTests(unittest.TestCase):
    def test_single_visit_cannot_establish_stable_trajectory(self):
        h=[ev('m','2020-01-01','clinical',{'MMSE.MMSCORE':29})]
        self.assertEqual(CognitiveTrajectory().run(h,'p','2020-01-01')['signal'],'unknown')

    def test_cross_modality_requires_two_modalities(self):
        h=[ev('m0','2020-01-01','clinical',{'MMSE.MMSCORE':29,'MOCA.MOCA':28}),ev('m1','2021-01-01','clinical',{'MMSE.MMSCORE':29,'MOCA.MOCA':28})]
        self.assertEqual(CrossModalityConcordance().run(h,'p','2021-01-01')['verdict'],'insufficient')

    def test_missing_prior_dti_scalar_does_not_crash_change_map(self):
        h=[ev('d0','2020-01-01','dti',{'roi.001.FA':.4}),ev('d1','2021-01-01','dti',{'roi.001.FA':.3,'roi.002.MD':.001})]
        norms=Norms({'cross':{'dti':{'roi.002.MD':[20,.001,.0001]}},'change_per_year':{'dti':{'roi.002.MD':[20,0,.0001]}},'subjects':[]})
        r=DtiChangeMap().run(h,'p','2021-01-01',ToolContext(norms))
        self.assertIsInstance(r,dict)

    def test_custom_atlas_changes_group_means(self):
        labels=dict(LABELS);labels[1],labels[37]=labels[37],labels[1]
        v={f'roi.{i:03d}.FA':float(i) for i in range(1,117)}
        self.assertNotEqual(derive('dti',v)['grp.medial_temporal.FA'],derive('dti',v,labels)['grp.medial_temporal.FA'])

    def test_unverified_atlas_withholds_names_but_exposes_numeric_measurements(self):
        h=[ev('d','2020-01-01','dti',{'roi.037.FA':.4})]
        ctx=ToolContext(atlas_verified=False)
        r=DtiRegionalProfile().run(h,'p','2020-01-01',ctx)
        self.assertEqual(r['scalar_means']['FA'],.4)
        self.assertIn('unverified_aal_mapping',r['warnings'])
        r=InspectRegion().run(h,'p','2020-01-01',ctx,'37')
        self.assertEqual(r['region'],'ROI_037')

    def test_absent_structural_volumes_explicit(self):
        h=[ev('s','2020-01-01','smri',{'global.eTIV':1500000,'global.BrainSegVol':1000000})]
        r=StructuralAtrophy().run(h,'p','2020-01-01')
        self.assertIn('missing_measurement:hippocampus',r['warnings'])
        self.assertNotIn('hippocampus',r['measures'])

    def test_missing_fc_qc_not_acceptable(self):
        h=[ev('f','2020-01-01','fc',{'pearson_fc.mean':.2})]
        r=FcSummary().run(h,'p','2020-01-01')
        self.assertIn('QC incomplete',r['summary'])

    def test_norms_do_not_assign_later_dx_to_earlier_observation(self):
        h=[ev('m0','2020-01-01','clinical',{'x':1},available='2022-01-01'),ev('m1','2020-02-01','clinical',{'x':2},available='2022-02-01'),ev('dx','2021-01-01','clinical',{'diagnosis':'CN'},kind='diagnosis')]
        self.assertEqual(build_norms(h,{'p'},min_n=2)['cross'],{})

    def test_norm_split_overlap_and_bad_sample_count(self):
        with self.assertRaises(ValueError):Norms({'cross':{},'subjects':['p']}).assert_disjoint({'p'})
        with self.assertRaises(ValueError):build_norms([],{'p'},min_n=1)

    def test_new_clinical_table_does_not_hide_stale_other_instrument(self):
        h=[ev('MMSE:1','2018-01-01','clinical',{'MMSE.MMSCORE':25}),ev('FAQ:1','2021-01-01','clinical',{'FAQ.FAQTOTAL':2})]
        r=EvidenceAudit().run(h,'p','2021-01-01')
        self.assertTrue(any('MMSE:1' in w for w in r['warnings']))

    def test_context_is_bounded_and_compaction_disclosed(self):
        c={'brief':{'tool':{'summary':'current measurement','signal':'adverse'}},'stance_history':[{'stance':'stable','text':'x'*1000}]*1000,'memory':[{'summary':'y'*1000}]*1000}
        r=bounded_context(c)
        self.assertLessEqual(len(json.dumps(r)),18000)
        self.assertIn('context_compaction',r)
        self.assertEqual(r['brief'],c['brief'])
        self.assertEqual(len(c['memory']),1000)

    def test_brief_tools_counted_and_logged_without_model(self):
        cfg=config_default();cfg['expert_checks']=1
        h=[ev('dx','2020-01-01','clinical',{'diagnosis':'CN'},kind='diagnosis'),ev('m','2020-02-01','clinical',{'MMSE.MMSCORE':26}),ev('dx1','2021-01-01','clinical',{'diagnosis':'MCI'},kind='diagnosis')]
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'r.sqlite';res=replay(h,cfg,path);metrics=evaluate(path)
            rows=read_log(path)
        self.assertEqual(res['provider_errors'],0)
        self.assertTrue(metrics['workflow']['brief_tools'])
        self.assertTrue(all(r['payload']['context_characters']<=18000 for r in rows if r['kind']=='message'))
        self.assertTrue(all(r['seq']<next(x['seq'] for x in rows if x['kind']=='reveal' and x['payload']['evidence_id']=='dx1') for r in rows if r['kind']=='expert_scorecard'))

    def test_smri_scanner_metadata_is_allowlisted_without_imaging_diagnosis(self):
        from agentic_ad.imaging import smri_events
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'freesurfer_session_global.csv').write_text('session_tag,Subject,T1_Study_Date,Diagnosis,ScannerManufacturer,ScannerModel,MagneticFieldStrength,MRIProtocolPhase,eTIV\nsub-001S0001_ses-20200101,001_S_0001,2020-01-01,AD,Vendor,Model,3,ADNI2,1500000\n')
            (root/'freesurfer_cortical_schaefer200.csv').write_text('session_tag,roi_index,ThickAvg\nsub-001S0001_ses-20200101,1,2.3\n')
            e=smri_events(root)[0]
        self.assertEqual(e.values['qc.scanner_manufacturer'],'Vendor')
        self.assertEqual(e.values['qc.field_strength_t'],3)
        self.assertFalse(any('diagnosis' in k.lower() for k in e.values))

    def test_tool_schema_pairs_each_tool_with_its_targets(self):
        from agentic_ad.contracts import report_schema
        schema=report_schema(['cognitive_trajectory'],[],{'cognitive_trajectory':['','MMSE.MMSCORE','MOCA.MOCA']})
        choices=schema['properties']['next_check']['anyOf']
        self.assertEqual(choices[0]['properties']['tool']['const'],'cognitive_trajectory')
        self.assertNotIn('MMSE.MMSCORE, MOCA.MOCA',choices[0]['properties']['target']['enum'])
        self.assertEqual(choices[-1]['properties']['target']['enum'],[''])

    def test_single_visit_does_not_present_change_threshold_as_cutoff(self):
        h=[ev('m','2020-01-01','clinical',{'MMSE.MMSCORE':26})]
        row=CognitiveTrajectory().run(h,'p','2020-01-01')['tests'][0]
        self.assertNotIn('threshold_heuristic',row)
        self.assertNotIn('change_threshold_heuristic',row)
        self.assertIn('change_status',row)

    def test_new_evidence_contradiction_adds_concern(self):
        cfg=config_default();cfg.update(peer_rounds=0,expert_checks=0)
        cfg['provider']={'plugin':'test_v03_regressions:MisleadingProvider'}
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'run.sqlite'
            replay([ev('m','2020-01-01','clinical',{'MMSE.MMSCORE':26})],cfg,path)
            rows=read_log(path)
        lead=next(r['payload']['lead_report'] for r in rows if r['kind']=='forecast')
        self.assertTrue(any('no new evidence' in c.lower() for c in lead['concerns']))

    def test_memory_off_does_not_reintroduce_prior_day_stances(self):
        CAPTURED.clear()
        cfg=config_default();cfg.update(memory=False,reflection=False,peer_rounds=0,expert_checks=0)
        cfg['provider']={'plugin':'test_v03_regressions:CapturingProvider'}
        h=[ev('m0','2020-01-01','clinical',{'MMSE.MMSCORE':26}),ev('m1','2021-01-01','clinical',{'MMSE.MMSCORE':25})]
        with tempfile.TemporaryDirectory() as tmp:replay(h,cfg,Path(tmp)/'run.sqlite')
        self.assertTrue(CAPTURED)
        for c in CAPTURED:
            self.assertEqual(c['memory'],[])
            self.assertTrue(all(x['day']==c['current_update_date'] for x in c['stance_history']))

from agentic_ad.providers import MockProvider
class MisleadingProvider(MockProvider):
    def report(self,role,context):
        report,usage=super().report(role,context)
        report['summary']='No new evidence.'
        return report,usage

CAPTURED=[]
class CapturingProvider(MockProvider):
    def report(self,role,context):
        CAPTURED.append(copy.deepcopy(context))
        return super().report(role,context)
