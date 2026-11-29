import copy
import tempfile
import time
import unittest
from pathlib import Path
from agentic_ad import tools as T
from agentic_ad.contracts import Event
from agentic_ad.derived import derive
from agentic_ad.norms import Norms, build_norms, write_norms
from agentic_ad.planning import ChangeSummary, EvidenceAudit
from agentic_ad.predictors import GroupedBranch, NumericBranch
from agentic_ad.scenarios import synthetic_cohort

EVENTS = synthetic_cohort(30, decliners=(0,))
TRAIN = {f"synth-{n:03d}" for n in range(1, 30)}
NORMS = Norms(build_norms(EVENTS, TRAIN))

def history(patient, upto=None):
    items = [e for e in EVENTS if e.patient == patient and e.kind != "diagnosis"]
    cutoff = upto or max(e.available_at for e in items)
    return [e for e in EVENTS if e.patient == patient and e.available_at <= cutoff], cutoff

def run(name, patient="synth-000", norms=NORMS, **kw):
    hist, cutoff = history(patient)
    cls = getattr(T, T.REGISTRY[name].split(":")[1])
    return cls().run(hist, patient, cutoff, T.ToolContext(norms=norms), **kw)

class ToolContractTests(unittest.TestCase):
    def test_every_tool_returns_valid_small_fast_result(self):
        hist, cutoff = history("synth-000"); ids = {e.evidence_id for e in hist}
        for name, spec in T.REGISTRY.items():
            kw = {"target": "Hippocampus_L"} if name == "inspect_region" else {}
            start = time.perf_counter(); r = run(name, **kw)
            self.assertLess(time.perf_counter() - start, 0.5, name)
            self.assertIn(r["signal"], T.SIGNALS); self.assertIs(type(r["request_review"]), bool)
            self.assertTrue(set(r["evidence_ids"]) <= ids, name)
            self.assertEqual(r["salience"], len(r["findings"]))
    def test_tools_enforce_cutoff_and_patient(self):
        hist, cutoff = history("synth-000")
        with self.assertRaises(ValueError): T.CognitiveTrajectory().run(hist, "synth-000", "2018-01-02")
        with self.assertRaises(ValueError): T.CognitiveTrajectory().run(hist, "someone-else", cutoff)
    def test_unknown_target_rejected(self):
        with self.assertRaises(ValueError): run("dti_regional_profile", target="not_a_group")
    def test_no_norms_means_no_fabricated_z(self):
        r = run("dti_regional_profile", norms=Norms())
        self.assertEqual(r["signal"], "unknown"); self.assertIn("no_norms", r["warnings"])
        self.assertNotIn("group_adverse_z", r)

class ClinicalSignalTests(unittest.TestCase):
    def test_decliner_is_adverse_where_planted_and_control_is_not(self):
        r = run("dti_regional_profile")
        self.assertEqual(r["signal"], "adverse")
        self.assertTrue(any("medial_temporal" in f for f in r["findings"]))
        self.assertEqual(run("structural_atrophy")["signal"], "adverse")
        self.assertIn(run("dti_regional_profile", patient="synth-005")["signal"], ("benign", "indeterminate"))
    def test_cross_modality_concordance(self):
        self.assertEqual(run("cross_modality_concordance")["verdict"], "concordant_adverse")
        self.assertNotEqual(run("cross_modality_concordance", patient="synth-005")["verdict"], "concordant_adverse")
    def test_cognitive_trajectory_applies_thresholds(self):
        r = run("cognitive_trajectory")
        self.assertEqual(r["signal"], "adverse")
        self.assertTrue(any(f.startswith("MMSE worsened") or "MoCA worsened" in f for f in r["findings"]))
    def test_practice_effect_and_education_cutoff(self):
        mk = lambda i, day, v: Event("p", f"m{i}", day, day, "clinical", "assessment", {"MMSE.MMSCORE": v, "PTDEMOG.PTEDUCAT": 16.0, "NEUROBAT.LDELTOTAL": 8.0}, "s")
        hist = [mk(0, "2020-01-01", 29.0), mk(1, "2020-05-01", 29.0), mk(2, "2020-09-01", 30.0)]
        r = T.CognitiveProfile().run(hist, "p", "2020-10-01", T.ToolContext())
        self.assertTrue(any("practice" in f for f in r["findings"]))
        self.assertIn("education 16y", r["domains"]["memory"][0]["test"])
        self.assertTrue(r["domains"]["memory"][0]["below_cutoff"])      # 8 < 9 for >=16 years of education
    def test_one_noisy_test_is_a_finding_not_an_adverse_signal(self):
        mk = lambda i, day, v: Event("p", f"m{i}", day, day, "clinical", "assessment", {"NEUROBAT.LDELTOTAL": v}, "s")
        r = T.CognitiveTrajectory().run([mk(0, "2020-01-01", 13.0), mk(1, "2020-07-01", 9.0)], "p", "2020-08-01", T.ToolContext())
        self.assertTrue(r["findings"]); self.assertEqual(r["signal"], "indeterminate")
    def test_inspect_region_resolves_names(self):
        self.assertEqual(run("inspect_region", target="Hippocampus_L")["region"], "Hippocampus_L")
        self.assertIn("bad_target", run("inspect_region", target="nonsense")["warnings"])

class HeldOutFalsePositiveTests(unittest.TestCase):
    """Guard against hair-trigger rules: controls never seen by the norms must rarely be called adverse."""
    @classmethod
    def setUpClass(cls):
        cls.ev = synthetic_cohort(40, decliners=(0, 1, 2, 3, 4))
        cls.ctx = T.ToolContext(norms=Norms(build_norms(cls.ev, {f"synth-{n:03d}" for n in range(5, 25)})))
    def signal(self, patient, tool):
        items = [e for e in self.ev if e.patient == patient and e.kind != "diagnosis"]; cut = max(e.available_at for e in items)
        return tool().run([e for e in self.ev if e.patient == patient and e.available_at <= cut], patient, cut, self.ctx)["signal"]
    def test_controls_rarely_adverse_and_decliners_detected(self):
        limits = {T.StructuralAtrophy: 4, T.DtiRegionalProfile: 3, T.DtiChangeMap: 3, T.CognitiveTrajectory: 2, T.CrossModalityConcordance: 3}
        for tool, limit in limits.items():
            controls = sum(self.signal(f"synth-{n:03d}", tool) == "adverse" for n in range(25, 40))
            decliners = sum(self.signal(f"synth-{n:03d}", tool) == "adverse" for n in range(0, 5))
            self.assertLessEqual(controls, limit, tool.__name__); self.assertGreaterEqual(decliners, 4, tool.__name__)

class QualityTests(unittest.TestCase):
    def test_focal_extremes_are_not_qc_failure_but_diffuse_offset_is(self):
        self.assertFalse(run("dti_quality")["request_review"])
        hist, cutoff = history("synth-000"); last = [e for e in hist if e.modality == "dti"][-1]
        bad = Event(**{**last.dictionary(), "values": {k: v + .15 if k.endswith(".FA") else v for k, v in last.values.items()}})
        hist = [bad if e is last else e for e in hist]
        self.assertTrue(T.DtiQuality().run(hist, "synth-000", cutoff, T.ToolContext(norms=NORMS))["request_review"])
    def test_audit_looks_at_latest_scan_not_every_old_scan(self):
        old = Event("p", "d0", "2018-01-01", "2018-01-01", "dti", "derived_dti", {"qc.tract_available": 0}, "s")
        new = Event("p", "d1", "2020-01-01", "2020-01-01", "dti", "derived_dti", {"qc.tract_available": 1}, "s")
        self.assertFalse(EvidenceAudit().run([old, new], "p", "2020-02-01")["warnings"])
        self.assertTrue(EvidenceAudit().run([old], "p", "2020-02-01")["warnings"])

class DataUseTests(unittest.TestCase):
    def test_change_summary_ranks_groups_not_alphabetical_roi_keys(self):
        hist, cutoff = history("synth-000")
        r = ChangeSummary().run(hist, "synth-000", cutoff, T.ToolContext(norms=NORMS))
        dti = [c["feature"] for c in r["changes"] if c["feature"].startswith("dti.")]
        self.assertTrue(dti and all(f.startswith(("dti.grp.", "dti.grpt.")) for f in dti))
        self.assertTrue(any("medial_temporal" in f or "cingulate" in f for f in dti))
    def test_grouped_branch_is_much_smaller_and_past_only(self):
        hist, cutoff = history("synth-000")
        raw = NumericBranch("dti").features(hist, cutoff); grouped = GroupedBranch("dti").features(hist, cutoff)
        self.assertLess(len(grouped), len(raw) / 5)
        early = [e for e in hist if e.available_at <= "2018-06-01"]
        self.assertEqual(GroupedBranch("dti").features(early, "2018-06-01"), GroupedBranch("dti").features(early + [], "2018-06-01"))
    def test_derived_features_are_pure_per_event(self):
        v = {f"roi.{i:03d}.FA": .4 for i in range(1, 117)}
        self.assertEqual(derive("dti", v), derive("dti", copy.deepcopy(v)))
    def test_norms_reject_overlap_and_tampering(self):
        with self.assertRaises(ValueError): NORMS.assert_disjoint({"synth-001"})
        NORMS.assert_disjoint({"synth-000"})
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "n.json"; info = write_norms(build_norms(EVENTS, TRAIN), path)
            Norms.load(path)
            path.write_text(path.read_text().replace('"min_n": 20', '"min_n": 21'))
            with self.assertRaises(ValueError): Norms.load(path)
    def test_norms_use_only_cn_labelled_scans_of_training_subjects(self):
        self.assertNotIn("synth-000", NORMS.subjects)
        self.assertGreaterEqual(NORMS.data["cross"]["dti"]["grp.medial_temporal.FA"][0], 20)

if __name__ == "__main__": unittest.main()

@unittest.skipUnless(__import__("importlib").util.find_spec("sklearn"), "Requires optional train dependencies")
class ExplainTests(unittest.TestCase):
    def test_explain_reports_only_differences_and_nothing_without_a_previous_vector(self):
        from datetime import date, timedelta
        from agentic_ad.predictors import SklearnPredictor, features, train
        events, split = [], {"train": [], "validation": [], "test": []}
        for i in range(18):
            pid = f"e{i:02d}"; split[("train", "validation", "test")[i // 6]].append(pid); d = date(2020, 1, 1)
            events += [Event(pid, "m", d.isoformat(), d.isoformat(), "clinical", "assessment", {"MMSE.MMSCORE": float(30 - 8 * (i % 3))}, "s"),
                       Event(pid, "o", (d + timedelta(days=365)).isoformat(), (d + timedelta(days=365)).isoformat(), "clinical", "diagnosis", {"diagnosis": ("CN", "MCI", "AD")[i % 3]}, "s")]
        branches = [GroupedBranch("clinical")]
        with tempfile.TemporaryDirectory() as temp:
            train(events, branches, split, Path(temp) / "m.joblib"); model = SklearnPredictor(Path(temp) / "m.joblib")
        now = features([events[0]], "2020-02-01", branches)
        self.assertEqual(model.explain(now), [])
        before = {k: (v + 5 if k == "clinical.MMSE.MMSCORE" else v) for k, v in now.items()}
        self.assertEqual(model.explain(now, now), [])
        self.assertEqual(model.explain(now, before)[0]["feature"], "clinical.MMSE.MMSCORE")
