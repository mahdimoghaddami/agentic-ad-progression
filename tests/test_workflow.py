import copy
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from agentic_ad.cli import config_default, demo_events
from agentic_ad.contracts import Event, validate_report
from agentic_ad.engine import replay
from agentic_ad.store import read_log, Store
from agentic_ad.evaluation import evaluate

class InvalidProvider:
    def __init__(self, **kwargs): pass
    def report(self, role, context):
        return {"summary": "unsupported", "evidence_ids": ["future_record"], "concerns": []}, {}

class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.config = config_default()
    def run_case(self, events=None, config=None, name="run"):
        path = self.path/f"{name}.sqlite"
        replay(events or demo_events(), config or self.config, path)
        return read_log(path)
    def test_score_before_reveal_and_reflect(self):
        rows = self.run_case()
        scores = [r["seq"] for r in rows if r["kind"] == "score"]
        reveal = next(r["seq"] for r in rows if r["kind"] == "reveal" and r["payload"]["evidence_id"] == "dx1")
        reflection = [r["seq"] for r in rows if r["kind"] == "message" and r["payload"]["stage"] == "reflection"]
        self.assertEqual(len(scores), 3)
        self.assertLess(max(scores), reveal)
        self.assertLess(reveal, min(reflection))
        self.assertEqual(sum(r["kind"] == "unverified" for r in rows), 1)
    def test_future_does_not_change_earlier_forecasts(self):
        first = self.run_case(name="one")
        events = demo_events()
        e = events[-1]; events[-1] = Event(**{**e.dictionary(), "values": {"diagnosis": "AD"}})
        second = self.run_case(events, name="two")
        get = lambda rows: [r["payload"] for r in rows if r["kind"] == "forecast" and r["day"] < "2021-01-01"]
        self.assertEqual(get(first), get(second))
    def test_same_day_evidence_not_used_for_target(self):
        events = demo_events()+[Event("synthetic-001", "same-day", "2021-01-01", "2021-01-01", "clinical", "assessment", {"x": 99}, "synthetic")]
        rows = self.run_case(events)
        prior = [r for r in rows if r["kind"] == "forecast" and r["day"] < "2021-01-01"]
        self.assertTrue(all("same-day" not in r["payload"]["evidence_ids"] for r in prior))
        scores = [r["payload"] for r in rows if r["kind"] == "score"]
        self.assertEqual(sum(s["primary"] for s in scores), 1)
    def test_patient_isolation(self):
        events = demo_events()
        twin = [Event(**{**e.dictionary(), "patient": "synthetic-002"}) for e in events]
        rows = self.run_case(events+twin)
        forecasts = [r for r in rows if r["kind"] == "forecast"]
        a = [r["payload"]["probabilities"] for r in forecasts if r["patient"] == "synthetic-001"]
        b = [r["payload"]["probabilities"] for r in forecasts if r["patient"] == "synthetic-002"]
        self.assertEqual(a, b)
    def test_immutable(self):
        self.run_case()
        db = sqlite3.connect(self.path/"run.sqlite")
        try:
            with self.assertRaises(sqlite3.IntegrityError): db.execute("DELETE FROM log")
            with self.assertRaises(sqlite3.IntegrityError): db.execute("UPDATE log SET payload='{}'")
        finally: db.close()
        with self.assertRaises(FileExistsError): Store(self.path/"run.sqlite")
    def test_disabled_dti_never_reaches_reports(self):
        cfg = copy.deepcopy(self.config); cfg["branches"]["dti"]["enabled"] = False
        rows = self.run_case(config=cfg)
        self.assertFalse(any(r["kind"] == "reveal" and r["payload"]["modality"] == "dti" for r in rows))
    def test_unknown_citation_rejected(self):
        with self.assertRaises(ValueError):
            validate_report({"summary": "x", "evidence_ids": ["future"], "concerns": []}, {"past"})
    def test_provider_failure_is_visible_and_uses_fallback(self):
        cfg = copy.deepcopy(self.config)
        cfg["provider"] = {"plugin": "test_workflow:InvalidProvider"}
        rows = self.run_case(config=cfg)
        self.assertGreater(rows[-1]["payload"]["provider_errors"], 0)
        forecasts = [r["payload"] for r in rows if r["kind"] == "forecast"]
        self.assertTrue(all(abs(sum(f["probabilities"]) - 1.0) < 1e-6 for f in forecasts))
    def test_duplicate_diagnosis_requires_resolution(self):
        events = demo_events()
        events.append(Event(**{**events[-1].dictionary(), "evidence_id": "dx_duplicate"}))
        with self.assertRaises(ValueError): self.run_case(events)
    def test_no_llm_baseline_makes_no_calls(self):
        cfg = copy.deepcopy(self.config); cfg["use_llm"] = False
        cfg["predictor"] = {"plugin": "agentic_ad.predictors:DemoPredictor"}; cfg["allow_demo"] = True
        rows = self.run_case(config=cfg)
        self.assertFalse(any(r["kind"] == "message" for r in rows))
    def test_missing_target_class_metric_not_misleading(self):
        self.run_case()
        metrics = evaluate(self.path/"run.sqlite")
        self.assertIsNone(metrics["last_per_episode"]["balanced_accuracy"])
    def test_option_a_lead_prediction_stored_on_forecast(self):
        rows = self.run_case()
        forecasts = [r["payload"] for r in rows if r["kind"] == "forecast"]
        self.assertTrue(forecasts)
        self.assertTrue(all(f["predicted"] in ("CN", "MCI", "AD") for f in forecasts))
        self.assertEqual(forecasts[0]["model_status"], "AGENTIC_LLM_NEXT_DX")
    def test_forecast_days_reveals_all_events_and_reflects_on_diagnosis(self):
        cfg = copy.deepcopy(self.config)
        cfg["forecast_days"] = {"synthetic-001": ["2020-03-01"]}
        rows = self.run_case(config=cfg)
        reveals = [r["payload"]["evidence_id"] for r in rows if r["kind"] == "reveal"]
        self.assertEqual(set(reveals), {"dx0", "dti0", "mmse0", "dx1"})
        forecasts = [r for r in rows if r["kind"] == "forecast"]
        self.assertEqual([f["day"] for f in forecasts], ["2020-03-01"])
        scores = [r for r in rows if r["kind"] == "score"]
        self.assertEqual(len(scores), 1)
        self.assertEqual(scores[0]["day"], "2021-01-01")
        reflections = [r for r in rows if r["kind"] == "message" and r["payload"]["stage"] == "reflection"]
        self.assertTrue(reflections)
        msgs = [r["payload"]["from"] for r in rows if r["kind"] == "message" and r["day"] == "2020-03-01"]
        self.assertIn("imaging_technologist", msgs)
    def test_forecast_days_runs_forecast_only_update_when_modality_disabled(self):
        cfg = copy.deepcopy(self.config)
        cfg["branches"]["dti"]["enabled"] = False
        cfg["experts"] = {k: v for k, v in cfg["experts"].items() if "dti" not in v.get("modalities", [])}
        # 2020-03-01 only has a dti event in demo_events(); the engine must still execute a forecast-only update on 2020-03-01.
        cfg["forecast_days"] = {"synthetic-001": ["2020-03-01"]}
        rows = self.run_case(config=cfg)
        self.assertFalse(any(r["kind"] == "reveal" and r["payload"]["modality"] == "dti" for r in rows))
        forecasts = [r for r in rows if r["kind"] == "forecast"]
        self.assertEqual([f["day"] for f in forecasts], ["2020-03-01"])
        scores = [r for r in rows if r["kind"] == "score"]
        self.assertEqual(len(scores), 1)
        self.assertEqual(scores[0]["payload"]["issued_at"], "2020-03-01")

    def test_availability_cannot_precede_observation(self):
        with self.assertRaises(ValueError):
            Event("p", "e", "2020-02-01", "2020-01-01", "dti", "derived_dti", {}, "synthetic")

if __name__ == "__main__": unittest.main()
