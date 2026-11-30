import copy
import tempfile
import unittest
from pathlib import Path
from agentic_ad.contracts import Event
from agentic_ad.cli import config_default
from agentic_ad.engine import replay
from agentic_ad.planning import replan, EvidenceAudit, ChangeSummary
from agentic_ad.providers import MockProvider
from agentic_ad.scenarios import scenario
from agentic_ad.store import read_log
from agentic_ad.trace import export_trace

class ScriptedPlanner:
    def __init__(self, actions): self.actions, self.contexts = list(actions), []
    def plan(self, context, schema):
        self.contexts.append(copy.deepcopy(context))
        decision = self.actions.pop(0)
        if isinstance(decision, str): decision = {"action": decision, "reason": "Test action", "evidence_ids": []}
        return decision, {"seconds": 0}

class FakeFutureTool:
    description = "Invalid test tool"
    def run(self, history, patient, cutoff):
        return {"evidence_ids": ["future"]}

class ResultDependentPlanner:
    def plan(self, context, schema):
        if not context["tool_results"]: action = "audit_evidence"
        elif len(context["tool_results"]) == 1 and context["tool_results"][0]["result"]["has_warnings"]:
            action = "consult_neurologist"
        else: action = "stop"
        return {"action": action, "reason": "Choose next action from the observed tool result.", "evidence_ids": []}, {}

class PlanningTests(unittest.TestCase):
    def setUp(self):
        self.events = scenario("changing")[:5]
        self.logs = []
        self.reports = {"neurologist": {"summary": "clinical report", "evidence_ids": [], "concerns": []}}
    def run_plan(self, actions, config=None):
        provider = ScriptedPlanner(actions)
        def consult(role, results):
            return {"summary": "Rechecked with tool results", "evidence_ids": ["mmse1"], "concerns": []}
        result = replan(provider, config or {"max_steps": 2}, self.events, "synthetic-changing", "2020-06-01",
                        self.reports, [], None, consult, lambda k, p: self.logs.append((k, p)))
        return result, provider
    def test_replanning_observes_actual_tool_results(self):
        result, provider = self.run_plan(["audit_evidence", "summarize_changes", "stop"])
        self.assertEqual(result["executed"], 2)
        self.assertEqual(result["stop_reason"], "model_stop")
        observed = provider.contexts[1]["tool_results"][0]["result"]["warnings"]
        self.assertIn("dti1: tract data unavailable", observed)
        changes = result["results"][1]["result"]["changes"]
        self.assertEqual(next(x["delta"] for x in changes if x["feature"] == "clinical.MMSE.MMSCORE"), -4)
    def test_repeat_action_rejected(self):
        result, _ = self.run_plan(["audit_evidence", "audit_evidence"])
        self.assertEqual(result["stop_reason"], "planning_error")
        self.assertEqual(result["executed"], 1)
    def test_unknown_tool_never_executes(self):
        result, _ = self.run_plan(["run_shell"])
        self.assertEqual(result["executed"], 0)
        self.assertEqual(result["stop_reason"], "planning_error")
    def test_budget_cannot_be_exceeded(self):
        result, _ = self.run_plan(["audit_evidence", "summarize_changes"], {"max_steps": 1})
        self.assertEqual(result["executed"], 1)
        self.assertEqual(result["stop_reason"], "budget_exhausted")
    def test_future_citation_rejected(self):
        result, _ = self.run_plan([{"action": "stop", "reason": "test", "evidence_ids": ["dx1"]}])
        self.assertEqual(result["stop_reason"], "planning_error")
    def test_specialist_recheck_executes(self):
        result, _ = self.run_plan(["consult_neurologist", "stop"])
        self.assertEqual(result["executed"], 1)
        self.assertEqual(self.reports["neurologist"]["summary"], "Rechecked with tool results")
    def test_inactive_specialist_unavailable(self):
        result, _ = self.run_plan(["consult_pet_specialist"])
        self.assertEqual(result["executed"], 0)
    def test_tool_future_citation_rejected(self):
        result, _ = self.run_plan(["bad"], {"max_steps": 1, "tools": {"bad": {"plugin": "test_planning:FakeFutureTool"}}})
        self.assertEqual(result["stop_reason"], "tool_error")
    def test_tools_enforce_cutoff_and_patient(self):
        for tool in (EvidenceAudit(), ChangeSummary()):
            with self.assertRaises(ValueError): tool.run(scenario("changing"), "synthetic-changing", "2020-06-01")
            with self.assertRaises(ValueError): tool.run(self.events, "other", "2020-06-01")
    def test_empty_history_is_not_fabricated_change(self):
        result = ChangeSummary().run([], "p", "2020-01-01")
        self.assertEqual(result["changes"], [])
    def test_zero_budget_stops_without_tools(self):
        result, _ = self.run_plan(["stop"], {"max_steps": 0})
        self.assertEqual(result["executed"], 0)
    def test_invalid_budget_rejected(self):
        with self.assertRaises(ValueError): self.run_plan(["stop"], {"max_steps": -1})
    def test_disabled_tool_is_not_available(self):
        result, _ = self.run_plan(["audit_evidence"], {"max_steps": 2, "tools": {
            "audit_evidence": {"plugin": "agentic_ad.planning:EvidenceAudit", "enabled": False}}})
        self.assertEqual(result["executed"], 0)
    def test_next_action_depends_on_returned_result(self):
        decisions = []
        for missing in (False, True):
            history = [Event("p", "dti", "2020-01-01", "2020-01-01", "dti", "derived_dti",
                             {"qc.tract_available": int(not missing)}, "synthetic")]
            result = replan(ResultDependentPlanner(), {"max_steps": 2}, history, "p", "2020-01-01",
                copy.deepcopy(self.reports), [], None,
                lambda role, results: {"summary": "recheck", "evidence_ids": [], "concerns": []},
                lambda *args: None)
            decisions.append([x["action"] for x in result["actions"]])
        self.assertEqual(decisions[0], ["audit_evidence", "stop"])
        self.assertEqual(decisions[1], ["audit_evidence", "consult_neurologist", "stop"])
    def test_planner_cannot_rewrite_explicit_predictor_probabilities(self):
        with tempfile.TemporaryDirectory() as temp:
            outputs = []
            for enabled in (False, True):
                cfg = config_default(); cfg["planning"] = {"enabled": enabled, "max_steps": 2}
                cfg["predictor"] = {"plugin": "agentic_ad.predictors:DemoPredictor"}; cfg["allow_demo"] = True
                path = Path(temp)/f"{enabled}.sqlite"
                replay(scenario("changing"), cfg, path)
                outputs.append([r["payload"]["probabilities"] for r in read_log(path) if r["kind"] == "forecast"])
            self.assertEqual(*outputs)
    def test_no_llm_runs_no_planner(self):
        cfg = config_default(); cfg.update(use_llm=False, planning={"enabled": True, "max_steps": 2},
                                           predictor={"plugin": "agentic_ad.predictors:DemoPredictor"}, allow_demo=True)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"run.sqlite"
            result = replay(scenario("changing"), cfg, path)
            self.assertEqual(result["tool_executions"], 0)
            self.assertFalse(any(r["kind"] == "plan_decision" for r in read_log(path)))
    def test_mandatory_qc_audit_runs_and_logs_warnings(self):
        cfg = config_default(); cfg.update(use_llm=False, planning={"enabled": False},
                                           predictor={"plugin": "agentic_ad.predictors:DemoPredictor"}, allow_demo=True)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"run.sqlite"
            replay(scenario("changing"), cfg, path)
            rows = read_log(path)
            audit = next(r["payload"] for r in rows if r["kind"] == "input_audit" and r["day"] == "2020-06-01")
            forecast = next(r["payload"] for r in rows if r["kind"] == "forecast" and r["day"] == "2020-06-01")
            self.assertIn("dti1: tract data unavailable", audit["warnings"])
            self.assertIn("Input audit warnings", forecast["validation_flags"])
    def test_explicit_rule_planner_works_with_mock_reports(self):
        cfg = config_default(); cfg["planning"] = {"enabled": True, "mode": "rules", "max_steps": 2}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"run.sqlite"
            replay(scenario("changing"), cfg, path)
            stops = [r["payload"]["stop_reason"] for r in read_log(path) if r["kind"] == "plan_complete"]
            self.assertEqual(stops, ["rule_stop"]*3)
    def test_planning_replay_and_trace_score_before_reveal(self):
        cfg = config_default(); cfg["planning"] = {"enabled": True, "max_steps": 2}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"run.sqlite"
            result = replay(scenario("changing"), cfg, path)
            self.assertEqual(result["tool_executions"], 6)
            rows = read_log(path)
            scores = [r["seq"] for r in rows if r["kind"] == "score"]
            diagnosis = next(r["seq"] for r in rows if r["kind"] == "reveal" and r["payload"]["evidence_id"] == "dx1")
            self.assertLess(max(scores), diagnosis)
            exported = export_trace(path, Path(temp)/"trace")
            self.assertEqual(exported["batches"], 3)
            self.assertTrue(exported["complete"])
            self.assertTrue((Path(temp)/"trace"/"timeline.csv").is_file())

if __name__ == "__main__": unittest.main()
