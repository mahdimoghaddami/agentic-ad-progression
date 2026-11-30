import copy
import json
import tempfile
import unittest
from pathlib import Path
from agentic_ad.cli import config_default
from agentic_ad.engine import replay
from agentic_ad.experts import scorecard, stance_conflicts
from agentic_ad.norms import build_norms, write_norms
from agentic_ad.scenarios import scenario, synthetic_cohort
from agentic_ad.store import read_log

CALLS = []

class Scripted:
    """Deterministic provider: options choose which role asks for which tool, stances, and messages."""
    def __init__(self, wants=None, stances=None, messages=None, **kwargs):
        self.wants, self.stances, self.messages = wants or {}, stances or {}, messages or {}
    def report(self, role, context):
        CALLS.append((role, context["stage"], copy.deepcopy(context)))
        ids = [e["id"] for e in context["evidence_index"]][-1:]
        results = context["tool_results"]
        want = self.wants.get(role, "none") if not results and context["stage"] == "independent" else "none"
        msgs = [{"to": m[0], "kind": m[1], "text": "check this", "evidence_ids": ids} for m in self.messages.get(role, [])] \
            if context["stage"] == "independent" else []
        out = {"summary": f"{role} {context['stage']}", "evidence_ids": ids, "concerns": [],
               "stance": self.stances.get(role, "stable") if not results else "progressing", "confidence": "high",
               "revision": "initial", "what_changed": "tool" if results else "",
               "next_check": {"tool": want, "target": ""}, "peer_messages": msgs}
        if context.get("predict_diagnosis"):
            out["predicted_diagnosis"] = "CN"
            out["probabilities"] = {"CN": 0.7, "MCI": 0.2, "AD": 0.1}
        return out, {"seconds": 0}
    def plan(self, context, schema): return {"action": "stop", "reason": "x", "evidence_ids": []}, {}

def config(**over):
    cfg = config_default(); cfg["provider"] = {"plugin": "test_experts:Scripted", "options": over.pop("options", {})}
    cfg["experts"] = {"neurologist": {"modalities": ["clinical"]}, "neuropsychologist": {"modalities": ["clinical"]}}
    cfg.update(peer_rounds=1, expert_checks=2, planning={"enabled": False}); cfg.update(over)
    return cfg

class ExpertLoopTests(unittest.TestCase):
    def setUp(self):
        CALLS.clear(); self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup); self.n = 0
    def run_case(self, cfg, events=None):
        self.n += 1; path = Path(self.temp.name) / f"r{self.n}.sqlite"
        result = replay(events or scenario("changing"), cfg, path); return result, read_log(path)
    def test_expert_updates_after_each_check_and_revision_is_logged(self):
        result, rows = self.run_case(config(options={"wants": {"neurologist": "cognitive_trajectory"}}))
        self.assertGreater(result["expert_checks"], 0)
        seq = [(r["kind"], r["payload"].get("stage") or r["payload"].get("tool")) for r in rows if r["day"] == "2020-06-01"
               and (r["kind"] in ("expert_check", "expert_revision") or (r["kind"] == "message" and r["payload"]["from"] == "neurologist"))]
        self.assertEqual([k for k, _ in seq[:3]], ["message", "expert_check", "message"])
        updates = [c for c in CALLS if c[0] == "neurologist" and c[1] == "check"]
        self.assertTrue(updates and updates[0][2]["tool_results"][0]["tool"] == "cognitive_trajectory")
        revision = next(r["payload"] for r in rows if r["kind"] == "expert_revision" and r["payload"]["stage"] == "check")
        self.assertTrue(revision["changed"])
    def test_check_budget_is_enforced(self):
        cfg = config(expert_checks=0, options={"wants": {"neurologist": "cognitive_trajectory"}})
        result, _ = self.run_case(cfg); self.assertEqual(result["expert_checks"], 0)
    def test_unavailable_tool_request_is_dropped_not_executed(self):
        result, _ = self.run_case(config(options={"wants": {"neurologist": "run_shell"}}))
        self.assertEqual(result["expert_checks"], 0); self.assertEqual(result["provider_errors"], 0)
    def test_quiet_check_skips_model_update(self):
        _, rows = self.run_case(config(options={"wants": {"neurologist": "diagnosis_history"}}), events=scenario("changing")[:2])
        self.assertTrue(any(r["kind"] == "expert_check_quiet" for r in rows))
        self.assertFalse(any(c[1] == "check" for c in CALLS))
    def test_peer_message_is_delivered_to_named_role_only(self):
        self.run_case(config(options={"messages": {"neurologist": [("neuropsychologist", "challenge")]}}))
        peer = [c for c in CALLS if c[1] == "peer_1" and c[2]["inbox"]]
        self.assertTrue(peer and all(c[0] == "neuropsychologist" and c[2]["inbox"][0]["from"] == "neurologist" for c in peer))
        self.assertFalse(any(c[2]["inbox"] for c in CALLS if c[0] == "neurologist" and c[1] == "peer_1"))
    def test_message_to_unknown_role_is_dropped(self):
        result, rows = self.run_case(config(options={"messages": {"neurologist": [("ghost", "share")]}}))
        self.assertEqual(result["provider_errors"], 0); self.assertFalse(any(r["kind"] == "peer_message" for r in rows))
    def test_stance_disagreement_is_logged_in_validation_flags(self):
        opts = {"stances": {"neurologist": "progressing", "neuropsychologist": "stable"}}
        _, rows = self.run_case(config(options=opts))
        first = next(r["payload"] for r in rows if r["kind"] == "forecast")
        self.assertIn("Specialist disagreement", first["validation_flags"])
    def test_scorecard_logged_before_diagnosis_is_revealed(self):
        _, rows = self.run_case(config())
        card = next(r for r in rows if r["kind"] == "expert_scorecard")
        reveal = next(r["seq"] for r in rows if r["kind"] == "reveal" and r["payload"]["evidence_id"] == "dx1")
        self.assertLess(card["seq"], reveal)
        self.assertEqual(card["payload"]["neurologist"]["truth_stance"], "progressing")
    def test_future_diagnosis_does_not_change_earlier_expert_state(self):
        events = scenario("changing"); alt = copy.deepcopy(events)
        alt[-1] = type(events[-1])(**{**events[-1].dictionary(), "values": {"diagnosis": "AD"}})
        cfg = config(options={"wants": {"neurologist": "cognitive_trajectory"}})
        _, a = self.run_case(cfg, events); _, b = self.run_case(cfg, alt)
        pick = lambda rows: [r["payload"] for r in rows if r["kind"] in ("forecast", "expert_check") and r["day"] < "2020-12-01"]
        self.assertEqual(pick(a), pick(b))
    def test_scorecard_and_conflict_helpers(self):
        log = {"a": [{"stance": "stable", "stage": "independent"}, {"stance": "progressing", "stage": "check"}]}
        card = scorecard(log, "CN", "MCI")["a"]
        self.assertTrue(card["final_correct"]); self.assertFalse(card["first_correct"]); self.assertEqual(card["checks_used"], 1)
        self.assertIsNone(scorecard(log, None, "MCI")["a"]["final_correct"])
        self.assertEqual(stance_conflicts({"a": {"stance": "progressing", "confidence": "low"}, "b": {"stance": "stable", "confidence": "high"}}), [])

class RealisticScaleTests(unittest.TestCase):
    def test_contexts_stay_small_and_norms_must_be_disjoint(self):
        events = synthetic_cohort(30, decliners=(0,)); test = [e for e in events if e.patient == "synth-000"]
        train = {f"synth-{n:03d}" for n in range(1, 30)}
        with tempfile.TemporaryDirectory() as temp:
            norms = Path(temp) / "n.json"; write_norms(build_norms(events, train), norms)
            cfg = config_default(); cfg["provider"] = {"plugin": "test_experts:Scripted", "options": {"wants": {"radiologist": "dti_change_map"}}}
            cfg["branches"]["smri"] = {"plugin": "agentic_ad.predictors:NumericBranch"}
            cfg["experts"] = {"neurologist": {"modalities": ["clinical"]}, "radiologist": {"modalities": ["smri", "dti"]},
                              "imaging_technologist": {"modalities": ["dti", "smri"]}}
            cfg.update(norms=str(norms), expert_checks=2, planning={"enabled": True, "max_steps": 2, "mode": "rules"})
            CALLS.clear(); result = replay(test, cfg, Path(temp) / "a.sqlite")
            self.assertEqual(result["provider_errors"], 0); self.assertGreater(result["expert_checks"], 0)
            self.assertLess(max(len(json.dumps(c[2])) for c in CALLS), 24000)
            with self.assertRaises(ValueError):
                replay([e for e in events if e.patient == "synth-001"], cfg, Path(temp) / "b.sqlite")

    def test_lead_all_tools_gives_single_agent_full_deterministic_briefs(self):
        from agentic_ad.experts import Toolbox
        cfg = config_default()
        cfg["branches"]["smri"] = {"plugin": "agentic_ad.predictors:NumericBranch", "enabled": True}
        cfg["branches"]["fc"] = {"plugin": "agentic_ad.predictors:NumericBranch", "enabled": True}
        cfg["experts"] = {}
        cfg["lead_all_tools"] = True
        tb = Toolbox(cfg)
        briefs = tb.brief_names("lead")
        for expected in ("diagnosis_history", "cognitive_profile", "cognitive_trajectory",
                         "structural_atrophy", "dti_regional_profile", "dti_quality",
                         "fc_summary", "temporal_alignment", "cross_modality_concordance"):
            self.assertIn(expected, briefs)
        ptools = tb.planning_tools(has_predictor=False)
        self.assertIn("structural_atrophy", ptools)
        self.assertNotIn("model_drivers", ptools)

if __name__ == "__main__": unittest.main()
