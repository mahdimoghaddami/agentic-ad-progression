from collections import defaultdict
from itertools import groupby
import copy
import math
from pathlib import Path
from .contracts import CLASSES, digest, load_plugin, probabilities, validate_report
from .predictors import features
from .store import Store
from .planning import replan, RulePlanner, EvidenceAudit

def batches(events):
    ordered = sorted(events, key=lambda e: (e.patient, e.available_at, e.evidence_id))
    for (patient, day), group in groupby(ordered, key=lambda e: (e.patient, e.available_at)):
        batch = list(group)
        diagnoses = [e for e in batch if e.kind == "diagnosis"]
        if len(diagnoses) > 1:
            raise ValueError(f"Multiple diagnosis records for {patient} on {day}; resolve explicitly before replay")
        yield patient, day, batch

def make_branches(config):
    return [load_plugin(b["plugin"], modality=name, **b.get("options", {}))
            for name, b in config["branches"].items() if b.get("enabled", True)]

def eligible_events(events, config):
    enabled = {k for k, v in config["branches"].items() if v.get("enabled", True)}
    return [e for e in events if e.modality in enabled or e.kind == "diagnosis"]

def replay(events, config, output):
    if not 0 <= config.get("peer_rounds", 0) <= 2: raise ValueError("peer_rounds must be 0..2")
    if config.get("planning", {}).get("mode", "llm") not in ("llm", "rules"):
        raise ValueError("Planning mode must be llm or rules")
    if len({(e.patient, e.evidence_id) for e in events}) != len(events): raise ValueError("Duplicate evidence")
    if not config.get("allow_demo", False) and config["predictor"]["plugin"].endswith(":DemoPredictor"):
        raise ValueError("Demo predictor requires allow_demo=true; never use it for research results")
    filtered = eligible_events(events, config)
    schedule = list(batches(filtered))  # Validate all same-day conflicts before any inference.
    predictor = load_plugin(config["predictor"]["plugin"], **config["predictor"].get("options", {}))
    if hasattr(predictor, "artifact"):
        split = config.get("evaluation_split", "test")
        allowed = set(predictor.artifact["split"][split])
        if not {e.patient for e in filtered} <= allowed:
            raise ValueError(f"Replay patients not confined to artifact's {split} split")
    provider = load_plugin(config["provider"]["plugin"], **config["provider"].get("options", {}))
    branches = make_branches(config)
    store = Store(output)
    store.add("run", "", "", {"config": config, "config_hash": digest(config),
              "source_hash": digest({p.name: p.read_text(encoding="utf-8") for p in Path(__file__).parent.glob("*.py")}),
              "events_hash": digest([e.dictionary() for e in events]),
              "predictor_hash": predictor.fingerprint, "status": predictor.status,
              "policy": "daily batches; score before entire diagnosis batch is revealed"})
    states = {}
    total_forecasts = total_scores = errors = 0
    planning_errors = tool_executions = 0
    planning_stop_counts = defaultdict(int)
    reviewed_forecasts = 0

    def call(role, stage, state, patient, day, peers=None, outcome=None, tool_results=None):
        nonlocal errors
        # Each call gets a serialized snapshot, not a reference to a changing shared state.
        history = state["history"]
        scope = config.get("experts", {}).get(role, {}).get("modalities")
        evidence = [e.dictionary() for e in history if scope is None or e.modality in scope or e.kind == "diagnosis"]
        # Models consume full numeric features. LLMs get explicitly labeled deterministic summaries.
        for e in evidence:
            if e["modality"] in ("fc", "smri"):
                original = e["values"]
                summary = {k: v for k, v in original.items() if k.startswith("qc.") or k in ("global.eTIV", "global.BrainSegVol", "global.lh_MeanThickness", "global.rh_MeanThickness", "pearson_fc.mean", "partial_fc.mean")}
                groups = {}
                for k, v in original.items():
                    if k.startswith("roi.") and type(v) in (int, float):
                        groups.setdefault(k.split(".", 2)[2], []).append(v)
                for name, vals in groups.items():
                    summary[name + ".regional_mean"] = sum(vals) / len(vals)
                e["values"] = summary
                e["representation"] = "regional means and coverage for LLM; predictor receives all imported numeric features"
            if e["modality"] == "dti":
                original = e["values"]
                summarized = {k: v for k, v in original.items() if k.startswith("qc.")}
                for suffix in ("FA", "MD", "RD", "AxD", "strength", "degree"):
                    vals = [v for k, v in original.items() if k.endswith("."+suffix) and type(v) in (int, float)]
                    if vals:
                        summarized[suffix+".regional_mean"] = sum(vals)/len(vals)
                        summarized[suffix+".regions_present"] = len(vals)
                e["values"] = summarized
                e["representation"] = "regional summaries for LLM; predictor receives full numeric features"
        memory = state["memory"].get(role, [])[-config.get("memory_reports", 6):] if config.get("memory", True) else []
        context = {"stage": stage, "evidence": evidence, "memory": memory,
                   "peers": peers or {}, "outcome": outcome, "model_output": state.get("model_output"),
                   "tool_results": tool_results or [], "input_audit": state.get("input_audit")}
        try:
            report, usage = provider.report(role, copy.deepcopy(context))
            # Peer reports may cite other modalities but all must have been revealed already.
            report = validate_report(report, {e.evidence_id for e in history})
            ok = True
        except Exception as exc:
            errors += 1
            report = {"summary": "Provider/report failure; review required.", "evidence_ids": [],
                      "concerns": [f"{type(exc).__name__}: {str(exc)[:180]}"], "request_review": True}
            usage, ok = {}, False
        store.add("message", patient, day, {"from": role, "to": "panel" if stage.startswith("peer") else "lead",
                   "stage": stage, "report": report, "usage": usage, "valid": ok,
                   "context_hash": digest(context)})
        if config.get("memory", True): state["memory"].setdefault(role, []).append({"day": day, "stage": stage, **report})
        return report

    try:
        for patient, day, batch in schedule:
            s = states.setdefault(patient, {"history": [], "memory": {}, "reports": {}, "pending": [], "episode": 0})
            diagnoses = [e for e in batch if e.kind == "diagnosis"]
            outcome = None
            if diagnoses:
                dx = diagnoses[0].values["diagnosis"]
                outcome_scores = []
                # No agents have access to this day's events yet.
                for index, forecast in enumerate(s["pending"]):
                    p = forecast["probabilities"]
                    truth = CLASSES.index(dx)
                    score = {"forecast_id": forecast["id"], "episode": s["episode"], "truth": dx,
                             "probabilities": p, "predicted": CLASSES[max(range(3), key=lambda j: p[j])],
                             "primary": index == len(s["pending"])-1,
                             "first": index == 0, "abstained": forecast["abstained"],
                             "issued_at": forecast["issued_at"], "previous_diagnosis": forecast["previous_diagnosis"],
                             "log_loss": -math.log(max(p[truth], 1e-12)),
                             "brier": sum((v-int(j == truth))**2 for j, v in enumerate(p))}
                    store.add("score", patient, day, score)
                    outcome_scores.append(score)
                    total_scores += 1
                outcome = {"diagnosis": dx, "scored_forecasts": outcome_scores}
                s["pending"] = []
                s["episode"] += 1
            for event in batch:
                s["history"].append(event)
                store.add("reveal", patient, day, event.dictionary())
            s["input_audit"] = EvidenceAudit().run(s["history"], patient, day)
            store.add("input_audit", patient, day, s["input_audit"])
            if outcome and outcome["scored_forecasts"] and config.get("reflection", True) and config.get("use_llm", True):
                for role in ["lead", *s["reports"]]:
                    call(role, "reflection", s, patient, day, outcome=outcome)
            values = features(s["history"], day, branches)
            p = probabilities(predictor.predict(values))
            s["model_output"] = {"probabilities": dict(zip(CLASSES, p)), "status": predictor.status,
                                  "evidence_ids": [e.evidence_id for e in s["history"]]}
            changed = {e.modality for e in batch}
            roles = [r for r, spec in config.get("experts", {}).items()
                     if spec.get("enabled", True) and (diagnoses or changed & set(spec["modalities"]))]
            if not config.get("use_llm", True): roles = []
            # Independent reports see no current peers.
            updates = {role: call(role, "independent", s, patient, day) for role in roles}
            s["reports"].update(updates)
            for round_no in range(config.get("peer_rounds", 0)):
                peer_snapshot = copy.deepcopy(s["reports"])
                updates = {role: call(role, f"peer_{round_no+1}", s, patient, day, peers=peer_snapshot) for role in roles}
                s["reports"].update(updates)
            plan = None
            if config.get("planning", {}).get("enabled", False) and config.get("use_llm", True):
                planner = RulePlanner() if config["planning"].get("mode") == "rules" else provider
                plan = replan(planner, config["planning"], s["history"], patient, day, s["reports"],
                    s["memory"].get("lead", [])[-config.get("memory_reports", 6):] if config.get("memory", True) else [],
                    s.get("last_plan") if config.get("memory", True) else None,
                    lambda role, results: call(role, "recheck", s, patient, day, peers=s["reports"], tool_results=results),
                    lambda kind, payload: store.add(kind, patient, day, payload))
                # Keep the previous plan bounded: no recursively nested patient history.
                s["last_plan"] = {"day": day, "actions": plan["actions"], "stop_reason": plan["stop_reason"]}
                planning_errors += plan["errors"]
                tool_executions += plan["executed"]
                planning_stop_counts[plan["stop_reason"]] += 1
            flags = []
            if s["input_audit"]["request_review"]: flags.append("Input audit requires review")
            if predictor.status.startswith("SYNTHETIC"): flags.append("Workflow-only predictor; not a clinical forecast")
            if any(r["request_review"] for r in s["reports"].values()): flags.append("Unresolved specialist concerns")
            if plan and plan["request_review"]: flags.append("Planning/tool checks require review")
            store.add("validation", patient, day, {"flags": flags, "probability_check": "passed"})
            if config.get("use_llm", True):
                lead = call("lead", "release", s, patient, day, peers={**s["reports"], "validation": flags},
                            tool_results=plan["results"] if plan else [])
            else:
                lead = {"summary": "Fixed predictor output; no LLM.", "evidence_ids": [], "concerns": [], "request_review": False}
            # Fixed lead release policy; validation flags cannot rewrite numeric predictions.
            review = (lead["request_review"] or any(r["request_review"] for r in s["reports"].values())
                      or bool(plan and plan["request_review"]) or s["input_audit"]["request_review"])
            abstain = review or max(p) < config.get("minimum_probability", .0)
            reviewed_forecasts += int(abstain)
            dxs = [e.values["diagnosis"] for e in s["history"] if e.kind == "diagnosis"]
            previous = dxs[-1] if dxs else None
            progression = sum(p[CLASSES.index(previous)+1:]) if previous in ("CN", "MCI") else None
            forecast = {"id": f"{patient}:{day}:{s['episode']}", "issued_at": day, "episode": s["episode"],
                        "probabilities": p, "previous_diagnosis": previous, "progression_probability": progression,
                        "abstained": abstain, "lead_report": lead, "validation_flags": flags,
                        "planning_stop": plan["stop_reason"] if plan else "disabled",
                        "evidence_ids": [e.evidence_id for e in s["history"]], "model_status": predictor.status}
            store.add("forecast", patient, day, forecast)
            s["pending"].append(forecast)
            total_forecasts += 1
        for patient, s in states.items():
            for forecast in s["pending"]: store.add("unverified", patient, forecast["issued_at"], {"forecast_id": forecast["id"]})
        result = {"patients": len(states), "forecasts": total_forecasts, "scored": total_scores,
                  "unverified": sum(len(s["pending"]) for s in states.values()), "provider_errors": errors,
                  "planning_errors": planning_errors, "tool_executions": tool_executions,
                  "planning_stops": dict(planning_stop_counts), "review_forecasts": reviewed_forecasts}
        store.add("complete", "", "", result)
        return result
    finally:
        store.close()
