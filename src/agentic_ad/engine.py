from collections import defaultdict
from itertools import groupby
import copy
import math
from pathlib import Path
from .contracts import CLASSES, digest, load_plugin, normalize_report, probabilities
from .experts import Toolbox, compact, evidence_index, peer_view, scorecard, stance_conflicts
from .norms import Norms
from .predictors import features
from .store import Store
from .planning import replan, RulePlanner, EvidenceAudit
from .tools import ToolContext
from .context import bounded_context

def batches(events):
    ordered = sorted(events, key=lambda e: (e.patient, e.available_at, e.evidence_id))
    for (patient, day), group in groupby(ordered, key=lambda e: (e.patient, e.available_at)):
        batch = list(group)
        diagnoses = [e for e in batch if e.kind == "diagnosis"]
        if len(diagnoses) > 1:
            raise ValueError(f"Multiple diagnosis records for {patient} on {day}; resolve explicitly before replay")
        yield patient, day, batch

def make_branches(config):
    branches = []
    for name, b in config["branches"].items():
        if not b.get("enabled", True): continue
        options = dict(b.get("options", {}))
        if b["plugin"].endswith(":GroupedBranch"):
            options.setdefault("atlas_labels", config.get("atlas_labels"))
            options.setdefault("atlas_labels_verified", config.get("atlas_labels_verified", False))
        branches.append(load_plugin(b["plugin"], modality=name, **options))
    return branches

def eligible_events(events, config):
    enabled = {k for k, v in config["branches"].items() if v.get("enabled", True)}
    return [e for e in events if e.modality in enabled or e.kind == "diagnosis"]

def replay(events, config, output):
    if not 0 <= config.get("peer_rounds", 0) <= 2: raise ValueError("peer_rounds must be 0..2")
    if type(config.get("expert_checks", 0)) is not int or not 0 <= config.get("expert_checks", 0) <= 4:
        raise ValueError("expert_checks must be an integer 0..4")
    if config.get("planning", {}).get("mode", "llm") not in ("llm", "rules"):
        raise ValueError("Planning mode must be llm or rules")
    if len({(e.patient, e.evidence_id) for e in events}) != len(events): raise ValueError("Duplicate evidence")
    predictor_spec = config.get("predictor")
    if predictor_spec and not config.get("allow_demo", False) and predictor_spec["plugin"].endswith(":DemoPredictor"):
        raise ValueError("Demo predictor requires allow_demo=true; never use it for research results")
    filtered = eligible_events(events, config)
    schedule = list(batches(filtered))  # Validate all same-day conflicts before any inference.
    predictor = load_plugin(predictor_spec["plugin"], **predictor_spec.get("options", {})) if predictor_spec else None
    if predictor is None and not config.get("use_llm", True):
        raise ValueError("Pure agentic mode requires use_llm=true or an explicit predictor")
    if hasattr(predictor, "artifact"):
        split = config.get("evaluation_split", "test")
        allowed = set(predictor.artifact["split"][split])
        if not {e.patient for e in filtered} <= allowed:
            raise ValueError(f"Replay patients not confined to artifact's {split} split")
    norms = Norms.load(config["norms"]) if config.get("norms") else Norms()
    if hasattr(predictor, "artifact") and not norms.subjects <= set(predictor.artifact["split"]["train"]):
        raise ValueError("Norm subjects must be confined to predictor training split")
    if norms.available: norms.assert_disjoint({e.patient for e in filtered})   # reference built from training subjects only
    labels = None
    if config.get("atlas_labels"):
        from .regions import load_labels
        labels = load_labels(config["atlas_labels"])
    provider = load_plugin(config["provider"]["plugin"], **config["provider"].get("options", {}))
    branches = make_branches(config)
    if hasattr(predictor, "artifact") and predictor.artifact.get("branch_contract"):
        contract = [{"class": type(b).__module__ + ":" + type(b).__name__, "modality": b.modality, "labels": getattr(b, "labels", None), "atlas_labels_verified": getattr(b, "atlas_labels_verified", None)} for b in branches]
        if digest(contract) != digest(predictor.artifact["branch_contract"]): raise ValueError("Replay branches differ from training artifact")
    toolbox = Toolbox(config)
    max_checks = config.get("expert_checks", 0)
    skip_quiet = config.get("skip_quiet_updates", True)
    forecast_days = config.get("forecast_days")
    if forecast_days is not None:
        forecast_days = {p: set(days) for p, days in forecast_days.items()}
        existing = {(p, d) for p, d, _ in schedule}
        active_patients = {p for p, _, _ in schedule}
        added = [
            (p, d, [])
            for p, days in forecast_days.items()
            if p in active_patients
            for d in days
            if (p, d) not in existing
        ]
        if added:
            schedule = sorted(schedule + added, key=lambda item: (item[0], item[1]))
    predictor_hash = predictor.fingerprint if predictor is not None else "none"
    predictor_status = predictor.status if predictor is not None else "AGENTIC_LLM_NEXT_DX"
    store = Store(output)
    store.add("run", "", "", {"config": config, "config_hash": digest(config),
              "source_hash": digest({p.name: p.read_text(encoding="utf-8") for p in Path(__file__).parent.glob("*.py")}),
              "events_hash": digest([e.dictionary() for e in events]),
              "predictor_hash": predictor_hash, "status": predictor_status, "norms_hash": norms.hash,
              "policy": "daily batches; score before entire diagnosis batch is revealed"})
    states = {}
    total_forecasts = total_scores = errors = 0
    planning_errors = tool_executions = 0
    expert_checks = expert_revisions = tool_errors = 0
    planning_stop_counts = defaultdict(int)
    ROLE_STAGES = ("independent", "check", "recheck") + tuple(f"peer_{n}" for n in (1, 2))

    def call(role, stage, s, patient, day, peers=None, outcome=None, tool_results=None, inbox=None, budget=0, active=(), predict_diagnosis=False):
        nonlocal errors, expert_revisions
        history = s["history"]
        scope = config.get("experts", {}).get(role, {}).get("modalities")
        visible = [e for e in history if scope is None or e.modality in scope or e.kind == "diagnosis"]
        memory = s["memory"].get(role, [])[-config.get("memory_reports", 6):] if config.get("memory", True) else []
        checks = toolbox.checks(role) if budget > 0 and role != "lead" else {}
        ran = s["checks_done"][role]
        targets = toolbox.targets(role) if checks else {}
        allowed_targets = {name: [target for target in targets[name] if (name, target) not in ran] for name in checks}
        checks = {name: description for name, description in checks.items() if allowed_targets[name]}
        audit = s.get("input_audit") or {}
        mo = s.get("model_output") or {}
        peer_roles = [r for r in active if r != role] if config.get("peer_rounds", 0) else []
        context = {"stage": stage, "current_update_date": day, "new_evidence_ids": [e.evidence_id for e in history if e.available_at == day], "evidence_index": evidence_index(visible), "brief": s["briefs"].get(role, {}),
                   "memory": memory,
                   "peers": {k: (peer_view(v) if isinstance(v, dict) and "summary" in v else v) for k, v in (peers or {}).items()},
                    "inbox": inbox or [], "peer_roles": peer_roles, "outcome": outcome,
                   "model_output": {"probabilities": mo.get("probabilities"), "status": mo.get("status"), "drivers": (mo.get("drivers") or [])[:3]} if mo else None,
                   "tool_results": tool_results or [], "available_checks": checks, "check_targets": {n: allowed_targets[n] for n in checks}, "check_budget_left": budget,
                   "stance_history": [x for x in s["stance_log"].get(role, []) if config.get("memory", True) or x["day"] == day], "conflicts": s.get("conflicts", []),
                   "checks_already_run": [{"tool": t, "target": g} for t, g in sorted(ran)],
                   "input_audit": {"warnings": audit.get("warnings", [])[:6]}}
        if predict_diagnosis:
            context["predict_diagnosis"] = True
        findings = config.get("requested_findings", {}) if stage == "release" else {}
        if findings:
            context["requested_findings"] = findings
        if stage == "independent" and peer_roles and config.get("peer_guidance"):
            context["peer_guidance"] = config["peer_guidance"]
        try:
            context = bounded_context(context)
            report, usage = provider.report(role, copy.deepcopy(context))
            # Peer reports may cite other modalities but all must have been revealed already.
            report = normalize_report(report, {e.evidence_id for e in history}, checks=set(checks),
                                      peers=peer_roles, sender=role, findings=findings,
                                      predict_diagnosis=predict_diagnosis)
            if stage in ("independent", "release") and context["new_evidence_ids"] and "no new evidence" in report["summary"].lower():
                report["concerns"].append("Evidence check: new records are present; the claim of no new evidence is unsupported.")
            ok = True
        except Exception as exc:
            errors += 1
            report = {"summary": "Provider/report failure; fallback used.", "evidence_ids": [],
                      "concerns": [f"{type(exc).__name__}: {str(exc)[:180]}"],
                      "stance": "insufficient", "confidence": "low", "revision": "initial", "what_changed": "",
                      "next_check": {"tool": "none", "target": ""}, "peer_messages": []}
            if predict_diagnosis:
                dxs = [e.values["diagnosis"] for e in history if e.kind == "diagnosis"]
                fallback_dx = dxs[-1] if dxs else "CN"
                report["predicted_diagnosis"] = fallback_dx
                report["probabilities"] = {c: (0.8 if c == fallback_dx else 0.1) for c in CLASSES}
            usage, ok = {}, False
        report["issued_at"] = day
        store.add("message", patient, day, {"from": role, "to": "panel" if stage.startswith("peer") else "lead",
                   "stage": stage, "report": report, "usage": usage, "valid": ok,
                   "context_hash": digest(context), "context_characters": len(__import__("json").dumps(context))})
        if config.get("memory", True): s["memory"].setdefault(role, []).append({"day": day, "stage": stage, **report})
        if role != "lead" and stage in ROLE_STAGES:
            log = s["stance_log"].setdefault(role, [])
            if log:
                before, after = log[-1], {"stance": report["stance"], "confidence": report["confidence"]}
                changed = (before["stance"], before["confidence"]) != (after["stance"], after["confidence"])
                if changed or stage == "check": store.add("expert_revision", patient, day, {"role": role, "stage": stage, "before": {k: before[k] for k in after},
                          "after": after, "changed": changed, "reported_revision": report["revision"], "what_changed": report["what_changed"]})
                expert_revisions += int(changed)
            log.append({"day": day, "stage": stage, "stance": report["stance"], "confidence": report["confidence"]})
        return report

    def expert_turn(role, stage, s, patient, day, ctx, peers, inbox, active):
        """One assessment, then up to the remaining check budget of tool calls, each followed by an update."""
        nonlocal expert_checks, tool_errors
        left = lambda: max_checks - s["checks_used"][role]
        report = call(role, stage, s, patient, day, peers=peers, inbox=inbox, budget=left(), active=active)
        results = []
        while left() > 0:
            nc = report["next_check"]
            if nc["tool"] == "none": break
            key = (nc["tool"], nc["target"])
            if key in s["checks_done"][role]:
                tool_errors += 1
                s["tool_flags"].append(f"{role}:{nc['tool']} repeated a check")
                store.add("expert_check_error", patient, day, {"role": role, "tool": nc["tool"], "error": "repeat of an executed check"})
                break
            s["checks_done"][role].add(key); s["checks_used"][role] += 1
            try:
                res = toolbox.run(nc["tool"], s["history"], patient, day, ctx, nc["target"])
                if not set(res.get("evidence_ids", [])) <= {e.evidence_id for e in s["history"]}:
                    raise ValueError("Expert tool cites unavailable evidence")
                digest(res)   # finite and serialisable
            except Exception as exc:
                tool_errors += 1; s["tool_flags"].append(f"{role}:{nc['tool']} failed")
                store.add("expert_check_error", patient, day, {"role": role, "tool": nc["tool"], "target": nc["target"],
                          "error": f"{type(exc).__name__}: {str(exc)[:160]}"})
                report = {**report, "next_check": {"tool": "none", "target": ""},
                          "concerns": [*report["concerns"], f"Check {nc['tool']} failed."]}
                break
            expert_checks += 1
            s.setdefault("episode_checks", defaultdict(int))[role] += 1
            store.add("expert_check", patient, day, {"role": role, "tool": nc["tool"], "target": nc["target"], "stage": stage, "result": res})
            results.append({"tool": nc["tool"], "target": nc["target"], "result": compact(res)})
            if skip_quiet and not res["salience"] and not res["warnings"]:
                # Nothing notable: skip the model call, keep the assessment, remember the check was quiet.
                if config.get("memory", True):
                    s["memory"].setdefault(role, []).append({"day": day, "stage": "check_quiet", "summary": f"{nc['tool']}: {res['summary']}"[:200],
                        "evidence_ids": res["evidence_ids"][:3], "concerns": []})
                store.add("expert_check_quiet", patient, day, {"role": role, "tool": nc["tool"]})
                report = {**report, "next_check": {"tool": "none", "target": ""}}
                break
            report = call(role, "check", s, patient, day, peers=peers, tool_results=results, budget=left(), active=active)
        return report

    try:
        for patient, day, batch in schedule:
            s = states.setdefault(patient, {"history": [], "memory": {}, "reports": {}, "pending": [], "episode": 0,
                                            "stance_log": {}, "briefs": {}, "conflicts": [], "changed_since_forecast": set()})
            s["conflicts"] = []
            s["checks_used"] = defaultdict(int); s["checks_done"] = defaultdict(set); s["tool_flags"] = []
            diagnoses = [e for e in batch if e.kind == "diagnosis"]
            outcome = None
            if diagnoses:
                dx = diagnoses[0].values["diagnosis"]
                outcome_scores = []
                # No agents have access to this day's events yet.
                for index, forecast in enumerate(s["pending"]):
                    p = forecast["probabilities"]
                    truth = CLASSES.index(dx)
                    predicted = forecast.get("predicted") or CLASSES[max(range(3), key=lambda j: p[j])]
                    score = {"forecast_id": forecast["id"], "episode": s["episode"], "truth": dx,
                             "probabilities": p, "predicted": predicted,
                             "primary": index == len(s["pending"])-1,
                             "first": index == 0,
                             "issued_at": forecast["issued_at"], "previous_diagnosis": forecast["previous_diagnosis"],
                             "log_loss": -math.log(max(p[truth], 1e-12)),
                             "brier": sum((v-int(j == truth))**2 for j, v in enumerate(p))}
                    store.add("score", patient, day, score)
                    outcome_scores.append(score)
                    total_scores += 1
                card = scorecard(s["stance_log"], s["pending"][0]["previous_diagnosis"], dx) if s["pending"] else {}
                for role, item in card.items(): item["checks_used"] = s.get("episode_checks", {}).get(role, 0)
                s["episode_checks"] = defaultdict(int)
                if card: store.add("expert_scorecard", patient, day, card)
                outcome = {"diagnosis": dx, "scored_forecasts": [{k: sc[k] for k in ("forecast_id", "issued_at", "probabilities", "predicted")}
                                                                   for sc in outcome_scores], "scorecard": card}
                s["pending"] = []
                s["episode"] += 1
                s["stance_log"] = {}      # stance updates belong to the episode that just resolved
            for event in batch:
                s["history"].append(event)
                store.add("reveal", patient, day, event.dictionary())
            s["input_audit"] = EvidenceAudit().run(s["history"], patient, day)
            store.add("input_audit", patient, day, s["input_audit"])
            s["changed_since_forecast"].update(e.modality for e in batch if e.kind != "diagnosis")
            should_forecast = forecast_days is None or day in forecast_days.get(patient, ())
            changed = {e.modality for e in batch}
            if should_forecast:
                if predictor is not None:
                    values = features(s["history"], day, branches)
                    p = probabilities(predictor.predict(values))
                    drivers = None
                    if hasattr(predictor, "explain"):
                        try: drivers = predictor.explain(values, s.get("last_values") if s["pending"] else None)
                        except Exception: drivers = None
                    s["last_values"] = values
                    s["model_output"] = {"probabilities": dict(zip(CLASSES, p)), "status": predictor.status, "drivers": drivers,
                                         "evidence_ids": [e.evidence_id for e in s["history"]]}
                else:
                    p, drivers = None, None
                    s["model_output"] = None
                ctx = ToolContext(norms, labels, s["model_output"], s["pending"][-1] if s["pending"] else None, atlas_verified=config.get("atlas_labels_verified", False))
                have_modalities = {e.modality for e in s["history"] if e.kind != "diagnosis"}
                relevant = (changed | s["changed_since_forecast"] | have_modalities) if forecast_days is not None else changed
                roles = [r for r, spec in config.get("experts", {}).items()
                         if spec.get("enabled", True) and (diagnoses or relevant & set(spec["modalities"]))]
                if not config.get("use_llm", True): roles = []
                active = tuple(roles)
                # Deterministic briefs: compact tool digests replace raw evidence dumps in every model context.
                s["briefs"] = {}
                if config.get("use_llm", True):
                    for role in [*roles, "lead"]:
                        s["briefs"][role], berrors = toolbox.brief(role, s["history"], patient, day, ctx)
                        tool_errors += berrors
                        for name, item in s["briefs"][role].items():
                            store.add("brief_tool", patient, day, {"role": role, "tool": name, "result": item})
                            if "error" not in item: s["briefs"][role][name] = compact(item)
                            if "error" in item: s["tool_flags"].append(f"{role}:{name} failed")
            else:
                roles, active = [], ()
                s["briefs"] = {}
            if outcome and outcome["scored_forecasts"] and config.get("reflection", True) and config.get("use_llm", True):
                for role in ["lead", *s["reports"]]:
                    view = {**outcome, "scorecard": outcome["scorecard"] if role == "lead" else outcome["scorecard"].get(role)}
                    call(role, "reflection", s, patient, day, outcome=view, active=active)
            if not should_forecast:
                continue
            # Independent reports see no current peers; each may run its own bounded check loop.
            updates = {role: expert_turn(role, "independent", s, patient, day, ctx, None, [], active) for role in roles}
            s["reports"].update(updates)
            outbox = [(r, m) for r, rep in updates.items() for m in rep["peer_messages"]]
            lead_inbox, open_messages = [], []
            for round_no in range(config.get("peer_rounds", 0)):
                inbox = {role: [] for role in roles}
                for sender, m in outbox:
                    store.add("peer_message", patient, day, {"from": sender, "round": round_no, **m})
                    if m["to"] == "lead": lead_inbox.append({"from": sender, "kind": m["kind"], "text": m["text"], "evidence_ids": m["evidence_ids"]})
                    elif m["to"] in inbox: inbox[m["to"]].append({"from": sender, "kind": m["kind"], "text": m["text"], "evidence_ids": m["evidence_ids"]})
                peer_snapshot = copy.deepcopy(s["reports"])
                updates = {role: expert_turn(role, f"peer_{round_no+1}", s, patient, day, ctx, peer_snapshot, inbox[role], active) for role in roles}
                s["reports"].update(updates)
                outbox = [(r, m) for r, rep in updates.items() for m in rep["peer_messages"]]
            for sender, m in outbox:       # produced after the last round: nobody can answer them
                store.add("peer_message", patient, day, {"from": sender, "round": config.get("peer_rounds", 0), **m, "answered": False})
                if m["to"] == "lead": lead_inbox.append({"from": sender, "kind": m["kind"], "text": m["text"], "evidence_ids": m["evidence_ids"]})
                elif m["kind"] in ("challenge", "request_recheck"): open_messages.append({"type": "unanswered_message", "from": sender, "to": m["to"], "kind": m["kind"]})
            plan = None
            if config.get("planning", {}).get("enabled", False) and config.get("use_llm", True):
                planner = RulePlanner() if config["planning"].get("mode") == "rules" else provider
                s["conflicts"] = stance_conflicts(s["reports"])
                plan_cfg = dict(config["planning"])
                if "tools" not in plan_cfg:
                    plan_cfg["tools"] = toolbox.planning_tools(has_predictor=predictor is not None)
                plan = replan(planner, plan_cfg, s["history"], patient, day, s["reports"],
                    s["memory"].get("lead", [])[-config.get("memory_reports", 6):] if config.get("memory", True) else [],
                    s.get("last_plan") if config.get("memory", True) else None,
                    lambda role, results: call(role, "recheck", s, patient, day, peers=s["reports"], tool_results=results, active=active),
                    lambda kind, payload: store.add(kind, patient, day, payload),
                    ctx=ctx, brief=s["briefs"].get("lead"), conflicts=s["conflicts"])
                # Keep the previous plan bounded: no recursively nested patient history.
                s["last_plan"] = {"day": day, "actions": plan["actions"], "stop_reason": plan["stop_reason"]}
                planning_errors += plan["errors"]
                tool_executions += plan["executed"]
                planning_stop_counts[plan["stop_reason"]] += 1
            s["conflicts"] = stance_conflicts(s["reports"]) + open_messages
            flags = []
            if s["input_audit"]["has_warnings"]: flags.append("Input audit warnings")
            if predictor is not None and predictor.status.startswith("SYNTHETIC"): flags.append("Workflow-only predictor; not a clinical forecast")
            if any(r["concerns"] for r in s["reports"].values()): flags.append("Specialist concerns noted")
            disagreement = any(c["type"] == "stance_disagreement" for c in s["conflicts"])
            if disagreement: flags.append("Specialist disagreement")
            if any(c["type"] == "unanswered_message" for c in s["conflicts"]): flags.append("Unanswered peer challenge")
            if s["tool_flags"]: flags.append("Tool flags: " + "; ".join(sorted(set(s["tool_flags"]))[:3]))
            store.add("validation", patient, day, {"flags": flags, "conflicts": s["conflicts"]})
            if config.get("use_llm", True):
                lead = call("lead", "release", s, patient, day, peers={**s["reports"], "validation": flags},
                            tool_results=plan["results"] if plan else [], inbox=lead_inbox, active=active,
                            predict_diagnosis=(predictor is None))
            else:
                lead = {"summary": "Fixed predictor output; no LLM.", "evidence_ids": [], "concerns": []}
            if predictor is None:
                p = probabilities([lead["probabilities"][c] for c in CLASSES])
                predicted = lead["predicted_diagnosis"]
            else:
                predicted = CLASSES[max(range(3), key=lambda j: p[j])]
            dxs = [e.values["diagnosis"] for e in s["history"] if e.kind == "diagnosis"]
            previous = dxs[-1] if dxs else None
            progression = sum(p[CLASSES.index(previous)+1:]) if previous in ("CN", "MCI") else None
            forecast = {"id": f"{patient}:{day}:{s['episode']}", "issued_at": day, "episode": s["episode"],
                        "probabilities": p, "predicted": predicted, "previous_diagnosis": previous,
                        "progression_probability": progression,
                        "lead_report": lead, "validation_flags": flags,
                        "expert_stances": {r: {"stance": x["stance"], "confidence": x["confidence"]} for r, x in s["reports"].items()},
                        "conflicts": s["conflicts"], "model_drivers": (drivers or [])[:5],
                        "planning_stop": plan["stop_reason"] if plan else "disabled",
                        "evidence_ids": [e.evidence_id for e in s["history"]], "model_status": predictor_status}
            store.add("forecast", patient, day, forecast)
            s["pending"].append(forecast)
            s["changed_since_forecast"].clear()
            total_forecasts += 1
        for patient, s in states.items():
            for forecast in s["pending"]: store.add("unverified", patient, forecast["issued_at"], {"forecast_id": forecast["id"]})
        result = {"patients": len(states), "forecasts": total_forecasts, "scored": total_scores,
                  "unverified": sum(len(s["pending"]) for s in states.values()), "provider_errors": errors,
                  "planning_errors": planning_errors, "tool_executions": tool_executions,
                  "expert_checks": expert_checks, "expert_revisions": expert_revisions, "tool_errors": tool_errors,
                  "planning_stops": dict(planning_stop_counts)}
        store.add("complete", "", "", result)
        return result
    finally:
        store.close()
