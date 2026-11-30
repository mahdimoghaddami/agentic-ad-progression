"""Specialist support: toolboxes, compact evidence briefs, conflict monitor, stance scorecards.

Nothing here calls a language model. The engine owns the loop (assess -> check -> update ->
peer messages); this module supplies the cheap, deterministic parts so they can be tested alone.
"""
import json
from .contracts import load_plugin
from .planning import run_tool
from .tools import DIAGNOSIS_ORDER, EXPERT_TOOLBOX, REGISTRY

# Tools whose output is placed in each role's brief automatically (no LLM cost) at every event.
BRIEF_TOOLS = {
    "neurologist": ("diagnosis_history", "cognitive_profile", "cognitive_trajectory"),
    "neuropsychologist": ("cognitive_profile", "cognitive_trajectory"),
    "radiologist": ("structural_atrophy", "dti_regional_profile"),
    "imaging_technologist": ("dti_quality", "fc_summary"),
    "geriatrician": ("cognitive_profile",),
    "lead": ("diagnosis_history", "temporal_alignment", "cross_modality_concordance"),
}
ALL_LEAD_BRIEF_TOOLS = (
    "diagnosis_history", "cognitive_profile", "cognitive_trajectory",
    "structural_atrophy", "dti_regional_profile", "dti_quality",
    "fc_summary", "temporal_alignment", "cross_modality_concordance",
)
# Modality a tool needs; tools whose modality is disabled in the config are not offered.
NEEDS = {"diagnosis_history": "clinical", "cognitive_trajectory": "clinical", "cognitive_profile": "clinical",
         "structural_atrophy": "smri", "dti_regional_profile": "dti", "dti_change_map": "dti", "dti_connectivity": "dti",
         "dti_quality": "dti", "inspect_region": "dti", "fc_summary": "fc"}

def compact(result, cap=900):
    """Shrink a tool result for a language-model context without dropping its findings."""
    out = {"summary": result.get("summary"), "signal": result.get("signal"),
           "findings": result.get("findings", [])[:5], "warnings": result.get("warnings", [])[:3]}
    size = len(json.dumps(out, default=str))
    for key, value in result.items():
        if key in out or key in ("evidence_ids", "salience", "signal", "findings", "warnings", "summary"): continue
        text = len(json.dumps(value, default=str))
        if text <= 500 and size + text <= cap: out[key] = value; size += text
    for key in ("tests", "domains", "measures", "scalar_means", "group_means", "fa_pct_change_per_year"):
        if key in result and key not in out:
            value = result[key]
            if isinstance(value, list): out[key] = value[:2]
            elif isinstance(value, dict): out[key] = dict(list(value.items())[:3])
            out["details_truncated"] = True
    out["evidence_ids"] = result.get("evidence_ids", [])[:6]
    return out

class Toolbox:
    def __init__(self, config):
        from .planning import ChangeSummary, EvidenceAudit
        self.tools = {name: load_plugin(spec) for name, spec in REGISTRY.items()}
        self.tools.update(audit_evidence=EvidenceAudit(), summarize_changes=ChangeSummary())
        self.modalities = {k for k, v in config.get("branches", {}).items() if v.get("enabled", True)}
        self.config = config

    def _allowed(self, name, has_predictor=True):
        if name not in self.tools:
            return False
        if name == "model_drivers" and not has_predictor:
            return False
        if name == "cross_modality_concordance" and len(self.modalities) < 2:
            return False
        return NEEDS.get(name, "clinical") in self.modalities

    def names(self, role):
        spec = self.config.get("experts", {}).get(role, {})
        names = spec.get("tools", EXPERT_TOOLBOX.get(role, ()))
        return [n for n in names if self._allowed(n, bool(self.config.get("predictor")))]

    def checks(self, role):
        """name -> description for the checks this role may request (with allowed targets)."""
        return {n: self.tools[n].description + (f" Targets: {', '.join(self.tools[n].targets)}." if getattr(self.tools[n], "targets", ()) else "")
                for n in self.names(role)}

    def targets(self, role):
        return {n: ["", *(list(map(str, range(1, 117))) if n == "inspect_region" else list(getattr(self.tools[n], "targets", ())))]
                for n in self.names(role)}

    def brief_names(self, role):
        spec = self.config.get("experts", {}).get(role, {})
        names = spec.get("brief_tools", BRIEF_TOOLS.get(role, ()))
        if role == "lead":
            if self.config.get("lead_brief_tools"):
                names = self.config["lead_brief_tools"]
            elif self.config.get("lead_all_tools"):
                names = ALL_LEAD_BRIEF_TOOLS
        return [n for n in names if self._allowed(n, bool(self.config.get("predictor")))]

    def planning_tools(self, has_predictor=False):
        from .planning import DEFAULT_TOOLS
        if self.config.get("lead_all_tools"):
            tools = {
                "audit_evidence": {"plugin": "agentic_ad.planning:EvidenceAudit"},
                "summarize_changes": {"plugin": "agentic_ad.planning:ChangeSummary"},
            }
            for name, spec in REGISTRY.items():
                if self._allowed(name, has_predictor):
                    tools[name] = {"plugin": spec}
            return tools
        return {k: v for k, v in DEFAULT_TOOLS.items() if self._allowed(k, has_predictor)}

    def run(self, name, history, patient, cutoff, ctx, target=""):
        tool = self.tools[name]
        targets = getattr(tool, "targets", ())
        if target and targets and target not in targets: raise ValueError(f"target {target[:40]!r} not allowed for {name}")
        return run_tool(tool, history, patient, cutoff, ctx, target)

    def brief(self, role, history, patient, cutoff, ctx):
        out, errors = {}, 0
        for name in self.brief_names(role):
            try: out[name] = self.run(name, history, patient, cutoff, ctx)
            except Exception as exc:       # a tool bug must be visible, never silent
                errors += 1; out[name] = {"error": f"{type(exc).__name__}: {str(exc)[:120]}"}
        return out, errors

def evidence_index(history, cap=40):
    items = sorted(history, key=lambda e: (e.observed_at, e.evidence_id))[-cap:]
    return [{"id": e.evidence_id, "modality": e.modality, "kind": e.kind, "observed_at": e.observed_at} for e in items]

def peer_view(report):
    keep = ("summary", "stance", "confidence", "concerns", "evidence_ids", "what_changed", "issued_at")
    return {k: report[k] for k in keep if k in report}

def stance_conflicts(reports):
    """Deterministic monitor. Low-confidence or insufficient stances do not count as disagreement."""
    groups = {}
    for role, rep in reports.items():
        if rep.get("confidence") != "low" and rep.get("stance") not in (None, "insufficient"):
            groups.setdefault(rep["stance"], []).append(role)
    if "progressing" in groups and ({"stable", "improving"} & set(groups)):
        return [{"type": "stance_disagreement", "roles_by_stance": {k: sorted(v) for k, v in groups.items()}}]
    return []

def truth_stance(previous_dx, observed_dx):
    if previous_dx not in DIAGNOSIS_ORDER: return None
    a, b = DIAGNOSIS_ORDER[previous_dx], DIAGNOSIS_ORDER[observed_dx]
    return "progressing" if b > a else "improving" if b < a else "stable"

def scorecard(stance_log, previous_dx, observed_dx):
    """Executable, per-patient score of each role's stance updates in the episode that just resolved."""
    truth = truth_stance(previous_dx, observed_dx); card = {}
    for role, log in stance_log.items():
        if not log: continue
        final = log[-1]["stance"]
        card[role] = {"truth_stance": truth, "first_stance": log[0]["stance"], "final_stance": final,
                      "final_correct": None if truth is None or final == "insufficient" else final == truth,
                      "first_correct": None if truth is None or log[0]["stance"] == "insufficient" else log[0]["stance"] == truth,
                      "n_updates": len(log), "n_stance_changes": sum(a["stance"] != b["stance"] for a, b in zip(log, log[1:])),
                      "checks_used": sum(1 for x in log if x["stage"] == "check")}
    return card
