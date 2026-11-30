from dataclasses import dataclass, asdict
from datetime import date
import hashlib
import importlib
import json
import math

CLASSES = ("CN", "MCI", "AD")

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()

def load_plugin(spec, **kwargs):
    module, name = spec.split(":")
    return getattr(importlib.import_module(module), name)(**kwargs)

@dataclass(frozen=True)
class Event:
    patient: str
    evidence_id: str
    observed_at: str
    available_at: str
    modality: str
    kind: str
    values: dict
    source: str
    availability_basis: str = "recorded"

    def __post_init__(self):
        if date.fromisoformat(self.available_at) < date.fromisoformat(self.observed_at):
            raise ValueError("Availability cannot precede observation")
        if not self.patient or not self.evidence_id or not self.source:
            raise ValueError("Missing patient, evidence ID, or provenance")
        if self.kind == "diagnosis" and self.values != {"diagnosis": self.values.get("diagnosis")}:
            raise ValueError("Diagnosis events must contain only the diagnosis")
        if self.kind == "diagnosis" and self.values["diagnosis"] not in CLASSES:
            raise ValueError("Expected CN, MCI, or AD")
        json.dumps(self.values, allow_nan=False)

    def dictionary(self):
        return asdict(self)

def read_events(path):
    with open(path, encoding="utf-8-sig") as handle:
        events = [Event(**json.loads(line)) for line in handle if line.strip()]
    ids = [(e.patient, e.evidence_id) for e in events]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate evidence IDs")
    return sorted(events, key=lambda e: (e.patient, e.available_at, e.evidence_id))

def probabilities(values):
    if len(values) != 3 or any(not math.isfinite(p) or p < 0 for p in values):
        raise ValueError("Invalid next-DX probabilities")
    if abs(sum(values) - 1) > 1e-6:
        raise ValueError("Probabilities do not sum to one")
    return list(values)

REPORT_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "summary": {"type": "string"},
        "evidence_ids": {"type": "array", "items": {"type": "string"}},
        "concerns": {"type": "array", "items": {"type": "string"}},
    }, "required": ["summary", "evidence_ids", "concerns"]
}

def validate_report(report, allowed):
    if set(report) != set(REPORT_SCHEMA["required"]):
        raise ValueError("Report schema mismatch")
    if not isinstance(report["summary"], str):
        raise ValueError("Report types invalid")
    for key in ("evidence_ids", "concerns"):
        if not isinstance(report[key], list) or not all(isinstance(v, str) for v in report[key]):
            raise ValueError("Report arrays invalid")
    if not set(report["evidence_ids"]).issubset(allowed):
        raise ValueError("Report cites unknown/future evidence")
    return report

def check_history(history, patient, cutoff):
    """Every tool and plugin calls this first: one patient, nothing available after the cutoff."""
    if any(e.patient != patient or e.available_at > cutoff for e in history):
        raise ValueError("Tool history crosses patient or availability boundary")

# ---- Expert/lead report contract v2 -------------------------------------------------------
# Adds a qualitative stance (NOT a probability), a revision marker, one requested follow-up
# check and addressed peer messages. Version-1 reports (three fields) are still accepted and
# filled with neutral defaults, so older providers and tests keep working.
STANCES = ("stable", "progressing", "improving", "insufficient")   # relative to the latest revealed diagnosis
CONFIDENCE = ("low", "medium", "high")
REVISIONS = ("initial", "unchanged", "strengthened", "weakened", "reversed")
MESSAGE_KINDS = ("share", "challenge", "request_recheck")
V2_DEFAULTS = {"stance": "insufficient", "confidence": "low", "revision": "initial", "what_changed": "",
               "next_check": {"tool": "none", "target": ""}, "peer_messages": []}
PREDICTION_FIELDS = ("predicted_diagnosis", "probabilities")

def report_schema(checks=(), peers=(), check_targets=None, findings=(), predict_diagnosis=False):
    """JSON schema for structured output; tool and recipient enums come from the caller's context."""
    props = dict(REPORT_SCHEMA["properties"])
    props.update({
        "stance": {"type": "string", "enum": list(STANCES)},
        "confidence": {"type": "string", "enum": list(CONFIDENCE)},
        "revision": {"type": "string", "enum": list(REVISIONS)},
        "what_changed": {"type": "string"},
        "next_check": {"type": "object", "additionalProperties": False,
                       "properties": {"tool": {"type": "string", "enum": [*checks, "none"]}, "target": {"type": "string"}},
                       "required": ["tool", "target"]},
        "peer_messages": {"type": "array", "maxItems": 2, "items": {"type": "object", "additionalProperties": False,
            "properties": {"to": {"type": "string", "enum": [*peers, "lead"]}, "kind": {"type": "string", "enum": list(MESSAGE_KINDS)},
                           "text": {"type": "string"}, "evidence_ids": {"type": "array", "items": {"type": "string"}}},
            "required": ["to", "kind", "text", "evidence_ids"]}}})
    if check_targets is not None:
        props["next_check"] = {"anyOf": [
            {"type": "object", "additionalProperties": False,
             "properties": {"tool": {"const": name}, "target": {"type": "string", "enum": check_targets.get(name, [""])}},
             "required": ["tool", "target"]} for name in [*checks, "none"]]}
    if findings:
        props["findings"] = {"type": "array", "maxItems": len(findings), "items": {
            "type": "object", "additionalProperties": False,
            "properties": {"key": {"type": "string", "enum": list(findings)}, "value": {"type": "number"},
                           "evidence_ids": {"type": "array", "minItems": 1, "items": {"type": "string"}}},
            "required": ["key", "value", "evidence_ids"],
        }}
    if predict_diagnosis:
        props["predicted_diagnosis"] = {"type": "string", "enum": list(CLASSES)}
        props["probabilities"] = {
            "type": "object", "additionalProperties": False,
            "properties": {c: {"type": "number"} for c in CLASSES},
            "required": list(CLASSES),
        }
    return {"type": "object", "additionalProperties": False, "properties": props, "required": list(props)}

def normalize_report(report, allowed, checks=None, peers=None, sender=None, findings=(), predict_diagnosis=False):
    """Validate a v1 or v2 report. Unknown evidence IDs raise; unusable follow-up requests are
    dropped with a visible concern instead of discarding an otherwise valid assessment."""
    if not isinstance(report, dict): raise ValueError("Report must be an object")
    claims = report.get("findings", [])
    pred_dx = report.get("predicted_diagnosis")
    pred_probs = report.get("probabilities")
    skip_keys = set()
    if findings: skip_keys.add("findings")
    if predict_diagnosis: skip_keys.update(PREDICTION_FIELDS)
    if skip_keys:
        report = {key: val for key, val in report.items() if key not in skip_keys}
    base_keys = set(REPORT_SCHEMA["required"])
    if not base_keys <= set(report) or not set(report) <= base_keys | set(V2_DEFAULTS):
        raise ValueError("Report schema mismatch")
    out = validate_report({k: report[k] for k in base_keys}, allowed)
    out = {**out, **{k: (dict(v) if isinstance(v, dict) else list(v) if isinstance(v, list) else v) for k, v in V2_DEFAULTS.items()},
           **{k: report[k] for k in V2_DEFAULTS if k in report}}
    out["concerns"] = list(out["concerns"])
    for key, options in (("stance", STANCES), ("confidence", CONFIDENCE), ("revision", REVISIONS)):
        if out[key] not in options: raise ValueError(f"Invalid {key}")
    if not isinstance(out["what_changed"], str): raise ValueError("Invalid what_changed")
    out["what_changed"] = out["what_changed"][:400]
    nc = out["next_check"]
    if not isinstance(nc, dict) or set(nc) != {"tool", "target"} or not all(isinstance(v, str) for v in nc.values()):
        raise ValueError("Invalid next_check")
    if checks is not None and nc["tool"] != "none" and nc["tool"] not in checks:
        out["concerns"].append(f"Ignored unavailable check request {nc['tool'][:40]!r}.")
        out["next_check"] = {"tool": "none", "target": ""}
    if not isinstance(out["peer_messages"], list): raise ValueError("Invalid peer_messages")
    kept = []
    for m in out["peer_messages"][:2]:
        if (not isinstance(m, dict) or set(m) != {"to", "kind", "text", "evidence_ids"} or m["kind"] not in MESSAGE_KINDS
                or not isinstance(m["text"], str) or not isinstance(m["evidence_ids"], list)
                or not all(isinstance(i, str) for i in m["evidence_ids"])): raise ValueError("Invalid peer message")
        if not set(m["evidence_ids"]) <= set(allowed): raise ValueError("Peer message cites unknown/future evidence")
        if peers is not None and (m["to"] not in (*peers, "lead") or m["to"] == sender):
            out["concerns"].append(f"Dropped message to unavailable recipient {str(m['to'])[:30]!r}."); continue
        kept.append({**m, "text": m["text"][:400]})
    out["peer_messages"] = kept
    if findings:
        if not isinstance(claims, list) or len(claims) > len(findings):
            raise ValueError("Invalid structured findings")
        seen = set()
        for claim in claims:
            if (not isinstance(claim, dict) or set(claim) != {"key", "value", "evidence_ids"}
                    or claim["key"] not in findings or claim["key"] in seen
                    or type(claim["value"]) not in (int, float) or not math.isfinite(claim["value"])
                    or not isinstance(claim["evidence_ids"], list) or not claim["evidence_ids"]
                    or not all(isinstance(i, str) for i in claim["evidence_ids"])):
                raise ValueError("Invalid structured finding")
            if not set(claim["evidence_ids"]) <= allowed:
                raise ValueError("Structured finding cites unknown/future evidence")
            seen.add(claim["key"])
        out["findings"] = claims
    if predict_diagnosis:
        if pred_dx not in CLASSES:
            raise ValueError("Invalid predicted_diagnosis")
        if not isinstance(pred_probs, dict) or set(pred_probs) != set(CLASSES):
            raise ValueError("Invalid probabilities schema")
        raw = [pred_probs[c] for c in CLASSES]
        if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in raw):
            raise ValueError("Invalid probability values")
        total = sum(raw)
        if total <= 0:
            norm = {c: (0.8 if c == pred_dx else 0.1) for c in CLASSES}
        else:
            norm = {c: float(pred_probs[c]) / total for c in CLASSES}
        out["predicted_diagnosis"] = pred_dx
        out["probabilities"] = norm
    return out
