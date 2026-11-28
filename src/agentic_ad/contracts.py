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
        "request_review": {"type": "boolean"}
    }, "required": ["summary", "evidence_ids", "concerns", "request_review"]
}

def validate_report(report, allowed):
    if set(report) != set(REPORT_SCHEMA["required"]):
        raise ValueError("Report schema mismatch")
    if not isinstance(report["summary"], str) or type(report["request_review"]) is not bool:
        raise ValueError("Report types invalid")
    for key in ("evidence_ids", "concerns"):
        if not isinstance(report[key], list) or not all(isinstance(v, str) for v in report[key]):
            raise ValueError("Report arrays invalid")
    if not set(report["evidence_ids"]).issubset(allowed):
        raise ValueError("Report cites unknown/future evidence")
    return report
