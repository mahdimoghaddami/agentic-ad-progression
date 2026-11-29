"""Frozen reference norms for cheap z-scores.

Norms are built ONCE from TRAINING subjects only, using scans taken while the latest
already-available diagnosis was CN. They are not age/sex/site adjusted, so a z-score is a
screening signal against a CN reference, not a diagnosis. Replay refuses to run if any
replayed patient appears in the norm subjects (see ``assert_disjoint``).
"""
from datetime import date
import json
import math
from pathlib import Path
from .contracts import digest
from .derived import with_derived

MIN_INTERVAL_DAYS = 90      # shorter gaps make annualized change dominated by noise
SKIP_PREFIXES = ("qc.",)

class _Running:
    __slots__ = ("n", "mean", "m2")
    def __init__(self): self.n, self.mean, self.m2 = 0, 0.0, 0.0
    def add(self, x):
        self.n += 1; d = x - self.mean; self.mean += d / self.n; self.m2 += d * (x - self.mean)
    def sd(self): return math.sqrt(self.m2 / (self.n - 1)) if self.n > 1 else 0.0

def _numeric(values):
    for k, v in values.items():
        if type(v) in (int, float) and math.isfinite(v) and not k.startswith(SKIP_PREFIXES): yield k, float(v)

def build_norms(events, train_subjects, min_n=20, labels=None):
    if type(min_n) is not int or min_n < 2: raise ValueError("min_n must be at least 2")
    train_subjects = set(train_subjects)
    if not train_subjects: raise ValueError("Norms need a nonempty training subject set")
    by_patient = {}
    for e in events:
        if e.patient in train_subjects: by_patient.setdefault(e.patient, []).append(e)
    cross, change = {}, {}
    for patient, items in by_patient.items():
        items.sort(key=lambda e: (e.available_at, e.evidence_id))
        dx_events = [e for e in items if e.kind == "diagnosis"]
        last_cn = {}   # (modality, key) -> (observed_at, value) for the last CN-labelled scan
        for e in items:
            if e.kind == "diagnosis": continue
            known = [d for d in dx_events if d.available_at <= e.available_at and d.observed_at <= e.observed_at]
            if not known or known[-1].values["diagnosis"] != "CN":
                last_cn.clear()   # a change in label breaks a CN-only change pair
                continue
            for key, value in _numeric(with_derived(e, labels)):
                slot = (e.modality, key)
                cross.setdefault(slot, _Running()).add(value)
                if slot in last_cn:
                    days = (date.fromisoformat(e.observed_at) - date.fromisoformat(last_cn[slot][0])).days
                    if days >= MIN_INTERVAL_DAYS:
                        change.setdefault(slot, _Running()).add((value - last_cn[slot][1]) / (days / 365.25))
                last_cn[slot] = (e.observed_at, value)
    def pack(table):
        out = {}
        for (modality, key), r in table.items():
            if r.n >= min_n and r.sd() > 0: out.setdefault(modality, {})[key] = [r.n, r.mean, r.sd()]
        return out
    norms = {"version": 1, "reference": "CN-labelled scans of training subjects; not age/sex/site adjusted",
             "min_n": min_n, "subjects": sorted(train_subjects), "cross": pack(cross), "change_per_year": pack(change)}
    from .regions import LABELS
    norms["atlas_labels_hash"] = digest(labels or LABELS)
    norms["sample_unit"] = "observations, not independent participants; repeated visits contribute"
    norms["events_hash"] = digest([e.dictionary() for e in events if e.patient in train_subjects])
    norms["hash"] = digest({k: v for k, v in norms.items() if k != "hash"})
    return norms

def write_norms(norms, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle: json.dump(norms, handle)
    return {"path": str(path), "hash": norms["hash"], "subjects": len(norms["subjects"]),
            "features": {m: len(v) for m, v in norms["cross"].items()}}

class Norms:
    """Lookup wrapper. A missing feature returns None, never a fabricated z-score."""
    def __init__(self, data=None):
        self.data = data or {"cross": {}, "change_per_year": {}, "subjects": [], "hash": None}
        self.hash = self.data.get("hash")
        self.subjects = set(self.data.get("subjects", []))
    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if digest({k: v for k, v in data.items() if k != "hash"}) != data.get("hash"):
            raise ValueError("Norm file hash does not verify")
        return cls(data)
    @property
    def available(self): return bool(self.data["cross"])
    def z(self, modality, key, value):
        row = self.data["cross"].get(modality, {}).get(key)
        if not row or value is None or not math.isfinite(value): return None
        return (value - row[1]) / row[2]
    def z_change(self, modality, key, delta, days):
        row = self.data["change_per_year"].get(modality, {}).get(key)
        if not row or days is None or days < MIN_INTERVAL_DAYS: return None
        return ((delta / (days / 365.25)) - row[1]) / row[2]
    def assert_disjoint(self, patients):
        overlap = self.subjects & set(patients)
        if overlap: raise ValueError(f"Norm subjects overlap replay patients: {sorted(overlap)[:3]}")
