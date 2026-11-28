"""Predictor plugins receive past-only event history, never the target date."""
import hashlib
import math
from pathlib import Path
from .contracts import CLASSES

class NumericBranch:
    """Latest numeric values, past change, and age of measurement in days."""
    def __init__(self, modality, **kwargs): self.modality = modality

    def features(self, history, cutoff):
        from datetime import date
        series = {}
        for e in history:
            if e.modality != self.modality or e.kind == "diagnosis": continue
            for key, value in e.values.items():
                if type(value) in (int, float) and math.isfinite(value):
                    series.setdefault(key, []).append((e.observed_at, e.available_at, e.evidence_id, value))
        result = {}
        for key, values in series.items():
            values.sort()
            last = values[-1]
            prefix = f"{self.modality}.{key}"
            result[prefix] = float(last[-1])
            result[prefix + ".age_days"] = (date.fromisoformat(cutoff)-date.fromisoformat(last[0])).days
            if len(values) > 1:
                prev = values[-2]
                result[prefix + ".change"] = last[-1]-prev[-1]
                days = (date.fromisoformat(last[0])-date.fromisoformat(prev[0])).days
                if days > 0: result[prefix + ".rate_per_year"] = (last[-1]-prev[-1]) / (days/365.25)
        return result

def features(history, cutoff, branches):
    result = {}
    for branch in branches: result.update(branch.features(history, cutoff))
    dx = [e for e in history if e.kind == "diagnosis"]
    if dx:
        result["previous_diagnosis"] = dx[-1].values["diagnosis"]
        result["prior_dx_count"] = len(dx)
        result["prior_dx_change_count"] = sum(a.values != b.values for a, b in zip(dx, dx[1:]))
    return result

class DemoPredictor:
    """Deliberately not learned or calibrated; tests orchestration only."""
    status = "SYNTHETIC_WORKFLOW_ONLY_UNCALIBRATED"
    fingerprint = "demo-constant-v1"
    def __init__(self, **kwargs): pass
    def predict(self, values):
        dx = values.get("previous_diagnosis", "CN")
        return {"CN": [.70, .25, .05], "MCI": [.10, .70, .20], "AD": [.05, .15, .80]}[dx]

class SklearnPredictor:
    status = "TRAINED_NEXT_DX_VALIDATION_TEMPERATURE"
    def __init__(self, artifact, **kwargs):
        import joblib
        # Only load artifacts created by this project: pickle is not a safe interchange format.
        self.fingerprint = hashlib.sha256(Path(artifact).read_bytes()).hexdigest()
        self.artifact = joblib.load(artifact)
        if tuple(self.artifact["classes"]) != CLASSES: raise ValueError("Unexpected target classes")
    def predict(self, values):
        import numpy as np
        p = self.artifact["pipeline"].predict_proba([values])[0]
        logits = np.log(np.maximum(p, 1e-12)) / self.artifact["temperature"]
        p = np.exp(logits-logits.max())
        return (p/p.sum()).tolist()

def train(events, branches, split, output):
    """One last earlier-day snapshot per next-DX episode; grouped subject holdout."""
    from collections import defaultdict
    import joblib
    import numpy as np
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import log_loss
    from .engine import batches
    rows = defaultdict(list)
    groups = [set(split[k]) for k in ("train", "validation", "test")]
    if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
        raise ValueError("Subject split overlap")
    if any(not group for group in groups): raise ValueError("Need nonempty train/validation/test subjects")
    owner = {p: k for k in split for p in split[k]}
    histories, pending = {}, {}
    for patient, day, batch in batches(events):
        history = histories.setdefault(patient, [])
        diagnoses = [e for e in batch if e.kind == "diagnosis"]
        if diagnoses and patient in pending and patient in owner:
            rows[owner[patient]].append((pending[patient], CLASSES.index(diagnoses[0].values["diagnosis"])))
        history.extend(batch)
        pending[patient] = features(history, day, branches)
    for k in ("train", "validation"):
        if {y for _, y in rows[k]} != {0, 1, 2}:
            raise ValueError(f"{k} needs examples of all three target classes")
    pipeline = make_pipeline(DictVectorizer(sparse=True), StandardScaler(with_mean=False),
                             LogisticRegression(max_iter=1000, random_state=77))
    pipeline.fit([x for x, _ in rows["train"]], [y for _, y in rows["train"]])
    raw = pipeline.predict_proba([x for x, _ in rows["validation"]])
    y = [y for _, y in rows["validation"]]
    def loss(t):
        z = np.log(np.maximum(raw, 1e-12))/t
        p = np.exp(z-z.max(axis=1, keepdims=True)); p /= p.sum(axis=1, keepdims=True)
        return log_loss(y, p, labels=[0, 1, 2])
    temperature = min(np.geomspace(.25, 4, 81), key=loss)
    artifact = {"pipeline": pipeline, "temperature": float(temperature), "classes": CLASSES,
                "split": split, "counts": {k: len(v) for k, v in rows.items()},
                "feature_policy": "latest+past_change+age; no future target interval"}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    if Path(output).exists(): raise FileExistsError(output)
    joblib.dump(artifact, output)
    return {k: v for k, v in artifact.items() if k != "pipeline"}
