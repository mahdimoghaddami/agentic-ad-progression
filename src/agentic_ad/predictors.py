"""Predictor plugins receive past-only event history, never the target date."""
import hashlib
import math
from pathlib import Path
from .contracts import CLASSES
from .derived import with_derived

class NumericBranch:
    """Latest numeric values, past change, and age of measurement in days."""
    def __init__(self, modality, **kwargs): self.modality = modality

    def values_of(self, event):
        return event.values

    def features(self, history, cutoff):
        from datetime import date
        series = {}
        for e in history:
            if e.modality != self.modality or e.kind == "diagnosis": continue
            for key, value in self.values_of(e).items():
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

class GroupedBranch(NumericBranch):
    """Low-dimensional branch: anatomical-group means and head-size-normalised ratios instead of
    ~700 raw ROI values. Same past-only latest/age/change/rate features, ~15x fewer columns, which
    matters when there are only hundreds of next-diagnosis episodes. Pure function of each event."""
    def __init__(self, modality, atlas_labels=None, atlas_labels_verified=False, **kwargs):
        super().__init__(modality)
        from .regions import load_labels
        self.labels = load_labels(atlas_labels) if atlas_labels else None
        self.atlas_labels_verified = atlas_labels_verified

    def values_of(self, event):
        if event.modality == "dti" and not self.atlas_labels_verified:
            # Until region names are verified, only index-independent global summaries.
            v = with_derived(event)
            return {k: x for k, x in v.items() if k.startswith(("grp.all.", "tract.global", "tract.density", "qc."))}
        v = with_derived(event, self.labels)
        if event.modality in ("dti", "smri"):
            keep = ("grp.", "grpt.", "derived.", "subcort.", "tract.global", "tract.density", "qc.")
            return {k: x for k, x in v.items() if k.startswith(keep)}
        if event.modality == "fc":
            out = {k: x for k, x in v.items() if not k.startswith("roi.")}
            for suffix in ("roi_alff", "roi_falff", "roi_coverage"):
                xs = [x for k, x in v.items() if k.startswith("roi.") and k.endswith("." + suffix) and type(x) in (int, float)]
                if xs: out[f"fc.{suffix}.mean"] = sum(xs) / len(xs)
            return out
        return v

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
    def explain(self, values, previous=None, top=5):
        """Which features moved the forecast between two feature vectors of the same patient.

        The pipeline scales without centering (sparse-safe), so a single vector's contribution is
        dominated by an uninterpretable baseline. The DIFFERENCE between previous and current
        vectors cancels it, so only that is reported. Exact for the multinomial logistic baseline."""
        import numpy as np
        if not previous: return []
        vec, scaler, model = (step for _, step in self.artifact["pipeline"].steps)
        now = scaler.transform(vec.transform([values])); before = scaler.transform(vec.transform([previous]))
        coef = model.coef_ - model.coef_.mean(axis=0, keepdims=True)
        c = int(np.argmax(self.artifact["pipeline"].predict_proba([values])[0]))
        row = np.asarray((now - before).multiply(coef[c]).todense()).ravel() / self.artifact["temperature"]
        names = vec.get_feature_names_out(); order = np.argsort(-np.abs(row))[:top]
        return [{"feature": str(names[i]), "logit_change": round(float(row[i]), 3), "toward": CLASSES[c]} for i in order if row[i] != 0]

    def predict(self, values):
        import numpy as np
        p = self.artifact["pipeline"].predict_proba([values])[0]
        logits = np.log(np.maximum(p, 1e-12)) / self.artifact["temperature"]
        p = np.exp(logits-logits.max())
        return (p/p.sum()).tolist()

def train(events, branches, split, output, c=1.0):
    """One last earlier-day snapshot per next-DX episode; grouped subject holdout."""
    from .engine import batches
    rows = []
    histories, pending = {}, {}
    for patient, day, batch in batches(events):
        history = histories.setdefault(patient, [])
        diagnoses = [e for e in batch if e.kind == "diagnosis"]
        if diagnoses and patient in pending:
            rows.append((patient, pending[patient], diagnoses[0].values["diagnosis"]))
        history.extend(batch)
        pending[patient] = features(history, day, branches)
    return fit_snapshots(rows, branches, split, output, c)


def fit_snapshots(snapshots, branches, split, output, c=1.0):
    """Fit and calibrate on caller-supplied earlier-day snapshots, grouped by subject."""
    import joblib
    import numpy as np
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import log_loss

    rows = {name: [] for name in ("train", "validation", "test")}
    groups = [set(split[name]) for name in rows]
    if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
        raise ValueError("Subject split overlap")
    if any(not group for group in groups): raise ValueError("Need nonempty train/validation/test subjects")
    owner = {patient: name for name in rows for patient in split[name]}
    for patient, values, diagnosis in snapshots:
        if patient in owner:
            rows[owner[patient]].append((values, CLASSES.index(diagnosis)))
    for k in ("train", "validation"):
        if {y for _, y in rows[k]} != {0, 1, 2}:
            raise ValueError(f"{k} needs examples of all three target classes")
    pipeline = make_pipeline(DictVectorizer(sparse=True), StandardScaler(with_mean=False),
                             LogisticRegression(max_iter=5000, random_state=77, C=c))
    pipeline.fit([x for x, _ in rows["train"]], [y for _, y in rows["train"]])
    model = pipeline.named_steps["logisticregression"]
    fit_iterations = int(max(model.n_iter_))
    if fit_iterations >= model.max_iter:
        raise RuntimeError("Logistic regression reached its iteration cap before convergence")
    raw = pipeline.predict_proba([x for x, _ in rows["validation"]])
    y = [y for _, y in rows["validation"]]
    def loss(t):
        z = np.log(np.maximum(raw, 1e-12))/t
        p = np.exp(z-z.max(axis=1, keepdims=True)); p /= p.sum(axis=1, keepdims=True)
        return log_loss(y, p, labels=[0, 1, 2])
    temperature = min(np.geomspace(.25, 4, 81), key=loss)
    artifact = {"pipeline": pipeline, "temperature": float(temperature), "classes": CLASSES,
                "split": split, "counts": {k: len(v) for k, v in rows.items()}, "fit_iterations": fit_iterations,
                "feature_policy": "latest+past_change+age; no future target interval", "C": c, "branch_contract": [{"class": type(b).__module__ + ":" + type(b).__name__, "modality": b.modality, "labels": getattr(b, "labels", None), "atlas_labels_verified": getattr(b, "atlas_labels_verified", None)} for b in branches]}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    if Path(output).exists(): raise FileExistsError(output)
    joblib.dump(artifact, output)
    return {k: v for k, v in artifact.items() if k != "pipeline"}
