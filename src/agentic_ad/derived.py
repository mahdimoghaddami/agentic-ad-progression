"""Compact derived features shared by norms, tools and the grouped predictor branch.

Everything here is a pure function of ONE event's values (no other visit, no labels), so it
cannot leak future information. Keys:
  dti : grp.<group>.<FA|MD|RD|AxD>   regional-group means of AAL116 ROI scalars
        grpt.<group>.<strength|degree>  group means of tract-count node summaries
  smri: derived.<name>_over_etiv     head-size-normalised volumes (x1000)
        derived.mean_thickness       mean of lh/rh mean cortical thickness
"""
from . import regions as R

SCALARS = ("FA", "MD", "RD", "AxD")
TRACT = ("strength", "degree")
_GROUPS = R.groups()

def _mean(xs): return sum(xs) / len(xs) if xs else None

def _dti(values, labels=None):
    out = {}
    all_by = {s: [] for s in SCALARS}
    for group, indices in R.groups(labels).items():
        need = max(1, (len(indices) + 1) // 2)       # require at least half the region group
        for s in SCALARS:
            xs = [values[k] for i in indices if type(values.get(k := f"roi.{i:03d}.{s}")) in (int, float)]
            if len(xs) >= need:
                out[f"grp.{group}.{s}"] = _mean(xs); all_by[s] += xs
        for s in TRACT:
            xs = [values[k] for i in indices if type(values.get(k := f"tract.{i:03d}.{s}")) in (int, float)]
            if len(xs) >= need: out[f"grpt.{group}.{s}"] = _mean(xs)
    for s, xs in all_by.items():
        if xs: out[f"grp.all.{s}"] = _mean(xs)
    return out

def _find(values, *needles):
    return [k for k in values if all(n in k.lower() for n in needles) and type(values[k]) in (int, float)]

def _smri(values):
    out, etiv = {}, values.get("global.eTIV")
    if etiv and etiv > 0:
        def ratio(name, keys):
            if keys: out[f"derived.{name}_over_etiv"] = 1000.0 * sum(values[k] for k in keys) / etiv
        ratio("hippocampus", _find(values, "hippocampus", "volume_mm3"))
        ratio("amygdala", _find(values, "amygdala", "volume_mm3"))
        ratio("lateral_ventricle", _find(values, "lateral-ventricle", "volume_mm3"))
        for name, key in (("brainseg", "global.BrainSegVol"), ("cortex", "global.CortexVol"),
                          ("ventricle_choroid", "global.VentricleChoroidVol")):
            if type(values.get(key)) in (int, float): out[f"derived.{name}_over_etiv"] = 1000.0 * values[key] / etiv
    thick = [values[k] for k in ("global.lh_MeanThickness", "global.rh_MeanThickness") if type(values.get(k)) in (int, float)]
    if len(thick) == 2: out["derived.mean_thickness"] = _mean(thick)
    return out

def derive(modality, values, labels=None):
    if modality == "dti": return _dti(values, labels)
    if modality == "smri": return _smri(values)
    return {}

def with_derived(event, labels=None):
    """Event values plus derived features (new dict; the event is not modified)."""
    return {**event.values, **derive(event.modality, event.values, labels)}
