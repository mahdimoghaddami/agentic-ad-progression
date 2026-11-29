"""Synthetic scenarios for execution checks, never estimates of ADNI performance."""
from .contracts import Event

def scenario(name):
    from .cli import demo_events
    if name == "basic": return demo_events()
    if name == "missing_dti":
        return [e for e in demo_events() if e.modality != "dti"]
    if name != "changing": raise ValueError(name)
    def event(eid, day, modality, kind, values):
        return Event("synthetic-changing", eid, day, day, modality, kind, values, "synthetic")
    return [
        event("dx0", "2020-01-01", "clinical", "diagnosis", {"diagnosis": "CN"}),
        event("mmse0", "2020-01-01", "clinical", "assessment", {"MMSE.MMSCORE": 29}),
        event("dti0", "2020-01-01", "dti", "derived_dti", {"roi.001.FA": .42, "qc.tract_available": 1}),
        event("mmse1", "2020-06-01", "clinical", "assessment", {"MMSE.MMSCORE": 25}),
        event("dti1", "2020-06-01", "dti", "derived_dti", {"roi.001.FA": .38, "qc.tract_available": 0}),
        event("dx1", "2020-12-01", "clinical", "diagnosis", {"diagnosis": "MCI"})]

def synthetic_cohort(n_patients=30, decliners=(0,), seed=7, visits=6, step_days=180):
    """Invented AAL116-style cohort for tests/demos. Decliners lose medial-temporal FA, hippocampal
    volume and MMSE and receive an MCI diagnosis at the last visit. Never an estimate of ADNI behaviour."""
    import random
    from datetime import date, timedelta
    from . import regions as R
    rng = random.Random(seed)
    base_fa = {i: .30 + .20 * rng.random() for i in range(1, 117)}
    group = {i: R.group_of(R.LABELS[i]) for i in range(1, 117)}
    events = []
    for n in range(n_patients):
        pid = f"synth-{n:03d}"; decline = n in decliners; start = date(2018, 1, 1); offset = rng.gauss(0, .015)
        etiv = rng.gauss(1.5e6, 1.0e5); hippo0 = rng.gauss(3500, 250)
        def add(eid, day, modality, kind, values, available=None):
            events.append(Event(pid, f"{pid}:{eid}:{day.isoformat()}", day.isoformat(), (available or day).isoformat(), modality, kind, values, "synthetic"))
        add("dx", start, "clinical", "diagnosis", {"diagnosis": "CN"})
        for v in range(visits):
            day = start + timedelta(days=v * step_days); t = v * step_days / 365.25
            drift = t if decline else 0.0
            add("mmse", day, "clinical", "assessment", {"MMSE.MMSCORE": float(max(0, min(30, round(rng.gauss(29, .6) - 2.2 * drift)))),
                "MOCA.MOCA": float(max(0, min(30, round(rng.gauss(26, 1) - 2.5 * drift)))), "CDR.CDRSB": max(0.0, round(rng.gauss(0, .2) + .7 * drift, 1)),
                "PTDEMOG.PTEDUCAT": 16.0, "NEUROBAT.LDELTOTAL": float(max(0, round(rng.gauss(12, 2) - 3 * drift)))})
            dti = {"qc.tract_available": 1}
            strengths = {}
            for i in range(1, 117):
                hit = decline and group[i] in ("medial_temporal", "cingulate")
                fa = base_fa[i] + offset + rng.gauss(0, .008) - (.018 * drift if hit else 0)
                md = 8e-4 * (1 + .2 * (.5 - base_fa[i])) + rng.gauss(0, 1.5e-5) + (4e-5 * drift if hit else 0)
                dti[f"roi.{i:03d}.FA"], dti[f"roi.{i:03d}.MD"] = fa, md
                dti[f"roi.{i:03d}.RD"], dti[f"roi.{i:03d}.AxD"] = md * (1.15 - fa * .5), md * (1.0 + fa)
                dti[f"tract.{i:03d}.strength"] = max(0.0, 50 + rng.gauss(0, 4) - (3 * drift if hit else 0))
                dti[f"tract.{i:03d}.degree"] = float(max(0, round(30 + rng.gauss(0, 2))))
            add("dti", day + timedelta(days=14), "dti", "derived_dti", dti, available=day + timedelta(days=16))
            hippo = (hippo0 - 160 * drift + rng.gauss(0, 40))
            add("t1", day + timedelta(days=10), "smri", "derived_smri", {
                "global.eTIV": etiv, "global.BrainSegVol": etiv * .75 - 8000 * drift + rng.gauss(0, 3000),
                "global.Left-Hippocampus_Volume_mm3": hippo / 2, "global.Right-Hippocampus_Volume_mm3": hippo / 2,
                "global.Left-Lateral-Ventricle_Volume_mm3": 8000 + 900 * drift + rng.gauss(0, 500),
                "global.lh_MeanThickness": 2.5 - .03 * drift + rng.gauss(0, .03), "global.rh_MeanThickness": 2.5 - .03 * drift + rng.gauss(0, .03),
                "global.euler_number": -60 + rng.gauss(0, 12), "qc.regions_present": 200})
        if decline:
            add("dx", start + timedelta(days=visits * step_days), "clinical", "diagnosis", {"diagnosis": "MCI"})
    return events
