"""Cheap, read-only evidence tools for experts and the lead.

Design rules
* Pure functions of the revealed history (<= cutoff) plus frozen norms. No raw images, no
  model training, no network. Typical cost is milliseconds per call: scans are already
  reduced to AAL116 / FreeSurfer / FC summaries at import time.
* Every result is a small dict: summary, findings (machine-written sentences with numbers),
  signal (adverse | benign | indeterminate | unknown), warnings, evidence_ids and a boolean
  request_review that is only set for data-quality problems, never for clinical findings.
* Thresholds marked HEURISTIC are screening conventions, not validated cut-offs. They are
  constants so they can be changed in one place and reported in a paper.
"""
from datetime import date
import math
from statistics import median
from . import regions as R
from .contracts import check_history
from .derived import SCALARS, with_derived
from .norms import MIN_INTERVAL_DAYS, Norms

ADVERSE_Z = 1.0          # HEURISTIC: group-level deviation worth reporting
STRONG_Z = 1.5           # HEURISTIC: a single measure this deviant can stand alone as adverse
REGION_Z = 2.0           # HEURISTIC: single-region deviation worth reporting
EXTREME_Z = 4.0          # HEURISTIC: implausible deviation, suggests a processing problem
TOP_K = 5
STALE_DAYS = 365
SIGN = {"FA": -1, "MD": 1, "RD": 1, "AxD": 1}       # +1 means "heuristic adverse" when value rises
KEY_GROUPS = ("medial_temporal", "cingulate", "parietal_default_mode", "temporal_lateral")
SIGNALS = ("adverse", "benign", "indeterminate", "unknown")

def _d(text): return date.fromisoformat(text)
def _days(a, b): return (_d(b) - _d(a)).days
def _r(x, n=3): return None if x is None else round(float(x), n)
def _mean(xs):
    xs = list(xs); return sum(xs) / len(xs) if xs else None

class ToolContext:
    """Frozen, past-only side information. Nothing here may depend on future events."""
    def __init__(self, norms=None, labels=None, model_output=None, previous_forecast=None, atlas_verified=True):
        self.norms = norms or Norms()
        self.labels = labels or R.LABELS
        self.atlas_verified = atlas_verified
        from .contracts import digest
        expected = self.norms.data.get("atlas_labels_hash")
        if expected and expected != digest(self.labels):
            raise ValueError("Norms and tool atlas mapping differ")
        self.model_output = model_output          # {"probabilities": {...}, "drivers": [...]} or None
        self.previous_forecast = previous_forecast

def series(history, modality):
    out = {}
    for e in history:
        if e.modality != modality or e.kind == "diagnosis": continue
        for k, v in e.values.items():
            if type(v) in (int, float) and math.isfinite(v):
                out.setdefault(k, []).append((e.observed_at, e.evidence_id, float(v)))
    for pts in out.values(): pts.sort()
    return out

def scans(history, modality):
    return sorted((e for e in history if e.modality == modality and e.kind != "diagnosis"),
                  key=lambda e: (e.observed_at, e.evidence_id))

def slope_per_year(points):
    if len(points) < 2: return None
    t0 = _d(points[0][0]); xs = [(_d(p[0]) - t0).days / 365.25 for p in points]; ys = [p[-1] for p in points]
    if xs[-1] - xs[0] < MIN_INTERVAL_DAYS / 365.25: return None
    mx, my = _mean(xs), _mean(ys); den = sum((x - mx) ** 2 for x in xs)
    return None if den == 0 else sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den

class Tool:
    accepts_context = True
    description = ""
    targets = ()                                   # () means no fixed target list
    def run(self, history, patient, cutoff, ctx=None, target=None):
        check_history(history, patient, cutoff)
        if target and self.targets and target not in self.targets:
            raise ValueError(f"Unknown target {target!r} for {type(self).__name__}")
        ctx = ctx or ToolContext()
        if not ctx.atlas_verified and type(self).__name__ in ("DtiRegionalProfile", "DtiChangeMap", "DtiConnectivity", "InspectRegion"):
            latest = scans(history, "dti")[-1:]
            if type(self).__name__ == "InspectRegion" and str(target or "").replace("roi.", "").isdigit():
                import copy
                numeric_ctx = copy.copy(ctx)
                numeric_ctx.labels = {i: f"ROI_{i:03d}" for i in range(1, 117)}
                out = self.compute(history, cutoff, numeric_ctx, target)
                out.update(signal="unknown", request_review=False, findings=[], salience=0)
                out["warnings"] = [*out.get("warnings", []), "unverified_aal_mapping: numeric index only"]
                return out
            values = latest[0].values if latest else {}
            scalar_means = {}
            for scalar in SCALARS:
                xs = [v for k, v in values.items() if k.startswith("roi.") and k.endswith("." + scalar) and type(v) in (int, float)]
                if xs: scalar_means[scalar] = sum(xs) / len(xs)
            return {"scalar_means": scalar_means, "summary": "Anatomical interpretation withheld: AAL116 index-to-name mapping is not verified.",
                    "signal": "unknown", "findings": [], "salience": 0, "request_review": False,
                    "warnings": ["unverified_aal_mapping"], "evidence_ids": [e.evidence_id for e in latest]}
        out = self.compute(history, cutoff, ctx, target or None)
        out.setdefault("findings", []); out.setdefault("warnings", [])
        out.setdefault("signal", "unknown"); out.setdefault("request_review", False)
        out["salience"] = len(out["findings"])
        out["evidence_ids"] = sorted(set(out.get("evidence_ids", [])))
        if out["signal"] not in SIGNALS: raise ValueError("Invalid tool signal")
        return out

# ----------------------------------------------------------------------------- clinical
DIAGNOSIS_ORDER = {"CN": 0, "MCI": 1, "AD": 2}

class DiagnosisHistory(Tool):
    description = "List revealed diagnoses, transitions, reversions and time since the last diagnosis."
    def compute(self, history, cutoff, ctx, target):
        dx = sorted((e for e in history if e.kind == "diagnosis"), key=lambda e: (e.observed_at, e.evidence_id))
        if not dx: return {"summary": "No diagnosis revealed yet.", "warnings": ["no_diagnosis"], "evidence_ids": []}
        labels = [e.values["diagnosis"] for e in dx]; findings, transitions = [], []
        for a, b in zip(dx, dx[1:]):
            x, y = a.values["diagnosis"], b.values["diagnosis"]
            if x != y:
                transitions.append({"from": x, "to": y, "date": b.observed_at})
                if DIAGNOSIS_ORDER[y] < DIAGNOSIS_ORDER[x]:
                    findings.append(f"Reversion {x}->{y} on {b.observed_at}; label may be unstable.")
        since = _days(dx[-1].observed_at, cutoff)
        if since > 540: findings.append(f"Last diagnosis ({labels[-1]}) is {since} days old; target episode is long-running.")
        dates = sorted({e.observed_at for e in history})
        gaps = [_days(a, b) for a, b in zip(dates, dates[1:]) if _days(a, b) > 0]
        return {"summary": f"{len(dx)} diagnoses; latest {labels[-1]} on {dx[-1].observed_at}.",
                "history": [[e.observed_at, e.values["diagnosis"]] for e in dx[-8:]], "transitions": transitions[-5:],
                "days_since_last_diagnosis": since, "median_gap_between_visit_dates_days": median(gaps) if gaps else None,
                "findings": findings, "signal": "benign" if labels[-1] == "CN" else "adverse",
                "evidence_ids": [e.evidence_id for e in dx[-4:]]}

# key: (label, higher_is_better, HEURISTIC change threshold)
COG = {"MMSE.MMSCORE": ("MMSE", True, 3), "MOCA.MOCA": ("MoCA", True, 3),
       "ADAS.TOTAL13": ("ADAS-Cog13", False, 4), "ADAS.TOTSCORE": ("ADAS-Cog11", False, 3),
       "CDR.CDRSB": ("CDR-SB", False, 1.0), "CDR.CDGLOBAL": ("CDR global", False, 0.5),
       "FAQ.FAQTOTAL": ("FAQ", False, 3), "NEUROBAT.LDELTOTAL": ("Logical Memory delayed", True, 3),
       "NEUROBAT.AVDEL30MIN": ("AVLT delayed", True, 2), "NEUROBAT.CATANIMSC": ("Animal fluency", True, 4),
       "GDSCALE.GDTOTAL": ("GDS-15", False, 3)}

class CognitiveTrajectory(Tool):
    description = "Per-test change, slope and threshold check across revealed cognitive/functional scores."
    targets = tuple(COG)
    def compute(self, history, cutoff, ctx, target):
        ser = series(history, "clinical"); rows, findings, ids = [], [], []
        measured = adverse = strong = 0
        for key, (label, higher_better, threshold) in COG.items():
            pts = ser.get(key)
            if not pts or (target and key != target): continue
            first, last = pts[0], pts[-1]; prev = pts[-2] if len(pts) > 1 else None
            sign = -1 if higher_better else 1            # +ve * sign = worse
            changes = [c for c in ((last[2] - prev[2]) if prev else None, (last[2] - first[2]) if prev else None) if c is not None]
            worse = max((sign * c for c in changes), default=0.0)
            days = _days(prev[0], last[0]) if prev else None
            zc = ctx.norms.z_change("clinical", key, last[2] - prev[2], days) if prev else None
            row = {"test": label, "key": key, "n": len(pts), "first": [first[0], first[2]], "latest": [last[0], last[2]],
                   "change_vs_previous": _r(last[2] - prev[2]) if prev else None, "days_between_last_two": days,
                   "slope_per_year": _r(slope_per_year(pts), 2), "worse_by": _r(worse, 2), "threshold_heuristic": threshold,
                   "z_change_vs_CN": _r(zc, 2)}
            if prev is None or days is None or days <= 0:
                row.pop("threshold_heuristic")
                row["change_status"] = "insufficient distinct dated observations; this is not a diagnostic classification"
            else:
                row["change_threshold_heuristic"] = row.pop("threshold_heuristic")
            rows.append(row); ids += [first[1], last[1]] + ([prev[1]] if prev else [])
            if key.startswith("GDSCALE"):
                if worse >= threshold: findings.append(f"{label} rose by {worse:g}: mood may confound cognitive scores.")
                continue
            if prev is None or days is None or days <= 0:
                continue
            measured += 1
            # With CN change norms a threshold crossing must also exceed typical retest noise (z >= 1).
            noise_ok = zc is None or sign * zc >= ADVERSE_Z
            if worse >= threshold and noise_ok:
                adverse += 1
                # One noisy test is a finding; the SIGNAL needs a strong z, a CDR change, or a second test.
                strong += int(key.startswith("CDR.") or (zc is not None and sign * zc >= 2 * ADVERSE_Z))
                findings.append(f"{label} worsened by {worse:g} (>= {threshold:g}, heuristic); latest {last[2]:g} on {last[0]}.")
            elif -worse >= threshold:
                findings.append(f"{label} improved by {-worse:g}: possible practice effect or fluctuation, not recovery.")
        signal = "unknown" if not measured else ("adverse" if adverse >= 2 or strong else ("indeterminate" if adverse else "benign"))
        return {"summary": f"{measured} cognitive/functional measures; {adverse} worsened beyond heuristic threshold.",
                "tests": rows, "findings": findings, "signal": signal, "evidence_ids": ids,
                "warnings": [] if measured else ["no_cognitive_scores"]}

class CognitiveProfile(Tool):
    description = "Latest cognitive/functional/mood status against screening cut-offs, plus practice-effect check."
    def compute(self, history, cutoff, ctx, target):
        ser = series(history, "clinical"); latest = {k: p[-1] for k, p in ser.items()}
        edu = latest.get("PTDEMOG.PTEDUCAT", (None, None, None))[2]
        def val(k): return latest[k][2] if k in latest else None
        status = {}
        def put(domain, label, key, below):
            v = val(key)
            if v is not None: status.setdefault(domain, []).append({"test": label, "value": v, "date": latest[key][0], "below_cutoff": below(v)})
        put("global", "MMSE", "MMSE.MMSCORE", lambda v: v <= 24)               # HEURISTIC screening cut-off
        put("global", "MoCA", "MOCA.MOCA", lambda v: v < 26)                   # HEURISTIC
        if edu is not None:                                                    # ADNI-style education-adjusted LM-II delayed cut-offs
            cut = 9 if edu >= 16 else 5 if edu >= 8 else 3
            put("memory", f"Logical Memory delayed (education {edu:g}y, cutoff<{cut})", "NEUROBAT.LDELTOTAL", lambda v: v < cut)
        else: put("memory", "Logical Memory delayed (no education on file; no cutoff)", "NEUROBAT.LDELTOTAL", lambda v: None)
        put("memory", "AVLT delayed (no cutoff)", "NEUROBAT.AVDEL30MIN", lambda v: None)
        put("function", "FAQ", "FAQ.FAQTOTAL", lambda v: v >= 9)               # HEURISTIC
        put("function", "CDR global", "CDR.CDGLOBAL", lambda v: v >= 0.5)
        put("function", "CDR-SB", "CDR.CDRSB", lambda v: v >= 0.5)
        put("mood", "GDS-15", "GDSCALE.GDTOTAL", lambda v: v >= 6)             # HEURISTIC
        below = [d for d in ("global", "memory", "function") if any(x["below_cutoff"] for x in status.get(d, []))]
        findings = [f"Below screening cut-off in: {', '.join(below)}."] if below else []
        if any(x["below_cutoff"] for x in status.get("mood", [])): findings.append("GDS-15 suggests depressive symptoms; possible non-AD contributor.")
        recent = {}
        for key in ("MMSE.MMSCORE", "MOCA.MOCA", "ADAS.TOTAL13"):
            n = sum(1 for p in ser.get(key, []) if _days(p[0], cutoff) <= 365)
            if n >= 3: recent[key] = n
        if recent: findings.append(f"Repeated testing within 12 months ({recent}); scores may be inflated by practice.")
        old = [k for k, v in latest.items() if k in COG and _days(v[0], cutoff) > STALE_DAYS]
        warnings = [f"{COG[k][0]} last measured >1 year ago" for k in old]
        measured = sum(len(v) for k, v in status.items() if k != "mood")
        signal = "unknown" if not measured else ("adverse" if below else "benign")
        return {"summary": f"{len(below)} of 3 core domains below screening cut-off.", "domains": status,
                "findings": findings, "signal": signal, "warnings": warnings,
                "evidence_ids": [v[1] for k, v in latest.items() if k in COG]}

# ----------------------------------------------------------------------------- structural
class StructuralAtrophy(Tool):
    description = "Head-size-normalised hippocampus, amygdala, ventricle and cortical thickness: z vs CN and change between scans."
    def compute(self, history, cutoff, ctx, target):
        sm = scans(history, "smri")
        if not sm: return {"summary": "No structural MRI revealed.", "warnings": ["no_smri"], "evidence_ids": []}
        e = sm[-1]; vals = with_derived(e, ctx.labels); norms = ctx.norms; findings, warnings = [], []
        ids = [e.evidence_id]; age = _days(e.observed_at, cutoff)
        if age > STALE_DAYS: warnings.append(f"Latest structural MRI is {age} days old.")
        names = {"hippocampus": ("derived.hippocampus_over_etiv", -1), "amygdala": ("derived.amygdala_over_etiv", -1),
                 "lateral_ventricle": ("derived.lateral_ventricle_over_etiv", 1), "brainseg": ("derived.brainseg_over_etiv", -1),
                 "mean_thickness": ("derived.mean_thickness", -1)}
        table, adverse_z = {}, {}
        for name, (key, sign) in names.items():
            if key not in vals:
                warnings.append(f"missing_measurement:{name}")
                continue
            z = norms.z("smri", key, vals[key]); table[name] = {"value": _r(vals[key], 4), "z_vs_CN": _r(z, 2)}
            if z is not None:
                adverse_z[name] = sign * z
                if sign * z >= ADVERSE_Z: findings.append(f"{name} deviates {sign * z:.1f} SD toward atrophy vs CN reference.")
        fast = None
        if len(sm) > 1:
            p = sm[-2]; days = _days(p.observed_at, e.observed_at); pv = with_derived(p, ctx.labels); ids.append(p.evidence_id)
            for name in ("hippocampus", "lateral_ventricle"):
                key = names.get(name, (None,))[0]
                if key in vals and key in pv and pv[key] and days >= 270:   # shorter gaps: annualised rate is noise
                    pct = 100.0 * (vals[key] - pv[key]) / pv[key] / (days / 365.25)
                    table.setdefault(name, {})["pct_change_per_year"] = _r(pct, 2)
                    zc = norms.z_change("smri", key, vals[key] - pv[key], days); table[name]["z_change_vs_CN"] = _r(zc, 2)
                    bad = (pct <= -3.0) if name == "hippocampus" else (pct >= 6.0)   # HEURISTIC; cross-sectional FreeSurfer is noisy
                    if (zc is not None and names[name][1] * zc >= STRONG_Z) or (zc is None and bad):
                        fast = True; findings.append(f"{name} changed {pct:+.1f}%/yr over {days} days (heuristic change screen; not a validated disease threshold).")
        thick = sorted(((norms.z("smri", f"roi.{i:03d}.ThickAvg", vals.get(f"roi.{i:03d}.ThickAvg")), i) for i in range(1, 201)
                        if f"roi.{i:03d}.ThickAvg" in vals), key=lambda t: (t[0] is None, t[0] if t[0] is not None else 0))
        low = [{"schaefer_roi": i, "z": _r(z, 2)} for z, i in thick if z is not None and z <= -REGION_Z][:TOP_K]
        if low: findings.append(f"{len(low)} cortical parcels with thickness z <= -{REGION_Z:g} (Schaefer index only; no labels on file).")
        eul = norms.z("smri", "global.euler_number", vals.get("global.euler_number"))
        review = eul is not None and eul <= -3.0
        if review: warnings.append("FreeSurfer Euler number far below CN reference: possible poor surface reconstruction.")
        if not norms.available: warnings.append("no_norms: values reported without deviation scoring")
        hip = adverse_z.get("hippocampus")
        n_adv = sum(v >= ADVERSE_Z for v in adverse_z.values())
        if fast or (hip is not None and hip >= STRONG_Z) or n_adv >= 2: signal = "adverse"
        elif adverse_z and max(adverse_z.values()) < 0.5 and not fast: signal = "benign"
        elif adverse_z or fast is not None: signal = "indeterminate"
        else: signal = "unknown"
        return {"summary": f"Structural MRI {e.observed_at}: {len(findings)} notable findings.", "measures": table,
                "acquisition_metadata": {k: v for k, v in vals.items() if k in ("qc.scanner_manufacturer", "qc.scanner_model", "qc.protocol_phase", "qc.field_strength_t")},
                "lowest_thickness_parcels": low, "findings": findings, "signal": signal, "warnings": warnings,
                "request_review": review, "evidence_ids": ids}

# ----------------------------------------------------------------------------- DTI
def _adverse_group_scores(vals, norms, prefix, scalars, sign, groups, delta=None, days=None):
    """Return {group: {scalar: adverse_z}}; +ve = more heuristic adverse. delta/days switch to change z."""
    result = {}
    for g in groups:
        zs = {}
        for s in scalars:
            key = f"{prefix}.{g}.{s}"
            if key not in vals or (delta is not None and key not in delta): continue
            z = norms.z_change("dti", key, delta[key], days) if delta is not None else norms.z("dti", key, vals[key])
            if z is not None: zs[s] = sign[s] * z
        if zs: result[g] = zs
    return result

def _dti_signal(scores):
    """Adverse needs a strong key-group deviation or corroboration across groups; one group at
    ~1 SD is reported as a finding but is not enough (multiple comparisons make it common in controls)."""
    comp = {g: _mean(z.values()) for g, z in scores.items()}
    if not comp: return "unknown", comp
    key = [comp[g] for g in KEY_GROUPS if g in comp]
    n_key = sum(c >= ADVERSE_Z for c in key); n_all = sum(c >= ADVERSE_Z for c in comp.values())
    if any(c >= 2 * ADVERSE_Z for c in key) or n_key >= 2 or n_all >= 3: return "adverse", comp
    return ("benign" if max(comp.values()) < 0.5 else "indeterminate"), comp

def _top_regions(vals, norms, labels, delta=None, days=None):
    rows = []
    for i in labels:
        zs = []
        for s in SCALARS:
            key = f"roi.{i:03d}.{s}"
            if key not in vals or (delta is not None and key not in delta): continue
            z = norms.z_change("dti", key, delta[key], days) if delta is not None else norms.z("dti", key, vals[key])
            if z is not None: zs.append(SIGN[s] * z)
        if zs: rows.append((_mean(zs), i))
    rows.sort(reverse=True)
    return rows

class DtiRegionalProfile(Tool):
    description = "DTI microstructure by anatomical group and top regions as z vs CN reference (positive = heuristic adverse). Optional target: a group name for region detail."
    targets = tuple(R.groups())
    def compute(self, history, cutoff, ctx, target):
        dti = scans(history, "dti")
        if not dti: return {"summary": "No DTI revealed.", "warnings": ["no_dti"], "evidence_ids": []}
        e = dti[-1]; vals = with_derived(e, ctx.labels); age = _days(e.observed_at, cutoff); groups = R.groups(ctx.labels)
        base = {"scan": e.evidence_id, "observed_at": e.observed_at, "age_days": age, "evidence_ids": [e.evidence_id]}
        warnings = [f"Latest DTI is {age} days old."] if age > STALE_DAYS else []
        if not ctx.norms.available:
            raw = {g: {s: _r(vals.get(f"grp.{g}.{s}"), 5) for s in SCALARS} for g in groups}
            return {**base, "summary": "DTI group means; no CN norms loaded so deviation is not scored.", "group_means": raw,
                    "warnings": warnings + ["no_norms"], "signal": "unknown"}
        scores = _adverse_group_scores(vals, ctx.norms, "grp", SCALARS, SIGN, list(groups) + ["all"])
        signal, comp = _dti_signal({g: z for g, z in scores.items() if g != "all"})
        findings = [f"{g}: {c:+.1f} SD toward heuristic adverse pattern (FA down / diffusivity up)." for g, c in
                    sorted(comp.items(), key=lambda t: -t[1]) if c >= ADVERSE_Z][:TOP_K]
        shift = _mean(scores.get("all", {}).values())
        if shift is not None and abs(shift) >= 1.5 and sum(abs(c) >= 1.0 and c * shift > 0 for c in comp.values()) >= 7:
            warnings.append(f"Diffuse whole-brain shift ({shift:+.1f} SD): consider acquisition/processing offset before reading as disease.")
        regions = _top_regions(vals, ctx.norms, ctx.labels)[:TOP_K]
        top = [{"region": ctx.labels[i], "group": R.group_of(ctx.labels[i]), "adverse_z": _r(z, 2)} for z, i in regions if z >= REGION_Z]
        if top: findings.append(f"{len(top)} regions with composite adverse z >= {REGION_Z:g}; top {top[0]['region']} ({top[0]['adverse_z']}).")
        out = {**base, "summary": f"DTI {e.observed_at}: {len(findings)} notable findings.",
               "group_adverse_z": {g: _r(c, 2) for g, c in sorted(comp.items(), key=lambda t: -t[1])},
               "global_shift_z": _r(shift, 2), "top_regions": top, "findings": findings, "signal": signal, "warnings": warnings}
        if target:
            detail = [(_mean(SIGN[s] * ctx.norms.z("dti", f"roi.{i:03d}.{s}", vals.get(f"roi.{i:03d}.{s}")) for s in SCALARS
                             if ctx.norms.z("dti", f"roi.{i:03d}.{s}", vals.get(f"roi.{i:03d}.{s}")) is not None), i) for i in groups[target]]
            out["region_detail"] = [{"region": ctx.labels[i], "adverse_z": _r(z, 2)} for z, i in sorted(
                ((z, i) for z, i in detail if z is not None), reverse=True)[:8]]
        return out

class DtiChangeMap(Tool):
    description = "Change between the last two DTI scans by group and region, scaled by CN annual change (positive = heuristic adverse)."
    def compute(self, history, cutoff, ctx, target):
        dti = scans(history, "dti")
        if len(dti) < 2: return {"summary": "Fewer than two DTI scans; change not estimable.", "warnings": ["insufficient_dti_scans"],
                                 "evidence_ids": [e.evidence_id for e in dti]}
        a, b = dti[-2], dti[-1]; days = _days(a.observed_at, b.observed_at); va, vb = with_derived(a, ctx.labels), with_derived(b, ctx.labels)
        ids = [a.evidence_id, b.evidence_id]
        if days < MIN_INTERVAL_DAYS:
            return {"summary": f"Scans are {days} days apart; annualised change would be dominated by noise.", "warnings": ["interval_too_short"], "evidence_ids": ids}
        delta = {k: vb[k] - va[k] for k in vb if k in va}; groups = R.groups(ctx.labels)
        if not ctx.norms.available:
            pct = {g: _r(100 * delta[f"grp.{g}.FA"] / va[f"grp.{g}.FA"] / (days / 365.25), 2) for g in groups if f"grp.{g}.FA" in delta and va[f"grp.{g}.FA"]}
            return {"summary": "FA percent change per year by group; no CN change norms loaded.", "fa_pct_change_per_year": pct,
                    "interval_days": days, "warnings": ["no_norms"], "evidence_ids": ids}
        scores = _adverse_group_scores(vb, ctx.norms, "grp", SCALARS, SIGN, list(groups), delta=delta, days=days)
        signal, comp = _dti_signal(scores)
        findings = [f"{g}: change {c:+.1f} SD toward heuristic adverse vs CN annual change over {days} days." for g, c in
                    sorted(comp.items(), key=lambda t: -t[1]) if c >= ADVERSE_Z][:TOP_K]
        regions = [(z, i) for z, i in _top_regions(vb, ctx.norms, ctx.labels, delta=delta, days=days)[:TOP_K] if z >= REGION_Z]
        return {"summary": f"DTI change {a.observed_at} -> {b.observed_at}: {len(findings)} notable group changes.",
                "interval_days": days, "group_adverse_change_z": {g: _r(c, 2) for g, c in sorted(comp.items(), key=lambda t: -t[1])},
                "top_regions": [{"region": ctx.labels[i], "adverse_change_z": _r(z, 2)} for z, i in regions],
                "findings": findings, "signal": signal, "evidence_ids": ids}

class DtiConnectivity(Tool):
    description = "Tract-count connectivity: group strength/degree z vs CN (negative strength = heuristic adverse) and global efficiency/density."
    def compute(self, history, cutoff, ctx, target):
        dti = scans(history, "dti")
        if not dti: return {"summary": "No DTI revealed.", "warnings": ["no_dti"], "evidence_ids": []}
        e = dti[-1]; vals = with_derived(e, ctx.labels); ids = [e.evidence_id]
        if not vals.get("qc.tract_available", 1):
            return {"summary": "Tract data unavailable for the latest DTI scan.", "warnings": ["tract_unavailable"], "evidence_ids": ids, "request_review": True}
        if not ctx.norms.available: return {"summary": "Connectivity values present; no CN norms loaded.", "warnings": ["no_norms"], "evidence_ids": ids}
        groups, comp, findings = list(R.groups(ctx.labels)), {}, []
        for g in groups:
            zs = [-ctx.norms.z("dti", f"grpt.{g}.{s}", vals[f"grpt.{g}.{s}"]) for s in ("strength", "degree")
                  if f"grpt.{g}.{s}" in vals and ctx.norms.z("dti", f"grpt.{g}.{s}", vals[f"grpt.{g}.{s}"]) is not None]
            if zs: comp[g] = _mean(zs)
        for key in ("tract.global_efficiency", "tract.density"):
            if key in vals:
                z = ctx.norms.z("dti", key, vals[key])
                if z is not None: comp[key.split(".")[1]] = -z
        findings = [f"{g}: connectivity {c:+.1f} SD toward heuristic adverse (lower)." for g, c in sorted(comp.items(), key=lambda t: -t[1]) if c >= ADVERSE_Z][:TOP_K]
        signal = "unknown" if not comp else ("adverse" if findings else ("benign" if max(comp.values()) < 0.5 else "indeterminate"))
        return {"summary": f"Connectivity {e.observed_at}: {len(findings)} notable findings.",
                "adverse_z": {g: _r(c, 2) for g, c in sorted(comp.items(), key=lambda t: -t[1])},
                "findings": findings, "signal": signal, "evidence_ids": ids}

class DtiQuality(Tool):
    description = "DTI quality screen: completeness, extreme regional values, whole-brain offset, tract availability, repeat-scan interval."
    def compute(self, history, cutoff, ctx, target):
        dti = scans(history, "dti")
        if not dti: return {"summary": "No DTI revealed.", "warnings": ["no_dti"], "evidence_ids": []}
        e = dti[-1]; vals = with_derived(e, ctx.labels); warnings, findings, review = [], [], False
        present = sum(1 for i in range(1, 117) if all(f"roi.{i:03d}.{s}" in vals for s in SCALARS))
        n_roi_keys = sum(1 for k in vals if k.startswith("roi."))
        if n_roi_keys >= 116 and present < 116:
            warnings.append(f"Only {present}/116 regions have all four scalars."); review = True
        elif present < 116:
            warnings.append(f"Not a full AAL116 record ({n_roi_keys} ROI values); completeness and extreme-value screens skipped.")
        if vals.get("qc.tract_available") == 0: warnings.append("Tract data unavailable."); review = True
        for s in SCALARS:
            xs = [vals[f"roi.{i:03d}.{s}"] for i in range(1, 117) if f"roi.{i:03d}.{s}" in vals]
            if s == "FA" and xs and (min(xs) < 0 or max(xs) > 1): warnings.append("FA outside [0,1]."); review = True
        extreme = total = 0; extreme_groups = set()
        if ctx.norms.available and ctx.atlas_verified:
            for i in range(1, 117):
                for s in SCALARS:
                    z = ctx.norms.z("dti", f"roi.{i:03d}.{s}", vals.get(f"roi.{i:03d}.{s}"))
                    if z is not None:
                        total += 1
                        if abs(z) >= EXTREME_Z: extreme += 1; extreme_groups.add(R.group_of(ctx.labels[i]))
            # Focal extremes can be real disease. Only a DIFFUSE pattern (many anatomical groups) suggests a processing problem.
            if total and extreme / total > 0.05 and len(extreme_groups) >= 7:
                warnings.append(f"{extreme}/{total} region-scalars have |z| >= {EXTREME_Z:g} across {len(extreme_groups)} groups: likely processing or registration problem."); review = True
            elif total and extreme / total > 0.05:
                findings.append(f"{extreme}/{total} region-scalars have |z| >= {EXTREME_Z:g}, confined to {len(extreme_groups)} groups: focal, so not treated as a QC failure.")
            offset = [ctx.norms.z("dti", f"grp.all.{s}", vals.get(f"grp.all.{s}")) for s in ("FA", "MD")]
            if all(z is not None for z in offset) and max(abs(z) for z in offset) >= 2.0:
                findings.append(f"Whole-brain FA/MD offset (z {offset[0]:+.1f}/{offset[1]:+.1f}): possible scanner or protocol shift.")
        else: warnings.append("no_verified_norms_and_atlas: extreme-value and offset screens skipped")
        if len(dti) > 1:
            gap = _days(dti[-2].observed_at, e.observed_at)
            if gap < 30: findings.append(f"Previous DTI only {gap} days earlier: repeat scan, check for failed first acquisition.")
        lag = _days(e.observed_at, e.available_at)
        if lag > 0: findings.append(f"Scan became available {lag} days after acquisition.")
        return {"summary": "DTI quality: " + ("problems found." if review else "no hard failures."),
                "regions_complete": present, "extreme_fraction": _r(extreme / total, 4) if total else None,
                "findings": findings, "warnings": warnings, "request_review": review,
                "signal": "unknown", "evidence_ids": [e.evidence_id]}

class FcSummary(Tool):
    description = "Functional connectivity: motion/coverage QC, global FC and ALFF/fALFF deviation vs CN, change since previous scan."
    def compute(self, history, cutoff, ctx, target):
        fc = scans(history, "fc")
        if not fc: return {"summary": "No functional connectivity revealed.", "warnings": ["no_fc"], "evidence_ids": []}
        e = fc[-1]; v = e.values; warnings, findings, review = [], [], False
        total = v.get("qc.total_regions"); valid = v.get("qc.valid_regions")
        missing_qc = [k for k in ("qc.total_regions", "qc.valid_regions", "qc.mean_fd", "qc.pct_fd_gt_0_5mm") if k not in v]
        if missing_qc: warnings.append("Missing QC fields: " + ", ".join(missing_qc))
        if total and valid is not None and valid / total < 0.9: warnings.append(f"Only {valid:g}/{total:g} regions valid."); review = True
        if v.get("qc.mean_fd", 0) > 0.5: warnings.append(f"High motion: mean FD {v['qc.mean_fd']:.2f} mm (HEURISTIC limit 0.5)."); review = True
        if v.get("qc.pct_fd_gt_0_5mm", 0) > 20: warnings.append("More than 20% of frames exceed 0.5 mm FD (HEURISTIC)."); review = True
        glob = {}
        for key in ("pearson_fc.mean", "pearson_fc.mean_absolute", "partial_fc.mean_absolute"):
            if key in v:
                z = ctx.norms.z("fc", key, v[key]); glob[key] = {"value": _r(v[key], 4), "z_vs_CN": _r(z, 2)}
                if z is not None and abs(z) >= 2.0: findings.append(f"{key} deviates {z:+.1f} SD from CN reference.")
        rows = []
        for suffix in ("roi_alff", "roi_falff"):
            zs = [(ctx.norms.z("fc", k, x), k) for k, x in v.items() if k.endswith("." + suffix) and ctx.norms.z("fc", k, x) is not None]
            if zs:
                rows.append({"measure": suffix, "mean_z": _r(_mean(z for z, _ in zs), 2), "n_regions": len(zs)})
                worst = sorted(zs, key=lambda t: -abs(t[0]))[:3]
                if abs(worst[0][0]) >= REGION_Z: findings.append(f"{suffix}: most deviant parcel {worst[0][1].split('.')[1]} (z {worst[0][0]:+.1f}).")
        if not ctx.norms.available: warnings.append("no_norms: FC deviation not scored")
        return {"summary": f"FC {e.observed_at}: {'QC problem' if review else 'QC incomplete' if missing_qc else 'no configured QC threshold exceeded'}; {len(findings)} notable findings.",
                "global": glob, "regional_amplitude": rows, "findings": findings, "warnings": warnings,
                "request_review": review, "signal": "unknown", "evidence_ids": [e.evidence_id]}

# ----------------------------------------------------------------------------- cross-cutting
class TemporalAlignment(Tool):
    description = "Per-modality latest date, age at cutoff, gaps and nearest-before alignment of imaging to cognitive testing."
    def compute(self, history, cutoff, ctx, target):
        by = {}
        for e in history:
            if e.kind != "diagnosis": by.setdefault(e.modality, []).append(e)
        rows, findings, warnings, ids = {}, [], [], []
        cog = [e for e in by.get("clinical", []) if e.kind == "assessment"]
        last_cog = max((e.observed_at for e in cog), default=None)
        for modality, items in sorted(by.items()):
            dates = sorted({e.observed_at for e in items}); last = items and max(items, key=lambda e: (e.observed_at, e.evidence_id))
            gaps = [_days(a, b) for a, b in zip(dates, dates[1:])]
            rows[modality] = {"n_dates": len(dates), "latest": dates[-1], "age_days": _days(dates[-1], cutoff),
                              "median_gap_days": median(gaps) if gaps else None,
                              "availability_lag_days": median(_days(e.observed_at, e.available_at) for e in items),
                              "days_from_latest_cognitive_test": _days(dates[-1], last_cog) if last_cog and modality != "clinical" else None}
            rows[modality]["acquisition_metadata"] = {k: v for k, v in last.values.items() if k in ("qc.scanner_manufacturer", "qc.scanner_model", "qc.protocol_phase", "qc.field_strength_t")}
            ids.append(last.evidence_id)
            if rows[modality]["age_days"] > STALE_DAYS: findings.append(f"{modality}: latest evidence is {rows[modality]['age_days']} days old.")
            gap = rows[modality]["days_from_latest_cognitive_test"]
            if gap is not None and abs(gap) > STALE_DAYS: findings.append(f"{modality} and latest cognitive test are {abs(gap)} days apart; do not read them as simultaneous.")
        missing = [m for m in ("clinical", "dti", "smri", "fc") if m not in by]
        if missing: warnings.append("No revealed evidence for: " + ", ".join(missing))
        return {"summary": f"{len(by)} modalities with revealed evidence.", "modalities": rows,
                "findings": findings, "warnings": warnings, "evidence_ids": ids}

class ModelDrivers(Tool):
    description = "What changed in the numeric model forecast since the previous one, and which features drove it."
    def compute(self, history, cutoff, ctx, target):
        mo, prev = ctx.model_output, ctx.previous_forecast
        if not mo: return {"summary": "No model output available.", "warnings": ["no_model_output"], "evidence_ids": []}
        now = mo["probabilities"]; out = {"probabilities_now": {k: _r(v, 3) for k, v in now.items()}, "evidence_ids": []}
        findings = []
        if prev:
            old = dict(zip(("CN", "MCI", "AD"), prev["probabilities"]))
            delta = {k: _r(now[k] - old[k], 3) for k in now}; out.update(probabilities_previous={k: _r(v, 3) for k, v in old.items()}, delta=delta)
            big = [k for k, v in delta.items() if abs(v) >= 0.10]
            if big: findings.append("Forecast moved by >= 0.10 for: " + ", ".join(f"{k} ({delta[k]:+.2f})" for k in big))
            new = sorted(set(mo.get("evidence_ids", [])) - set(prev["evidence_ids"])); out["new_evidence_ids"] = new[:12]
            out["evidence_ids"] = [i for i in new[:12] if i in {e.evidence_id for e in history}]
        else: out["delta"] = None
        drivers = mo.get("drivers")
        if drivers: out["top_drivers"] = drivers[:TOP_K]
        else: out.setdefault("warnings", []).append("Predictor provides no feature attribution (e.g. demo predictor).")
        out.update(summary="Model forecast change and drivers.", findings=findings)
        return out

class InspectRegion(Tool):
    description = "Drill into one AAL region (target = label such as Hippocampus_L or index): DTI scalars over time with z vs CN."
    def compute(self, history, cutoff, ctx, target):
        index = R.region_index(target, ctx.labels) if target else None
        if index is None: return {"summary": "Unknown or missing region target.", "warnings": ["bad_target"], "evidence_ids": []}
        rows, ids = [], []
        for e in scans(history, "dti")[-4:]:
            row = {"date": e.observed_at, "evidence_id": e.evidence_id}; ids.append(e.evidence_id)
            for s in SCALARS:
                key = f"roi.{index:03d}.{s}"
                if key in e.values: row[s] = {"value": _r(e.values[key], 5), "z_vs_CN": _r(ctx.norms.z("dti", key, e.values[key]), 2)}
            for s in ("strength", "degree"):
                key = f"tract.{index:03d}.{s}"
                if key in e.values: row[s] = _r(e.values[key], 2)
            rows.append(row)
        return {"summary": f"{ctx.labels[index]} ({R.group_of(ctx.labels[index])}) over {len(rows)} scans.", "region": ctx.labels[index],
                "scans": rows, "evidence_ids": ids, "warnings": [] if rows else ["no_dti"]}

class CrossModalityConcordance(Tool):
    description = "Compare adverse/benign signals across cognition, structural MRI and DTI; flag discordance."
    def compute(self, history, cutoff, ctx, target):
        parts = {"cognition_profile": CognitiveProfile(), "cognition_trajectory": CognitiveTrajectory(),
                 "structural_mri": StructuralAtrophy(), "dti_profile": DtiRegionalProfile(), "dti_change": DtiChangeMap()}
        signals, ids = {}, []
        for name, tool in parts.items():
            r = tool.run(history, history[0].patient if history else "", cutoff, ctx) if history else {"signal": "unknown", "evidence_ids": []}
            signals[name] = r["signal"]; ids += r["evidence_ids"]
        known = {k: v for k, v in signals.items() if v in ("adverse", "benign")}
        adverse = sorted(k for k, v in known.items() if v == "adverse"); benign = sorted(k for k, v in known.items() if v == "benign")
        findings = []
        domains = {"clinical" if k.startswith("cognition") else "dti" if k.startswith("dti") else "smri" for k in known}
        if len(domains) < 2: verdict = "insufficient"
        elif not benign: verdict = "concordant_adverse"
        elif not adverse: verdict = "concordant_benign"
        else:
            verdict = "discordant"; findings.append(f"Discordant: adverse in {', '.join(adverse)}; benign in {', '.join(benign)}.")
        return {"summary": f"Cross-modality verdict: {verdict}.", "verdict": verdict, "signals": signals, "findings": findings,
                "signal": {"concordant_adverse": "adverse", "concordant_benign": "benign", "discordant": "indeterminate"}.get(verdict, "unknown"),
                "evidence_ids": ids}

REGISTRY = {
    "diagnosis_history": "agentic_ad.tools:DiagnosisHistory", "cognitive_trajectory": "agentic_ad.tools:CognitiveTrajectory",
    "cognitive_profile": "agentic_ad.tools:CognitiveProfile", "structural_atrophy": "agentic_ad.tools:StructuralAtrophy",
    "dti_regional_profile": "agentic_ad.tools:DtiRegionalProfile", "dti_change_map": "agentic_ad.tools:DtiChangeMap",
    "dti_connectivity": "agentic_ad.tools:DtiConnectivity", "dti_quality": "agentic_ad.tools:DtiQuality",
    "fc_summary": "agentic_ad.tools:FcSummary", "temporal_alignment": "agentic_ad.tools:TemporalAlignment",
    "model_drivers": "agentic_ad.tools:ModelDrivers", "inspect_region": "agentic_ad.tools:InspectRegion",
    "cross_modality_concordance": "agentic_ad.tools:CrossModalityConcordance"}

# Which cheap tools each specialist may call itself. Every tool is read-only and allowlisted.
EXPERT_TOOLBOX = {
    "neurologist": ("diagnosis_history", "cognitive_trajectory", "cross_modality_concordance", "model_drivers"),
    "neuropsychologist": ("cognitive_profile", "cognitive_trajectory", "temporal_alignment"),
    "radiologist": ("structural_atrophy", "dti_regional_profile", "dti_change_map", "dti_connectivity", "inspect_region"),
    "imaging_technologist": ("dti_quality", "fc_summary", "temporal_alignment"),
    "geriatrician": ("cognitive_profile", "cognitive_trajectory"),
}
