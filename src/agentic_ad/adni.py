"""Allowlisted clinical ingestion. Never merge arbitrary CSV columns into model inputs."""
import csv
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
from .contracts import Event

TABLES = {
    "DXSUM": ("diagnosis", "EXAMDATE", {"DIAGNOSIS": [1, 3]}),
    "PTDEMOG": ("assessment", "VISDATE", {"PTGENDER": [1, 2], "PTEDUCAT": [0, 30]}),
    "MMSE": ("assessment", "VISDATE", {"MMSCORE": [0, 30]}),
    "MOCA": ("assessment", "VISDATE", {"MOCA": [0, 30]}),
    "ADAS": ("assessment", "VISDATE", {"TOTAL13": [0, 85], "TOTSCORE": [0, 70]}),
    "CDR": ("assessment", "VISDATE", {"CDGLOBAL": [0, 3], "CDRSB": [0, 18]}),
    "FAQ": ("assessment", "VISDATE", {"FAQTOTAL": [0, 30]}),
    "NEUROBAT": ("assessment", "VISDATE", {"LDELTOTAL": [0, 30], "AVDEL30MIN": [0, 15], "CATANIMSC": [0, 100]}),
    "GDSCALE": ("assessment", "VISDATE", {"GDTOTAL": [0, 15]})
}
RECOMMENDED = ["DATADIC", "DXSUM", "PTDEMOG", "REGISTRY", "VISITS", "ROSTER", "MMSE",
               "MOCA", "ADAS", "CDR", "FAQ", "NEUROBAT", "GDSCALE", "NPIQ", "ECOGPT", "ECOGSP",
               "RECCMEDS", "NEUROEXM", "LOCLAB", "APOERES"]

def find(root, table):
    return sorted(p for p in Path(root).rglob("*.csv") if p.name.split("_")[0].upper() == table)

def inventory(root):
    return {name: [str(p) for p in find(root, name)] for name in RECOMMENDED}

def iso(value):
    value = (value or "").strip()
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%Y-%m-%d %H:%M:%S"):
        try: return datetime.strptime(value, fmt).date().isoformat()
        except ValueError: pass
    raise ValueError(f"Unrecognized date {value!r}")

def import_clinical(root, output, subjects=None, availability="assessment", tables=None):
    events, report, _ = collect_clinical(root, subjects, availability, tables)
    write_events(events, output)
    Path(str(output)+".audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def collect_clinical(root, subjects=None, availability="assessment", tables=None, *, quarantine_diagnoses=False):
    """Apply the clinical allowlist, optionally identifying subjects with ambiguous diagnoses."""
    if availability not in ("assessment", "entry"):
        raise ValueError("Availability must be assessment or entry")
    events, counts, hashes, quarantined = [], Counter(), {}, set()
    for table, (kind, date_column, fields) in (tables or TABLES).items():
        files = find(root, table)
        if not files:
            counts[f"missing_table.{table}"] += 1
            continue
        if len(files) != 1: raise ValueError(f"Choose one release of {table}, found {len(files)}")
        path = files[0]
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if date_column not in reader.fieldnames:
                raise ValueError(f"{table}: missing {date_column}; provide reviewed table mapping")
            for row_no, row in enumerate(reader, 2):
                patient = row.get("PTID", "").strip()
                if not patient or (subjects is not None and patient not in subjects): continue
                if row.get("HAS_QC_ERROR", "").strip() in ("1", "Y", "true"):
                    counts[f"qc_excluded.{table}"] += 1
                    continue
                try:
                    observed = iso(row[date_column])
                    available = max(observed, iso(row.get("USERDATE"))) if availability == "entry" else observed
                except ValueError:
                    counts[f"missing_date.{table}"] += 1
                    continue
                values = {}
                for field, (low, high) in fields.items():
                    try: value = float(row[field])
                    except (KeyError, TypeError, ValueError): continue
                    if low <= value <= high: values[f"{table}.{field}"] = value
                if kind == "diagnosis":
                    dx = values.get("DXSUM.DIAGNOSIS")
                    if dx not in (1, 2, 3):
                        counts["unmapped_diagnosis"] += 1
                        continue
                    if dx == 3 and not (row.get("DXDDUE", "").strip() == "1" or
                            (row.get("PHASE") == "ADNI1" and row.get("DXAD", "").strip() == "1")):
                        if quarantine_diagnoses:
                            quarantined.add(patient)
                            counts["unconfirmed_ad_rows"] += 1
                            continue
                        raise ValueError(f"{patient} {observed}: dementia not confirmed as AD; resolve cohort/target definition before import. Source {path.name}:{row_no}")
                    values = {"diagnosis": {1: "CN", 2: "MCI", 3: "AD"}[dx]}
                if not values:
                    counts[f"empty_features.{table}"] += 1
                    continue
                eid = f"{table}:{row_no}"
                events.append(Event(patient, eid, observed, available, "clinical", kind, values,
                    f"{path.name}:row={row_no};sha256={hashes[str(path)]}",
                    "assessment-date proxy" if availability == "assessment" else "USERDATE entry-date proxy"))
                counts[f"included.{table}"] += 1
    # The caller handles duplicate diagnosis dates before building a replay schedule.
    report = {"availability_assumption": availability, "counts": dict(counts), "source_hashes": hashes,
              "patients": len({e.patient for e in events}), "events": len(events),
              "limitations": "Entry/assessment dates are proxies, not proven real-time availability; later record corrections may remain."}
    return events, report, quarantined

def write_events(events, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        for e in sorted(events, key=lambda e: (e.patient, e.available_at, e.evidence_id)):
            handle.write(json.dumps(e.dictionary(), allow_nan=False)+"\n")

def import_dti(manifest, output):
    """Derived ROI/tract summary manifest, not raw diffusion image preprocessing."""
    events = []
    with open(manifest, encoding="utf-8-sig", newline="") as handle:
        for number, row in enumerate(csv.DictReader(handle), 2):
            values = {}
            for key, val in row.items():
                if key.startswith(("roi.", "tract.", "qc.")) and val:
                    values[key] = float(val)
            if not values: raise ValueError(f"No numeric DTI features at row {number}")
            events.append(Event(row["patient"], f"dti:{number}", iso(row["observed_at"]), iso(row["available_at"]),
                          "dti", "derived_dti", values, row["source"], row.get("availability_basis", "recorded")))
    write_events(events, output)
    return {"events": len(events)}
