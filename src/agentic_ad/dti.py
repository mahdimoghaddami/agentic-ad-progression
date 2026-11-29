"""Read existing AAL ROI CSVs and tract counts; never read diagnosis-bearing metadata.json."""
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from .contracts import Event
from .adni import write_events

def graph_metrics(matrix):
    """Global density and weighted efficiency of the 116x116 tract-count graph (a few ms with numpy).
    Skipped silently when numpy is absent so the core package keeps zero dependencies."""
    try: import numpy as np
    except ImportError: return {}
    m = np.array(matrix, dtype=float); np.fill_diagonal(m, 0.0); m = np.maximum(m, m.T)
    n = len(m); out = {"tract.density": float((m > 0).sum() / (n * (n - 1)))}
    w = np.log1p(m); dist = np.where(w > 0, 1.0 / np.where(w > 0, w, 1), np.inf); np.fill_diagonal(dist, 0.0)
    for k in range(n): dist = np.minimum(dist, dist[:, k:k+1] + dist[k:k+1, :])
    inv = np.where(np.isfinite(dist) & (dist > 0), 1.0 / np.where(dist > 0, dist, 1), 0.0)
    out["tract.global_efficiency"] = float(inv.sum() / (n * (n - 1)))
    return out

def export_existing(roi_root, tract_root, output, subjects=None, limit=None):
    root = Path(roi_root)
    if not root.is_dir(): raise FileNotFoundError(root)
    events, skipped = [], []
    for folder in sorted(root.iterdir()):
        match = re.fullmatch(r"(\d{3}_S_\d+)_(\d{4}-\d{2}-\d{2})", folder.name)
        if not match: continue
        patient, day = match.groups()
        if subjects is not None and patient not in subjects: continue
        values, sources = {}, []
        complete = True
        roi_dir = folder / "roi_stats" / "aal"
        if not roi_dir.is_dir(): roi_dir = folder / "roi_stats"
        for scalar, label in (("fa", "FA"), ("md", "MD"), ("rd", "RD"), ("ad", "AxD")):
            path = roi_dir / f"roi_{scalar}_stats.csv"
            if not path.is_file():
                complete = False; skipped.append({"visit": folder.name, "missing": str(path)}); break
            sources.append(f"{path};sha256={hashlib.sha256(path.read_bytes()).hexdigest()}")
            ids = set()
            with path.open(newline="", encoding="utf-8-sig") as handle:
                for row in csv.DictReader(handle):
                    idx = int(row["roi_id"])
                    if idx not in range(1, 117) or idx in ids: raise ValueError(f"Unexpected/duplicate AAL index in {path}")
                    ids.add(idx)
                    value = float(row[f"mean_{scalar}"])
                    if math.isfinite(value) and value >= 0:
                        values[f"roi.{idx:03d}.{label}"] = value
            if len(ids) != 116: raise ValueError(f"Expected 116 ROI rows in {path}")
        if not complete: continue
        counts = Path(tract_root) / folder.name / "connectome_counts.csv" if tract_root else None
        if counts and counts.is_file():
            with counts.open(newline="", encoding="utf-8-sig") as handle:
                matrix = [[float(v) for v in row] for row in csv.reader(handle) if row]
            if len(matrix) != 116 or any(len(row) != 116 for row in matrix):
                raise ValueError(f"Expected 116 x 116 tract count matrix in {counts}")
            if any(not math.isfinite(v) or v < 0 for row in matrix for v in row):
                raise ValueError(f"Invalid tract counts: {counts}")
            for i, row in enumerate(matrix):
                weights = [v for j, v in enumerate(row) if j != i]
                values[f"tract.{i+1:03d}.strength"] = sum(weights)
                values[f"tract.{i+1:03d}.degree"] = sum(v > 0 for v in weights)
            values.update(graph_metrics(matrix))
            sources.append(f"{counts};sha256={hashlib.sha256(counts.read_bytes()).hexdigest()}")
        values["qc.tract_available"] = int(bool(counts and counts.is_file()))
        events.append(Event(patient, f"dti:{folder.name}", day, day, "dti", "derived_dti", values,
                            " | ".join(sources), "scan-date proxy; processing availability not recorded"))
        if limit and len(events) >= limit: break
    write_events(events, output)
    result = {"events": len(events), "patients": len({e.patient for e in events}), "skipped": skipped,
              "representation": "464 ROI means plus 232 tract summaries where available; tabular prototype, not GraphSAGE",
              "ignored": "metadata.json labels, nearest diagnosis, converter flags, global adjacency, extra image modalities"}
    Path(str(output)+".audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return {**result, "skipped": len(skipped), "audit": str(output)+".audit.json"}
