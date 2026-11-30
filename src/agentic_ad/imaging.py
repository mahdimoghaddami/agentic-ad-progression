"""Import derived FC/FreeSurfer measurements, never imaging-table diagnoses.

Dates are acquisition-date proxies, not verified processing availability dates.
Use one atlas per FC event file. NumPy is required only for FC import.
"""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
from .contracts import Event
from .adni import write_events

def identity(tag):
    m = re.fullmatch(r"sub-(\d{3})S(\d+)_ses-(\d{8})", tag)
    if not m:
        raise ValueError(f"Invalid ADNI session identifier: {tag}")
    site, rid, day = m.groups()
    return f"{site}_S_{rid}", datetime.strptime(day, "%Y%m%d").date().isoformat()

def provenance(path):
    return f"{path.name};sha256={hashlib.sha256(path.read_bytes()).hexdigest()}"

def fc_events(root, subjects=None):
    import numpy as np
    sizes = {"schaefer200_subcort14": 214, "destrieux148_subcort14": 162}
    root = Path(root)
    if root.name not in sizes:
        raise ValueError("Select exactly one supported atlas directory")
    n = sizes[root.name]
    events = []
    for path in sorted(root.glob("*.npz")):
        patient, day = identity(path.stem)
        if subjects is not None and patient not in subjects:
            continue
        values = {}
        with np.load(path, allow_pickle=False) as z:
            tag = str(z["subject"].item()) + "_" + str(z["session"].item())
            if tag != path.stem or str(z["atlas"].item()) != root.name:
                raise ValueError(f"Identity/atlas mismatch: {path.name}")
            valid = z["valid_roi_mask"]
            if valid.shape != (n,) or valid.dtype.kind != "b":
                raise ValueError("Invalid ROI mask")
            values["qc.valid_regions"] = int(valid.sum())
            values["qc.total_regions"] = n
            for field in ("pearson_fc", "partial_fc"):
                matrix = z[field]
                if matrix.shape != (n, n):
                    raise ValueError("Incorrect FC matrix shape")
                block = matrix[np.ix_(valid, valid)]
                if not np.isfinite(block).all() or not np.allclose(block, block.T, atol=1e-5):
                    raise ValueError("Nonfinite or asymmetric valid FC block")
                if (np.abs(block) > 1.0001).any():
                    raise ValueError("Correlation outside [-1, 1]")
                upper = block[np.triu_indices(len(block), 1)]
                if len(upper):
                    values[field + ".mean"] = float(upper.mean())
                    values[field + ".mean_absolute"] = float(np.abs(upper).mean())
                for i in np.flatnonzero(valid):
                    neighbors = valid.copy(); neighbors[i] = False
                    if neighbors.any():
                        values[f"roi.{i+1:03d}.{field}_absolute_mean"] = float(np.abs(matrix[i, neighbors]).mean())
            for field in ("roi_alff", "roi_falff", "roi_coverage"):
                array = z[field]
                if array.shape != (n,):
                    raise ValueError("Incorrect regional vector shape")
                for i in np.flatnonzero(valid):
                    if np.isfinite(array[i]):
                        values[f"roi.{i+1:03d}.{field}"] = float(array[i])
            for field in ("mean_fd", "max_fd", "pct_fd_gt_0_5mm", "tr_s", "n_volumes_clean"):
                value = float(z[field].item())
                if math.isfinite(value): values["qc." + field] = value
        events.append(Event(patient, f"fc:{root.name}:{path.stem}", day, day, "fc", "derived_fc", values,
                            provenance(path), "scan-date proxy; processing availability not recorded"))
    return events

CORTICAL = ("NumVert", "SurfArea", "GrayVol", "ThickAvg", "ThickStd", "MeanCurv", "GausCurv", "FoldInd", "CurvInd", "WGPctMean", "WGPctStd", "WGPctSNR")
GLOBAL = ("eTIV", "BrainSegVol", "BrainSegVolNotVent", "VentricleChoroidVol", "CortexVol", "lhCortexVol", "rhCortexVol", "CerebralWhiteMatterVol", "lhCerebralWhiteMatterVol", "rhCerebralWhiteMatterVol", "SubCortGrayVol", "TotalGrayVol", "SupraTentorialVol", "SupraTentorialVolNotVent", "lh_MeanThickness", "rh_MeanThickness", "lh_WhiteSurfArea", "rh_WhiteSurfArea", "lh_SurfaceHoles", "rh_SurfaceHoles", "total_SurfaceHoles", "lh_euler_number", "rh_euler_number", "mean_euler_number", "euler_number")

def numeric(row, names, prefix=""):
    result = {}
    for key in names:
        try: value = float(row[key])
        except (KeyError, ValueError, TypeError): continue
        if math.isfinite(value): result[prefix + key] = value
    return result

SUBCORTICAL = ("NVoxels", "Volume_mm3", "normMean", "normStdDev")

def smri_events(root, subjects=None):
    root = Path(root)
    global_path = root / "freesurfer_session_global.csv"
    cortical_path = root / "freesurfer_cortical_schaefer200.csv"
    subcort_path = root / "freesurfer_subcortical_14.csv"
    records = {}
    with global_path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            tag = row["session_tag"]
            patient, _ = identity(tag)
            if subjects is not None and patient not in subjects: continue
            if row["Subject"] != patient: raise ValueError("sMRI identity mismatch")
            day = datetime.strptime(row["T1_Study_Date"], "%Y-%m-%d").date().isoformat()
            if tag in records: raise ValueError("Duplicate sMRI session")
            # Explicit measurement names; never import Diagnosis, Age, Visit or Days_Apart.
            volumes = [k for k in row if k.endswith("_Volume_mm3")]
            values = numeric(row, (*GLOBAL, *volumes), "global.")
            for source, key in (("ScannerManufacturer", "qc.scanner_manufacturer"), ("ScannerModel", "qc.scanner_model"), ("MRIProtocolPhase", "qc.protocol_phase")):
                if row.get(source, "").strip(): values[key] = row[source].strip()
            if row.get("MagneticFieldStrength"):
                field = numeric(row, ("MagneticFieldStrength",))
                if field: values["qc.field_strength_t"] = field["MagneticFieldStrength"]
            records[tag] = [patient, day, values, set(), set()]
    with cortical_path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["session_tag"] not in records: continue
            rec = records[row["session_tag"]]
            idx = int(row["roi_index"])
            if idx not in range(1, 201) or idx in rec[3]: raise ValueError("Invalid/duplicate cortical ROI")
            rec[3].add(idx)
            rec[2].update(numeric(row, CORTICAL, f"roi.{idx:03d}."))
    source = provenance(global_path) + " | " + provenance(cortical_path)
    if subcort_path.is_file():
        with subcort_path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["session_tag"] not in records: continue
                rec = records[row["session_tag"]]
                idx = int(row["subcort_index"])
                if idx not in range(1, 15) or idx in rec[4]: raise ValueError("Invalid/duplicate subcortical ROI")
                rec[4].add(idx)
                rec[2].update(numeric(row, SUBCORTICAL, f"subcort.{idx:02d}."))
                struct = (row.get("aseg_struct_name") or "").strip()
                if struct:
                    vol = numeric(row, ("Volume_mm3",))
                    if vol: rec[2][f"global.{struct}_Volume_mm3"] = vol["Volume_mm3"]
        source += " | " + provenance(subcort_path)
    result = []
    for tag, (patient, day, values, rois, subcort_rois) in records.items():
        values["qc.regions_present"] = len(rois)
        if subcort_path.is_file():
            values["qc.subcortical_regions_present"] = len(subcort_rois)
        result.append(Event(patient, f"smri:{tag}", day, day, "smri", "derived_smri", values, source,
                            "T1 acquisition-date proxy; processing availability not recorded"))
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modality", choices=["fc", "smri"])
    parser.add_argument("--root", required=True)
    parser.add_argument("--subjects", help="Optional text file of ADNI PTIDs")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if Path(args.out).exists(): raise FileExistsError(args.out)
    subjects = set(Path(args.subjects).read_text().split()) if args.subjects else None
    events = (fc_events if args.modality == "fc" else smri_events)(args.root, subjects)
    if not events: raise ValueError("No matching imaging events")
    ids = [(e.patient, e.evidence_id) for e in events]
    if len(ids) != len(set(ids)): raise ValueError("Duplicate imaging evidence")
    write_events(events, args.out)
    summary = {"events": len(events), "participants": len({e.patient for e in events}), "modality": args.modality,
               "availability": "acquisition date proxy", "diagnosis_columns_imported": False}
    Path(args.out + ".audit.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

if __name__ == "__main__": main()
