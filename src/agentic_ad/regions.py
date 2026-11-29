"""AAL116 region labels and coarse anatomical groups.

ASSUMPTION TO VERIFY: the default order below is the standard AAL116 index order (1..116).
The DTI importer reads ``roi_id`` 1..116 from the ROI CSVs. Compare this list with the
lookup files in ``data/dti/atlas_labels`` before trusting group-level summaries. A different
order can be supplied with ``load_labels(path)`` (CSV with columns ``index,label``).
"""
import csv
from pathlib import Path

_BASE = (
    "Precentral", "Frontal_Sup", "Frontal_Sup_Orb", "Frontal_Mid", "Frontal_Mid_Orb", "Frontal_Inf_Oper",
    "Frontal_Inf_Tri", "Frontal_Inf_Orb", "Rolandic_Oper", "Supp_Motor_Area", "Olfactory",
    "Frontal_Sup_Medial", "Frontal_Med_Orb", "Rectus", "Insula", "Cingulum_Ant", "Cingulum_Mid",
    "Cingulum_Post", "Hippocampus", "ParaHippocampal", "Amygdala", "Calcarine", "Cuneus", "Lingual",
    "Occipital_Sup", "Occipital_Mid", "Occipital_Inf", "Fusiform", "Postcentral", "Parietal_Sup",
    "Parietal_Inf", "SupraMarginal", "Angular", "Precuneus", "Paracentral_Lobule", "Caudate", "Putamen",
    "Pallidum", "Thalamus", "Heschl", "Temporal_Sup", "Temporal_Pole_Sup", "Temporal_Mid",
    "Temporal_Pole_Mid", "Temporal_Inf",
    "Cerebellum_Crus1", "Cerebellum_Crus2", "Cerebellum_3", "Cerebellum_4_5", "Cerebellum_6",
    "Cerebellum_7b", "Cerebellum_8", "Cerebellum_9", "Cerebellum_10",
)
_VERMIS = ("Vermis_1_2", "Vermis_3", "Vermis_4_5", "Vermis_6", "Vermis_7", "Vermis_8", "Vermis_9", "Vermis_10")

def default_labels():
    labels = []
    for name in _BASE:
        labels += [name + "_L", name + "_R"]
    labels += list(_VERMIS)
    assert len(labels) == 116
    return {i + 1: label for i, label in enumerate(labels)}

LABELS = default_labels()

def load_labels(path):
    with open(path, newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
        labels = {int(r["index"]): r["label"] for r in rows}
    if len(rows) != 116 or len(set(labels.values())) != 116:
        raise ValueError("Duplicate or incomplete AAL labels")
    if sorted(labels) != list(range(1, 117)):
        raise ValueError("Expected AAL indices 1..116")
    return labels

# Group membership by base-name prefix. A region belongs to the first matching group.
GROUP_RULES = (
    ("medial_temporal", ("Hippocampus", "ParaHippocampal", "Amygdala")),
    ("temporal_lateral", ("Temporal_", "Fusiform", "Heschl")),
    ("cingulate", ("Cingulum_",)),
    ("parietal_default_mode", ("Precuneus", "Angular", "Parietal_Inf", "SupraMarginal")),
    ("parietal_other", ("Parietal_Sup", "Postcentral", "Paracentral")),
    ("frontal", ("Frontal_", "Rectus", "Olfactory", "Supp_Motor", "Precentral", "Rolandic")),
    ("insula", ("Insula",)),
    ("occipital", ("Occipital_", "Calcarine", "Cuneus", "Lingual")),
    ("subcortical", ("Caudate", "Putamen", "Pallidum", "Thalamus")),
    ("cerebellum", ("Cerebellum_", "Vermis_")),
)

def group_of(label):
    for group, prefixes in GROUP_RULES:
        if label.startswith(prefixes): return group
    return "other"

def groups(labels=None):
    labels = labels or LABELS
    result = {}
    for index, label in labels.items():
        result.setdefault(group_of(label), []).append(index)
    return {g: sorted(v) for g, v in result.items()}

def hemisphere_pairs(labels=None):
    labels = labels or LABELS
    by_label = {v: k for k, v in labels.items()}
    return [(by_label[l], by_label[l[:-2] + "_R"]) for l in by_label if l.endswith("_L") and l[:-2] + "_R" in by_label]

def region_index(name, labels=None):
    """Resolve 'Hippocampus_L', '37' or 'roi.037' to an AAL index, else None."""
    labels = labels or LABELS
    text = str(name).strip()
    for index, label in labels.items():
        if label.lower() == text.lower(): return index
    digits = text.replace("roi.", "")
    if digits.isdigit() and int(digits) in labels: return int(digits)
    return None
