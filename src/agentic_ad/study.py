"""Cohort construction and matched, earlier-day evaluation for Project 2."""
import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .adni import collect_clinical
from .contracts import CLASSES, Event, digest
from .engine import batches
from .predictors import features


IMAGING = {
    "dti": "dti_all_events.jsonl",
    "fc": "fc_schaefer_events.jsonl",
    "smri": "smri_events.jsonl",
}
MODALITIES = {"clinical", *IMAGING}
SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class Episode:
    patient: str
    forecast_day: str
    outcome_day: str
    prior: str
    outcome: str

    @property
    def progresses(self):
        return CLASSES.index(self.outcome) > CLASSES.index(self.prior)


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def imaging_records(path, modality):
    with path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                if record["modality"] != modality or record["kind"] == "diagnosis":
                    raise ValueError(f"Unexpected modality or diagnosis in {path.name}")
                yield record


def build_cohort(data):
    paths = {modality: Path(data) / "processed" / file for modality, file in IMAGING.items()}
    subjects = {modality: {r["patient"] for r in imaging_records(path, modality)}
                for modality, path in paths.items()}
    imaging_overlap = set.intersection(*subjects.values())
    clinical, clinical_audit, unconfirmed = collect_clinical(
        Path(data) / "clinical", imaging_overlap, quarantine_diagnoses=True,
    )
    dates = Counter((e.patient, e.available_at) for e in clinical if e.kind == "diagnosis")
    duplicate = {patient for (patient, _), count in dates.items() if count > 1}
    clinical_subjects = {e.patient for e in clinical if e.kind != "diagnosis"}
    pool = imaging_overlap & clinical_subjects - (unconfirmed | duplicate)
    events = [e for e in clinical if e.patient in pool]
    for modality, path in paths.items():
        events.extend(Event(**r) for r in imaging_records(path, modality) if r["patient"] in pool)

    eligible = {episode.patient for episode, _ in matching_snapshots(events, {})}
    events = [e for e in events if e.patient in eligible]
    audit = {
        "subjects_by_imaging_modality": {name: len(group) for name, group in subjects.items()},
        "imaging_overlap": len(imaging_overlap),
        "clinical_assessment_and_all_imaging": len(imaging_overlap & clinical_subjects),
        "excluded_any_unconfirmed_ad": len(unconfirmed),
        "excluded_same_day_diagnoses": len(duplicate),
        "excluded_union": len(unconfirmed | duplicate),
        "excluded_no_eligible_episode_after_diagnosis_screen": len(pool - eligible),
        "eligible_subjects": len(eligible),
        "included_events_by_modality": dict(Counter(e.modality for e in events)),
        "date_policy": "Assessment and acquisition date proxies; the entire target day is withheld.",
        "eligibility": "Prior recorded diagnosis and one earlier observation from each modality; no recency window.",
        "source_sha256": {path.name: file_hash(path) for path in paths.values()} | {
            Path(path).name: value for path, value in clinical_audit["source_hashes"].items()
        },
        "clinical_row_audit": clinical_audit["counts"],
    }
    return events, audit


def matching_snapshots(events, models):
    """Yield one earlier-day cutoff shared by all models, before revealing the diagnosis batch."""
    history, coverage, patient = [], set(), None
    prior, last_day = None, None
    for subject, day, batch in batches(events):
        if subject != patient:
            history, coverage, patient = [], set(), subject
            prior, last_day = None, None
        diagnosis = next((e.values["diagnosis"] for e in batch if e.kind == "diagnosis"), None)
        if diagnosis is not None and prior is not None and MODALITIES <= coverage:
            episode = Episode(subject, last_day, day, prior, diagnosis)
            yield episode, {name: features(history, last_day, branches) for name, branches in models.items()}
        if diagnosis is not None:
            prior = diagnosis
        history.extend(batch)
        coverage.update(e.modality for e in batch if e.kind != "diagnosis")
        last_day = day


def participant_split(episodes, seed=77):
    """Stratify participants by whether any eligible episode progresses."""
    progression = defaultdict(bool)
    for episode in episodes:
        progression[episode.patient] |= episode.progresses
    split = {name: [] for name in SPLITS}
    rng = random.Random(seed)
    for progresses in (False, True):
        subjects = sorted(p for p, value in progression.items() if value == progresses)
        rng.shuffle(subjects)
        train_end, validation_end = round(len(subjects) * .6), round(len(subjects) * .8)
        for name, group in zip(SPLITS, (subjects[:train_end], subjects[train_end:validation_end], subjects[validation_end:])):
            split[name].extend(group)
    for name in SPLITS:
        split[name].sort()
        group = set(split[name])
        available = {ep.outcome for ep in episodes if ep.patient in group}
        if available != set(CLASSES):
            raise ValueError(f"The prespecified split lacks a target class in {name}: {sorted(available)}")
    return split


def describe_episodes(episodes):
    return {
        "subjects": len({e.patient for e in episodes}),
        "episodes": len(episodes),
        "targets": {label: sum(e.outcome == label for e in episodes) for label in CLASSES},
        "progression_episodes": sum(e.progresses for e in episodes),
        "episode_sha256": digest([vars(e) for e in episodes]),
    }


def select_agent_subset(events, episodes, split, n_prog=5, n_nonprog=5, seed=77):
    """Deterministically select a stratified multi-visit subset of held-out test subjects."""
    test_subjects = set(split["test"])
    by_patient = defaultdict(list)
    for ep in episodes:
        if ep.patient in test_subjects:
            by_patient[ep.patient].append(ep)
    batch_dates = defaultdict(set)
    for e in events:
        if e.patient in test_subjects:
            batch_dates[e.patient].add(e.available_at)

    pools = {True: [], False: []}
    for patient, eps in by_patient.items():
        if len(eps) < 2:
            continue
        max_day = max(ep.outcome_day for ep in eps)
        n_batches = sum(1 for d in batch_dates[patient] if d <= max_day)
        is_prog = any(ep.progresses for ep in eps)
        tie = digest(f"{seed}:{patient}")
        pools[is_prog].append((n_batches, len(eps), tie, patient))

    selected = []
    for is_prog, need in ((True, n_prog), (False, n_nonprog)):
        candidates = sorted(pools[is_prog])
        if len(candidates) < need:
            raise ValueError(f"Need {need} multi-visit test subjects with progression={is_prog}, found {len(candidates)}")
        selected.extend(item[3] for item in candidates[:need])

    selected_eps = [ep for ep in episodes if ep.patient in set(selected)]
    covered = {ep.outcome for ep in selected_eps}
    if covered != set(CLASSES):
        raise ValueError(f"Selected 10-subject subset missing target classes: {sorted(set(CLASSES) - covered)}")
    return sorted(selected)
