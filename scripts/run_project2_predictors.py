"""Build the ADNI cohort and evaluate matched next-diagnosis baselines."""
import argparse
import json
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_ad.adni import write_events
from agentic_ad.contracts import CLASSES
from agentic_ad.norms import build_norms, write_norms
from agentic_ad.predictors import GroupedBranch, SklearnPredictor, fit_snapshots
from agentic_ad.study import (MODALITIES, build_cohort, describe_episodes, file_hash,
                              matching_snapshots, participant_split, write_json)


def metrics(episodes, predictions, probabilities=None):
    import numpy as np
    from sklearn.metrics import (average_precision_score, balanced_accuracy_score, confusion_matrix,
                                 f1_score, log_loss, recall_score, roc_auc_score)

    truth = [e.outcome for e in episodes]
    result = {
        "balanced_accuracy": balanced_accuracy_score(truth, predictions),
        "macro_f1": f1_score(truth, predictions, labels=CLASSES, average="macro", zero_division=0),
        "recall": dict(zip(CLASSES, recall_score(truth, predictions, labels=CLASSES, average=None, zero_division=0))),
        "confusion_matrix_order": list(CLASSES),
        "confusion_matrix": confusion_matrix(truth, predictions, labels=CLASSES).tolist(),
    }
    at_risk = [i for i, e in enumerate(episodes) if e.prior in ("CN", "MCI")]
    labels = [episodes[i].progresses for i in at_risk]
    predicted_progression = [CLASSES.index(predictions[i]) > CLASSES.index(episodes[i].prior) for i in at_risk]
    result["progression"] = {"episodes": len(labels), "positives": sum(labels),
                             "recall": sum(a and b for a, b in zip(labels, predicted_progression)) / sum(labels)
                             if sum(labels) else None}
    if probabilities is not None:
        truth_ids = [CLASSES.index(label) for label in truth]
        result["log_loss"] = log_loss(truth_ids, probabilities, labels=range(len(CLASSES)))
        result["mauc"] = (
            float(roc_auc_score(truth_ids, probabilities, multi_class="ovr", average="macro"))
            if len(set(truth_ids)) == len(CLASSES)
            else None
        )
        risk = [sum(probabilities[i][CLASSES.index(episodes[i].prior) + 1:]) for i in at_risk]
        if len(set(labels)) == 2:
            result["progression"].update(roc_auc=roc_auc_score(labels, risk),
                                         average_precision=average_precision_score(labels, risk))
    return result


def paired_log_loss(episodes, clinical, multimodal):
    """Bootstrap participants, preserving their repeated episodes and paired forecasts."""
    import numpy as np

    groups = {}
    for episode, p0, p1 in zip(episodes, clinical, multimodal):
        index = CLASSES.index(episode.outcome)
        value = float(np.log(max(p0[index], 1e-12)) - np.log(max(p1[index], 1e-12)))
        groups.setdefault(episode.patient, []).append(value)
    sums = np.asarray([sum(values) for values in groups.values()])
    sizes = np.asarray([len(values) for values in groups.values()])
    draws = np.random.default_rng(77).integers(len(groups), size=(2000, len(groups)))
    estimates = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return {"difference_multimodal_minus_clinical": float(sums.sum() / sizes.sum()),
            "interval_95": np.quantile(estimates, [.025, .975]).tolist(), "participant_bootstrap_draws": 2000}


def main():
    import joblib
    import numpy
    import sklearn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True, help="Fresh directory for local study artifacts")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    events, audit = build_cohort(args.data)
    print(f"Cohort contains {audit['eligible_subjects']} participants", flush=True)
    branches = {"clinical": [GroupedBranch("clinical")],
                "multimodal": [GroupedBranch(name) for name in sorted(MODALITIES)]}
    rows = list(matching_snapshots(events, branches))
    episodes = [episode for episode, _ in rows]
    split = participant_split(episodes)
    write_json(out / "split.json", split)
    write_json(out / "episode_schedule.json", [vars(episode) for episode in episodes])
    write_events(events, out / "cohort_events.jsonl")
    split_members = {key: set(patients) for key, patients in split.items()}
    by_split = {key: [episode for episode in episodes if episode.patient in patients]
                for key, patients in split_members.items()}
    audit.update(all_eligible_episodes=describe_episodes(episodes),
                 split={name: describe_episodes(items) for name, items in by_split.items()}, split_seed=77)
    write_json(out / "cohort_audit.json", audit)
    train_subjects = set(split["train"])
    norms = write_norms(build_norms(events, train_subjects), out / "cn_norms.json")

    test_set = set(split["test"])
    test_rows = [(episode, values) for episode, values in rows if episode.patient in test_set]
    test_episodes = [episode for episode, _ in test_rows]
    result = {"cohort": audit, "last_diagnosis": metrics(test_episodes, [ep.prior for ep in test_episodes]),
              "versions": {"python": platform.python_version(), "numpy": numpy.__version__,
                           "scikit_learn": sklearn.__version__, "joblib": joblib.__version__},
              "norms": {key: val for key, val in norms.items() if key != "path"}}
    probabilities_by_model = {}
    for name, model_branches in branches.items():
        artifact = out / f"{name}.joblib"
        snapshots = ((episode.patient, values[name], episode.outcome) for episode, values in rows)
        fitted = fit_snapshots(snapshots, model_branches, split, artifact)
        predictor = SklearnPredictor(artifact)
        actual = [predictor.predict(values[name]) for _, values in test_rows]
        probabilities_by_model[name] = actual
        predicted = [CLASSES[max(range(len(p)), key=p.__getitem__)] for p in actual]
        result[name] = metrics(test_episodes, predicted, actual)
        result[name]["model"] = {"temperature": fitted["temperature"], "C": fitted["C"],
                                 "sha256": file_hash(artifact), "split_episode_counts": fitted["counts"],
                                 "fit_iterations": fitted["fit_iterations"]}
        print(f"Evaluated {name} on {len(test_rows)} held-out episodes", flush=True)
    result["paired_log_loss"] = paired_log_loss(test_episodes, probabilities_by_model["clinical"],
                                               probabilities_by_model["multimodal"])
    write_json(out / "predictor_metrics.json", result)
    write_json(out / "predictions.json", [{"episode": vars(ep), "probabilities": {
        name: values[index] for name, values in probabilities_by_model.items()}}
        for index, ep in enumerate(test_episodes)])
    print(json.dumps({name: result[name] for name in (*branches, "last_diagnosis", "paired_log_loss")}, indent=2))


if __name__ == "__main__":
    main()
