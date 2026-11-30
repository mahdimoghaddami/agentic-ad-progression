"""Build the ADNI cohort, select the 10-subject agent test set, and evaluate Temporal Transformer baselines."""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_ad.adni import write_events
from agentic_ad.contracts import CLASSES
from agentic_ad.norms import build_norms, write_norms
from agentic_ad.predictors import GroupedBranch
from agentic_ad.study import (
    MODALITIES,
    build_cohort,
    describe_episodes,
    matching_snapshots,
    participant_split,
    select_agent_subset,
    write_json,
)
from agentic_ad.transformer import build_episode_sequences, train_and_evaluate_transformer


def compute_metrics(episodes, predictions, probabilities=None):
    import numpy as np
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        balanced_accuracy_score,
        confusion_matrix,
        f1_score,
        log_loss,
        recall_score,
        roc_auc_score,
    )

    truth = [e.outcome for e in episodes]
    result = {
        "n": len(episodes),
        "subjects": len({e.patient for e in episodes}),
        "accuracy": float(accuracy_score(truth, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predictions)),
        "macro_f1": float(f1_score(truth, predictions, labels=CLASSES, average="macro", zero_division=0)),
        "recall": dict(zip(CLASSES, [float(v) for v in recall_score(truth, predictions, labels=CLASSES, average=None, zero_division=0)])),
        "confusion_matrix_order": list(CLASSES),
        "confusion_matrix": confusion_matrix(truth, predictions, labels=CLASSES).tolist(),
    }
    at_risk = [i for i, e in enumerate(episodes) if e.prior in ("CN", "MCI")]
    labels = [int(episodes[i].progresses) for i in at_risk]
    pred_prog = [int(CLASSES.index(predictions[i]) > CLASSES.index(episodes[i].prior)) for i in at_risk]
    tp = sum(a and b for a, b in zip(labels, pred_prog))
    result["progression"] = {
        "episodes": len(labels),
        "positives": sum(labels),
        "recall": tp / sum(labels) if sum(labels) else None,
        "f1": (2 * tp) / (sum(labels) + sum(pred_prog)) if (sum(labels) + sum(pred_prog)) else None,
    }
    if probabilities is not None:
        truth_ids = [CLASSES.index(label) for label in truth]
        probs_arr = np.asarray(probabilities, dtype=np.float64)
        probs_arr = probs_arr / np.clip(probs_arr.sum(axis=1, keepdims=True), 1e-12, None)
        result["log_loss"] = float(log_loss(truth_ids, probs_arr, labels=range(len(CLASSES))))
        if len(set(truth_ids)) == len(CLASSES):
            result["mauc"] = float(roc_auc_score(truth_ids, probs_arr, multi_class="ovr", average="macro"))
        else:
            result["mauc"] = None
        risk = [sum(probs_arr[i][CLASSES.index(episodes[i].prior) + 1:]) for i in at_risk]
        if len(set(labels)) == 2:
            result["progression"].update(
                roc_auc=float(roc_auc_score(labels, risk)),
                average_precision=float(average_precision_score(labels, risk)),
            )
    return result


def main():
    import numpy
    import sklearn
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=80)
    args = parser.parse_args()

    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    events, audit = build_cohort(args.data)
    print(f"Cohort contains {audit['eligible_subjects']} participants", flush=True)

    episodes = [episode for episode, _ in matching_snapshots(events, {})]
    split = participant_split(episodes, seed=77)
    agent_subjects = select_agent_subset(events, episodes, split, n_prog=5, n_nonprog=5, seed=77)

    write_json(out / "split.json", split)
    write_json(out / "episode_schedule.json", [vars(ep) for ep in episodes])
    write_events(events, out / "cohort_events.jsonl")

    split_members = {k: set(v) for k, v in split.items()}
    by_split = {k: [ep for ep in episodes if ep.patient in members] for k, members in split_members.items()}
    audit.update(
        all_eligible_episodes=describe_episodes(episodes),
        split={name: describe_episodes(items) for name, items in by_split.items()},
        split_seed=77,
    )
    write_json(out / "cohort_audit.json", audit)

    agent_set = set(agent_subjects)
    agent_eps = [ep for ep in episodes if ep.patient in agent_set]
    max_day_by_p = {}
    for ep in agent_eps:
        max_day_by_p[ep.patient] = max(max_day_by_p.get(ep.patient, ""), ep.outcome_day)
    total_batches = sum(
        len({e.available_at for e in events if e.patient == p and e.available_at <= max_day_by_p[p]})
        for p in agent_subjects
    )
    agent_subset_info = {
        **describe_episodes(agent_eps),
        "n_subjects": len(agent_subjects),
        "subjects": agent_subjects,
        "total_date_batches": total_batches,
    }
    write_json(out / "agent_test_subjects.json", agent_subset_info)
    print(
        f"Selected 10-subject stratified subset: {agent_subset_info['episodes']} episodes "
        f"({agent_subset_info['progression_episodes']} progression), {total_batches} date batches",
        flush=True,
    )

    norms = write_norms(build_norms(events, set(split["train"])), out / "cn_norms.json")

    test_episodes = by_split["test"]
    subset_indices = [i for i, ep in enumerate(test_episodes) if ep.patient in agent_set]
    subset_episodes = [test_episodes[i] for i in subset_indices]

    result = {
        "cohort": audit,
        "agent_subset": agent_subset_info,
        "norms": {k: v for k, v in norms.items() if k != "path"},
        "versions": {
            "python": platform.python_version(),
            "numpy": numpy.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        "last_diagnosis": {
            "full_test": compute_metrics(test_episodes, [ep.prior for ep in test_episodes]),
            "agent_subset": compute_metrics(subset_episodes, [ep.prior for ep in subset_episodes]),
        },
    }

    configs = {
        "transformer_multimodal": sorted(MODALITIES),
        "transformer_clinical": ["clinical"],
    }
    predictions_export = []
    probs_by_model = {}
    for name, mods in configs.items():
        t0 = time.perf_counter()
        branches = [GroupedBranch(m) for m in mods]
        seqs = build_episode_sequences(events, episodes, branches)
        fitted = train_and_evaluate_transformer(episodes, seqs, split, mods, epochs=args.epochs, seed=77)
        elapsed = round(time.perf_counter() - t0, 3)

        assert fitted["test_episodes"] == test_episodes
        probs = fitted["test_probabilities"]
        preds = [CLASSES[max(range(len(p)), key=p.__getitem__)] for p in probs]
        probs_by_model[name] = probs

        sub_probs = [probs[i] for i in subset_indices]
        sub_preds = [preds[i] for i in subset_indices]
        result[name] = {
            "modalities": mods,
            "elapsed_seconds": elapsed,
            "model": fitted["metadata"],
            "full_test": compute_metrics(test_episodes, preds, probs),
            "agent_subset": compute_metrics(subset_episodes, sub_preds, sub_probs),
        }
        print(
            f"{name}: full_test bal_acc={result[name]['full_test']['balanced_accuracy']:.3f} "
            f"log_loss={result[name]['full_test']['log_loss']:.3f} | "
            f"10-subj bal_acc={result[name]['agent_subset']['balanced_accuracy']:.3f} "
            f"log_loss={result[name]['agent_subset']['log_loss']:.3f} ({elapsed}s)",
            flush=True,
        )

    for idx, ep in enumerate(test_episodes):
        predictions_export.append({
            "episode": vars(ep),
            "in_agent_subset": ep.patient in agent_set,
            "probabilities": {name: probs_by_model[name][idx] for name in configs},
        })

    write_json(out / "transformer_metrics.json", result)
    write_json(out / "transformer_predictions.json", predictions_export)


if __name__ == "__main__":
    main()
