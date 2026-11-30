"""Export Project 2 aggregates and synthetic examples without participant data."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_ad.store import read_log
from agentic_ad.study import write_json

from run_project2_agents import VARIANTS


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_completed(directory, data_type, counts):
    metrics = read_json(directory / "agent_metrics.json")
    actual = {name: row["cases"] for name, row in metrics["variants"].items()}
    if (metrics["data"] != data_type or metrics["provider"] != "ollama" or actual != counts
            or not metrics["frozen_probabilities_verified"]):
        raise ValueError(f"Expected the completed real-model {data_type} experiment")
    return metrics


def is_success(result):
    return (result["correct"] == result["reported"] == result["expected"]
            and result["review"] == result["review_expected"] and not any(result["errors"].values()))


def public_held_out(metrics):
    """Keep only aggregate records from the real participant replay."""
    result = {key: val for key, val in metrics.items() if key != "cases"}
    for name, rows in metrics["cases"].items():
        variant = result["variants"][name]
        variant["correct_next_labels"] = sum(row["outcome"] == row["predicted"] for row in rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictors", required=True, type=Path)
    parser.add_argument("--synthetic", required=True, type=Path)
    parser.add_argument("--held-out", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    numerical = read_json(args.predictors / "predictor_metrics.json")
    synthetic = read_completed(args.synthetic, "synthetic", dict.fromkeys(VARIANTS, 16))
    held = read_completed(args.held_out, "held-out descriptive replay", {"full_panel": 4, "lead_only": 4})
    manifest = read_json(args.synthetic / "experiment.json")
    fixtures = read_json(args.synthetic / "synthetic_cases.json")
    if any(event["source"] != "synthetic-project2" for case in fixtures for event in case["events"]):
        raise ValueError("Examples must come from the synthetic project fixtures")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "predictor_metrics.json", numerical)
    write_json(out / "agent_metrics.json", synthetic)
    write_json(out / "held_out_agent_metrics.json", public_held_out(held))
    write_json(out / "synthetic_experiment.json", manifest)
    write_json(out / "synthetic_cases.json", fixtures)
    candidates = [(variant, row) for variant in VARIANTS for row in synthetic["cases"][variant]]
    success = next((item for item in candidates if is_success(item[1])), None)
    failure = next((item for item in candidates if not is_success(item[1])), None)
    selected = {"success": success, "failure": failure,
                "provider_error": next((item for item in candidates if item[1]["errors"]["provider_errors"]), None)}
    if success is None:
        selected["best_partial"] = max(candidates, key=lambda item: (
            item[1]["correct"], item[1]["review"] == item[1]["review_expected"], -sum(item[1]["errors"].values()),
        ))
    for label, item in selected.items():
        if item is not None:
            variant, row = item
            log = read_log(args.synthetic / row["case"] / variant / "replay.sqlite")
            write_json(out / f"synthetic_{label}_log.json", {"variant": variant, "result": row, "records": log})


if __name__ == "__main__":
    main()
