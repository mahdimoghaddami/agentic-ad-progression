"""Export anonymized Project 2 aggregate metrics and representative traces."""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_ad.store import read_log
from agentic_ad.study import write_json

PTID_RE = re.compile(r"\d{3}_S_\d+")
BIDS_RE = re.compile(r"sub-\d{3}S\d+")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_alias_map(subjects):
    return {pid: f"subject_{i:02d}" for i, pid in enumerate(sorted(subjects), 1)}


def scrub(obj, aliases):
    if isinstance(obj, str):
        out = obj
        for pid, alias in aliases.items():
            out = out.replace(pid, alias)
            compact_id = pid.replace("_S_", "S")
            out = out.replace(f"sub-{compact_id}", alias)
        out = PTID_RE.sub("subject_redacted", out)
        out = BIDS_RE.sub("subject_redacted", out)
        return out
    if isinstance(obj, list):
        return [scrub(x, aliases) for x in obj]
    if isinstance(obj, dict):
        return {scrub(k, aliases) if isinstance(k, str) else k: scrub(v, aliases) for k, v in obj.items()}
    return obj


def assert_no_ptids(directory):
    for path in Path(directory).glob("*.json"):
        text = path.read_text(encoding="utf-8")
        if PTID_RE.search(text) or BIDS_RE.search(text):
            raise AssertionError(f"Found unredacted ADNI identifier in {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path, help="runs/project2_transformer")
    parser.add_argument("--agents", required=True, type=Path, help="runs/project2_agents_real")
    parser.add_argument("--out", required=True, type=Path, help="evaluation/project2")
    args = parser.parse_args()

    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    subset_info = read_json(args.baseline / "agent_test_subjects.json")
    agent_raw = read_json(args.agents / "agent_metrics.json")
    all_subjects = set(subset_info["subjects"])
    split_file = args.baseline / "split.json"
    if split_file.is_file():
        all_subjects.update(read_json(split_file).get("test", []))
    for vdata in agent_raw.get("variants", {}).values():
        all_subjects.update(row["patient"] for row in vdata.get("subjects", []))
    aliases = build_alias_map(all_subjects)

    baseline_raw = read_json(args.baseline / "transformer_metrics.json")
    baseline_export = scrub(baseline_raw, aliases)
    agent_export = scrub(agent_raw, aliases)
    manifest_raw = read_json(args.agents / "experiment.json")
    manifest_export = scrub(manifest_raw, aliases)
    for fname, obj in (("baseline_metrics.json", baseline_export), ("agent_metrics.json", agent_export), ("experiment_manifest.json", manifest_export)):
        target = out / fname
        if target.exists():
            target.unlink()
        write_json(target, obj)

    # Pick one representative correct progression/stable subject and one error subject from multi_agent_qwen3_8b.
    main_variant = "multi_agent_qwen3_8b"
    rows = agent_raw["variants"][main_variant]["subjects"]

    def accuracy_of(row):
        return sum(ep["truth"] == ep["predicted"] for ep in row["episodes"]) / len(row["episodes"])

    best_row = max(rows, key=lambda r: (accuracy_of(r), -r["errors"]["provider_errors"], len(r["episodes"])))
    worst_row = min(rows, key=lambda r: (accuracy_of(r), -len(r["episodes"])))

    for label, row in (("representative_success_trace.json", best_row), ("representative_failure_trace.json", worst_row)):
        log_path = args.agents / main_variant / row["patient"] / "replay.sqlite"
        records = read_log(log_path)
        sanitized = []
        for rec in records:
            if rec["kind"] == "reveal":
                p = dict(rec["payload"])
                vals = p.pop("values", {})
                p["n_values"] = len(vals)
                if "diagnosis" in vals:
                    p["diagnosis"] = vals["diagnosis"]
                p.pop("source", None)
                rec = {**rec, "payload": p}
            sanitized.append(rec)
        payload = scrub({"variant": main_variant, "summary": row, "records": sanitized}, aliases)
        if Path(out / label).exists():
            Path(out / label).unlink()
        write_json(out / label, payload)

    assert_no_ptids(out)
    print(f"Exported anonymized Project 2 evidence to {out} (verified 0 ADNI PTIDs).")


if __name__ == "__main__":
    main()
