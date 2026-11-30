"""Run the fixed Project 2 panel comparison and optional held-out ADNI replay."""
import argparse
import copy
import json
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_ad.contracts import digest, read_events
from agentic_ad.engine import replay
from agentic_ad.evaluation import evaluate
from agentic_ad.store import read_log
from agentic_ad.study import file_hash, write_json
from agentic_ad.study_agents import FINDINGS, synthetic_cases, synthetic_score
from agentic_ad.trace import export_trace


VARIANTS = {
    "full_panel": {},
    "lead_only": {"experts": {}, "peer_rounds": 0},
    "no_peers": {"peer_rounds": 0},
    "no_memory": {"memory": False},
    "no_expert_checks": {"expert_checks": 0},
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def freeze_json(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Cannot resume an experiment with changed inputs or settings: {path}")
    else:
        write_json(path, value)


def ollama_info(provider, base_url):
    if provider == "mock":
        return None
    base = f"{base_url}/api"
    with urlopen(f"{base}/tags", timeout=10) as response:
        models = json.load(response)["models"]
    model = next((model for model in models if model["name"] == "qwen3:4b"), None)
    if model is None:
        raise RuntimeError("Pull qwen3:4b into Ollama before running the agent study")
    with urlopen(f"{base}/version", timeout=10) as response:
        version = json.load(response)["version"]
    return {"name": model["name"], "digest": model["digest"], "version": version}


def held_out_cases(numerical_run):
    """Two short early episodes per outcome stratum, for descriptive transfer only."""
    test = set(read_json(numerical_run / "split.json")["test"])
    history = defaultdict(list)
    for event in read_events(numerical_run / "cohort_events.jsonl"):
        if event.patient in test:
            history[event.patient].append(event)
    order = {label: index for index, label in enumerate(("CN", "MCI", "AD"))}
    first = {}
    for episode in read_json(numerical_run / "episode_schedule.json"):
        if episode["patient"] in test:
            first.setdefault(episode["patient"], episode)
    ranked = defaultdict(list)
    for subject, episode in first.items():
        events = [e for e in history[subject] if e.available_at <= episode["outcome_day"]]
        progression = order[episode["outcome"]] > order[episode["prior"]]
        ranked[progression].append((len({e.available_at for e in events}), digest(subject), episode, events))
    cases = []
    for progression in (False, True):
        for _, _, episode, events in sorted(ranked[progression])[:2]:
            cases.append({"case": f"held_out_{len(cases) + 1}", "group": "progression" if progression else "non_progression",
                          "day": episode["forecast_day"], "outcome_day": episode["outcome_day"], "events": events})
    if len(cases) != 4:
        raise ValueError("Expected at least two held-out participants in each progression stratum")
    return cases


def case_result(case, config, directory):
    directory.mkdir(parents=True, exist_ok=True)
    saved = directory / "result.json"
    if saved.exists():
        try:
            return read_json(saved)
        except json.JSONDecodeError:
            saved.rename(directory / f"interrupted_result_{time.time_ns()}.json")
    path = directory / "replay.sqlite"
    finished = False
    if path.exists():
        try:
            records = read_log(path)
            finished = bool(records and records[-1]["kind"] == "complete")
        except sqlite3.OperationalError as exc:
            if "no such table: log" not in str(exc):
                raise
        if not finished:
            path.rename(directory / f"interrupted_{time.time_ns()}.sqlite")
    elapsed = None
    if not finished:
        start = time.perf_counter()
        replay(case["events"], config, path)
        elapsed = round(time.perf_counter() - start, 3)
    trace = directory / "trace"
    if trace.exists() and not all((trace / name).is_file() for name in ("trace.json", "timeline.csv")):
        trace.rename(directory / f"interrupted_trace_{time.time_ns()}")
    if not trace.exists():
        export_trace(path, trace)
    logs = read_log(path)
    issued, = (row["payload"] for row in logs if row["kind"] == "forecast" and row["day"] == case["day"])
    metrics = evaluate(path)
    usage = metrics["workflow"]
    provider_calls = [row for row in logs if row["kind"] in ("message", "plan_decision", "plan_error")]
    result = {
        "case": case["case"], "group": case["group"], "probabilities": issued["probabilities"],
        "review": issued["abstained"], "elapsed_seconds": elapsed,
        "model_requests": len(provider_calls), "short_response_retries": usage["retried_calls"],
        "peer_messages": usage["peer_messages"], "provider_seconds": usage["provider_seconds_recorded"],
        "input_tokens": usage["input_tokens_recorded"], "output_tokens": usage["output_tokens_recorded"],
        "errors": {key: metrics["complete"][key] for key in ("provider_errors", "planning_errors", "tool_errors")},
    }
    if "findings" in case:
        result.update(synthetic_score(case, issued))
    else:
        scored, = (row["payload"] for row in logs if row["kind"] == "score" and row["day"] == case["outcome_day"]
                   and row["payload"]["forecast_id"] == issued["id"])
        result.update(outcome=scored["truth"], predicted=scored["predicted"], log_loss=scored["log_loss"])
    write_json(saved, result)
    return result


def summarize(results):
    totals = Counter()
    for row in results:
        for key in ("model_requests", "short_response_retries", "peer_messages", "provider_seconds", "input_tokens", "output_tokens"):
            totals[key] += row[key]
        totals.update(row["errors"])
    elapsed = [row["elapsed_seconds"] for row in results if row["elapsed_seconds"] is not None]
    summary = {"cases": len(results), "totals": dict(totals), "elapsed_seconds": round(sum(elapsed), 3),
               "cases_with_elapsed_timing": len(elapsed)}
    if "review_expected" in results[0]:
        correct, reported, expected = (sum(row[key] for row in results) for key in ("correct", "reported", "expected"))
        summary["findings"] = {"correct": correct, "reported": reported, "expected": expected,
                               "precision": correct / reported if reported else None, "recall": correct / expected}
        summary["review"] = {
            "required": sum(row["review_expected"] for row in results),
            "missed": sum(row["review_expected"] and not row["review"] for row in results),
            "unnecessary": sum(row["review"] and not row["review_expected"] for row in results),
        }
    else:
        summary["flagged_for_review"] = sum(row["review"] for row in results)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Local results directory; verified completed cases are reused")
    parser.add_argument("--provider", choices=("ollama", "mock"), default="ollama")
    parser.add_argument("--base-url", default="http://localhost:11434", help="Local Ollama endpoint")
    parser.add_argument("--workers", type=int, default=1, help="Independent cases on a parallel Ollama server")
    parser.add_argument("--numerical-run", type=Path, help="Replay four held-out ADNI timelines instead of synthetic cases")
    parser.add_argument("--smoke", action="store_true", help="Only the first synthetic case and full panel")
    args = parser.parse_args()
    if args.numerical_run and args.smoke:
        parser.error("--smoke applies to synthetic cases")
    base_url = args.base_url.rstrip("/")
    endpoint = urlsplit(base_url)
    if (endpoint.scheme != "http" or endpoint.hostname not in ("127.0.0.1", "localhost", "::1")
            or endpoint.path or endpoint.query or endpoint.fragment or endpoint.username is not None):
        parser.error("--base-url must be a local HTTP origin")
    if args.workers < 1:
        parser.error("--workers must be positive")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    cfg = read_json(Path(__file__).resolve().parents[1] / "configs/full_multimodal.json")
    cfg["provider"]["plugin"] = f"agentic_ad.providers:{'Ollama' if args.provider == 'ollama' else 'Mock'}Provider"
    cfg["provider"]["options"]["base_url"] = base_url
    cfg["branches"]["fc"]["enabled"] = True
    cfg["branches"] = dict(sorted(cfg["branches"].items()))
    cfg["lead_brief_tools"] = ["temporal_alignment", "cognitive_trajectory", "cross_modality_concordance", "model_drivers"]
    cfg["peer_guidance"] = ("If you found a material measurement change or quality concern that another active specialist "
                            "can help verify, send that specialist one message citing the relevant evidence ID.")
    cfg["planning"]["max_steps"] = 2
    cfg["expert_checks"] = 1
    variants = VARIANTS
    if args.numerical_run:
        cases = held_out_cases(args.numerical_run)
        cfg["predictor"]["options"]["artifact"] = str(args.numerical_run / "multimodal.joblib")
        cfg["norms"] = str(args.numerical_run / "cn_norms.json")
        variants = {name: VARIANTS[name] for name in ("full_panel", "lead_only")}
    else:
        cases = synthetic_cases()
        cfg["predictor"] = {"plugin": "agentic_ad.predictors:DemoPredictor"}
        cfg.update(norms=None, allow_demo=True, requested_findings=FINDINGS)
        if args.smoke:
            cases, variants = cases[:1], {"full_panel": VARIANTS["full_panel"]}
        freeze_json(out / "synthetic_cases.json", [{**case, "events": [e.dictionary() for e in case["events"]]} for case in cases])

    source = Path(__file__).resolve().parents[1] / "src/agentic_ad"
    freeze_json(out / "experiment.json", {
        "config": cfg, "variants": variants, "provider": ollama_info(args.provider, base_url), "workers": args.workers,
        "case_hashes": {case["case"]: digest([e.dictionary() for e in case["events"]]) for case in cases},
        "package_sha256": digest({p.name: file_hash(p) for p in source.glob("*.py")}),
        "runner_sha256": file_hash(__file__),
    })
    results = {}
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        for name, overrides in variants.items():
            config = copy.deepcopy(cfg)
            config.update(overrides)
            jobs = [workers.submit(case_result, case, config, out / case["case"] / name) for case in cases]
            results[name] = []
            for index, job in enumerate(jobs, 1):
                result = job.result()
                results[name].append(result)
                print(f"Case {index}/{len(cases)} {result['case']} {name} completed", flush=True)
    for matched in zip(*results.values()):
        if any(row["probabilities"] != matched[0]["probabilities"] for row in matched):
            raise AssertionError("Agent variants changed frozen numerical probabilities")
    summary = {"variants": {name: summarize(rows) for name, rows in results.items()}, "cases": results,
               "data": "held-out descriptive replay" if args.numerical_run else "synthetic",
               "provider": args.provider, "frozen_probabilities_verified": True}
    freeze_json(out / "agent_metrics.json", summary)
    print(json.dumps(summary["variants"], indent=2))


if __name__ == "__main__":
    main()
