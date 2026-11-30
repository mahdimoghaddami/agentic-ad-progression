"""Run the real-ADNI 10-subject multi-date agent benchmark and three ablations."""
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agentic_ad.contracts import digest, read_events
from agentic_ad.engine import replay
from agentic_ad.evaluation import evaluate
from agentic_ad.store import read_log
from agentic_ad.study import Episode, file_hash, write_json
from agentic_ad.trace import export_trace
from run_project2_transformer import compute_metrics


VARIANTS = {
    "multi_agent_qwen3_8b": {
        "model": "qwen3:8b",
        "think": False,
        "overrides": {},
    },
    "single_agent_qwen3_8b": {
        "model": "qwen3:8b",
        "think": False,
        "overrides": {"experts": {}, "peer_rounds": 0, "lead_all_tools": True},
    },
    "clinical_only_qwen3_8b": {
        "model": "qwen3:8b",
        "think": False,
        "overrides": {
            "branches": {"clinical": {"plugin": "agentic_ad.predictors:GroupedBranch", "enabled": True}},
            "experts": {
                "neurologist": {"modalities": ["clinical"], "enabled": True},
                "neuropsychologist": {"modalities": ["clinical"], "enabled": True},
            },
        },
    },
    "multi_agent_gemma3_12b": {
        "model": "gemma3:12b",
        "think": None,
        "overrides": {},
    },
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def ollama_info(provider, base_url, models_needed):
    if provider == "mock":
        return {"provider": "mock"}
    base = f"{base_url}/api"
    with urlopen(f"{base}/tags", timeout=10) as response:
        installed = {m["name"]: m["digest"] for m in json.load(response)["models"]}
    missing = [m for m in models_needed if m not in installed]
    if missing:
        raise RuntimeError(f"Pull missing Ollama models before running: {missing}")
    with urlopen(f"{base}/version", timeout=10) as response:
        version = json.load(response)["version"]
    return {"provider": "ollama", "version": version, "models": {m: installed[m] for m in models_needed}}


def build_variant_config(base_cfg, variant_spec, provider_kind, base_url, norms_path):
    cfg = copy.deepcopy(base_cfg)
    cfg["provider"]["plugin"] = f"agentic_ad.providers:{'Ollama' if provider_kind == 'ollama' else 'Mock'}Provider"
    cfg["provider"]["options"]["model"] = variant_spec["model"]
    cfg["provider"]["options"]["base_url"] = base_url
    if variant_spec["think"] is None:
        cfg["provider"]["options"].pop("think", None)
    else:
        cfg["provider"]["options"]["think"] = variant_spec["think"]
    cfg["predictor"] = None
    cfg["norms"] = str(norms_path)
    cfg["branches"] = dict(sorted(cfg["branches"].items()))
    cfg["planning"] = {"enabled": True, "max_steps": 2}
    cfg["expert_checks"] = 1
    cfg["peer_rounds"] = 1
    cfg["peer_guidance"] = (
        "If you found a material measurement change or quality concern that another active specialist "
        "can help verify, send that specialist one message citing the relevant evidence ID."
    )
    for key, val in variant_spec["overrides"].items():
        cfg[key] = copy.deepcopy(val)
    return cfg


def load_real_cases(baseline_run, all_test=False):
    subjects = read_json(baseline_run / "split.json")["test"] if all_test else read_json(baseline_run / "agent_test_subjects.json")["subjects"]
    subject_set = set(subjects)
    all_episodes = [Episode(**ep) for ep in read_json(baseline_run / "episode_schedule.json") if ep["patient"] in subject_set]
    eps_by_p = defaultdict(list)
    for ep in all_episodes:
        eps_by_p[ep.patient].append(ep)

    ev_by_p = defaultdict(list)
    for event in read_events(baseline_run / "cohort_events.jsonl"):
        if event.patient in subject_set:
            ev_by_p[event.patient].append(event)

    cases = []
    for pid in subjects:
        eps = sorted(eps_by_p[pid], key=lambda ep: (ep.outcome_day, ep.forecast_day))
        max_day = eps[-1].outcome_day
        events = [e for e in ev_by_p[pid] if e.available_at <= max_day]
        cases.append({"patient": pid, "episodes": eps, "events": events})
    return cases, all_episodes


def subject_config_for_case(base_config, case):
    cfg = copy.deepcopy(base_config)
    # Use the matched cohort episode cutoff dates so all modality ablations forecast on the same dates.
    cfg["forecast_days"] = {case["patient"]: sorted({ep.forecast_day for ep in case["episodes"]})}
    return cfg


def run_subject(case, config, directory, require_exact_cutoff=True):
    directory.mkdir(parents=True, exist_ok=True)
    saved = directory / "result.json"
    if saved.exists():
        try:
            cached = read_json(saved)
            if require_exact_cutoff and any(ep["issued_at"] != ep["forecast_day"] for ep in cached["episodes"]):
                raise AssertionError(
                    f"Cached result in {saved} has issued_at != forecast_day; rerun in a fresh --out directory"
                )
            return cached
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
        t0 = time.perf_counter()
        replay(case["events"], config, path)
        elapsed = round(time.perf_counter() - t0, 3)

    trace = directory / "trace"
    if trace.exists() and not all((trace / name).is_file() for name in ("trace.json", "timeline.csv")):
        trace.rename(directory / f"interrupted_trace_{time.time_ns()}")
    if not trace.exists():
        export_trace(path, trace)

    logs = read_log(path)
    scores_by_day = {}
    for row in logs:
        if row["kind"] == "score" and row["payload"].get("primary"):
            scores_by_day[row["day"]] = row["payload"]

    episode_results = []
    for ep in case["episodes"]:
        sc = scores_by_day.get(ep.outcome_day)
        if sc is None:
            raise AssertionError(f"Missing primary score for {ep.patient} on {ep.outcome_day}")
        if sc["truth"] != ep.outcome:
            raise AssertionError(f"Truth mismatch on {ep.patient} {ep.outcome_day}: {sc['truth']} != {ep.outcome}")
        if sc["issued_at"] > ep.forecast_day or sc["issued_at"] >= ep.outcome_day:
            raise AssertionError(f"Invalid causal issued_at {sc['issued_at']} for {ep.patient} ({ep.forecast_day} -> {ep.outcome_day})")
        if require_exact_cutoff and sc["issued_at"] != ep.forecast_day:
            raise AssertionError(
                f"Expected exact matched cutoff issued_at == {ep.forecast_day} for {ep.patient}, got {sc['issued_at']}"
            )
        episode_results.append({
            "patient": ep.patient,
            "forecast_day": ep.forecast_day,
            "issued_at": sc["issued_at"],
            "outcome_day": ep.outcome_day,
            "prior": ep.prior,
            "truth": ep.outcome,
            "predicted": sc["predicted"],
            "probabilities": sc["probabilities"],
            "log_loss": sc["log_loss"],
        })

    metrics = evaluate(path)
    usage = metrics["workflow"]
    provider_calls = [row for row in logs if row["kind"] in ("message", "plan_decision", "plan_error")]
    result = {
        "patient": case["patient"],
        "episodes": episode_results,
        "elapsed_seconds": elapsed,
        "model_requests": len(provider_calls),
        "short_response_retries": usage["retried_calls"],
        "peer_messages": usage["peer_messages"],
        "expert_checks": sum(usage["expert_checks"].values()),
        "expert_revisions_changed": usage["expert_revisions_changed"],
        "tool_executions": metrics["complete"]["tool_executions"],
        "provider_seconds": usage["provider_seconds_recorded"],
        "input_tokens": usage["input_tokens_recorded"],
        "output_tokens": usage["output_tokens_recorded"],
        "errors": {key: metrics["complete"][key] for key in ("provider_errors", "planning_errors", "tool_errors")},
    }
    write_json(saved, result)
    return result


def summarize_variant(subject_rows):
    all_eps = []
    preds = []
    probs = []
    totals = Counter()
    elapsed = []
    for row in subject_rows:
        for key in ("model_requests", "short_response_retries", "peer_messages", "expert_checks",
                    "expert_revisions_changed", "tool_executions", "provider_seconds", "input_tokens", "output_tokens"):
            totals[key] += row[key]
        totals.update(row["errors"])
        if row["elapsed_seconds"] is not None:
            elapsed.append(row["elapsed_seconds"])
        for ep in row["episodes"]:
            all_eps.append(Episode(ep["patient"], ep["forecast_day"], ep["outcome_day"], ep["prior"], ep["truth"]))
            preds.append(ep["predicted"])
            probs.append(ep["probabilities"])

    perf = compute_metrics(all_eps, preds, probs)
    return {
        "metrics": perf,
        "workflow": {
            "subjects": len(subject_rows),
            "cases_with_elapsed_timing": len(elapsed),
            "elapsed_seconds": round(sum(elapsed), 3),
            **dict(totals),
        },
        "subjects": subject_rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-run", type=Path, default=Path("runs/project2_transformer"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--provider", choices=("ollama", "mock"), default="ollama")
    parser.add_argument("--base-url", default="http://127.0.0.1:11436")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--variant", choices=tuple(VARIANTS), help="Run only one variant")
    parser.add_argument("--all-test-subjects", action="store_true", help="Replay all 55 held-out test subjects from split.json instead of the 10-subject subset")
    parser.add_argument("--allow-earlier-cutoffs", action="store_true", help="Allow reusing or scoring episodes where issued_at precedes forecast_day")
    parser.add_argument("--smoke", action="store_true", help="Run only first subject on multi_agent_qwen3_8b")
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    endpoint = urlsplit(base_url)
    if endpoint.scheme != "http" or endpoint.hostname not in ("127.0.0.1", "localhost", "::1"):
        parser.error("--base-url must be a local HTTP origin")

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    base_cfg = read_json(Path(__file__).resolve().parents[1] / "configs/full_multimodal.json")
    cases, _ = load_real_cases(args.baseline_run, all_test=args.all_test_subjects)

    selected_variants = [args.variant] if args.variant else list(VARIANTS)
    if args.smoke:
        cases = cases[:1]
        selected_variants = ["multi_agent_qwen3_8b"]

    models_needed = sorted({VARIANTS[v]["model"] for v in selected_variants})
    prov_meta = ollama_info(args.provider, base_url, models_needed)
    source_dir = Path(__file__).resolve().parents[1] / "src/agentic_ad"
    manifest = {
        "baseline_run": str(args.baseline_run),
        "provider": prov_meta,
        "package_sha256": digest({p.name: file_hash(p) for p in source_dir.glob("*.py")}),
        "runner_sha256": file_hash(__file__),
        "case_hashes": {c["patient"]: digest([e.dictionary() for e in c["events"]]) for c in cases},
    }
    save_json(out / "experiment.json", manifest)

    for vname in selected_variants:
        vspec = VARIANTS[vname]
        cfg = build_variant_config(base_cfg, vspec, args.provider, base_url, args.baseline_run / "cn_norms.json")
        vdir = out / vname
        vdir.mkdir(parents=True, exist_ok=True)
        save_json(vdir / "config.json", cfg)
        rows = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = [
                pool.submit(
                    run_subject,
                    case,
                    subject_config_for_case(cfg, case),
                    vdir / case["patient"],
                    not args.allow_earlier_cutoffs,
                )
                for case in cases
            ]
            for idx, job in enumerate(jobs, 1):
                res = job.result()
                rows.append(res)
                print(
                    f"[{vname}] {idx}/{len(cases)} {res['patient']}: "
                    f"{len(res['episodes'])} eps, reqs={res['model_requests']}, "
                    f"errs={res['errors']}, time={res['elapsed_seconds']}s",
                    flush=True,
                )
        summary = summarize_variant(rows)
        save_json(vdir / "summary.json", summary)
        print(
            f"Completed {vname}: acc={summary['metrics']['accuracy']:.3f}, "
            f"bal_acc={summary['metrics']['balanced_accuracy']:.3f}, "
            f"macro_f1={summary['metrics']['macro_f1']:.3f}, "
            f"log_loss={summary['metrics']['log_loss']:.3f}, "
            f"prog_recall={summary['metrics']['progression']['recall']}",
            flush=True,
        )

    if not args.smoke:
        combined = {}
        for vname in VARIANTS:
            sfile = out / vname / "summary.json"
            if sfile.is_file():
                combined[vname] = read_json(sfile)
        if combined:
            save_json(out / "agent_metrics.json", {
                "data": "real-adni-all-test-subjects" if args.all_test_subjects else "real-adni-10-subject-stratified",
                "provider": args.provider,
                "variants": combined,
            })


if __name__ == "__main__":
    main()
