import argparse
import copy
import json
from pathlib import Path
from .contracts import Event, read_events

def config_default(provider="mock"):
    return {"provider": {"plugin": f"agentic_ad.providers:{'Ollama' if provider == 'ollama' else 'Mock'}Provider",
                         "options": {"model": "qwen3:4b", "threads": 6, "think": False}},
        "predictor": {"plugin": "agentic_ad.predictors:DemoPredictor"}, "allow_demo": True,
        "branches": {name: {"plugin": "agentic_ad.predictors:NumericBranch", "enabled": True}
                     for name in ("clinical", "dti")},
        "experts": {"neurologist": {"modalities": ["clinical"]},
                    "neuropsychologist": {"modalities": ["clinical"]},
                    "imaging_technologist": {"modalities": ["dti"]}},
        "peer_rounds": 1, "expert_checks": 2, "memory": True, "reflection": True, "use_llm": True,
        "minimum_probability": .0}

def demo_events():
    return [Event("synthetic-001", "dx0", "2020-01-01", "2020-01-01", "clinical", "diagnosis", {"diagnosis": "CN"}, "synthetic"),
            Event("synthetic-001", "dti0", "2020-02-01", "2020-02-03", "dti", "derived_dti", {"roi.001.FA": .42, "tract.mean_weight": .3}, "synthetic"),
            Event("synthetic-001", "mmse0", "2020-03-01", "2020-03-01", "clinical", "assessment", {"MMSE.MMSCORE": 26}, "synthetic"),
            Event("synthetic-001", "dx1", "2021-01-01", "2021-01-01", "clinical", "diagnosis", {"diagnosis": "MCI"}, "synthetic")]

def main():
    parser = argparse.ArgumentParser(description="DTI + clinical next-DX research workflow")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo"); demo.add_argument("--provider", choices=["mock", "ollama"], default="mock")
    demo.add_argument("--out", required=True); demo.add_argument("--smoke", action="store_true")
    demo.add_argument("--model", help="Ollama model tag; overrides the default without changing prompts or tool budget")
    demo.add_argument("--think", action=argparse.BooleanOptionalAction, default=None,
                      help="Optional Ollama thinking toggle; use --no-think for the initial Qwen3 structured-output comparison")
    demo.add_argument("--planning", action=argparse.BooleanOptionalAction, default=True,
                      help="Bounded tool replanning (default on; --no-planning disables it)")
    demo.add_argument("--scenario", choices=["basic", "changing", "missing_dti"], default="basic")
    demo.add_argument("--max-steps", type=int, default=4)
    demo.add_argument("--expert-checks", type=int, default=2, help="Tool checks each specialist may run per event (0 disables)")
    demo.add_argument("--planner", choices=["llm", "rules"], default="llm")
    inv = sub.add_parser("inventory"); inv.add_argument("--clinical-root", required=True); inv.add_argument("--out")
    imp = sub.add_parser("import-clinical"); imp.add_argument("--clinical-root", required=True)
    imp.add_argument("--out", required=True); imp.add_argument("--subjects", help="Text file, one PTID per line")
    imp.add_argument("--availability", choices=["assessment", "entry"], required=True)
    imp.add_argument("--mapping", help="Reviewed JSON table map; defaults target local November 2026 release")
    dt = sub.add_parser("import-dti"); dt.add_argument("--manifest", required=True); dt.add_argument("--out", required=True)
    existing = sub.add_parser("export-existing-dti")
    existing.add_argument("--roi-root", required=True); existing.add_argument("--tract-root")
    existing.add_argument("--out", required=True); existing.add_argument("--subjects"); existing.add_argument("--limit", type=int)
    merge = sub.add_parser("merge"); merge.add_argument("inputs", nargs="+"); merge.add_argument("--out", required=True)
    run = sub.add_parser("replay"); run.add_argument("--events", required=True); run.add_argument("--config", required=True)
    run.add_argument("--out", required=True)
    ev = sub.add_parser("evaluate"); ev.add_argument("--run", required=True); ev.add_argument("--out")
    status = sub.add_parser("status"); status.add_argument("--run", required=True)
    trace = sub.add_parser("trace"); trace.add_argument("--run", required=True); trace.add_argument("--out", required=True)
    tr = sub.add_parser("train"); tr.add_argument("--events", required=True); tr.add_argument("--config", required=True)
    tr.add_argument("--split", required=True); tr.add_argument("--out", required=True)
    tr.add_argument("--c", type=float, default=1.0, help="Inverse L2 strength; use <1 with many correlated group features")
    nm = sub.add_parser("build-norms", help="Build frozen CN reference norms from TRAINING subjects only")
    nm.add_argument("--events", required=True); nm.add_argument("--split", required=True, help="JSON with a train list"); nm.add_argument("--out", required=True)
    nm.add_argument("--min-n", type=int, default=20)
    nm.add_argument("--atlas-labels")
    ins = sub.add_parser("inspect", help="Run one cheap tool on one patient/date without any LLM")
    ins.add_argument("--events", required=True); ins.add_argument("--patient", required=True); ins.add_argument("--day", required=True)
    ins.add_argument("--atlas-labels"); ins.add_argument("--atlas-labels-verified", action="store_true")
    ins.add_argument("--tool", required=True); ins.add_argument("--target", default=""); ins.add_argument("--norms")
    sc = sub.add_parser("schema-check", help="Report which allowlisted clinical columns exist in your release")
    sc.add_argument("--clinical-root", required=True)
    ab = sub.add_parser("ablations"); ab.add_argument("--events", required=True); ab.add_argument("--config", required=True)
    ab.add_argument("--out", required=True)
    args = parser.parse_args()
    def read(path): return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    from .adni import inventory, import_clinical, import_dti, write_events
    from .engine import replay, make_branches, eligible_events
    from .evaluation import evaluate
    if args.command == "demo":
        cfg = config_default(args.provider)
        if args.model:
            cfg["provider"]["options"]["model"] = args.model
            cfg["provider"]["options"].pop("think", None)
        if args.think is not None: cfg["provider"]["options"]["think"] = args.think
        elif cfg["provider"]["options"]["model"].split(":")[0] == "qwen3":
            cfg["provider"]["options"]["think"] = False
        if args.smoke: cfg.update(experts={}, peer_rounds=0)
        cfg["expert_checks"] = args.expert_checks
        cfg["planning"] = {"enabled": args.planning, "max_steps": args.max_steps, "mode": args.planner}
        from .scenarios import scenario
        result = replay(scenario(args.scenario), cfg, args.out)
    elif args.command == "inventory": result = inventory(args.clinical_root)
    elif args.command == "import-clinical":
        subjects = set(Path(args.subjects).read_text().split()) if args.subjects else None
        result = import_clinical(args.clinical_root, args.out, subjects, args.availability,
                                 read(args.mapping) if args.mapping else None)
    elif args.command == "import-dti": result = import_dti(args.manifest, args.out)
    elif args.command == "export-existing-dti":
        from .dti import export_existing
        subjects = set(Path(args.subjects).read_text().split()) if args.subjects else None
        result = export_existing(args.roi_root, args.tract_root, args.out, subjects, args.limit)
    elif args.command == "merge":
        events = [e for f in args.inputs for e in read_events(f)]
        if len({(e.patient, e.evidence_id) for e in events}) != len(events): raise ValueError("Duplicate evidence IDs")
        write_events(events, args.out); result = {"events": len(events)}
    elif args.command == "replay": result = replay(read_events(args.events), read(args.config), args.out)
    elif args.command == "evaluate": result = evaluate(args.run)
    elif args.command == "trace":
        from .trace import export_trace
        result = export_trace(args.run, args.out)
    elif args.command == "status":
        from collections import Counter
        from .store import read_log
        rows = read_log(args.run)
        result = {"records": dict(Counter(r["kind"] for r in rows)), "completed": bool(rows and rows[-1]["kind"] == "complete")}
    elif args.command == "train":
        from .predictors import train
        cfg = read(args.config)
        result = train(eligible_events(read_events(args.events), cfg), make_branches(cfg), read(args.split), args.out, args.c)
    elif args.command == "build-norms":
        from .norms import build_norms, write_norms
        split = read(args.split)
        from .regions import load_labels
        groups = [set(split.get(k, [])) for k in ("train", "validation", "test")]
        if any(groups[i] & groups[j] for i in range(3) for j in range(i)): raise ValueError("Subject split overlap")
        result = write_norms(build_norms(read_events(args.events), split["train"], args.min_n, load_labels(args.atlas_labels) if args.atlas_labels else None), args.out)
    elif args.command == "inspect":
        from .norms import Norms
        from .experts import Toolbox
        from .tools import ToolContext
        events = [e for e in read_events(args.events) if e.patient == args.patient and e.available_at <= args.day]
        norms = Norms.load(args.norms) if args.norms else Norms()
        norms.assert_disjoint({args.patient})
        from .regions import load_labels
        result = Toolbox({"branches": {m: {} for m in ("clinical", "dti", "smri", "fc")}}).run(
            args.tool, events, args.patient, args.day, ToolContext(norms, load_labels(args.atlas_labels) if args.atlas_labels else None, atlas_verified=args.atlas_labels_verified), args.target)
    elif args.command == "schema-check":
        import csv
        from .adni import TABLES, find
        result = {}
        for table, (_, date_column, fields) in TABLES.items():
            files = find(args.clinical_root, table)
            if not files: result[table] = "table file not found"; continue
            if len(files) != 1:
                result[table] = {"error": "multiple releases", "files": [str(p) for p in files]}; continue
            with files[0].open(encoding="utf-8-sig", newline="") as handle: header = next(csv.reader(handle), [])
            result[table] = {"file": files[0].name, "date_column_present": date_column in header,
                             "fields_missing": [f for f in fields if f not in header], "has_PTID": "PTID" in header}
    elif args.command == "ablations":
        cfg, events = read(args.config), read_events(args.events)
        variants = {"fixed_predictor": {"use_llm": False, "reflection": False},
                    "lead_only": {"experts": {}, "peer_rounds": 0},
                    "independent_panel": {"peer_rounds": 0},
                    "panel_two_rounds": {"peer_rounds": 2},
                    "reread_history": {"memory": False, "reflection": False},
                    "memory_no_reflection": {"reflection": False},
                    "memory_reflection": {"reflection": True},
                    "no_replanning": {"planning": {"enabled": False}},
                    "bounded_replanning": {"planning": {"enabled": True, "max_steps": 2, "mode": "llm"}},
                    "deterministic_tools": {"planning": {"enabled": True, "max_steps": 2, "mode": "rules"}},
                    "experts_no_requested_checks": {"expert_checks": 0}, "experts_with_requested_checks": {"expert_checks": 2},
                    "no_conflict_review": {"conflicts": {"review": False}}}
        for role, spec in cfg.get("experts", {}).items():     # leave-one-role-out: which experts earn their cost?
            if spec.get("enabled", True):
                variants[f"drop_{role}"] = {"experts": {**cfg["experts"], role: {**spec, "enabled": False}}}
        result = {}
        folder = Path(args.out); folder.mkdir(parents=True, exist_ok=False)
        for name, patch in variants.items():
            variant = copy.deepcopy(cfg); variant.update(patch)
            path = folder / f"{name}.sqlite"
            result[name] = replay(events, variant, path)
            (folder/f"{name}.metrics.json").write_text(json.dumps(evaluate(path), indent=2), encoding="utf-8")
            print(f"Completed {len(result)}/{len(variants)}: {name}", flush=True)
    if args.command in ("inventory", "evaluate") and args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))

if __name__ == "__main__": main()
