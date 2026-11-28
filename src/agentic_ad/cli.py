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
        "peer_rounds": 1, "memory": True, "reflection": True, "use_llm": True,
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
        result = train(eligible_events(read_events(args.events), cfg), make_branches(cfg), read(args.split), args.out)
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
                    "deterministic_tools": {"planning": {"enabled": True, "max_steps": 2, "mode": "rules"}}}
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
