"""Export actual audit records for presentations and workflow inspection."""
import csv
import json
from pathlib import Path
from collections import Counter
from .store import read_log

def export_trace(run, output):
    rows = read_log(run)
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    batches = {}
    for row in rows:
        if not row["patient"]: continue
        key = (row["patient"], row["day"])
        batch = batches.setdefault(key, {"patient": key[0], "day": key[1], "evidence": [], "actions": [],
            "tools": [], "brief_tools": [], "expert_checks": [], "messages": 0, "scored": 0, "unverified": 0, "errors": []})
        p = row["payload"]
        if row["kind"] == "reveal": batch["evidence"].append(p["evidence_id"])
        if row["kind"] == "plan_decision": batch["actions"].append(p["decision"])
        if row["kind"] == "tool_result": batch["tools"].append(p)
        if row["kind"] == "brief_tool": batch["brief_tools"].append(p)
        if row["kind"] == "expert_check": batch["expert_checks"].append(f'{p["role"]}:{p["tool"]}')
        if row["kind"] in ("plan_error", "tool_error", "expert_check_error"): batch["errors"].append(p)
        if row["kind"] == "message": batch["messages"] += 1
        if row["kind"] == "score": batch["scored"] += 1
        if row["kind"] == "unverified": batch["unverified"] += 1
        if row["kind"] == "forecast": batch["forecast"] = p
        if row["kind"] == "plan_complete": batch["stop_reason"] = p["stop_reason"]
    messages = [r for r in rows if r["kind"] in ("message", "plan_decision")]
    seconds = sum(r["payload"].get("usage", {}).get("seconds", 0) for r in messages)
    result = {"run": str(Path(run).resolve()), "complete": bool(rows and rows[-1]["kind"] == "complete"),
              "model_status": rows[0]["payload"]["status"], "counts": dict(Counter(r["kind"] for r in rows)),
              "provider_seconds_successful_calls": seconds, "batches": list(batches.values()),
              "notice": "Workflow verification only when the model status is synthetic. Times exclude failed calls without recorded usage."}
    (output/"trace.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (output/"timeline.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["patient", "day", "new_evidence", "tool_actions", "expert_checks", "stop_reason", "scored", "predicted", "p_CN", "p_MCI", "p_AD"])
        for b in result["batches"]:
            f = b.get("forecast", {})
            writer.writerow([b["patient"], b["day"], ";".join(b["evidence"]), ";".join(t["action"] for t in b["tools"]), ";".join(b["expert_checks"]),
                             b.get("stop_reason", "disabled"), b["scored"], f.get("predicted"), *f.get("probabilities", [None]*3)])
    return {"complete": result["complete"], "batches": len(batches), "trace": str(output/"trace.json"),
            "timeline": str(output/"timeline.csv")}
