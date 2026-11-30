from collections import defaultdict, Counter
from statistics import mean
from datetime import date
from .contracts import CLASSES
from .store import read_log

def evaluate(path):
    log = read_log(path)
    if not log or log[-1]["kind"] != "complete": raise ValueError("Incomplete run; do not report partial results")
    groups = defaultdict(list)
    for row in log:
        if row["kind"] == "score":
            score = {**row["payload"], "patient": row["patient"],
                     "lead_days": (date.fromisoformat(row["day"]) - date.fromisoformat(row["payload"]["issued_at"])).days}
            groups["all_updates"].append(score)
            if score["primary"]: groups["last_per_episode"].append(score)
            if score["first"]: groups["first_per_episode"].append(score)
    def summarize(rows):
        matrix = [[0]*3 for _ in CLASSES]
        for r in rows: matrix[CLASSES.index(r["truth"])][CLASSES.index(r["predicted"])] += 1
        recall = [matrix[i][i]/sum(matrix[i]) if sum(matrix[i]) else None for i in range(3)]
        f1 = [2*matrix[i][i]/(sum(matrix[i])+sum(row[i] for row in matrix))
              if sum(matrix[i])+sum(row[i] for row in matrix) else None for i in range(3)]
        patients = defaultdict(list)
        for r in rows: patients[r["patient"]].append(r["log_loss"])
        mauc = None
        if rows:
            y_true = [CLASSES.index(r["truth"]) for r in rows]
            if len(set(y_true)) == len(CLASSES):
                try:
                    import numpy as np
                    from sklearn.metrics import roc_auc_score
                    y_prob = np.asarray([r["probabilities"] for r in rows], dtype=np.float64)
                    y_prob = y_prob / np.clip(y_prob.sum(axis=1, keepdims=True), 1e-12, None)
                    mauc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
                except ImportError:
                    mauc = None
        return {"n": len(rows), "subjects": len(patients), "confusion_matrix_CN_MCI_AD": matrix,
                "accuracy": mean(r["truth"] == r["predicted"] for r in rows) if rows else None,
                "recall": dict(zip(CLASSES, recall)),
                "balanced_accuracy": mean(recall) if all(v is not None for v in recall) else None,
                "macro_f1": mean(f1) if all(v is not None for v in f1) else None,
                "log_loss": mean(r["log_loss"] for r in rows) if rows else None,
                "mauc": mauc,
                "patient_mean_log_loss": mean(mean(v) for v in patients.values()) if patients else None}
    output = {"model_status": log[0]["payload"]["status"], "complete": log[-1]["payload"],
              **{k: summarize(v) for k, v in groups.items()}}
    calls = [r["payload"].get("usage", {}) for r in log if r["kind"] in ("message", "plan_decision")]
    attempts = [a for c in calls for a in c.get("attempts", [c])]
    output["workflow"] = {
        "messages": sum(r["kind"] == "message" for r in log),
        "planning_decisions": sum(r["kind"] == "plan_decision" for r in log),
        "executed_tools": dict(Counter(r["payload"]["action"] for r in log if r["kind"] == "tool_result")),
        "planning_stops": dict(Counter(r["payload"]["stop_reason"] for r in log if r["kind"] == "plan_complete")),
        "provider_seconds_recorded": sum(c.get("seconds", 0) for c in calls),
        "input_tokens_recorded": sum(a.get("input_tokens") or 0 for a in attempts),
        "output_tokens_recorded": sum(a.get("output_tokens") or 0 for a in attempts),
        "retried_calls": sum(len(c.get("attempts", [])) > 1 for c in calls),
        "usage_note": "Recorded successful calls and their retries; failures without usage are excluded. No monetary cost estimate."
    }
    buckets = {"0-90d": (0, 90), "91-180d": (91, 180), "181-365d": (181, 365), ">365d": (366, 10**6)}
    output["by_lead_time"] = {name: summarize([r for r in groups["all_updates"] if lo <= r["lead_days"] <= hi])
                              for name, (lo, hi) in buckets.items()}
    # Per-role stance accuracy from the executable scorecards (final stance vs what actually happened).
    roles = defaultdict(lambda: {"scored": 0, "first_scored": 0, "final_correct": 0, "first_correct": 0, "updates": 0, "stance_changes": 0, "checks": 0})
    for row in log:
        if row["kind"] != "expert_scorecard": continue
        for role, c in row["payload"].items():
            r = roles[role]; r["updates"] += c["n_updates"]; r["stance_changes"] += c["n_stance_changes"]; r["checks"] += c["checks_used"]
            if c["final_correct"] is not None:
                r["scored"] += 1; r["final_correct"] += int(c["final_correct"])
            if c["first_correct"] is not None:
                r["first_scored"] += 1; r["first_correct"] += int(c["first_correct"])
    output["expert_stance_accuracy"] = {k: {**v, "first_accuracy": v["first_correct"] / v["first_scored"] if v["first_scored"] else None, "final_accuracy": v["final_correct"] / v["scored"] if v["scored"] else None}
                                        for k, v in roles.items()}
    output["workflow"]["brief_tools"] = dict(Counter(f'{r["payload"]["role"]}:{r["payload"]["tool"]}' for r in log if r["kind"] == "brief_tool"))
    output["workflow"]["tool_errors"] = sum(r["kind"] in ("tool_error", "expert_check_error") for r in log)
    output["workflow"]["expert_checks"] = dict(Counter(f'{r["payload"]["role"]}:{r["payload"]["tool"]}' for r in log if r["kind"] == "expert_check"))
    output["workflow"]["expert_revisions_changed"] = sum(r["payload"]["changed"] for r in log if r["kind"] == "expert_revision")
    output["workflow"]["peer_messages"] = sum(r["kind"] == "peer_message" for r in log)
    primary = groups["last_per_episode"]
    # Optional sklearn metrics; undefined one-class AUC is not replaced with zero.
    at_risk = [r for r in primary if r["previous_diagnosis"] in ("CN", "MCI")]
    y = [int(CLASSES.index(r["truth"]) > CLASSES.index(r["previous_diagnosis"])) for r in at_risk]
    y_hat = [int(CLASSES.index(r["predicted"]) > CLASSES.index(r["previous_diagnosis"])) for r in at_risk]
    tp = sum(a and b for a, b in zip(y, y_hat))
    prog = {"episodes": len(y), "positives": sum(y),
            "recall": tp / sum(y) if sum(y) else None,
            "f1": (2 * tp) / (sum(y) + sum(y_hat)) if (sum(y) + sum(y_hat)) else None}
    try:
        from sklearn.metrics import roc_auc_score, average_precision_score
        p = [sum(r["probabilities"][CLASSES.index(r["previous_diagnosis"])+1:]) for r in at_risk]
        prog.update({"auc": roc_auc_score(y, p) if len(set(y)) == 2 else None,
                     "average_precision": average_precision_score(y, p) if len(set(y)) == 2 else None})
        y_all = [CLASSES.index(r["truth"]) for r in primary]
        p_all = [r["probabilities"] for r in primary]
        if len(set(y_all)) == len(CLASSES):
            output["last_per_episode"]["mauc"] = float(roc_auc_score(y_all, p_all, multi_class="ovr", average="macro"))
    except ImportError:
        prog["status"] = "Install .[train] for sklearn AUC metrics"
    output["progression"] = prog
    return output
