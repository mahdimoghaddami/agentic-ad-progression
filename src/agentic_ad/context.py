"""Explicit, bounded model views. Never truncate the underlying evidence store."""
import copy
import json

def bounded_context(context, limit=18000):
    out = copy.deepcopy(context)
    original = len(json.dumps(out))
    def shrink(x, cap=6):
        if isinstance(x, dict): return {k: shrink(v, cap) for k, v in x.items()}
        if isinstance(x, list): return [shrink(v, cap) for v in x[-cap:]]
        if isinstance(x, str): return x[:600]
        return x
    if original <= limit: return out
    for cap in (6, 3, 1):
        out = shrink(context, cap)
        out["context_compaction"] = {"original_characters": original, "list_limit": cap,
                                      "note": "Model view shortened; complete records remain in the log. Omitted details are not negative findings."}
        if len(json.dumps(out)) <= limit: return out
    # Retain the current brief and response schema inputs rather than stale discussion.
    for key in ("memory", "lead_memory", "stance_history", "peers", "reports", "outcome", "previous_plan"):
        if key in out: out[key] = [] if isinstance(out[key], list) else {}
        if len(json.dumps(out)) <= limit: return out
    raise ValueError(f"Current evidence context exceeds the reviewed {limit}-character budget")
