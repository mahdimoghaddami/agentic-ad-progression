# Bounded replanning in version 0.2

The lead can now choose one allowed action, inspect its actual result, and choose again. It retains a compact previous-plan record per patient. Specialist re-checks receive the tool results and update their own reports. The prior patient-local memory, peer discussion and diagnosis-triggered reflection remain in place.

## Available actions

- `audit_evidence`: checks input provenance context, old observations, missing tract data and recorded QC flags. It does not inspect raw images or certify clinical quality.
- `summarize_changes`: computes latest-minus-previous measurements from already revealed observations. It reports the actual evidence IDs and elapsed days, with no causal interpretation.
- `consult_ROLE`: requests another assessment from an active specialist with the current reports and tool observations.
- `stop`: releases the forecast under the fixed review policy.

The demo and supplied Ollama configuration now default to at most four executed actions per date batch, with up to five planning decisions including the chance to stop. The earlier 0.5B comparison used two actions and three decisions; those saved results remain unchanged. Repeated actions, inactive specialists, arbitrary commands and unknown/future citations are rejected. Hitting the budget while requesting another action ends the plan and requests review. Invalid output and tool errors also request review. Numeric model probabilities and earlier forecasts remain unchanged by language-model decisions.

An **automatic input audit runs in every variant**, before release. Its review flags cannot be skipped by choosing a different plan. This also makes fixed and agentic comparisons share the same basic input checks. Natural-language reports can still contain mistakes: schema validation and evidence-ID validation do not establish factual correctness.

## Commands

From `D:\agentic-ad-progression`:

```powershell
python -m agentic_ad demo --provider ollama --scenario changing --planning --out runs\new_replanning.sqlite
python -m agentic_ad status --run runs\new_replanning.sqlite
python -m agentic_ad trace --run runs\new_replanning.sqlite --out runs\new_replanning_trace
python -m agentic_ad evaluate --run runs\new_replanning.sqlite
```

Use a fresh output filename for each run. Planning is on by default for `demo`; `--no-planning` gives the fixed-workflow comparison. `--planner rules` uses a clearly labeled deterministic audit-then-change policy with the same report provider. `--max-steps 2` sets the action budget. The real-data replay command follows the JSON configuration, which explicitly enables/disables planning.

```powershell
python -m agentic_ad demo --provider ollama --scenario changing --no-planning --out runs\new_fixed.sqlite
python -m agentic_ad demo --provider ollama --scenario changing --planner rules --out runs\new_rules.sqlite
python scripts\run_workflow_checks.py --out runs\new_offline_checks
python -m unittest discover -s tests -v
```

The offline matrix uses mock agents across basic, changing-evidence and missing-DTI scenarios, each with planning off, fixed rules, and a mock planner. It validates orchestration, not reasoning quality. The main `ablations` command now has ten variants, including no replanning, bounded LLM replanning, and deterministic tools.

## Synthetic changing-evidence scenario

- January 1: revealed CN, MMSE 29, DTI FA 0.42 with tract data available.
- June 1: MMSE 25, DTI FA 0.38, tract data unavailable. The executable change tool finds MMSE -4 and FA -0.04. The compulsory audit flags missing tract data.
- December 1: MCI arrives. Score the two earlier forecasts before revealing this outcome, reflect, and issue the next forecast. That last forecast remains unverified.

These are deliberately invented data for software checks. The demo predictor returns fixed probabilities based on the latest revealed diagnosis. No BA/AUC benefit can be inferred from these runs.

## Extensions and remaining work

Tool plugins implement a `description` string and `run(history, patient, cutoff) -> dict`, including `evidence_ids` and boolean `request_review`. Only import paths supplied in trusted configuration can be loaded. The model chooses names from the configured allowlist and cannot supply paths, Python or shell commands.

This release implements bounded replanning, not an unrestricted autonomous research agent. It does not retrain predictors, download data, acquire additional modalities, execute arbitrary code or override numeric probabilities. Graph/temporal encoder integration, trained fusion/tool-selection policies, stronger semantic grounding, real ADNI evaluation and clinical validation remain unfinished. Small-model failure traces are retained rather than presented as successful reasoning.

## Current local model and stopping checks

The default is Qwen3 4B with explicit thinking disabled for structured responses. `--model` overrides the model; `--think` or `--no-think` explicitly selects thinking behavior when supported. A `model_stop` or `rule_stop` normally ends planning for one update, not the whole replay. `budget_exhausted` means another action was requested after the cap and requests review. Review also occurs independently for missing inputs, even after a normal stop. The final summary now includes `planning_stops` and `review_forecasts`. Saved execution logs can be inspected with the trace and evaluate commands. The model choice is a workflow default, not evidence of clinical accuracy.
