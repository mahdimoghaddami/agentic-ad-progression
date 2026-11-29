# Mapping the supplied design to code

The supplied Beamer describes a longitudinal patient process, not a one-shot multi-agent vote. Its visible slides and commented experiment plans informed this implementation; clinical, DTI, structural MRI and functional-connectivity branches are configurable; PET and medication specialists remain disabled until their adapters are implemented.

1. **Data audit/alignment**: `adni.py`, `dti.py`, `contracts.py`. Events have observation and availability dates, evidence IDs and source hashes. Numeric clinical fields are allowlisted. DTI labels from metadata are ignored.
2. **Predictive tools**: `predictors.py`. Pluggable branch extractors build past-only features. A three-class logistic baseline provides probabilities; validation temperature scaling is frozen. Demo probabilities are visibly synthetic.
3. **Experts**: roles in the configuration use a shared provider with separate memory, a compact tool brief, a bounded check->update loop and addressed peer messages (`docs/TOOLS.md`). Independent updates happen before peer reports are exchanged. A peer round uses a fixed snapshot, so role iteration order cannot change which reports are visible.
4. **Lead**: owns final forecast emission and a fixed review/abstention policy. Numeric predictions are not invented by the language model. Initial activation uses availability rules. Bounded replanning now chooses allowlisted audit/change tools or active specialist re-checks and observes their results before another choice. Learned predictive routing and fusion remain extension work.
5. **Evidence/conflict checks**: reports must follow the schema and cite already revealed IDs. Concerns remain in the audit trail and trigger review. A mandatory input audit checks provided QC/missingness flags in every variant. Structural citation validation cannot prove that natural-language claims are true; human review and stronger evidence checking remain necessary.
6. **Validation**: executable probability checks and scoring, outside the LLM. This layer does not alter model probabilities. The lead's frozen release policy uses concerns to abstain.
7. **Memory/reflection**: each patient starts fresh. After scoring, the newly observed diagnosis is revealed and the lead/specialists append reflections. No weights are updated. The last six reports per role are passed as memory by default; full records remain in the audit log, and the eligible event history remains available. Model views are explicitly compacted to at most 12,000 characters, with a compaction notice; oversized essential views fail closed. Full records remain in the log.
8. **Immutable outputs**: SQLite insert-only log with hash-chain verification, source/config/model hashes, evidence IDs, peer reports, usage, forecasts, outcome scores and terminal unverified forecasts. This is application immutability, not cryptographic protection from an administrator rewriting the entire database.

## Event policy

On a day with a diagnosis: score all pending forecasts -> reveal the entire day's batch -> mandatory input audit -> reflect on observed outcome -> update relevant experts -> bounded peers -> bounded tool replanning -> lead releases a forecast for the subsequent diagnosis. On other days: reveal batch -> mandatory input audit -> update experts -> bounded peers -> bounded tool replanning -> lead revises the active episode. Actual future diagnosis date is available only to the scorer, never as a model feature.

The primary forecast is the last prediction from a strictly earlier day. Same-day diagnoses cannot score a forecast issued after same-day cognitive results. Conflicting or duplicate diagnoses in a batch are rejected until reconciled explicitly.

See [REPLANNING.md](REPLANNING.md) for action budgets, stopping conditions and tool contracts. Full traces can be exported with the `trace` command.

## Extension contracts

Use import paths in JSON rather than editing the replay loop. A future graph branch can load its own trained encoder and return an embedding through `features(history, cutoff)`. A future fusion predictor can consume branch embeddings and return three probabilities. Freeze every branch weight and preprocessing statistic on the development split and include external model hashes in the plugin fingerprint. Never point new code at an old checkpoint and assert it is a trained three-class predictor.

For a new imaging modality, add a dated event adapter, modality branch plugin, specialist role and matched training/evaluation protocol. A configuration entry alone does not create or validate a new encoder. Future plugins must read only the supplied history, not reach into unfiltered patient directories for future records.

## Scope of the initial experiments

The included orchestration variants test communication, memory, reflections, latency and abstention with one fixed predictor. Their numeric forecasts are intentionally identical for the same event histories. Demonstrating predictive improvement from agents requires a separately specified and frozen selection/fusion mechanism and a matched test experiment. Modality ablations require retraining predictor artifacts on the same subject splits with the selected branch set.

The prototype provides no medical treatment advice. Its generated text and synthetic demonstrations should not be reported as validated clinical results.
