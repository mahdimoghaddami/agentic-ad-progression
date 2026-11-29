# v0.3 integration review

The proposed archive was reviewed against the current checkout and local ADNI-derived data. Its synthetic tests were useful but did not establish real-data or language-model correctness.

## Retained functionality

- Bounded specialist check/update loops and addressed peer messages.
- Conflict review, per-episode expert scorecards, and patient-local reflection.
- Thirteen specialist tools plus the existing audit/change tools.
- Training-subject reference norms, grouped/global feature branch and calibrated linear-model change attribution.
- Lead-time evaluation, separate first/final stance denominators, tool counters, trace support, `build-norms`, `inspect`, `schema-check`, and leave-one-role-out ablations.

## Corrections

- Missing prior ROI measurements no longer crash DTI change tools.
- Custom atlas labels propagate through derivation, norms and tools; mapping hashes detect mismatches. Default real-data configurations withhold named AAL interpretations until `atlas_labels_verified` is true. Numeric ROI lookup and global scalar summaries remain available. Grouped predictor branches use index-independent globals while the mapping is unverified.
- Current sMRI tables have no hippocampal or amygdala volumes. Missing measurements are explicit. Available ventricular/thickness/global measurements remain usable. Scanner manufacturer/model/field strength/protocol are now allowlisted QC metadata on re-import; imaging diagnosis columns remain excluded.
- Reference construction cannot apply a diagnosis observed after a measurement to that earlier measurement. Replay and inspection reject reference-subject overlap; trained-model replay confines reference subjects to its training split. Reference observation counts are not independent participant counts.
- Single measurements cannot establish a stable trajectory. Change thresholds are not shown as single-visit diagnostic cutoffs. Cross-modality concordance requires more than one modality. Missing FC QC fields are marked incomplete.
- Clinical auditing tracks the latest record of each instrument, so a recent FAQ cannot hide an old MMSE. Prior resolved imaging QC failures do not automatically invalidate every later scan.
- Model views are bounded and compaction is disclosed. Full brief results are logged separately. Expert check counts include quiet checks; first/final stance accuracy denominators are separate. Unanswered challenges trigger review.
- Tool/target pairs are constrained by the output schema. This fixes a real Qwen3 request containing two cognitive targets in one string. Prompts distinguish current impairment, longitudinal change and future diagnostic progression.
- Reports include issuance dates. A targeted check flags the unsupported phrase “no new evidence” when new records are present. Citation/schema checks still cannot establish that every generated statement is true.
- Trained artifacts record their feature-branch contract; replay rejects a different branch configuration. Attribution uses calibrated logit changes, including temperature scaling.

## Local verification

- The supplied archive's 74 tests passed natively with two training tests skipped. The final reviewed suite passed all 91 tests in the scientific Python environment, including training tests; none were skipped.
- All nine supported clinical tables have the expected participant, date and feature columns in this release.
- The prepared 25-record real converter replay exercised all 13 specialist tools with refreshed DTI/sMRI measurements and a mock provider: 10 forecasts, 56 expert checks, 20 lead tool calls, zero provider/planner/tool errors, and a maximum context of 11,757 characters. All nine clinical schemas passed; scanner metadata was present.
- A bounded local Qwen3 4B replay used seven real records across two update dates. The corrected run completed two forecasts, four expert checks and two lead tool calls, with no provider, planner or tool errors. The first attempt exposed the combined-target error and threshold confusion; both were corrected before integration.
- The Qwen smoke test had no later diagnoses to score. It used preset DemoPredictor probabilities. These are execution checks, not predictive-performance results. Remaining wording errors require review, and the targeted contradiction check is not a general factual validator.

## Remaining work

Verify an AAL index-to-name lookup against the actual source atlas before enabling anatomical interpretation. Train and validate a predictor and reference norms on explicit disjoint participant splits. The current example uses no learned reference norms. PET/biomarker and medication adapters, adjusted reference models, bootstrap intervals and site-shift evaluation remain future work. Existing raw clinical files include APOE and medication tables; their presence is different from an implemented adapter.

Existing event JSONL files are not silently rewritten. Re-import sMRI to add scanner metadata, and re-export DTI to add graph density/efficiency. Existing datasets, source files and runs remain preserved.

## Reproduce the offline real-case check

```powershell
python scripts/validate_local_case.py --out runs/local_case_check
```

Use a fresh output directory. Local validation outputs are in `runs/v03_validation_20261129/` (ignored by Git), including `summary.json`, mock metrics, tool outputs and traces, and both the initial and corrected local Ollama logs. Previous code versions are preserved under `runs/v03_integration_backup_20261129/`. The memory-off ablation also suppresses prior-day stance history in the model view; same-update revisions remain available.
