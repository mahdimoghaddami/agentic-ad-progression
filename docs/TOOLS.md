# Cheap evidence tools and specialist check loops

Goal: make every reasoning step use the data, without heavy computation. Scans are reduced once at
import time (AAL116 ROI scalars, tract node summaries, FreeSurfer globals, FC summaries). Tools then
work on those summaries plus a frozen reference ("norms"). Tool execution is local and deterministic; end-to-end runtime is dominated by language-model calls and audit-log writes. Measure latency on the intended machine and cohort.

## What changed in the loop

Before: each expert wrote one report per event from a coarse text summary (global DTI means, four sMRI
globals); only the lead could run two tools. Now:

1. **Brief (no LLM cost).** Each role gets a compact digest from its brief tools, e.g. radiologist:
   `structural_atrophy`, `dti_regional_profile`. Findings are machine-written sentences with numbers.
2. **Assess.** The expert writes a v2 report: summary, evidence IDs, concerns, `stance`
   (stable / progressing / improving / insufficient; qualitative, never a probability), `confidence`,
   `revision`, `what_changed`, one requested `next_check`, and up to two addressed `peer_messages`.
3. **Check -> update.** The engine runs the requested tool, logs `expert_check`, and calls the expert
   again with the result; the new stance is logged in `expert_revision`. Up to `expert_checks` per
   expert per event. Quiet results (no findings, no warnings, no QC flag) skip the model call.
4. **Peers.** Messages are delivered only to the named role. Unanswered challenges are logged.
5. **Conflict monitor (deterministic).** Confident `progressing` vs `stable/improving` is an
   unresolved disagreement and triggers review unless `conflicts.review=false`.
6. **Reflection.** After scoring, each expert sees an executable scorecard of its own stance updates
   in the resolved episode (first/final stance vs what actually happened).

## Tools

| Tool | Used by | Reads | Returns |
|---|---|---|---|
| diagnosis_history | neurologist | dx events | transitions, reversions, time since last dx |
| cognitive_trajectory | neurologist, neuropsych, geriatrician | clinical scores | per-test change/slope vs threshold; z of change vs CN if norms |
| cognitive_profile | neuropsych, geriatrician | clinical scores | domains vs screening cut-offs, mood confound, practice effects |
| structural_atrophy | radiologist | sMRI | hippocampus/amygdala/ventricle/thickness (head-size normalised), z vs CN, rate |
| dti_regional_profile | radiologist | DTI | group + top-region adverse z (positive = AD-like); target = group for detail |
| dti_change_map | radiologist | last 2 DTI | annualised change z vs CN change |
| dti_connectivity | radiologist | tract summaries | group strength/degree, global efficiency/density |
| inspect_region | radiologist | DTI | one AAL region over time (target = label or index) |
| dti_quality | imaging technologist | DTI | completeness, diffuse extremes, whole-brain offset, tract availability |
| fc_summary | imaging technologist | FC | motion/coverage QC, global FC and ALFF z |
| temporal_alignment | technologist, neuropsych, lead | all | modality ages, gaps, imaging vs cognitive timing |
| model_drivers | neurologist, lead | forecasts | probability change since previous forecast, feature drivers |
| cross_modality_concordance | neurologist, lead | all | concordant / discordant adverse-benign signals |
| audit_evidence, summarize_changes | lead (and any role by config) | all | provenance/QC; largest changes per modality |

Every tool is read-only, obeys the patient/cutoff boundary, and returns `signal`
(adverse / benign / indeterminate / unknown). `request_review` is set only for data-quality problems.

## Norms (the reference behind every z-score)

```
python -m agentic_ad build-norms --events data/processed/all_events.jsonl --split splits.json --out models/cn_norms.json
python -m agentic_ad inspect --events ... --patient PTID --day 2024-05-01 --tool dti_regional_profile --norms models/cn_norms.json
```
Norms use CN-labelled scans of **training subjects only** and a hash. Replay refuses to run if any
replayed patient is in the norm subjects. They are **not** age, sex or site adjusted: a z-score is a
screening signal. Without norms tools say so (`no_norms`) and never invent a deviation.

## Predictor features

`GroupedBranch` uses global DTI summaries by default. After atlas verification it can use anatomical-group means (plus sMRI ratios), with the
same latest/age/change/rate features. Set `atlas_labels_verified=true` only after verifying the index mapping; custom CSV mappings use `atlas_labels`. Build norms with the same mapping via `build-norms --atlas-labels`. Use it in `branches` and retrain. `SklearnPredictor.explain` reports
the logit change between the previous and current feature vectors (single-vector contributions are
meaningless because the scaler is uncentred). `train --c 0.1` strengthens regularisation.

## Compute knobs

`expert_checks` (0-4 per expert per event), `peer_rounds` (0-2), `skip_quiet_updates`, enabled roles,
`planning.max_steps`. Check budgets are shared across independent and peer rounds for each expert/day. A model-call upper bound is roles x (1 + peer_rounds + expert_checks), plus lead release, planner decisions, planner-requested specialist rechecks, and any outcome reflection calls. Roles are activated only when
their modalities change. Use `ablations` (now includes `experts_no_requested_checks`, `experts_with_requested_checks`,
`no_conflict_review` and `drop_<role>`) to see which parts earn their cost.

## Heuristics to review before reporting

All constants named HEURISTIC in `tools.py`: group z >= 1 reported, strong z >= 1.5, region z >= 2,
extreme z >= 4, screening cut-offs (MMSE <= 24, MoCA < 26, FAQ >= 9, GDS >= 6, education-adjusted
Logical Memory), per-test change thresholds, hippocampal rate. Signals need corroboration (two tests, two
key groups, or one strong deviation) because a single ~1 SD finding is common in healthy people.
On the synthetic cohort with controls held out of the norms, adverse was 1-3 of 15 controls and 4-5 of 5
planted decliners depending on the tool (`HeldOutFalsePositiveTests`). That validates logic, not ADNI performance.

## Must verify on your data

* **AAL116 order.** `regions.py` assumes the standard index order. Compare with `data/dti/atlas_labels`.
* **FreeSurfer column names.** sMRI ratios search for `hippocampus`/`amygdala`/`lateral-ventricle` keys
  ending `volume_mm3`; check they exist (`inspect --tool structural_atrophy`).
* **Schaefer parcels** have source label files, but event-to-label linkage is not yet imported; findings use indices.
* Local data schema and replay checks are documented in `V03_REVIEW.md`; these are workflow checks, not clinical validation.

## Reviewed data behavior

The default configs leave AAL anatomy unverified. Anatomical DTI findings are withheld until the mapping is verified; tools still show scalar means and `inspect_region --target 37` can show numeric ROI 37 without inventing an anatomical label. The current copied label files cover Schaefer, not AAL. Named AAL interpretations remain unavailable until a matching lookup is supplied and verified.

The current FreeSurfer export does not contain hippocampal/amygdala volumes. The tool explicitly reports them as missing; ventricle, cortical-thickness and other available measurements remain usable. Scanner manufacturer, model, field strength and phase are imported as QC metadata on re-import. Diagnosis and age columns in the imaging table remain excluded.

Model contexts are explicitly compacted to at most 12,000 characters or fail closed. Compaction is disclosed in the model view. Complete tool outputs and evidence remain in the log. Brief-tool calls, requested expert checks and lead tools are counted separately. Zero requested expert checks does not disable automatic tool briefs.

Norms must come from training subjects, cannot overlap replay/inspection subjects, and must agree with the configured atlas mapping. When a trained predictor is used, norm subjects must be a subset of its training split. Reference sample counts are observations, not independent participants. No age/sex/site adjustment or validated diagnostic thresholds are supplied.

Per-role stances predict the next recorded diagnosis relative to the last known diagnosis. Current impairment alone is not proof of future progression. First and final stance accuracies have separate denominators; missing/insufficient stances are not treated as wrong answers. No probability is changed by agent opinions.
