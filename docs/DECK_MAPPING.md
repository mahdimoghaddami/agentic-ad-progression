# Architecture capability status

Status: **Done**, **Partial**, **Not done** (and why).

| Deck item | Status | Where / note |
|---|---|---|
| Process evidence in order; save each prediction before later evidence; score then reflect | Done | `engine.py`, hash-chained `store.py` |
| Persistent lead and expert state | Done | memory + per-role stance log; revisions logged (`expert_revision`) |
| Experts update when relevant information arrives, after each check | Implemented | expert check loop, `experts.py`, `docs/TOOLS.md` |
| Experts request a tool re-check when findings conflict | Implemented | `next_check` + `request_recheck` messages |
| Addressed peer messages, challenges, evidence IDs; all logged | Implemented | `peer_message` records; delivered only to the named role |
| Unresolved conflicts trigger review | Implemented | deterministic stance monitor, `conflicts.review` |
| Experts reflect on their own earlier claims after diagnosis | Implemented | executable per-role scorecard before reveal |
| "Explain what changed since the previous prediction" | Implemented | `model_drivers` tool, `what_changed`, logit-change attribution |
| DTI route (AAL116 FA/MD/RD/AxD + tract support) | Done | regional/change/connectivity/quality tools; global efficiency/density at import |
| Structural MRI route | Done | `structural_atrophy` (FreeSurfer data) |
| fMRI route | Partial | FC QC + global/ALFF z; no parcel labels, no network-level analysis |
| Clinical route | Partial | nine allowlisted tables; `schema-check` shows which columns exist |
| PET route, PET/biomarker specialist | Not done | no PET/CSF/plasma/APOE tables ingested |
| Family doctor (medications, comorbidities) | Not done | medication tables not ingested; roles stay disabled in config |
| Geriatrician | Partial | GDS/FAQ/CDR only; enabled=false by default |
| Radiologist | Done | structural + DTI findings from derived measurements (not raw images, no lesion/vascular claims) |
| Imaging technologist | Partial | QC from derived data and FC motion; scanner/protocol fields exist in the sMRI export and are imported as QC metadata; acquisition-shift validation is not implemented |
| Validation agent | Done | executable checks; flags never override probabilities |
| Temporal alignment, data audit | Done | `temporal_alignment`, `EvidenceAudit` (now latest-record based) |
| Evidence agent (source-linked summaries) | Partial | reports cite IDs and tool findings carry IDs; no separate agent |
| Missingness-aware route gating, calibrated routing | Not done | reported via tools/confidence only; learned gating is future work |
| Temporal model for irregular visit gaps | Partial | age/change/rate features + alignment tool; no learned temporal encoder |
| Same-day batching, no reading the outcome | Done | unchanged |
| Experiment table: single-modality baselines, fusion | Partial | retrain `train` with different `branches` on the same split |
| Peer-communication ablations | Done | `ablations` variants, plus `drop_<role>` leave-one-out |
| Memory/reflection ablations | Partial | event vs visit update comparison not implemented |
| Accuracy by lead time | Implemented | `evaluate` -> `by_lead_time` |
| Abstention, latency, cost | Partial | counts and recorded seconds/tokens; no money estimate |
| Subject-level bootstrap CIs | Not done | `evaluate` reports point estimates |
| Cohort-shift stress test | Not done | needs held-out site/phase splits |

## Behaviour changes to existing code (please review)

* `EvidenceAudit` checks staleness and QC on the **latest record per modality**. Before, any old scan or
  one scan with missing tract data forced abstention on every later forecast (15 of 19 abstained in the
  synthetic run; now 3).
* `summarize_changes` ranks changes per modality (group-level for DTI/sMRI) instead of returning the first
  12 features alphabetically.
* Model contexts no longer contain raw evidence dumps; they contain a bounded evidence index and tool briefs
  (explicit 12,000-character cap with disclosed compaction).
* `config_default` now sets `expert_checks=2`; set 0 to restore the old one-report-per-event behaviour.
* Reports are v2 (extra fields). Four-field reports are still accepted and filled with neutral defaults.

See `V03_REVIEW.md` for local-data verification and remaining restrictions. Anatomical AAL findings are gated on verified region order; current source data do not establish that mapping.
