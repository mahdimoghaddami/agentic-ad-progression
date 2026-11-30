# Project 2 evaluation results

See the [evaluation protocol](../../docs/PROJECT2_EVALUATION.md) for inputs, cohort rules, exact commands, and provider settings.

## Held-out next-diagnosis forecasts

Both probability models used the same 258 test episodes from 55 participants. The cohort contained 278 participants and 1,243 eligible episodes. The training and validation groups contained 167 and 56 participants, respectively.

| Predictor | Balanced accuracy | Macro F1 | Log loss | Brier score | Progression recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Last recorded diagnosis | .872 | .887 | — | — | 0/17 |
| Clinical-only logistic regression | .797 | .819 | .433 | .214 | 3/17 |
| Four-modality logistic regression | .813 | .836 | .393 | .215 | 6/17 |

Adding the imaging features lowered held-out log loss by .041. The paired participant-bootstrap 95% interval for the multimodal-minus-clinical difference was −.170 to .048. Repeating the prior diagnosis produced the highest balanced accuracy and macro F1 while identifying no worsening episodes. The multimodal model found six of the 17 worsening episodes and had lower progression ROC AUC than the clinical-only model (.810 versus .818). The last-diagnosis baseline supplied hard labels, so probability metrics are omitted for it.

[Full numerical metrics and cohort audit](predictor_metrics.json)

## Qwen3 4B controlled benchmark

The five configurations replayed the same 16 synthetic timelines. The benchmark had 46 scorable numeric findings and eight cases marked for review. Precision requires the correct value and both source IDs when a change is claimed.

| Variant | Correct findings | Precision | Missed reviews | Unnecessary reviews | Model requests | Total tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full panel | 34/46 | 97% | 0/8 | 8/8 | 724 | 1,949,881 |
| Lead only | 33/46 | 100% | 3/8 | 0/8 | 145 | 348,850 |
| No peer discussion | 32/46 | 94% | 4/8 | 5/8 | 518 | 1,294,387 |
| No patient report memory | 44/46 | 98% | 4/8 | 0/8 | 743 | 1,578,176 |
| No requested specialist checks | 37/46 | 100% | 0/8 | 8/8 | 574 | 1,511,503 |

### Main observations

- The full panel caught every required review and also flagged all eight cases where the reference called for release. Every unnecessary flag included an unresolved specialist concern. Lead-only saved about 80% of model requests and made no unnecessary referrals, while missing three required reviews.
- Removing patient report memory produced the most correct findings (44 of 46) and zero unnecessary referrals, with four missed reviews. This variant made slightly more calls than the full panel but used fewer tokens.
- Disabling requested specialist checks preserved the full panel’s review outcomes and improved correct findings from 34 to 37 with 150 fewer requests. Disabling peer rounds reduced unnecessary referrals from eight to five and missed four required reviews.
- The no-memory run had two rejected reports because their peer messages cited unknown or unrevealed evidence IDs. The validation failures remain in the audit trail.

Elapsed times, request failures, retries, peer messages, and the per-case comparison are in the [full agent results](agent_metrics.json). Per-case times include concurrent scheduling on the local GPU.

## Descriptive held-out replay

| Variant | Correct next labels | Forecasts flagged for review | Model requests |
| --- | ---: | ---: | ---: |
| Full panel | 3/4 | 3/4 | 465 |
| Lead only | 3/4 | 2/4 | 100 |

Both variants produced identical probabilities on every update with the frozen four-modality model. Correct next labels count the highest-probability class on all four cases, including forecasts flagged for review. Two full-panel reports were rejected for citation validation errors. The intentionally selected cases were used to check transfer and runtime. [Held-out aggregate](held_out_agent_metrics.json)

## Shareable inputs and audit evidence

- [Synthetic timelines and frozen answer key](synthetic_cases.json)
- [Experiment settings and model digest](synthetic_experiment.json)
- [Failure case audit log](synthetic_failure_log.json) for full_panel on synthetic-decline-1
- [Provider error case audit log](synthetic_provider_error_log.json) for no_memory on synthetic-quality-2
- [Success case audit log](synthetic_success_log.json) for full_panel on synthetic-discordant-3
