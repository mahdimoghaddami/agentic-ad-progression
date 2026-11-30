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
