# Project 2 evaluation results

See the [evaluation protocol](../../docs/PROJECT2_EVALUATION.md) for inputs, cohort rules, exact commands, and provider settings. All metrics below come strictly from real ADNI participants and real `DXSUM` diagnoses (`CN`, `MCI`, `AD`), with zero synthetic data and zero human-in-the-loop review flags.

## 1. Full held-out ADNI test split (55 participants, 258 episodes, 17 progressions)

The matched four-modality ADNI cohort contains 278 participants (1,243 eligible episodes), split 60/20/20 by participant (`seed=77`: 167 train, 56 validation, 55 test). Both Temporal Transformers were trained on GPU (`LongitudinalTransformer`, `seed=77`) using strictly past-only chronological visit sequences and validation temperature scaling.

| Baseline | Accuracy | Balanced Acc | Macro F1 | Log Loss | mAUC | Prog. Recall | Prog. ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Last recorded diagnosis | .899 | .872 | .887 | — | — | 0/17 (.000) | — |
| Temporal Transformer (Clinical only) | .857 | .811 | .833 | .353 | .959 | 6/17 (.353) | .826 |
| Temporal Transformer (4-Modality) | .771 | .762 | .755 | .518 | .911 | 6/17 (.353) | .748 |

## 2. Matched 10-subject stratified test subset (33 episodes, 6 progressions)

Ten multi-visit held-out test participants (5 progressors, 5 non-progressors; selected from shortest eligible timelines by date-batch count to bound local GPU replay time; 33 repeated episodes: 7 `CN`, 17 `MCI`, 9 `AD`, 6 worsening transitions) were replayed chronologically with post-diagnosis reflection across visits (`forecast_days` scheduling at pre-outcome cutoffs). All agentic variants run under Option A (the Lead Agent directly outputs `predicted_diagnosis` and normalized class probabilities). Note that `clinical_only_qwen3_8b` targeted the same 33 diagnosis visits, but its `issued_at` cutoff moved back 1–25 days to the latest eligible clinical event on 6 of 33 episodes where imaging-only events fell after the last clinical visit; the clinical-only Transformer skips imaging-only sequence steps while predicting on the common episode cutoffs.

| System / Variant | Accuracy | Balanced Acc | Macro F1 | Log Loss | mAUC | Prog. Recall | Prog. ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Last recorded diagnosis | .758 | .752 | .755 | — | — | 0/6 (.000) | — |
| Temporal Transformer (4-Modality) | .636 | .639 | .639 | .947 | .832 | 1/6 (.167) | .858 |
| Temporal Transformer (Clinical only) | .758 | .717 | .739 | .756 | **.901** | 2/6 (.333) | .842 |
| **Multi-Agent 4-Modality (`qwen3:8b`) [Main]** | **.788** | **.772** | .775 | .762 | .834 | 1/6 (.167) | .554 |
| Single-Agent Lead-Only (`qwen3:8b`) [Ablation 1] | .697 | .640 | .659 | .917 | .776 | 2/6 (.333) | .513 |
| Multi-Agent Clinical-Only (`qwen3:8b`) [Ablation 2] | **.788** | **.772** | **.781** | **.588** | **.901** | 1/6 (.167) | .717 |
| Multi-Agent 4-Modality (`gemma3:12b`) [Ablation 3] | .667 | .578 | .591 | .874 | .832 | **3/6 (.500)** | .688 |

## 3. Workflow efficiency and reliability (10-subject replay)

| Variant | Model Requests | Input Tokens | Output Tokens | Summed Replay Time (s) | Peer Messages | Expert Checks | Errors (Prov / Plan / Tool) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Multi-Agent 4-Modality (`qwen3:8b`) | 637 | 2,380,340 | 197,659 | 3,942.5 | 374 | 82 | 5 / 1 / 0 |
| Single-Agent Lead-Only (`qwen3:8b`) | 135 | 630,700 | 24,015 | 615.0 | 0 | 0 | 1 / 0 / 0 |
| Multi-Agent Clinical-Only (`qwen3:8b`) | 404 | 1,320,413 | 95,876 | 1,986.4 | 122 | 48 | 6 / 0 / 0 |
| Multi-Agent 4-Modality (`gemma3:12b`) | 635 | 2,596,977 | 198,641 | 4,597.9 | 267 | 72 | 1 / 0 / 0 |

### Key findings

- **Multi-agent vs. Temporal Transformer baseline:** On this retrospective 10-participant, 33-episode benchmark, `multi_agent_qwen3_8b` achieved **26/33 (.788)** accuracy and **.772** balanced accuracy vs. **21/33 (.636)** / **.639** for `transformer_multimodal`, **25/33 (.758)** / **.717** for `transformer_clinical`, and **25/33 (.758)** / **.752** for carry-forward (`last_diagnosis`), with zero task-specific gradient training on the target split. However, this 1-episode edge over carry-forward stems from high accuracy on stable visits (`25/25`, including `5/5` stable `CN` vs. `2/5` for `single_agent_qwen3_8b`) alongside `1/6` worsening detections (vs. `2/6` single-agent); counting `multi_agent_qwen3_8b`'s 1 successful final Lead fallback (`subject_31` Ep 2) as an agent failure reduces both `multi_agent_qwen3_8b` and carry-forward to **25/33** (vs. `22/33` for `single_agent_qwen3_8b` excluding its fallback).
- **Ablation 1 (Multi-agent vs. single-agent):** Giving a single Lead agent (`single_agent_qwen3_8b`) the exact same deterministic tools (`lead_all_tools=True`) cut requests by ~79% (135 vs. 637) and summed replay time by ~84% (615.0s vs. 3,942.5s), but dropped accuracy from 26/33 (.788) to 23/33 (.697) and balanced accuracy from .772 to .640 (−13.2 pp).
- **Ablation 2 (4-modality vs. clinical-only):** `clinical_only_qwen3_8b` matched 4-modality accuracy (26/33 = .788) and balanced accuracy (.772) while improving probability scores (log loss **.588** vs. .762, mAUC **.901** vs. .834) with 37% fewer requests (404 vs. 637). (Note that 6 of its 33 forecasts used 1–25 day earlier clinical cutoffs.) This mirrors the Transformer baseline, where clinical-only achieved stronger probability scores than 4-modality on this cohort size.
- **Ablation 3 (LLM backbone — `qwen3:8b` vs. `gemma3:12b`):** `gemma3:12b` had only 1 provider error across 635 calls and tripled progression recall relative to `multi_agent_qwen3_8b` (**3/6 = .500** vs. 1/6), but over-predicted `MCI` (0.941 MCI recall vs. 0.222 AD recall), lowering overall accuracy to 22/33 (.667) and balanced accuracy to .578.
- **Failure audit note:** Across all 4 agent runs (14 total errors: 9 report/peer citation-boundary errors, 1 planner citation-boundary error, 4 JSON parse errors), two failed final Lead predictions (`subject_31` Ep 2 in `multi_agent_qwen3_8b`; `subject_15` Ep 1 in `single_agent_qwen3_8b`) used the carry-forward `AD` fallback (`p = [0.10, 0.10, 0.80]`) and entered the primary episode scores.

## Shareable anonymized artifacts

- [Numerical baseline metrics and cohort audit](baseline_metrics.json)
- [Real-ADNI 10-subject agentic benchmark metrics](agent_metrics.json)
- [Experiment settings, Ollama version, and model digests](experiment_manifest.json)
- [Representative success trace](representative_success_trace.json) (`multi_agent_qwen3_8b`, anonymized)
- [Representative failure trace](representative_failure_trace.json) (`multi_agent_qwen3_8b`, anonymized)
