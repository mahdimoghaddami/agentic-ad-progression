# Project 2 evaluation results

See the [evaluation protocol](../../docs/PROJECT2_EVALUATION.md) for inputs, cohort rules, exact commands, and provider settings. All metrics below come strictly from real ADNI participants and real `DXSUM` diagnoses (`CN`, `MCI`, `AD`), with zero synthetic data and zero human-in-the-loop review flags.

## 1. Full held-out ADNI test split (55 participants, 258 episodes, 17 progressions)

The matched four-modality ADNI cohort contains 278 participants (1,243 eligible episodes), split 60/20/20 by participant (`seed=77`: 167 train, 56 validation, 55 test). Both Temporal Transformers were trained on GPU (`LongitudinalTransformer`, `seed=77`) using strictly past-only chronological visit sequences and validation temperature scaling.

| Baseline | Accuracy | Balanced Acc | Macro F1 | Log Loss | Brier | Prog. Recall | Prog. ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Last recorded diagnosis | .899 | .872 | .887 | — | — | 0/17 (.000) | — |
| Temporal Transformer (Clinical only) | .845 | .793 | .821 | .390 | .228 | 5/17 (.294) | .816 |
| Temporal Transformer (4-Modality) | .771 | .762 | .755 | .518 | .319 | 6/17 (.353) | .748 |

## 2. Matched 10-subject stratified test subset (33 episodes, 6 progressions)

Ten multi-visit held-out test participants (5 progressors, 5 non-progressors; 33 episodes: 7 `CN`, 17 `MCI`, 9 `AD`, 6 worsening transitions) were replayed chronologically with post-diagnosis reflection across visits (`forecast_days` scheduling at exact pre-outcome episode cutoffs). All agentic variants run under Option A (the Lead Agent directly outputs `predicted_diagnosis` and normalized class probabilities).

| System / Variant | Accuracy | Balanced Acc | Macro F1 | Log Loss | Brier | Prog. Recall | Prog. ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Last recorded diagnosis | .758 | .752 | .755 | — | — | 0/6 (.000) | — |
| Temporal Transformer (4-Modality) | .636 | .639 | .639 | .947 | .562 | 1/6 (.167) | .858 |
| Temporal Transformer (Clinical only) | .758 | .717 | .739 | .808 | .415 | 2/6 (.333) | .825 |
| **Multi-Agent 4-Modality (`qwen3:8b`) [Main]** | **.788** | **.772** | .775 | .762 | .403 | 1/6 (.167) | .554 |
| Single-Agent Lead-Only (`qwen3:8b`) [Ablation 1] | .697 | .640 | .659 | .917 | .475 | 2/6 (.333) | .513 |
| Multi-Agent Clinical-Only (`qwen3:8b`) [Ablation 2] | **.788** | **.772** | **.781** | **.588** | **.324** | 1/6 (.167) | .717 |
| Multi-Agent 4-Modality (`gemma3:12b`) [Ablation 3] | .667 | .578 | .591 | .874 | .500 | **3/6 (.500)** | .692 |

## 3. Workflow efficiency and reliability (10-subject replay)

| Variant | Model Requests | Input Tokens | Output Tokens | Elapsed (s) | Peer Messages | Expert Checks | Errors (Prov / Plan / Tool) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Multi-Agent 4-Modality (`qwen3:8b`) | 637 | 2,380,340 | 197,659 | 3,942.5 | 374 | 82 | 5 / 1 / 0 |
| Single-Agent Lead-Only (`qwen3:8b`) | 135 | 630,700 | 24,015 | 615.0 | 0 | 0 | 1 / 0 / 0 |
| Multi-Agent Clinical-Only (`qwen3:8b`) | 404 | 1,320,413 | 95,876 | 1,986.4 | 122 | 48 | 6 / 0 / 0 |
| Multi-Agent 4-Modality (`gemma3:12b`) | 635 | 2,596,977 | 198,641 | 4,597.9 | 267 | 72 | 1 / 0 / 0 |

### Key findings

- **Multi-agent vs. Temporal Transformer baseline:** On the identical 10-subject, 33-episode test set, `multi_agent_qwen3_8b` outperformed both supervised `LongitudinalTransformer` baselines on accuracy (**.788** vs. .636 multimodal / .758 clinical), balanced accuracy (**.772** vs. .639 / .717), macro F1 (.775 vs. .639 / .739), and log loss (.762 vs. .947 / .808), while requiring zero task-specific gradient training on the target split.
- **Ablation 1 (Multi-agent vs. single-agent):** Giving a single Lead agent (`single_agent_qwen3_8b`) the exact same deterministic tools (`lead_all_tools=True`) cut requests by ~79% (135 vs. 637) and runtime by ~84% (615s vs. 3,942s), but dropped accuracy from .788 to .697 (−9.1 pp) and balanced accuracy from .772 to .640 (−13.2 pp).
- **Ablation 2 (4-modality vs. clinical-only):** `clinical_only_qwen3_8b` matched 4-modality accuracy (.788) and balanced accuracy (.772) while improving probability calibration (log loss **.588** vs. .762, Brier **.324** vs. .403) with 37% fewer requests (404 vs. 637). This mirrors the Transformer baseline, where clinical-only outperformed 4-modality on overall calibration on this cohort size.
- **Ablation 3 (LLM backbone — `qwen3:8b` vs. `gemma3:12b`):** `gemma3:12b` achieved near-perfect schema adherence (1 provider error / 635 calls) and the highest progression recall (**3/6 = .500**), but over-predicted `MCI` (0.941 MCI recall vs. 0.222 AD recall), lowering overall balanced accuracy (.578 vs. .772).

## Shareable anonymized artifacts

- [Numerical baseline metrics and cohort audit](baseline_metrics.json)
- [Real-ADNI 10-subject agentic benchmark metrics](agent_metrics.json)
- [Experiment settings, Ollama version, and model digests](experiment_manifest.json)
- [Representative success trace](representative_success_trace.json) (`multi_agent_qwen3_8b`, anonymized)
- [Representative failure trace](representative_failure_trace.json) (`multi_agent_qwen3_8b`, anonymized)
