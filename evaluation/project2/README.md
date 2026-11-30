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

The benchmark covers 10 held-out participants with at least two eligible visits each, including five with worsening transitions and five without. The 33 target diagnoses comprise 7 CN, 17 MCI, and 9 AD episodes, including six worsening transitions and two reversions. All configurations forecast the same target visits at the same pre-outcome cutoffs. The clinical-only panel uses the clinical history through the cutoff, including at scheduled cutoffs with no new clinical observation. The clinical Transformer builds steps from clinical and diagnosis dates. The lead directly predicts a diagnosis and class probabilities, and outcome reflection follows scoring.

| System / Variant | Accuracy | Balanced Acc | Macro F1 | Log Loss | mAUC | Prog. Recall | Prog. ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Last recorded diagnosis | .758 | .752 | .755 | — | — | 0/6 (.000) | — |
| Temporal Transformer (4-Modality) | .636 | .639 | .639 | .947 | .832 | 1/6 (.167) | **.858** |
| Temporal Transformer (Clinical only) | .758 | .717 | .739 | .756 | **.901** | 2/6 (.333) | .842 |
| **Multi-Agent 4-Modality (`qwen3:8b`) [Main]** | **.788** | **.772** | **.775** | .762 | .834 | 1/6 (.167) | .554 |
| Single-Agent Lead-Only (`qwen3:8b`) [Ablation 1] | .697 | .640 | .659 | .917 | .776 | 2/6 (.333) | .513 |
| Multi-Agent Clinical-Only (`qwen3:8b`) [Ablation 2] | .758 | .752 | .755 | **.650** | .843 | 0/6 (.000) | .721 |
| Multi-Agent 4-Modality (`gemma3:12b`) [Ablation 3] | .667 | .578 | .591 | .874 | .832 | **3/6 (.500)** | .688 |

## 3. Workflow efficiency and reliability (10-subject replay)

| Variant | Model Requests | Input Tokens | Output Tokens | Summed Replay Time (s) | Peer Messages | Expert Checks | Errors (Prov / Plan / Tool) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Multi-Agent 4-Modality (`qwen3:8b`) | 637 | 2,380,340 | 197,659 | 3,942.5 | 374 | 82 | 5 / 1 / 0 |
| Single-Agent Lead-Only (`qwen3:8b`) | 135 | 630,700 | 24,015 | 615.0 | 0 | 0 | 1 / 0 / 0 |
| Multi-Agent Clinical-Only (`qwen3:8b`) | 397 | 1,285,779 | 89,434 | 2,105.5 | 119 | 44 | 4 / 0 / 0 |
| Multi-Agent 4-Modality (`gemma3:12b`) | 635 | 2,596,977 | 198,641 | 4,597.9 | 267 | 72 | 1 / 0 / 0 |

### Key findings

- The four-modality Qwen3-8B panel correctly forecasts 26/33 episodes, compared with 21/33 for the four-modality Transformer and 25/33 for carry-forward. It correctly forecasts all 25 stable episodes and detects one of six worsening transitions. Counting its successful fallback as a miss yields 25/33.
- The single lead correctly forecasts 23/33 episodes and detects two of six worsening transitions. It uses 135 model requests compared with 637 for the four-modality Qwen3-8B panel. Counting its successful fallback as a miss yields 22/33.
- The clinical-only Qwen3-8B panel correctly forecasts 25/33 diagnoses and detects none of the six worsening transitions. It achieves the lowest log loss on the matched subset (.650) and uses 397 requests.
- The Gemma3-12B panel detects three of six worsening transitions and correctly forecasts 22/33 diagnoses. It labels seven of nine AD episodes as MCI.
- Across 1,804 model requests, the logs record eight report citation rejections, three JSON parse failures, one planner citation rejection, and zero tool execution errors. The two final-report failures use carry-forward and correctly forecast stable AD.

## Shareable anonymized artifacts

- [Numerical baseline metrics and cohort audit](baseline_metrics.json)
- [Real-ADNI 10-subject agentic benchmark metrics](agent_metrics.json)
- [Experiment settings, Ollama version, and model digests](experiment_manifest.json)
- [Representative success trace](representative_success_trace.json) (`multi_agent_qwen3_8b`, anonymized)
- [Representative failure trace](representative_failure_trace.json) (`multi_agent_qwen3_8b`, anonymized)
