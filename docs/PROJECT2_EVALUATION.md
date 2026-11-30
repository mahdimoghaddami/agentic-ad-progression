# Project 2 evaluation protocol

The intended users are researchers studying how a participant's evolving clinical and imaging evidence affects a next-diagnosis forecast. The system's contribution is an auditable separation between an earlier-day forecast and the specialist panel that interprets the evidence and recommends release or review. The evaluation measures both the predictive value of imaging and the quality and cost of adding the panel.

```mermaid
flowchart TD
    sources[Clinical, DTI, structural MRI, functional connectivity] --> batch[Order by participant and availability day]
    batch --> diagnosis{Diagnosis arrives?}
    diagnosis -->|Yes| score[Score earlier forecasts from the SQLite log]
    diagnosis -->|No| history[Reveal the batch and audit the evidence]
    score --> history
    history --> predict[Frozen predictor calculates probabilities]
    history --> briefs[Deterministic tools prepare evidence briefs]
    score --> reflection[Outcome reflection updates patient memory]
    reflection --> panel
    briefs --> panel[Specialists assess, request checks, and exchange reports]
    predict --> lead[Lead synthesizes findings and recommends review]
    panel --> lead
    lead --> release[Release or abstain under the review policy]
    release --> log[Append forecast, reports, and tool results to SQLite]
    log -. on the next diagnosis .-> score
```

## Install and run

Use Python 3.13 with the project's training and imaging extras. Run the commands below from the repository root. Every numerical run needs a fresh output directory. The agent runner resumes completed cases when the source files, config, model digest, and cases match its manifest.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[train,imaging]"
ollama pull qwen3:4b
ollama list
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

```powershell
# Quick local Ollama check using one synthetic timeline
.\.venv\Scripts\python.exe scripts/run_project2_agents.py --smoke --out runs/project2_agent_smoke

# Matched forecasting study with local ADNI data
.\.venv\Scripts\python.exe scripts/run_project2_predictors.py --data data --out runs/project2_predictors

# Real-model comparison on 16 shareable synthetic timelines
.\.venv\Scripts\python.exe scripts/run_project2_agents.py --out runs/project2_agents

# Descriptive comparison on four held-out timelines
.\.venv\Scripts\python.exe scripts/run_project2_agents.py --numerical-run runs/project2_predictors --out runs/project2_held_out

# Export aggregate metrics and shareable synthetic evidence
.\.venv\Scripts\python.exe scripts/export_project2_evidence.py --predictors runs/project2_predictors --synthetic runs/project2_agents --held-out runs/project2_held_out --out runs/project2_shareable
```

`--provider mock` can exercise the runner and audit path before an Ollama model is available. The mock output measures wiring only. Each completed case writes a result and can be reused after interruption. An interrupted case starts a fresh SQLite log on retry.

### Parallel Ollama setup used for the benchmark

The benchmark used a separate loopback listener on an RTX 4070 Ti (12 GB VRAM). Start it in its own PowerShell window, then add `--base-url http://127.0.0.1:11436 --workers 4` to the two agent-study commands. The default invocation also supports the regular Ollama app on port 11434 with one worker.

```powershell
$env:OLLAMA_HOST = '127.0.0.1:11436'
$env:OLLAMA_NUM_PARALLEL = '4'
$env:OLLAMA_MAX_LOADED_MODELS = '1'
$env:OLLAMA_FLASH_ATTENTION = '1'
$env:OLLAMA_KV_CACHE_TYPE = 'q8_0'
$env:OLLAMA_NO_CLOUD = '1'
ollama serve
```

Independent cases can share a batch on the GPU. Each case runs its own timeline in order and writes a separate SQLite log. Timing sums reflect observed per-case and provider time under the shared GPU load. They are useful alongside call counts and token usage. [Ollama parallelism and memory options](https://docs.ollama.com/faq#how-does-ollama-handle-concurrent-requests)

## Matched forecasting protocol

Use the nine allowlisted ADNI tables, primary DTI events, Schaefer functional-connectivity events, and FreeSurfer structural MRI events. See [the ADNI access guide](ADNI_DOWNLOADS.md) and [processed data layout](DATA_LAYOUT.md). The input files are `data/processed/dti_all_events.jsonl`, `fc_schaefer_events.jsonl`, and `smri_events.jsonl`, without a case-only subject filter. Access to the corresponding derived imaging source collections is needed to regenerate them.

Intersect participant IDs across imaging and clinical assessments. Exclude a participant if the clinical release has a diagnosis of dementia with unconfirmed AD etiology or more than one usable diagnosis record on a date. An eligible episode has a prior recorded diagnosis and a clinical assessment and all three imaging modalities revealed before the outcome date. There is no maximum lookback interval. Assessment and acquisition dates are availability proxies. At the primary cutoff, both models use history through the *same last earlier day*, even when that day's update is imaging-only. The diagnosis and every other record on its day are withheld.

Split participants 60/20/20 using seed 77, stratified by whether any eligible episode progresses. Confirm all three target classes are present in each split. Use the same episodes for the clinical and multimodal grouped-feature logistic regressions. The prior diagnosis is available to both models. Fit on training participants with `C=1`, then freeze temperature scaling using validation log loss. Build CN reference norms from training participants for the held-out agent runs. The anatomical DTI mapping stays unverified, so grouped prediction uses index-independent DTI values. Saved cohort events, splits, norms, and weights remain local.

Report log loss as the primary score for probabilities. Also report balanced accuracy, macro F1, per-class recall, Brier score, and progression metrics with their denominators. The last-diagnosis comparison supplies a hard label. Compare clinical and multimodal log loss with 2,000 paired participant bootstrap draws that preserve repeated episodes within each participant. The split, cohort counts, and artifact hashes are recorded in the run.

## Agent evaluation protocol

Qwen3 4B runs locally with thinking off, temperature zero, and seed 77. The model digest and Ollama version are recorded in `experiment.json`. The full panel enables one peer round and up to one specialist-requested check per update. The independent assessment invites a cross-check when a specialist sees material evidence another active role can verify. With peer rounds disabled, direct messages to the lead remain available. The lead can perform two additional actions after the common mandatory audit. The five configurations share the same numerical predictor, lead tools, lead action budget, and cases.

| Run | Change from the full panel |
| --- | --- |
| Full panel | Lead, four specialists, peer discussion, saved report memory, and requested checks |
| Lead only | Remove the panel and its discussion |
| No peer discussion | Set peer rounds to zero |
| No report memory | Remove earlier reports, stance history, and the previous plan from context. Keep revealed evidence and same-update history available. |
| No specialist checks | Set requested specialist checks to zero. Retain automatic briefs. |

The 16 synthetic trajectories include four each with stable measurements, decline, poor-quality or missing evidence, and discordant findings. The fixtures have all 116 DTI regions and the FC quality fields expected by the tools. A fixture test confirms that only the intended poor-quality cases trigger imaging QC. The numeric forecast uses the same preset predictor across synthetic variants. For each case, evaluate the middle day's lead response. A claim is correct only when its value and complete evidence IDs match the frozen reference. Report micro-averaged precision and recall for latest MMSE, latest-minus-previous MMSE, and latest FAQ. An absent measurement change is scored as unknown. The reference asks for review when the scan has missing tract support or when the planted clinical and imaging findings disagree. Compare the actual release flag with that reference. These labels are specific to the synthetic test. Report calls, tokens, elapsed and provider time, retries, errors, and peer messages. The numeric claims and review labels use deterministic scoring against the predefined reference.

For the descriptive transfer check, take the first eligible episode per held-out participant. In each progression stratum, pick the two shortest complete participant histories using a deterministic hashed-ID tie-break. Limit each replay to the outcome day and retain the complete earlier event history. Compare the full panel and lead only with the frozen four-modality predictor and training norms. Verify identical issued probabilities, then inspect the review behavior and call costs. This intentionally selected four-case set supports examples and a runtime check.

## Evidence to include in the submission

The export contains aggregate numerical and agent results, the complete synthetic benchmark inputs and answer key, and representative synthetic SQLite logs exported as JSON. Patient-level forecasts, raw data, local replay databases, environment caches, and model weights stay out of the submission. The class report and slides can refer to the aggregate files and synthetic examples.
