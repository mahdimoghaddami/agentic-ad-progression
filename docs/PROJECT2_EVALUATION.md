# Project 2 evaluation protocol

The system predicts a participant's **next recorded Alzheimer's diagnosis** (`CN`, `MCI`, or `AD`) strictly from earlier clinical and neuroimaging evidence (`clinical`, `smri` including 14 FreeSurfer subcortical volumes, `dti`, and `fc`) without any human-in-the-loop review flags or synthetic evaluation fixtures.

```mermaid
flowchart TD
    sources[Clinical, DTI, structural MRI + subcortical, functional connectivity] --> batch[Order by participant and availability day]
    batch --> diagnosis{Diagnosis arrives?}
    diagnosis -->|Yes| score[Score earlier forecasts in SQLite log]
    diagnosis -->|No| history[Reveal batch and audit evidence]
    score --> history
    history --> briefs[Deterministic tools & training-split CN norms compute briefs]
    score --> reflection[Outcome reflection updates patient-local memory]
    reflection --> panel
    briefs --> panel[Specialists assess, run checks, and exchange peer messages]
    panel --> lead[Lead agent runs bounded tool planning & synthesizes evidence]
    lead --> predict[Lead directly predicts CN / MCI / AD + class probabilities]
    predict --> log[Append forecast, reports, and tool outputs to hash-chained SQLite]
    log -. on the next diagnosis .-> score
```

## Install and run

Use Python 3.13 with training, imaging, and PyTorch CUDA dependencies on an RTX 4070 Ti (12 GB VRAM).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[train,imaging]"
uv pip install --python .\.venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu124
ollama pull qwen3:8b
ollama pull gemma3:12b
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### Parallel Ollama setup

```powershell
$env:OLLAMA_HOST = '127.0.0.1:11436'
$env:OLLAMA_NUM_PARALLEL = '2'
$env:OLLAMA_MAX_LOADED_MODELS = '1'
$env:OLLAMA_FLASH_ATTENTION = '1'
$env:OLLAMA_KV_CACHE_TYPE = 'q8_0'
$env:OLLAMA_NO_CLOUD = '1'
ollama serve
```

### End-to-end reproduction commands

```powershell
# 1. Regenerate sMRI events including freesurfer_subcortical_14.csv
.\.venv\Scripts\python.exe -m agentic_ad.imaging smri --root data/sMRI_features --out data/processed/smri_events.jsonl

# 2. Build 278-subject ADNI cohort, select 10-subject stratified subset, and train Temporal Transformer baselines
.\.venv\Scripts\python.exe scripts/run_project2_transformer.py --data data --out runs/project2_transformer

# 3. Quick 1-subject Ollama smoke check (qwen3:8b)
.\.venv\Scripts\python.exe scripts/run_project2_agents.py --baseline-run runs/project2_transformer --out runs/project2_agents_real --base-url http://127.0.0.1:11436 --smoke

# 4. Run main multi-agent system + 3 ablations across the 10 stratified real ADNI test subjects
.\.venv\Scripts\python.exe scripts/run_project2_agents.py --baseline-run runs/project2_transformer --out runs/project2_agents_real --base-url http://127.0.0.1:11436 --variant multi_agent_qwen3_8b --workers 2
.\.venv\Scripts\python.exe scripts/run_project2_agents.py --baseline-run runs/project2_transformer --out runs/project2_agents_real --base-url http://127.0.0.1:11436 --variant single_agent_qwen3_8b --workers 2
.\.venv\Scripts\python.exe scripts/run_project2_agents.py --baseline-run runs/project2_transformer --out runs/project2_agents_real --base-url http://127.0.0.1:11436 --variant clinical_only_qwen3_8b --workers 2
.\.venv\Scripts\python.exe scripts/run_project2_agents.py --baseline-run runs/project2_transformer --out runs/project2_agents_real --base-url http://127.0.0.1:11436 --variant multi_agent_gemma3_12b --workers 1

# 5. Export anonymized metrics and representative traces (verified 0 ADNI PTIDs)
.\.venv\Scripts\python.exe scripts/export_project2_evidence.py --baseline runs/project2_transformer --agents runs/project2_agents_real --out evaluation/project2
```

## Cohort, baseline, and agent evaluation protocol

- **Cohort & causality:** Intersect 9 allowlisted ADNI clinical tables with `dti_all_events.jsonl`, `fc_schaefer_events.jsonl`, and `smri_events.jsonl` (with `freesurfer_subcortical_14.csv`). Exclude participants with unconfirmed-AD dementia or duplicate same-day diagnoses. Require a prior diagnosis and at least one earlier observation from all four modalities before an episode's target day (`278` participants, `1,243` eligible episodes). Split participants 60/20/20 (`seed=77`: `167` train / `56` validation / `55` test). Build CN reference norms strictly from training participants (`167` subjects).
- **Temporal Transformer baseline (`LongitudinalTransformer`):** Processes strictly past-only chronological visit sequences (`build_episode_sequences`, emitting sequence steps only on dates with a diagnosis or active-modality event) with `GroupedBranch` features, per-modality presence flags, continuous time-gap MLP encodings, causal attention masking, early stopping on validation log loss, and validation temperature scaling. Evaluated on both the full 55-subject test split (`258` episodes) and the stratified 10-subject subset (`33` episodes).
- **Stratified 10-subject multi-date agent benchmark:** `select_agent_subset` deterministically picks 5 progressor and 5 non-progressor multi-visit held-out test subjects (`>=2` eligible episodes each, preferring shortest eligible timelines by date-batch count to bound GPU replay time; `33` repeated episodes, `6` progressions, `99` date batches). `forecast_days` invokes the full panel at each subject's latest eligible pre-outcome cutoff (note that disabling imaging branches in `clinical_only_qwen3_8b` moves `issued_at` 1–25 days earlier on 6/33 episodes where imaging-only dates intervened). All intermediate events are still revealed chronologically and post-diagnosis reflection runs on every resolved episode.
- **Main system & three ablations (`temperature=0`, `seed=77`):**
  1. **Main (`multi_agent_qwen3_8b`):** `qwen3:8b` (`think=false`), 4 modalities, 4 specialists (`neurologist`, `neuropsychologist`, `radiologist`, `imaging_technologist`), `peer_rounds=1`, `expert_checks=1`, `planning.max_steps=2`, `memory=true`, `reflection=true`.
  2. **Ablation 1 (`single_agent_qwen3_8b`):** Lead-only (`experts={}`, `peer_rounds=0`) with `lead_all_tools=true` providing identical deterministic tool briefs and planning tools across all 4 modalities.
  3. **Ablation 2 (`clinical_only_qwen3_8b`):** Multi-agent workflow restricted to `clinical` modality (`neurologist` + `neuropsychologist`).
  4. **Ablation 3 (`multi_agent_gemma3_12b`):** Identical 4-modality multi-agent workflow using `gemma3:12b` (`think` omitted).

See [evaluation/project2/README.md](../../evaluation/project2/README.md) for the complete results tables.
