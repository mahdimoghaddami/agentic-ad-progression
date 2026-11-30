# Agentic AD Progression

**Authors:** Mahdi Moghaddami and Brett Piggott

A longitudinal research workflow for processing clinical and medical-imaging evidence as it becomes available. A lead agent coordinates specialist reports, bounded peer discussion, patient-local memory, and tool checks. Forecasts are saved before later diagnoses are revealed.

## Repository structure

```text
agentic-ad-progression/
|-- src/agentic_ad/                # Engine, agents, tools and data adapters
|-- src/agentic_ad_progression/    # Command entry point
|-- configs/                      # Workflow configurations
|-- examples/                     # Synthetic examples only
|-- scripts/                      # Workflow checks and case preparation
|-- tests/
|-- docs/
|-- data/                         # Local only; excluded from Git
|   |-- fc_matrices/              # .npz functional connectivity matrices for different atlases
|   |   |-- schaefer200_subcort14/ # 214*214 (Schaefer 200 + Harvard-Oxford Subcortical 14)
|   |   `-- destrieux148_subcort14/ # 162*162 (Destrieux 148 + Harvard-Oxford Subcortical 14)
|   |-- sMRI_features/            # FreeSurfer global and cortical measurements
|   |-- clinical/                 # Complete local clinical CSV release
|   |-- dti/                      # Derived diffusion MRI features and supporting files
|   |   |-- roi/                  # Primary cohort scalar ROI files
|   |   |-- tract/                # Primary cohort tract-count matrices
|   |   |-- additional_collections/ # Other available atlas/cohort feature collections
|   |   `-- atlas_labels/         # Atlas region lookup files
|   |-- processed/                # Generated JSONL event files
|   |-- cohorts/                  # Participant selection files
|   |-- provenance/               # Copy checksums and import audit records
|   `-- case_replay/              # Converter events and provenance
|-- runs/                         # Local outputs; excluded from Git
|-- pyproject.toml
`-- .python-version
```

The implementation package retains the name `agentic_ad`. The command `agentic-ad-progression` and module `agentic_ad_progression` launch the same workflow. Keeping both entry points preserves existing scripts and imports.

## Setup

Python 3.10 or newer is required. `.python-version` selects Python 3.13 for local development. The core workflow has no third-party Python dependencies; training dependencies are optional.

For the course experiments, see the [Project 2 evaluation protocol](docs/PROJECT2_EVALUATION.md) for the cohort audit, matched predictor baselines, three agent ablations, and evidence export commands.

From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m agentic_ad_progression --help
```

For the tabular predictor training path:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[train]"
```

Linux/WSL can use the equivalent `.venv/bin/python` commands. The package uses a standard setuptools `src` layout and is also installable with uv. No dependency lock file is currently supplied.

## Run a workflow check

Use a fresh output filename for each run. Saved runs are not overwritten.

```powershell
.\.venv\Scripts\python.exe -m agentic_ad_progression demo --provider mock --scenario changing --out runs\demo.sqlite
.\.venv\Scripts\python.exe -m agentic_ad_progression status --run runs\demo.sqlite
.\.venv\Scripts\python.exe -m agentic_ad_progression trace --run runs\demo.sqlite --out runs\demo_trace
```

For local language-model execution, start Ollama and install `qwen3:4b`:

```powershell
ollama pull qwen3:4b
.\.venv\Scripts\python.exe -m agentic_ad_progression demo --provider ollama --scenario changing --out runs\ollama_demo.sqlite
```

The Ollama demo defaults to Qwen3 4B, explicit thinking disabled, and a maximum of four optional tool actions per update. `--model`, `--max-steps`, `--no-planning`, and `--planner rules` support controlled workflow comparisons. The original `python -m agentic_ad` interface remains available after installation.

Demo scenarios are synthetic. Their numerical probabilities are preset placeholders, not trained clinical predictions. Real-data replay requires explicit event inputs and a configuration; the default `configs/ollama.json` expects a separately trained predictor artifact.

## Functional-connectivity data

Place the extracted folder at **`data/fc_matrices/`**. 

The local collection contains 3,215 `.npz` files per atlas:

- `schaefer200_subcort14`: 214 regions.
- `destrieux148_subcort14`: 162 regions.

Files contain Pearson and partial-correlation matrices, regional time series, ALFF/fALFF, ROI coverage and validity information, and motion-related metadata. Collection manifests and atlas-label files accompany the matrices.

## Multimodal data integration

`agentic_ad.imaging` imports derived FC and structural-MRI measurements as dated events. It does not process raw images. FC and sMRI are separate optional numeric branches; no trained multimodal imaging model is bundled.

- **FC:** choose one atlas. Pearson/partial-correlation summaries, per-region mean absolute connectivity, ALFF/fALFF, coverage and motion fields are imported. Invalid regions are excluded. Full matrices and time series remain in the NPZ source files; the current numeric branch does not consume every matrix edge.
- **sMRI:** global FreeSurfer measurements and the 200-region cortical measurements are imported. `Diagnosis`, demographic and visit-label columns are excluded from imaging evidence. The event date is `T1_Study_Date`, which may differ from the associated fMRI session date.
- **Clinical:** all CSVs from the local November 2026 release are copied intact, including cognition, diagnoses, demographics, medications, genetics, labs and study administration tables. Data dictionaries retain their source download folders under `clinical/dictionaries/`. The current importer reads nine explicitly allowlisted tables; the other tables are available for future adapters, not silently used as model inputs.
- **DTI:** `dti/roi/` and `dti/tract/` contain the full available primary collections, across participants and visits. `dti/additional_collections/` preserves other available ROI atlases and tract-feature collections under their original collection names. Feature CSV/TSV, NumPy arrays, JSON metadata and supporting text are retained; image volumes, transforms, tractograms and image previews are excluded. Diagnosis-bearing metadata is retained for provenance but is not consumed by the imaging importer. Additional collections may overlap and must not be concatenated without checking participant/visit/atlas identity.

Source data are organized by modality. Generated JSONL events live in `data/processed/`, cohort filters in `data/cohorts/`, and audit/copy manifests in `data/provenance/`. Original sources are preserved. `data/provenance/source_copy_manifest.json` records source locations and SHA-256 hashes. `data/case_replay/events.jsonl` preserves the earlier demonstration under its display alias. Newly imported events use canonical ADNI PTIDs, so do not merge that aliased file directly with PTID-based imaging events.

Install the optional imaging dependency, then import either atlas and the structural measurements:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[imaging]"
.\.venv\Scripts\python.exe -m agentic_ad.imaging fc --root data/fc_matrices/schaefer200_subcort14 --out data/processed/fc_schaefer_events.jsonl
.\.venv\Scripts\python.exe -m agentic_ad.imaging smri --root data/sMRI_features --out data/processed/smri_events.jsonl
```

Add `--subjects data/cohorts/case_subjects.txt` to restrict either importer to the selected case. The second FC atlas can be imported separately with `--root data/fc_matrices/destrieux148_subcort14` and a different output name. Use fresh output names; existing event files are not overwritten. Import audit files record event and participant counts.

To regenerate clinical and DTI events from repository-local copies:

```powershell
.\.venv\Scripts\python.exe -m agentic_ad import-clinical --clinical-root data/clinical --subjects data/cohorts/case_subjects.txt --availability assessment --out data/processed/clinical_case_events.jsonl
.\.venv\Scripts\python.exe -m agentic_ad export-existing-dti --roi-root data/dti/roi --tract-root data/dti/tract --subjects data/cohorts/case_subjects.txt --out data/processed/dti_case_events.jsonl
```

Merge compatible PTID-based event files with `python -m agentic_ad merge <input1.jsonl> <input2.jsonl> ... --out data/processed/combined_events.jsonl`. The importer preserves acquisition/assessment dates as availability proxies; actual processing or clinical release times are not established. Modalities are not automatically matched by calendar year or assigned diagnoses from imaging tables. Missing modalities are allowed; coverage must be checked before interpreting a combined cohort.

`configs/multimodal_workflow.json` enables clinical, DTI, FC and sMRI with a mock reporting provider and **preset, untrained probabilities**, for offline workflow checks:

```powershell
.\.venv\Scripts\python.exe -m agentic_ad replay --events data/processed/combined_events.jsonl --config configs/multimodal_workflow.json --out runs/multimodal_check.sqlite
```

### Verified local case

The prepared case combines the original 19 clinical/DTI/diagnosis records with three FC and three sMRI records (25 total). Both FC atlas adapters were checked; the combined example uses Schaefer. The offline replay produced 10 forecasts, nine subsequently scored and one awaiting a later diagnosis, with zero provider or planning errors. These counts verify execution only: the mock configuration has no LLM calls or optional replanning, and its probabilities are placeholders.

To reproduce the combined input, first import subject-filtered Schaefer events with `--subjects data/cohorts/case_subjects.txt --out data/processed/fc_schaefer_case_events.jsonl`, then run:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_multimodal_case.py --out data/processed/combined_events.jsonl
```

This helper maps the existing case display alias to its source PTID using the local manifest and adds imaging observations only within the documented case period. It preserves the prior diagnosis context and original dates. Use fresh output names when rerunning. The local full imports contain 3,215 FC sessions and 3,215 sMRI sessions across 1,321 participants each; the prepared replay remains a one-participant example, while the source folders contain the broader available data. Remove `--subjects` to import the full available collection; this does not create a validated evaluation cohort.

Numeric branches receive the configured regional or grouped features. Specialists receive compact tool briefs, can request bounded follow-up checks, and exchange addressed peer messages; complete evidence and tool results remain in the log. The imaging role reviews supplied measurements and quality fields, not raw scans. To use Ollama, copy this configuration and change its provider to `agentic_ad.providers:OllamaProvider` with your local model options. Training and held-out evaluation are separate steps; successful replay is not evidence of predictive accuracy.

All patient data, generated events, local manifests, models and run outputs remain excluded from Git. Only synthetic examples belong in `examples/`.

## Implementation guide

- `cli.py`: commands and default configurations.
- `engine.py`: chronological replay, specialist updates, peer rounds, reflection and release.
- `providers.py`: reporting prompts, role instructions and model-provider interfaces.
- `planning.py`: planning prompt, evidence audit, change calculations and specialist re-checks.
- `contracts.py`: event and report formats, validation and plugin loading.
- `adni.py` / `dti.py` / `imaging.py`: clinical, derived-DTI, functional-connectivity and FreeSurfer adapters.
- `predictors.py`: numerical features, placeholder predictions and trainable tabular baseline.
- `store.py`: append-only SQLite execution log with integrity hashes.
- `evaluation.py` / `trace.py`: evaluation summaries and readable execution traces.
- `scenarios.py`: synthetic test cases.

Each patient has separate evidence history and per-role report memory. Recent reports are explicitly included in model requests; the model weights do not change. Full execution records persist in SQLite, but automatic resume of interrupted replay is not implemented.

See [Architecture](docs/ARCHITECTURE.md), [Replanning](docs/REPLANNING.md), and [ADNI input guidance](docs/ADNI_DOWNLOADS.md).

## Verification

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts\run_workflow_checks.py --out runs\offline_checks
```

The optional training test requires the `train` extra. Offline checks validate software behavior, not language-model reasoning quality or diagnostic accuracy. Generated claims still require verification against the underlying evidence.
### Local data coverage

The complete copy inventory is recorded in `data/provenance/full_feature_copy_manifest.json`, with original locations, destination paths and SHA-256 checksums. Earlier case-copy manifests are retained as historical provenance; their former generated-output paths may precede the folder reorganization. Files present on disk are not necessarily enabled model inputs. Do not train directly on metadata or merge overlapping feature collections without an explicit schema and participant split.

The source-copy verification covered **57349 files** (0.938 GB), in addition to the existing FC and sMRI data. See [Data layout](docs/DATA_LAYOUT.md) for collection boundaries and full-cohort import commands.


## Expert tools and evaluation (v0.3)

Specialists can request bounded data checks, revise their assessments, and exchange addressed messages. Thirteen specialist tools support clinical trajectories, imaging measurements, QC, temporal alignment and model explanations. Evaluation includes lead-time buckets, expert stance scorecards and separate automatic-brief/expert/lead tool counts. Numeric predictions still come from the configured predictor, not from an agent vote.

`configs/multimodal_workflow.json` is an offline mock workflow with preset probabilities. `configs/full_multimodal.json` is a template requiring separately trained predictor and norm artifacts. Atlas anatomy is unverified by default: named AAL interpretations are withheld, while global and numeric-index measurements remain available. Current sMRI exports lack hippocampal and amygdala volumes; tools explicitly report that missingness. Scanner metadata is added on sMRI re-import.

```powershell
python -m agentic_ad schema-check --clinical-root data/clinical
python -m agentic_ad replay --events data/processed/combined_events.jsonl --config configs/multimodal_workflow.json --out runs/v03_example.sqlite
python -m agentic_ad evaluate --run runs/v03_example.sqlite --out runs/v03_example.metrics.json
python -m agentic_ad trace --run runs/v03_example.sqlite --out runs/v03_example_trace
```

Use a fresh output name for each run. See [Tools and configuration](docs/TOOLS.md) and [Integration review](docs/V03_REVIEW.md) for changes, verified data schemas, local test scope and remaining limitations. Synthetic tests and a bounded local Qwen3 4B smoke test do not establish clinical accuracy. No trained norms or predictive model are supplied by this integration.
