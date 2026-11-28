# Agentic AD Progression

**Authors:** Mahdi Moghaddami and Brett Piggott

A longitudinal research workflow for processing clinical and medical-imaging evidence as it becomes available. A lead agent coordinates specialist reports, bounded peer discussion, patient-local memory, and tool checks. Forecasts are saved before later diagnoses are revealed.

## Repository structure

```text
agentic-ad-progression/
├── src/
│   ├── agentic_ad/                 # Event engine, agents, tools and data adapters
│   └── agentic_ad_progression/     # Repository-named command entry point
├── configs/                       # Mock, Ollama and optional cloud configurations
├── examples/                      # Synthetic examples only
├── scripts/run_workflow_checks.py # Offline scenario checks
├── tests/                         # Automated workflow tests
├── docs/                          # Architecture, replanning and input guidance
├── data/                          # Local only; excluded from Git
│   └── fc_matrices/                # .npz functional connectivity matrices for different atlases
│       ├── schaefer200_subcort14/   # 214×214 (Schaefer 200 + Harvard-Oxford Subcortical 14)
│       └── destrieux148_subcort14/  # 162×162 (Destrieux 148 + Harvard-Oxford Subcortical 14)
├── runs/                          # Generated logs and outputs; excluded from Git
├── pyproject.toml
└── .python-version
```

The implementation package retains the name `agentic_ad`. The command `agentic-ad-progression` and module `agentic_ad_progression` launch the same workflow. Keeping both entry points preserves existing scripts and imports.

## Setup

Python 3.10 or newer is required. `.python-version` selects Python 3.13 for local development. The core workflow has no third-party Python dependencies; training dependencies are optional.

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

Place the extracted folder at **`data/fc_matrices/`**, using an underscore. Both Google Drive ZIP parts contribute files to this same directory; they should not become separate datasets or an extra nested `fc_matrices/fc_matrices` folder.

The supplied local collection contains 3,215 `.npz` files per atlas:

- `schaefer200_subcort14`: 214 regions.
- `destrieux148_subcort14`: 162 regions.

Inspected files contain Pearson and partial-correlation matrices, regional time series, ALFF/fALFF, ROI coverage and validity information, and motion-related metadata. Collection manifests and atlas-label files accompany the matrices.

**Integration status:** these FC matrices are available as local input files, but an FC-to-event adapter and predictive FC branch are not implemented yet. `agentic_ad/dti.py` reads DTI-derived ROI/tract files; it does not read these functional-connectivity archives. Running a demo does not load the FC dataset.

Patient data, local manifests, models, and run outputs are excluded from Git. Only synthetic examples belong in `examples/`. Existing DTI and clinical source data can remain at their original locations and be selected with CLI paths. Local machine-specific reference paths may be stored in the ignored `configs/local_paths.json`.

## Implementation guide

- `cli.py`: commands and default configurations.
- `engine.py`: chronological replay, specialist updates, peer rounds, reflection and release.
- `providers.py`: reporting prompts, role instructions and model-provider interfaces.
- `planning.py`: planning prompt, evidence audit, change calculations and specialist re-checks.
- `contracts.py`: event and report formats, validation and plugin loading.
- `adni.py` / `dti.py`: clinical-table and derived-DTI adapters.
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
