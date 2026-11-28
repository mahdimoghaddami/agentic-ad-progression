# Local data layout

All paths below are relative to the repository root. `data/` is Git-ignored.
Source files were copied, not removed from their original drives. No image
volumes, registration transforms, tractograms or image previews were copied.

- `data/clinical/`: 25 intact clinical CSV tables from the November 2026 release.
- `data/clinical/dictionaries/`: nine source data dictionaries, preserving download folder names.
- `data/dti/roi/`: scalar ROI measurements and supporting metadata from the primary AAL collection.
- `data/dti/tract/`: primary tract-count matrices, NumPy features and supporting text.
- `data/dti/additional_collections/`: other available DTI feature collections, each named after its source directory.
- `data/dti/atlas_labels/`: available atlas lookup text/XML files; atlas image volumes are excluded.
- `data/fc_matrices/`: original functional-connectivity NPZ files for both atlases.
- `data/sMRI_features/`: original FreeSurfer structural measurement tables.
- `data/processed/`: generated event JSONL files. Existing files are examples/import products, not an automatically combined cohort.
- `data/cohorts/`: explicit participant filters.
- `data/case_replay/`: the original selected converter example.
- `data/provenance/`: import audits and verified source-copy manifests.

The model does not automatically consume every stored file. The clinical adapter
currently imports nine allowlisted tables. The existing DTI adapter expects AAL
116-region measurements. Additional atlases and other clinical tables need
reviewed adapters before use. Metadata may contain diagnoses or selection flags;
these are not imaging input features. Collections can overlap and must not be
concatenated as independent participants. Training requires explicit participant
splits and a reviewed feature/time-availability policy.

## Full available primary collections

Run from the repository root after installation. Omit `--subjects` to import all
available participants. Use fresh output filenames on subsequent runs.

```powershell
python -m agentic_ad import-clinical --clinical-root data/clinical --availability assessment --out data/processed/clinical_all_events.jsonl
python -m agentic_ad export-existing-dti --roi-root data/dti/roi --tract-root data/dti/tract --out data/processed/dti_all_events.jsonl
```

Availability dates are proxies, and missing or invalid observations may be
skipped according to the adapter. Inspect each generated audit. Clinical tables
can contain more participants than imaging collections; copying all sources
does not establish a fully matched multimodal cohort.

## Verified source collections

- `data\dti\roi`: 6,034 files.
- `data\dti\tract`: 3,752 files.
- `data\dti\additional_collections\adni_multiscalar_visits`: 2,497 files.
- `data\dti\additional_collections\adni_multiscalar_visits_aal_txt`: 1,829 files.
- `data\dti\additional_collections\adni_aal_tract_connectomes_50k_ad64`: 1,243 files.
- `data\dti\additional_collections\adni_aal_tract_connectomes_50k_retry_noassign`: 4 files.
- `data\dti\additional_collections\adni_aal_tract_connectomes_50k_test20`: 77 files.
- `data\dti\additional_collections\adni_multiscalar_visits_forwardonly_outside300_ants_aal`: 825 files.
- `data\dti\additional_collections\adni_multiscalar_visits_JHU_labels_from_existing_mni`: 6,857 files.
- `data\dti\additional_collections\adni_multiscalar_visits_Schaefer100_7net_from_existing_mni`: 6,855 files.
- `data\dti\additional_collections\adni_multiscalar_visits_Schaefer200_17net_from_existing_mni`: 6,768 files.
- `data\dti\additional_collections\adni_multiscalar_visits_Schaefer200_7net_from_existing_mni`: 6,855 files.
- `data\dti\additional_collections\adni_multiscalar_visits_Schaefer400_7net_from_existing_mni`: 6,855 files.
- `data\dti\additional_collections\adni_multiscalar_visits_selected300_plus_forwardonly_ants`: 0 files.
- `data\dti\additional_collections\adni_multiscalar_visits_selected300_plus_forwardonly_ants_ad64`: 6,859 files.
- `data/dti/atlas_labels/E`: 1 files.
- `data/dti/atlas_labels/F`: 4 files.

Zero-file entries are retained in the manifest to document inspected empty/alias collections. The full manifest records exact source/destination paths, sizes and SHA-256 checksums.
