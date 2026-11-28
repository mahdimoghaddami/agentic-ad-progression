# ADNI downloads for the DTI + clinical phase

## First: use what is already present

The local November 7, 2026 clinical release contains the core tables below. Processed DTI ROI data are on `E:\adni_multiscalar_visits_selected300_ants`; tract count matrices are on `F:\adni_aal_tract_connectomes_50k`. The prototype reads these in place. Connect both drives before using the exporter. **No additional imaging download is necessary for the initial workflow test.**

Run `python -m agentic_ad inventory --clinical-root C:\Research\DTI_ablation\clinical_data_raw\2026-11-07` for the exact local filenames. Date suffixes differ between ADNI exports; retain one release of each table and its data dictionary.

## Clinical files to retain/download from IDA Study Data

1. **DATADIC**: definitions, coding, missing values and phase-specific meanings.
2. **DXSUM** (older exports may be `DXSUM_PDXCONV_ADNIALL`): dated diagnoses and dementia etiology. This supplies revealed diagnoses and future targets, not unfiltered feature columns. The current importer supports the local harmonized DXSUM schema, not every older export automatically.
3. **PTDEMOG**: demographics; **REGISTRY, VISITS, ROSTER**: participant/visit identity and timing checks.
4. **MMSE, MOCA, ADAS, NEUROBAT**: cognition and domain scores.
5. **CDR, FAQ**: dementia severity and daily function.
6. **GDSCALE**: depression context.

The initial importer reads DXSUM, PTDEMOG, MMSE, MOCA, ADAS, NEUROBAT, CDR, FAQ and GDSCALE with explicit numeric allowlists. Registry/visit/dictionary files support audit rather than direct model features.

Optional clinical-only expansion: **NPIQ, ECOGPT/ECOGSP or ECOG12PT/ECOG12SP, RECCMEDS, NEUROEXM, LOCLAB**, and **APOERES** if genetic context belongs in the planned study. These were found locally, but require reviewed feature mappings before being added. Medication timing and adverse effects must not be inferred from a bare drug name. No PET images or T1 images are needed to add these clinical tables.

ADNIMERGE can help cross-check merged fields but is not a substitute for dated source records. Do not feed converter flags, future diagnosis, nearest-future matches, outcome CSVs or retrospectively known next-visit intervals into prediction features.

## DTI files

For the current processed-data prototype, retain each visit's:

The exporter also supports the existing flat `roi_stats/` layout when the `aal/` subdirectory is absent, and checks that the ROI indices are exactly 1–116.

- `roi_stats/aal/roi_fa_stats.csv`
- `roi_stats/aal/roi_md_stats.csv`
- `roi_stats/aal/roi_rd_stats.csv`
- `roi_stats/aal/roi_ad_stats.csv` (source filename; feature name is **AxD**)
- `connectome_counts.csv` and associated tractography/QC provenance
- Atlas identity, ROI ordering, scanner/protocol information and preprocessing provenance for audit.

If you later need to process **additional DTI scans**, select diffusion/dMRI/DTI acquisitions only in IDA and keep original diffusion DICOMs (or complete 4D NIfTI with matching `.bval`, `.bvec`, and acquisition `.json`), scan IDs/dates, scanner/protocol and available diffusion QC records. For original DICOMs, a suitable converter such as dcm2niix extracts the gradient files. A processed FA map alone does not supply the gradients or full diffusion signal required for new tractography.

Do not download T1, FLAIR, PET or fMRI during this phase. A new DTI-only preprocessing workflow must explicitly support registration without requiring an unavailable structural scan; this project reuses existing derived outputs and does not implement raw-image preprocessing.

ADNI's optional `DTIROI_MEAN` and `DTIROI_ROBUSTMEAN` numeric releases are useful for a separate tabular DTI baseline. They are **not drop-in replacements for this AAL116 tract graph**: atlas, release coverage and preprocessing differ. Keep their methods documentation if using them.

## Timing is part of the dataset

Each event needs PTID, observation date, availability date (or an explicitly documented proxy), modality, source record and unique evidence ID. Do not interpret a download/update timestamp as the original clinical availability time. Keep the same date policy across comparisons. Daily batching prevents within-day ordering assumptions from creating apparent prediction gains.

## Official sources checked November 24, 2026

- [ADNI IDA access and downloads FAQ](https://adni.loni.usc.edu/help-faqs/faqs/)
- [ADNI clinical table guide](https://adni.loni.usc.edu/quick-start-guide-asset/clinical.html)
- [ADNI MRI numerical tables](https://adni.loni.usc.edu/quick-start-guide-asset/MRI_tables.html)
- [ADNI explanation of diffusion DICOM gradient extraction](https://adni.loni.usc.edu/support/experts-knowledge-base/question/?QID=995)
- [ADNI MRI acquisition information](https://adni.loni.usc.edu/data-samples/adni-data/neuroimaging/mri/)

Access/downloads remain through your authorized ADNI account. This project does not scrape or download participant data from ADNI.
