# 04 — Data access and verification

We use a patient-level subset of **CheXpert** (D14). No reports are needed, and no data ever goes to an API.

## Sources

| What | Where | Size | Access |
|---|---|---|---|
| **CheXpert-v1.0-small**: images plus `train.csv`/`valid.csv` with the rule-labeller labels | Stanford AIMI: https://aimi.stanford.edu/datasets/chexpert-chest-x-rays | ~11 GB [unverified] | Free registration and a research-use agreement |
| **Test labels**: 500 studies, majority vote of 5 radiologists | https://github.com/rajpurkarlab/cheXpert-test-set-labels (`groundtruth.csv`) | Small | Public |
| **Test images**: 668 | Via Stanford AIMI; possibly bundled with CheXlocalize (https://aimi.stanford.edu/datasets/chexlocalize) [unverified] | Small | Registration |

- Download the downsampled release. **Don't download the ~439 GB full-resolution release**, because we train at 128 px.
- **Use official sources only.** An unofficial Kaggle mirror (`ashery/chexpert`) exists, but the terms say "you may not distribute, publish or reproduce a copy of this dataset". A mirror may itself breach that, so prefer AIMI.

## Licence and terms

- Research use only: no commercial use and no redistribution.
- Never commit or upload images or labels anywhere public, including GitHub and shared Drive links outside the team.
- The LLM tuner receives only aggregate metrics and hyperparameters (docs/05), never data.
- Cite Irvin et al., *CheXpert*, AAAI 2019 in the notebook and slides.

## Day-1 verification checklist (log results in docs/STATUS.md)

- [x] ~~CheXpert-v1.0-small downloads from AIMI.~~ **False on 2026-11-28**: AIMI now offers only the 471 GB full-resolution zip. We use the Kaggle mirror (D17), 11.5 GB. Record the actual size. Check that `train.csv` has the columns `Path, Sex, Age, Frontal/Lateral, AP/PA` plus the 14 observations.
- [x] Count train frontal images, patients and studies. Result: 223,414 rows, 191,027 frontal, 64,540 patients, 187,641 studies (`outputs/tables/data_verification.csv`).
- [x] ~~Get the test `groundtruth.csv` and test images.~~ The test images aren't in the mirror, so the official **validation** set is used instead (202 frontal images, D19). Record their columns and counts: 500 studies and 668 images expected.
- [x] Patient IDs parse from `Path` (`train/patientXXXXX/studyY/...`).
- [x] **Duplicate check across splits:** 0 cross-split duplicates and 5 same-patient pairs (`outputs/tables/duplicate_summary.csv`). use a perceptual hash (e.g. `imagehash`) on the 128 px cache. Record any near-duplicates that cross the patient split, and handle them before freezing.
- [x] **Pilot timing:** M3 at 82.7 s train + 8.3 s eval per epoch; the A100 is measured in `scripts/colab_runner.ipynb`. one epoch of `cnn4` at 128 px on 22k images on the team's GPU. If it takes more than about 60 s, see docs/01 §8.

## Subset construction (Phase 1; `scripts/build_subset.py`)

1. Start from CheXpert train **frontal** images and group them by patient.
2. Shuffle patients with `SUBSET_SEED`.
3. Assign whole patients to `audit`, then `val_guarded`, then `val_open`, then `train`, until each reaches its `SPLIT_TARGETS` count. Patients are never split across sets.
4. Save `data/interim/subset_manifest.parquet` with one row per image: path, patient, study, split, the 14 raw labels, age, sex and view.
5. Record the manifest's hash in docs/07 when freezing.

## Storage layout

```
data/
  raw/chexpert-small/   # as downloaded (git-ignored)
  raw/test/             # test images + groundtruth.csv
  interim/              # subset_manifest.parquet
  processed/            # uint8 memmaps at 64 and 128 px for the subset + test
```

- On Colab or Kaggle, keep `data/` on Drive or in a private Kaggle dataset and set `DL_GP_DATA_DIR`.
- Copy the memmaps to local disk at the start of each session. They are small: about 0.5 GB at 128 px for 32k images.
