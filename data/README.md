# data/

Everything here is git-ignored except the README and `.gitkeep` files. **Never commit data**: the CheXpert licence forbids redistribution.

| Folder | Contents | Made by |
|---|---|---|
| `raw/chexpert-small/` | CheXpert-v1.0-small as downloaded | Human download (Kaggle mirror `ashery/chexpert`) |
| `raw/test/` | Official test images and `groundtruth.csv` | Human download |
| `interim/` | `subset_manifest.parquet`: one row per subset image with path, patient, study, split (train/val_open/val_guarded/audit), raw labels and metadata | `scripts/build_subset.py` |
| `processed/` | uint8 memmaps at 64 px and 128 px for the subset and test set, plus index CSVs | `scripts/cache_images.py` |
| `archive/` | Rejected brain-MRI sample (decision D1). Safe to delete. | — |

To keep this folder elsewhere (e.g. on Google Drive), set `DL_GP_DATA_DIR`; see `src/config.py`.
