#!/usr/bin/env bash
# Sync between this repo and Google Drive (Drive for desktop) for Colab runs. Data never goes to git.
#
#   scripts/sync_drive.sh push   # code (+ data caches) -> Drive/DL-SEM5/{repo,data}; never overwrites Colab results
#   scripts/sync_drive.sh pull   # Colab results (outputs/) on Drive -> this repo's outputs/
#
# Override the Drive folder with DRIVE_DIR=/path/to/My\ Drive/DL-SEM5.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
DRIVE_DIR="${DRIVE_DIR:-$(ls -d "$HOME"/Library/CloudStorage/GoogleDrive-*/"My Drive" 2>/dev/null | head -1)/DL-SEM5}"
[ -d "$(dirname "$DRIVE_DIR")" ] || { echo "Google Drive folder not found; set DRIVE_DIR" >&2; exit 1; }

case "${1:-}" in
  push)
    mkdir -p "$DRIVE_DIR/repo" "$DRIVE_DIR/data/interim" "$DRIVE_DIR/data/processed"
    rsync -a --delete \
      --exclude '.git/' --exclude 'venv/' --exclude '.venv/' --exclude 'data/' --exclude '.env' \
      --exclude '__pycache__/' --exclude '.ipynb_checkpoints/' --exclude 'notebooks/scratch/' \
      --exclude 'outputs/' \
      "$REPO/" "$DRIVE_DIR/repo/"
    # outputs/: create the folders and copy what exists locally, but never delete or overwrite newer Colab files
    rsync -a --update --exclude 'checkpoints/' "$REPO/outputs/" "$DRIVE_DIR/repo/outputs/"
    rsync -a "$REPO/data/interim/subset_manifest.parquet" "$DRIVE_DIR/data/interim/"
    rsync -a "$REPO/data/processed/images_128.npy" "$REPO/data/processed/images_64.npy" \
             "$REPO/data/processed/cache_meta.json" "$DRIVE_DIR/data/processed/"
    echo "pushed code + data to $DRIVE_DIR"
    ;;
  pull)
    rsync -a --update --exclude 'checkpoints/' "$DRIVE_DIR/repo/outputs/" "$REPO/outputs/"
    echo "pulled outputs from $DRIVE_DIR/repo/outputs"
    ;;
  *)
    echo "usage: $0 push|pull" >&2; exit 2 ;;
esac
