#!/usr/bin/env bash
set -euo pipefail

# Optional data download wrapper (Kaggle CLI)
# Project: House Prices Prediction
# This script downloads the Kaggle competition data (house-prices-advanced-regression-techniques)
# via the Kaggle CLI, extracts train.csv and test.csv into the project's data/raw directory.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"  # Outputs/house-prices-mlops
DEFAULT_DEST_DIR="$ROOT_DIR/../house-prices-mlops/data/raw" 2>/dev/null || true
# Fallback if path resolution differs
if [ ! -d "$DEFAULT_DEST_DIR" ]; then
  DEFAULT_DEST_DIR="$ROOT_DIR/data/raw"
fi

# Default parameters
COMPETITION="house-prices-advanced-regression-techniques"
DEST_DIR="$DEFAULT_DEST_DIR"
KEEP_ZIP=0
QUIET=0
DRY_RUN=0

print_usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Options:
  -d, --dest DIR            Destination directory for data (default: $DEST_DIR)
  -c, --competition SLUG      Kaggle competition slug (default: house-prices-advanced-regression-techniques)
  -k, --keep-zip              Keep downloaded zip file after extraction
  -q, --quiet                 Suppress non-error output
  --dry-run                   Print commands without executing
  -h, --help                  Show this help message
EOF
}

# Parse arguments
while [[ $# -gt 0 ]]; do
  case "$1" in
    -d|--dest)
      DEST_DIR="$2"
      shift 2
      ;;
    -c|--competition)
      COMPETITION="$2"
      shift 2
      ;;
    -k|--keep-zip)
      KEEP_ZIP=1
      shift
      ;;
    -q|--quiet)
      QUIET=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      print_usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      print_usage
      exit 1
      ;;
  esac
done

# Helper: run command (respect dry-run)
run_cmd() {
  local CMD="$1"
  if [ "$DRY_RUN" -eq 1 ]; then
    echo "$CMD"
  else
    eval "$CMD"
  fi
}

# Ensure Kaggle CLI is available
if ! command -v kaggle >/dev/null 2>&1; then
  echo "Kaggle CLI not found. Install it with: pip install kaggle, and configure your API credentials." >&2
  echo "Refer to https://github.com/Kaggle/kaggle-api" >&2
  exit 0
fi

# Normalize destination directory
DEST_DIR="$(realpath -m "$DEST_DIR")"
mkdir -p "$DEST_DIR"

# If dataset already present, skip download
if [ -f "$DEST_DIR/train.csv" ] && [ -f "$DEST_DIR/test.csv" ]; then
  [ "$QUIET" -eq 0 ] && echo "Train/test CSVs already present in $DEST_DIR. Skipping download."
  exit 0
fi

# Download via Kaggle CLI
DOWNLOAD_CMD="kaggle competitions download -c \"${COMPETITION}\" -p \"${DEST_DIR}\""
run_cmd "$DOWNLOAD_CMD"

# Locate the downloaded zip file
ZIP_FILE="$(ls "${DEST_DIR}"/*.zip 2>/dev/null | head -n 1 || true)"
if [ -z "$ZIP_FILE" ]; then
  echo "No zip file found in $DEST_DIR after download. Please verify the competition slug and your Kaggle credentials." >&2
  exit 1
fi

# Unzip
UNZIP_CMD="unzip -o"
if [ "$QUIET" -eq 1 ]; then
  UNZIP_CMD+=" -q"
fi
UNZIP_CMD+=" \"$ZIP_FILE\" -d \"$DEST_DIR\""
run_cmd "$UNZIP_CMD"

# Remove zip unless requested to keep
if [ "$KEEP_ZIP" -eq 0 ]; then
  rm -f "$ZIP_FILE"
fi

# Final check
if [ -f "$DEST_DIR/train.csv" ] && [ -f "$DEST_DIR/test.csv" ]; then
  [ "$QUIET" -eq 0 ] && echo "Data downloaded and extracted to $DEST_DIR."
  exit 0
else
  echo "Warning: train.csv or test.csv not found after extraction. Please verify the contents of $DEST_DIR." >&2
  exit 1
fi