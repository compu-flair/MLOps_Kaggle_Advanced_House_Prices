#!/usr/bin/env python3
"""
prepare_submission.py

Generate Kaggle submission for House Prices prediction.

This utility expects:
- A test dataset (CSV) containing an Id column (default 'Id').
- A predictions file (CSV/NPY) containing one column of predicted SalePrice
  aligned with the test set order, or a CSV with a 'SalePrice' column.

The script will create a submission file with two columns:
 Id, SalePrice

Usage examples:
  python Outputs/house-prices-mlops/scripts/prepare_submission.py \
    --test-csv data/test.csv \
    --preds outputs/house-prices-mlops/predictions/test_preds.csv

"""

import os
import argparse
import logging
import numpy as np
import pandas as pd

def load_predictions(preds_path: str, pred_column: str = None) -> np.ndarray:
    path = preds_path
    if not os.path.exists(path):
        raise FileNotFoundError(f"Predictions file not found: {path}")

    ext = os.path.splitext(path)[1].lower()
    if ext == '.npy':
        arr = np.load(path)
        arr = arr.ravel()
        return arr
    else:
        # Try as CSV/TSV text
        df = pd.read_csv(path)
        if pred_column and pred_column in df.columns:
            return df[pred_column].values
        if df.shape[1] == 1:
            return df.iloc[:, 0].values
        if 'SalePrice' in df.columns:
            return df['SalePrice'].values
        raise ValueError(f"Could not determine prediction column in {path}. "
                         f"Provide --pred-column if needed.")

def main():
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    parser = argparse.ArgumentParser(description="Generate Kaggle submission from predictions.")
    parser.add_argument('--test-csv', required=True, help="Path to test.csv containing the Id column.")
    parser.add_argument('--preds', required=True, help="Path to predictions file (CSV/NPY).")
    parser.add_argument('--output', default='Outputs/house-prices-mlops/submissions/submission.csv',
                        help="Output submission file path.")
    parser.add_argument('--id-column', default='Id', help="Name of the Id column in the test CSV.")
    parser.add_argument('--pred-column', default=None,
                        help="Optional: name of the prediction column in the predictions file.")
    args = parser.parse_args()

    # Load test data
    if not os.path.exists(args.test_csv):
        raise FileNotFoundError(f"Test CSV not found: {args.test_csv}")
    test_df = pd.read_csv(args.test_csv)

    if args.id_column not in test_df.columns:
        raise ValueError(f"Id column '{args.id_column}' not found in test CSV columns: {list(test_df.columns)}")

    # Load predictions
    preds = load_predictions(args.preds, args.pred_column)

    if len(preds) != len(test_df):
        raise ValueError(f"Number of predictions ({len(preds)}) does not match test set size ({len(test_df)}).")

    # Build submission
    submission = pd.DataFrame({
        'Id': test_df[args.id_column],
        'SalePrice': preds
    })

    # Ensure directory exists
    out_dir = os.path.dirname(args.output)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    submission.to_csv(args.output, index=False)
    logging.info(f"Submission file written to: {args.output}")

if __name__ == '__main__':
    main()