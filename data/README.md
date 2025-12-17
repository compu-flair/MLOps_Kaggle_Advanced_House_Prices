# Data folder usage guidelines

Project context: House Prices Prediction

This folder stores all data artifacts that power the ML pipeline for the House Prices Prediction project. It contains the raw sources, intermediate cleans, and final processed datasets used for model training, validation, and experimentation. The guidelines below help maintain data quality, provenance, and reproducibility across environments and team members.

## Directory layout and purpose

- data/raw
  - Original datasets as downloaded from sources (e.g., Kaggle House Prices dataset)
  - train.csv, test.csv
  - data_description.txt (data dictionary describing columns)
  - notes.txt (source notes, licensing, and version information)
- data/interim
  - Intermediate datasets produced during cleaning/feature engineering
  - examples: cleaned_train.csv, cleaned_test.csv
- data/processed
  - Final datasets used for model training and evaluation
  - train_processed.csv, test_processed.csv
  - train_valid.csv, train_full.csv (optional)
  - encoders and scalers saved for reproducibility (e.g., preprocessor.pkl)
- data/metadata
  - Versioning and provenance information
  - version.txt (current dataset version)
  - checksums.md (hashes of files for integrity)
  - data_schema.md (data dictionary excerpt or links to data_description.txt)
- data/archives (optional)
  - Archived snapshots of older dataset versions for reproducibility

Note: Do not commit large raw datasets to git. Use a data versioning strategy (e.g., DVC, git-annex, or a dedicated data store) and track references (DVC files, checksums).

## Data sources and licensing

- Primary data source: House Prices dataset (commonly used for regression tasks).
- Licensing and usage: Ensure you comply with the source’s terms. Include citations in data_description.txt and LICENSE/NOTES as appropriate.
- Data provenance: Keep a short provenance note in data/raw/notes.txt describing the source, download date, and any preprocessing applied before storing in raw (e.g., minimal formatting or renaming).

## Data versioning and provenance

- Track dataset versions for reproducibility. Store a human-readable version in data/metadata/version.txt.
- Optionally use a data versioning tool (e.g., DVC) to manage raw and processed data files and generate corresponding .dvc tracking files.
- Maintain a small changelog (data/metadata/CHANGELOG.md or data/notes) describing major data refreshes, column changes, or schema updates.

## Data schema and dictionary

- A data dictionary describes each column, data type, allowed values, and treatment in processing.
- Primary dictionary is in data/raw/data_description.txt; an excerpt or summarized schema may live in data/metadata/data_schema.md.
- Ensure the target variable (e.g., SalePrice) is clearly identified in the dictionary and in any processed datasets used for modeling.

## Data quality and validation

- Implement automated checks before training:
  - Record shape and row counts for raw and processed files.
  - Validate data types and allowed value ranges.
  - Detect missing values and document imputation strategies.
  - Check for duplicates and outliers where applicable.
- Maintain a data_quality_report (e.g., data/metadata/quality_report.md) after every data refresh.
- Use a lightweight validation script or a data validation framework (e.g., Great Expectations) and commit the results to data/metadata.

## Data processing workflow

- Ingest -> Clean -> Feature Engineering -> Split -> Persist
  - Ingest: bring raw data into data/raw without altering the original files.
  - Clean: handle missing values, incorrect types, and obvious data quality issues; save to data/interim.
  - Feature engineering: create useful features, encode categoricals, and scale numerical features; save to data/processed.
  - Split: create train/validation splits if required for baseline experiments; save split metadata in data/metadata.
- Save artifacts with deterministic filenames (e.g., train_processed.csv) to ensure reproducibility across runs.

## Data storage conventions

- Store raw data in data/raw with a timestamp or version tag for each import.
- Store all intermediate results in data/interim and final artifacts in data/processed.
- Record checksums for each file in data/metadata/checksums.md.
- Do not store敏敏 PII data in the repo; sanitize as needed and follow privacy guidelines.

## Environment and reproducibility

- Document the software environment used for data processing:
  - Python version
  - Key library versions (pandas, numpy, scikit-learn, etc.)
  - Data processing/configuration used for the run (config.yaml or data.yaml)
- If you use a config-driven pipeline (e.g., Hydra/OmegaConf), keep a config file under config/ (e.g., config/data.yaml) and reference it in run commands.
- Keep a minimal, reproducible script or entrypoint (e.g., scripts/process_data.py) that reads the config and produces data/processed outputs.

## Data privacy and compliance

- Avoid storing personal identifiers or sensitive information beyond what is provided by the source.
- Apply anonymization or encoding as needed before moving data into interim/processed stages.
- Ensure access control is in place for data storage locations, and document any data-sharing restrictions.

## How to use data in experiments

- Use data/processed/train_processed.csv for training and data/processed/test_processed.csv for evaluation.
- If you generate new features, update data/processed accordingly and re-run validation.
- Record the data version and config used in each experiment to enable exact replication.

## Typical runbook (example, adjust to your project’s tooling)

- Prerequisites:
  - Install dependencies: pip install -r requirements.txt
  - Prepare data storage paths and versioning (as documented above)

- Steps:
  1) Acquire data:
     - Place raw files into data/raw (or run your data ingestion script)
  2) Validate raw data:
     - Run a data quality check and update data/metadata/quality_report.md
  3) Process data:
     - Run the data processing pipeline to produce data/interim and data/processed
     - Example (config-driven): python -m data_pipeline.preprocess --config-name data
  4) Verify processed data:
     - Check shapes, sample rows, and a quick sanity check on target distribution
  5) Train/evaluate:
     - Use data/processed/train_processed.csv and data/processed/test_processed.csv for model training and evaluation
  6) Version and document:
     - Update data/metadata/version.txt and data/metadata/checksums.md with the new dataset state

## Troubleshooting

- Missing files in data/raw: ensure the source download step completed successfully and that you are using the correct version tag.
- Mismatched schemas between raw and processed: verify the data_description.txt and the data processing configuration.
- Data drift between runs: log the dataset version, config, and performance metrics; compare against prior runs.

## Appendix: file manifest (example)

- data/raw/train.csv
- data/raw/test.csv
- data/raw/data_description.txt
- data/raw/notes.txt
- data/interim/clean_train.csv
- data/interim/clean_test.csv
- data/processed/train_processed.csv
- data/processed/test_processed.csv
- data/metadata/version.txt
- data/metadata/checksums.md
- data/metadata/data_schema.md

If you adopt a data versioning tool (e.g., DVC), ensure that the corresponding .dvc files and pipeline stages are tracked alongside the above structure, and that pipeline commands reproduce the exact data state used for each experiment.

End of guidelines.