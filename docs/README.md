# House Prices Prediction - MLOps

Project overview and quickstart for a reproducible machine learning workflow that predicts house prices using an XGBoost-based model, configured via Hydra and OmegaConf for traceability and repeatability. This project demonstrates a lightweight MLOps approach: data preprocessing, model training, evaluation, artifact management, and a config-driven pipeline suitable for local development and CI/CD integrations.

## Project scope

- Objective: Predict house prices (regression) with a strong baseline and a clean feature engineering pipeline.
- Data: Tabular dataset with house attributes (e.g., size, location, age, amenities).
- Model: Gradient-boosted tree ensemble (XGBoost) with robust preprocessing and cross-validation-ready evaluation.
- Config: Hydra-based configuration to control data splits, model hyperparameters, and experiment tracking.
- MLOps goals:
  - Reproducible experiments via explicit seeds and versioned configs
  - Clear separation between data processing, model training, evaluation, and inference
  - Artifact storage for data transforms, trained models, and evaluation metrics
  - Lightweight deployment-ready inference workflow

## Project structure (high level)

- data/
  - raw/           Raw input data
  - processed/     Preprocessed features
- models/           Trained model artifacts
- configs/          Hydra configuration files (train.yaml, eval.yaml, predict.yaml)
- src/              Python modules for data prep, training, evaluation, and inference
- docs/             This documentation
- requirements.txt  Dependency list (pandas, numpy, scikit-learn, seaborn, matplotlib, xgboost, hydra-core, omegaconf)

## Quickstart

These steps assume you are running locally and have Python 3.8+. Adapt paths if your repository layout differs.

1) Create and activate a virtual environment

- macOS/Linux:
  - python3 -m venv venv
  - source venv/bin/activate
- Windows:
  - python -m venv venv
  - venv\Scripts\activate

2) Install dependencies

- pip install -r ../../requirements.txt

Note: The path ../../requirements.txt is relative to Outputs/house-prices-mlops/docs/README.md, which points to Outputs/house-prices-mlops/requirements.txt.

3) Prepare data (if not already present)

- Place your raw data under data/raw/house_prices.csv (or as configured in your data config).
- Preprocessing scripts will generate data/processed/...

4) Train a model (config-driven with Hydra)

- Hydra config files live under configs/. Use the train configuration as the entry point.

- Command (example):
  - python -m src.train --config-path ./configs --config-name train

- This will:
  - Load defaults from configs/train.yaml
  - Apply any overrides you pass (e.g., --param=value)
  - Produce a trained model in models/ and log metrics to outputs/

5) Evaluate the model

- Command (example):
  - python -m src.evaluate --config-path ./configs --config-name eval

- This runs the evaluation pipeline and stores metrics (MAE, RMSE, R^2, etc.) in outputs/

6) Inference (predict on new data)

- Command (example):
  - python -m src.predict --config-path ./configs --config-name predict

- Provides predictions saved to data/processed/predictions.csv or as configured.

7) Reproduce and experiment

- The project uses Hydra to lock in configurations. You can:
  - Sweep hyperparameters with Hydra’s multirun features
  - Pin exact seeds for reproducibility (set in configs/train.yaml)
  - Version data transforms and model artifacts under data/processed/ and models/

## Example configuration (defaults)

Config files live in configs/. Here is a minimal illustrative snippet you would find in configs/train.yaml (for reference):


defaults:
  - _self_

seed: 42
test_size: 0.2
random_state: 42

model:
  type: xgboost
  params:
    n_estimators: 500
    learning_rate: 0.05
    max_depth: 6
    subsample: 0.8
    colsample_bytree: 0.8
    objective: reg:squarederror
    eval_metric: rmse
    n_jobs: 4

preprocessing:
  numeric_features:
    - feature_age
    - feature_size
    - num_rooms
  categorical_features:
    - neighborhood
    - house_style
  imputation:
    strategy: median

data:
  path_raw: data/raw/house_prices.csv
  path_processed: data/processed/house_prices_processed.csv
  train_split: 0.8
  stratified_by: none

output:
  artifacts_dir: outputs/
  model_dir: outputs/models/
  metrics_dir: outputs/metrics/

- This snippet is for reference. The actual project contains the full train.yaml with all required fields and defaults.

## Reproducibility and best practices

- Seeds: Set random_state/seed in all relevant components.
- Versioning: Track data and model artifacts with explicit paths and names; include a hash or timestamp in artifact names.
- Dependency management: Pin exact package versions in requirements.txt.
- Documentation: Every run records the config, hyperparameters, and key metrics for auditability.
- CI/CD: Integrate with a simple workflow to run training and evaluation on push or PR to ensure reproducibility and detect regressions.

## How to customize or extend

- Add new features in data preprocessing (src/preprocessing.py) and update the config to enable/disable them.
- Try alternative models by adjusting the model section in configs/train.yaml (e.g., RandomForestRegressor, LightGBM if available).
- Extend evaluation with additional metrics or plots in data/processed/ and logs.

## Troubleshooting

- If dependencies fail to import, verify your virtual environment is active and that you installed requirements.txt with the correct path.
- If Hydra cannot find configs, ensure you run the commands from the project root and point to --config-path configs.
- Check for missing data paths in data/ and ensure the raw input exists.

## Documentation and further reading

- Hydra: configuration management for Python projects
- OmegaConf: structured configurations for Python applications
- XGBoost: gradient-boosted decision trees for tabular data
- MLOps basics: reproducibility, artifact management, and lightweight CI/CD for ML

If you’d like, I can tailor the README to match your exact repository layout (paths to data, module/package names, and config filenames) or provide a minimal example script to bootstrap training and evaluation.