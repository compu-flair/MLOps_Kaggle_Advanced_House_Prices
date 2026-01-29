# House Prices MLOps

A production-ready MLOps project for the [Kaggle House Prices - Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques) competition. This repository demonstrates best practices in machine learning engineering, including reproducible pipelines, configuration management, automated testing, and code quality tooling.
<img width="1383" height="583" alt="5" src="https://github.com/user-attachments/assets/f5127599-2ebc-4f67-a4c9-dee38ebab840" />

## 🚀 Features

- **End-to-End Pipeline**: From data ingestion to model training and submission generation.
- **Model Selection**: Supports Linear Regression, ElasticNet, Lasso, and Gradient Boosting with hyperparameter tuning.
- **Robust Evaluation**: Uses K-Fold Cross-Validation on a development set and a hold-out validation set for final sanity checks.
- **Configuration Management**: Centralized configuration for training parameters.
- **Code Quality**: Integrated `flake8`, `black`, and `isort` for linting and formatting.
- **Testing**: Unit tests with `pytest`.
- **Reproducibility**: Fixed random seeds and environment management.

## 📂 Project Structure

```
house-prices-mlops/
├── artifacts/          # Generated artifacts (submissions, models)
├── config/             # Configuration files (YAML)
├── data/               # Data directory (raw, processed)
├── docs/               # Documentation (Architecture, etc.)
├── house_prices_mlops/ # Source code package
│   ├── data_loading.py
│   ├── feature_engineering.py
│   ├── model_factory.py
│   ├── pipeline.py
│   ├── train.py
│   └── ...
├── notebooks/          # Jupyter notebooks for exploration
├── scripts/            # Helper scripts (data download, etc.)
├── tests/              # Unit tests
├── Dockerfile          # Docker configuration
├── Makefile            # Command shortcuts
├── pyproject.toml      # Project metadata and dependencies
└── requirements.txt    # Python dependencies
```

## 🛠️ Prerequisites

- Python 3.8+
- `make` (optional, for using Makefile shortcuts)
- Kaggle API key (for downloading data)

## 📦 Installation

1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd house-prices-mlops
    ```

2.  **Create and activate a virtual environment:**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    # OR
    pip install -e .
    ```

## 📊 Data Setup

This project uses the Kaggle API to download the dataset. Ensure you have your `kaggle.json` credentials set up (usually in `~/.kaggle/`).

To download the data:

```bash
./scripts/download_data.sh
```

Alternatively, manually place `train.csv` and `test.csv` in `data/raw/`.

## 🏃 Usage

The project uses a `Makefile` to simplify common tasks.

### Training, Testing, and Submission

To train the model and generate a submission:

```bash
make train
```

This command runs the training pipeline defined in `house_prices_mlops/train.py`, using the configuration in `config/train.yaml`. It will:
1.  Load and split the data.
2.  Perform cross-validation to select the best model/hyperparameters.
3.  Train the final model on the full training set.
4.  Generate predictions for the test set.
5.  Save the submission file to `artifacts/submission.csv` (or `data/submission.csv` depending on config).

### Testing

To run the unit tests:

```bash
make test
```

### Code Quality

To run linters (flake8, isort, black check):

```bash
make lint
```

To automatically format code:

```bash
make format
```

### Cleaning

To remove artifacts and cache files:

```bash
make clean
```

## ⚙️ Configuration

Training parameters are managed via YAML files in the `config/` directory. You can modify `config/train.yaml` to change:
-   Model hyperparameters
-   Cross-validation settings
-   Feature engineering options

## 🏗️ Architecture

For a detailed overview of the system architecture, component responsibilities, and data flow, please refer to [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## 📄 License

This project is licensed under the MIT License. See `pyproject.toml` for details.
