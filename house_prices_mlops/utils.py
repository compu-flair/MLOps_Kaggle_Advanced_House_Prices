# =============================================================================
# Reproducibility safeguards
# - Centralize randomness control across Python, NumPy, and (where applicable)
#   XGBoost to make training and model selection deterministic.
# - Log package versions once to make runs auditable/debuggable.
# =============================================================================
import os
import random
import sys
import platform
import numpy as np

GLOBAL_SEED = 42

def set_global_seed(seed: int = 42):
    # Ensure stable hashing (affects dict/set iteration ordering in some contexts).
    os.environ["PYTHONHASHSEED"] = str(seed)
    # Standard random sources.
    random.seed(seed)
    np.random.seed(seed)
    # Best-effort: XGBoost reads this in some environments/configurations.
    os.environ["XGB_SEED"] = str(seed)

set_global_seed(GLOBAL_SEED)

def log_package_versions_once():
    # Print versions for reproducibility and debugging.
    import sklearn
    import numpy
    import pandas
    import matplotlib
    import seaborn
    versions = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "scikit_learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
        "seaborn": seaborn.__version__,
    }
    try:
        import xgboost
        versions["xgboost"] = xgboost.__version__
    except Exception:
        versions["xgboost"] = "not_installed"

    print("=== Package versions (logged once) ===")
    for k, v in versions.items():
        print(f"{k}: {v}")
    return versions

_ = log_package_versions_once()


# =============================================================================
# Metric helpers
# - Kaggle evaluates this competition using RMSE on log1p(SalePrice).
# - Keep the metric in a tiny helper so it is consistent across CV/holdout.
# =============================================================================
def kaggle_rmse_log1p(y_true_log1p, y_pred_log1p) -> float:
    y_true_log1p = np.asarray(y_true_log1p, dtype=float)
    y_pred_log1p = np.asarray(y_pred_log1p, dtype=float)
    return float(np.sqrt(np.mean((y_true_log1p - y_pred_log1p) ** 2)))

def report_kaggle_metric(label: str, y_true_log1p, y_pred_log1p):
    rmse = kaggle_rmse_log1p(y_true_log1p, y_pred_log1p)
    print(f"{label} | Kaggle RMSE (on log1p(SalePrice)) = {rmse:.5f}")
    return rmse



