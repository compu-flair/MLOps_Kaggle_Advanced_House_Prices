import argparse
import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from omegaconf import OmegaConf
from sklearn.model_selection import train_test_split, KFold, GridSearchCV
from sklearn.linear_model import LinearRegression, Lasso, ElasticNet
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from house_prices_mlops.utils import set_global_seed, kaggle_rmse_log1p, report_kaggle_metric, GLOBAL_SEED
from house_prices_mlops.preprocessing import build_preprocessor_and_model
from house_prices_mlops.data_loading import kaggle_setup_and_download

# Parse arguments
parser = argparse.ArgumentParser()
parser.add_argument("--config", default="config/train.yaml")
parser.add_argument("--output-dir", default="outputs/models")
args = parser.parse_args()

# Load config
cfg = OmegaConf.load(args.config)

# Setup
set_global_seed(GLOBAL_SEED)
DATA_DIR = "data" 

# Data Loading
if not os.path.exists(cfg.data.raw.train):
    print(f"Data not found at {cfg.data.raw.train}. Attempting download...")
    kaggle_setup_and_download("house-prices-advanced-regression-techniques", cfg.data.root)

print(f"Loading data from {cfg.data.raw.train} and {cfg.data.raw.test}")
train_df = pd.read_csv(cfg.data.raw.train)
test_df = pd.read_csv(cfg.data.raw.test)

# Preprocessing (log target)
train_df["SalePrice"] = np.log1p(train_df["SalePrice"])

target_col = "SalePrice"
X_full_raw_df = train_df.drop(columns=[target_col]).copy()
y_full = train_df[target_col].to_numpy(dtype=float)
X_kaggle_test_raw_df = test_df.copy()
test_Id = test_df["Id"].tolist()

# =============================================================================
# 4) Train/holdout split
# - Create a development split for cross-validation model selection.
# - Keep a hold-out set for a final sanity check (not used in CV tuning).
# =============================================================================
HOLDOUT_SIZE = 0.15
RANDOM_STATE = GLOBAL_SEED

X_dev_raw_df, X_holdout_raw_df, y_dev, y_holdout = train_test_split(
    X_full_raw_df,
    y_full,
    test_size=HOLDOUT_SIZE,
    random_state=RANDOM_STATE,
)

print("=== Data separation ===")
print(f"Full Kaggle train: {X_full_raw_df.shape[0]} rows")
print(f"Dev (for CV folds): {X_dev_raw_df.shape[0]} rows")
print(f"Hold-out validation: {X_holdout_raw_df.shape[0]} rows")
print(f"Kaggle test: {X_kaggle_test_raw_df.shape[0]} rows")


# =============================================================================
# 5) Model evaluation (DEV only, KFold)
# - Evaluate a hierarchy of candidate models using KFold on the DEV split.
# - Within each outer fold, run a small inner GridSearchCV to tune hyperparams.
# - Track fold RMSEs and best hyperparams to later build a robust final model.
# =============================================================================
COMPARE_ELASTICNET = False
COMPARE_LASSO = False
COMPARE_GBR = False
COMPARE_XGB = False

def evaluate_model_hierarchy_kfold_cv(
    X_raw_df: pd.DataFrame,
    y_log1p: np.ndarray,
    *,
    n_splits: int = 5,
    random_state: int = 42,
    outlier_k: float = 3.0,
    elasticnet_grid=None,
    lasso_alpha_grid=None,
    gbr_grid=None,
    xgb_grid=None,
    enable_elasticnet: bool = True,
    enable_lasso: bool = True,
    enable_gbr: bool = True,
    enable_xgb: bool = True,
):
    # Default hyperparameter grids (used if not provided).
    if elasticnet_grid is None:
        elasticnet_grid = {
            "model__alpha": np.logspace(-4, 0.5, 10),
            "model__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9],
        }

    if lasso_alpha_grid is None:
        lasso_alpha_grid = {"model__alpha": np.logspace(-4, 0.0, 12)}

    if gbr_grid is None:
        gbr_grid = {
            "model__n_estimators": [1000, 2000],
            "model__learning_rate": [0.02, 0.05],
            "model__max_depth": [2, 3],
            "model__subsample": [0.7, 1.0],
            "model__min_samples_leaf": [5, 15],
        }

    if xgb_grid is None:
        xgb_grid = {
            "model__n_estimators": [2000, 4000],
            "model__learning_rate": [0.02, 0.05],
            "model__max_depth": [2, 3, 4],
            "model__subsample": [0.7, 1.0],
            "model__colsample_bytree": [0.6, 0.9],
            "model__reg_alpha": [0.0, 0.1],
            "model__reg_lambda": [1.0, 3.0],
            "model__min_child_weight": [1, 5],
        }

    # Early validation: if XGB requested, fail fast if it cannot be imported.
    if enable_xgb:
        try:
            from xgboost import XGBRegressor
        except Exception as e:
            raise ImportError("xgboost is enabled but could not be imported. Install xgboost.") from e

    # Outer CV split generator.
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    # Ensure aligned indices and strict float dtype for metric computations.
    X_raw_df = X_raw_df.reset_index(drop=True)
    y_log1p = np.asarray(y_log1p, dtype=float)

    # Storage for per-model fold RMSEs and selected hyperparams.
    results = {name: {"rmses_log1p": [], "best_params": []} for name in
               ["LinearRegression", "ElasticNet", "Lasso", "GradientBoosting", "XGBoost"]}

    # Outer CV loop: for each fold, tune each enabled model and score on validation.
    for fold, (tr_idx, va_idx) in enumerate(kf.split(X_raw_df), start=1):
        Xtr_df, Xva_df = X_raw_df.iloc[tr_idx], X_raw_df.iloc[va_idx]
        ytr, yva = y_log1p[tr_idx], y_log1p[va_idx]

        # ---- LinearRegression baseline: typically strong for this competition with good preprocessing.
        lr_pipe = build_preprocessor_and_model(
            LinearRegression(),
            outlier_k=outlier_k
        )
        lr_gs = GridSearchCV(
            lr_pipe,
            {},
            cv=3,
            n_jobs=-1
        )
        lr_gs.fit(Xtr_df, ytr)
        pred = lr_gs.best_estimator_.predict(Xva_df)
        rmse = kaggle_rmse_log1p(yva, pred)
        results["LinearRegression"]["rmses_log1p"].append(rmse)
        results["LinearRegression"]["best_params"].append(lr_gs.best_params_)
        msg = f"[CV fold {fold}/{n_splits}] LinearRegression KaggleRMSE(log1p)={rmse:.5f} (best={lr_gs.best_params_})"

        # ---- ElasticNet: blends L1/L2, can help with high-dimensional one-hot features.
        if enable_elasticnet:
            enet_pipe = build_preprocessor_and_model(
                ElasticNet(max_iter=50000, random_state=random_state),
                outlier_k=outlier_k
            )
            enet_gs = GridSearchCV(enet_pipe, elasticnet_grid, cv=3, n_jobs=-1)
            enet_gs.fit(Xtr_df, ytr)
            pred = enet_gs.best_estimator_.predict(Xva_df)
            rmse_en = kaggle_rmse_log1p(yva, pred)
            results["ElasticNet"]["rmses_log1p"].append(rmse_en)
            results["ElasticNet"]["best_params"].append(enet_gs.best_params_)
            msg += f" | ENet KaggleRMSE(log1p)={rmse_en:.5f}"

        # ---- Lasso: pure L1, can select sparse set of useful one-hot features.
        if enable_lasso:
            lasso_pipe = build_preprocessor_and_model(
                Lasso(max_iter=50000, random_state=random_state),
                outlier_k=outlier_k
            )
            lasso_gs = GridSearchCV(lasso_pipe, lasso_alpha_grid, cv=3, n_jobs=-1)
            lasso_gs.fit(Xtr_df, ytr)
            pred = lasso_gs.best_estimator_.predict(Xva_df)
            rmse_la = kaggle_rmse_log1p(yva, pred)
            results["Lasso"]["rmses_log1p"].append(rmse_la)
            results["Lasso"]["best_params"].append(lasso_gs.best_params_)
            msg += f" | Lasso KaggleRMSE(log1p)={rmse_la:.5f}"

        # ---- GradientBoostingRegressor: tree boosting baseline (no external deps).
        if enable_gbr:
            gbr_pipe = build_preprocessor_and_model(
                GradientBoostingRegressor(random_state=random_state),
                outlier_k=outlier_k
            )
            gbr_gs = GridSearchCV(gbr_pipe, gbr_grid, cv=3, n_jobs=-1)
            gbr_gs.fit(Xtr_df, ytr)
            pred = gbr_gs.best_estimator_.predict(Xva_df)
            rmse_gbr = kaggle_rmse_log1p(yva, pred)
            results["GradientBoosting"]["rmses_log1p"].append(rmse_gbr)
            results["GradientBoosting"]["best_params"].append(gbr_gs.best_params_)
            msg += f" | GBR KaggleRMSE(log1p)={rmse_gbr:.5f}"

        # ---- XGBoost: often strong for tabular data; tuned via GridSearchCV.
        if enable_xgb:
            from xgboost import XGBRegressor
            xgb_pipe = build_preprocessor_and_model(
                XGBRegressor(
                    objective="reg:squarederror",
                    random_state=random_state,
                    tree_method="hist",
                    n_jobs=-1,
                ),
                outlier_k=outlier_k
            )
            xgb_gs = GridSearchCV(xgb_pipe, xgb_grid, cv=3, n_jobs=-1)
            xgb_gs.fit(Xtr_df, ytr)
            pred = xgb_gs.best_estimator_.predict(Xva_df)
            rmse_xgb = kaggle_rmse_log1p(yva, pred)
            results["XGBoost"]["rmses_log1p"].append(rmse_xgb)
            results["XGBoost"]["best_params"].append(xgb_gs.best_params_)
            msg += f" | XGB KaggleRMSE(log1p)={rmse_xgb:.5f}"

        # Emit per-fold summary line.
        print(msg)

    # Aggregate CV performance across folds for each model.
    summary_rows = []
    for name, d in results.items():
        if len(d["rmses_log1p"]) == 0:
            continue
        summary_rows.append({
            "model": name,
            "kaggle_rmse_log1p_mean": float(np.mean(d["rmses_log1p"])),
            "kaggle_rmse_log1p_std": float(np.std(d["rmses_log1p"], ddof=1)) if len(d["rmses_log1p"]) > 1 else 0.0,
        })
    summary_df = pd.DataFrame(summary_rows).sort_values("kaggle_rmse_log1p_mean").reset_index(drop=True)

    return results, summary_df


# Run the DEV-only model comparison/tuning and display summary table.
model_results, model_summary_df = evaluate_model_hierarchy_kfold_cv(
    X_dev_raw_df,
    y_dev,
    n_splits=3,
    random_state=RANDOM_STATE,
    outlier_k=3.0,
    enable_elasticnet=COMPARE_ELASTICNET,
    enable_lasso=COMPARE_LASSO,
    enable_gbr=COMPARE_GBR,
    enable_xgb=COMPARE_XGB,
)

print("\n=== Modeling Hierarchy CV Summary on DEV (lower Kaggle RMSE on log1p is better) ===")
print(model_summary_df)

# Choose a final model:
# - Default to LinearRegression (stable, usually competitive).
# - Switch only if the best model beats LinearRegression by a small threshold to avoid
#   over-reacting to CV noise.
DEFAULT_FINAL_MODEL = "LinearRegression"
final_choice = DEFAULT_FINAL_MODEL

lr_rmse = float(model_summary_df.loc[model_summary_df["model"] == "LinearRegression", "kaggle_rmse_log1p_mean"].iloc[0])
best_model_name = str(model_summary_df.iloc[0]["model"])
best_rmse = float(model_summary_df.iloc[0]["kaggle_rmse_log1p_mean"])

IMPROVEMENT_THRESHOLD = 0.002
if best_model_name != "LinearRegression" and (lr_rmse - best_rmse) > IMPROVEMENT_THRESHOLD:
    final_choice = best_model_name

print(
    f"\n[Final selection from DEV-CV] \nDefault={DEFAULT_FINAL_MODEL} \nBestCV={best_model_name} \n"
    f"KaggleRMSE(log1p)={best_rmse:.5f} \nLinearRegressionCV={lr_rmse:.5f} -> Chosen='{final_choice}'"
)


# =============================================================================
# 6) Hold-out sanity check
# - Build a single tuned model configuration based on fold-wise best params.
# - Fit on DEV, evaluate on the untouched holdout to detect obvious leakage or
#   severe overfitting.
# =============================================================================
def _robust_param_from_folds(best_params_list, key, agg="median"):
    # Aggregate a parameter across folds; median is stable against outliers.
    vals = []
    for bp in best_params_list:
        if bp and key in bp:
            vals.append(bp[key])
    if not vals:
        return None
    vals = np.array(vals, dtype=float)
    if agg == "median":
        return float(np.median(vals))
    if agg == "mode":
        return float(pd.Series(vals).mode().iloc[0])
    return float(np.mean(vals))

sanity_pred = None
sanity_pipe = None

# Instantiate the chosen model using robust hyperparameters aggregated from folds.
if final_choice == "LinearRegression":
    sanity_pipe = build_preprocessor_and_model(LinearRegression(), outlier_k=3.0)
    sanity_pipe.fit(X_dev_raw_df, y_dev)
    sanity_pred = sanity_pipe.predict(X_holdout_raw_df)

elif final_choice == "ElasticNet":
    alpha = _robust_param_from_folds(model_results["ElasticNet"]["best_params"], "model__alpha", agg="median")
    l1_ratio = _robust_param_from_folds(model_results["ElasticNet"]["best_params"], "model__l1_ratio", agg="median")
    sanity_pipe = build_preprocessor_and_model(
        ElasticNet(alpha=float(alpha), l1_ratio=float(l1_ratio), max_iter=50000, random_state=RANDOM_STATE),
        outlier_k=3.0
    )
    sanity_pipe.fit(X_dev_raw_df, y_dev)
    sanity_pred = sanity_pipe.predict(X_holdout_raw_df)

elif final_choice == "Lasso":
    alpha = _robust_param_from_folds(model_results["Lasso"]["best_params"], "model__alpha", agg="median")
    sanity_pipe = build_preprocessor_and_model(
        Lasso(alpha=float(alpha), max_iter=50000, random_state=RANDOM_STATE),
        outlier_k=3.0
    )
    sanity_pipe.fit(X_dev_raw_df, y_dev)
    sanity_pred = sanity_pipe.predict(X_holdout_raw_df)

elif final_choice == "GradientBoosting":
    # For non-scalar hyperparams dicts, take the most common configuration across folds.
    bp = model_results["GradientBoosting"]["best_params"]
    bp_mode = pd.Series([str(d) for d in bp]).mode().iloc[0]
    best_params = eval(bp_mode)
    params = {k.replace("model__", ""): v for k, v in best_params.items()}
    sanity_pipe = build_preprocessor_and_model(
        GradientBoostingRegressor(random_state=RANDOM_STATE, **params),
        outlier_k=3.0
    )
    sanity_pipe.fit(X_dev_raw_df, y_dev)
    sanity_pred = sanity_pipe.predict(X_holdout_raw_df)

elif final_choice == "XGBoost":
    from xgboost import XGBRegressor
    # For non-scalar hyperparams dicts, take the most common configuration across folds.
    bp = model_results["XGBoost"]["best_params"]
    bp_mode = pd.Series([str(d) for d in bp]).mode().iloc[0]
    best_params = eval(bp_mode)
    params = {k.replace("model__", ""): v for k, v in best_params.items()}
    sanity_pipe = build_preprocessor_and_model(
        XGBRegressor(
            objective="reg:squarederror",
            random_state=RANDOM_STATE,
            tree_method="hist",
            n_jobs=-1,
            **params
        ),
        outlier_k=3.0
    )
    sanity_pipe.fit(X_dev_raw_df, y_dev)
    sanity_pred = sanity_pipe.predict(X_holdout_raw_df)

else:
    raise ValueError(f"Unknown final_choice: {final_choice}")

# Report holdout metric in Kaggle's evaluation space (log1p target).
report_kaggle_metric("[Hold-out sanity check]", y_holdout, sanity_pred)


# =============================================================================
# 7) Final fit on all training data + predict Kaggle test once
# - Refit the chosen model on the full Kaggle training dataset (DEV + holdout).
# - Generate predictions on the Kaggle test set exactly once to avoid any
#   accidental mixing of models/predictions.
# =============================================================================
X_final_train_raw_df = pd.concat([X_dev_raw_df, X_holdout_raw_df], axis=0).reset_index(drop=True)
y_final_train = np.concatenate([y_dev, y_holdout], axis=0)

final_pipe = None
final_model_tag = None
final_model_config = None

# Rebuild the final pipeline with robust hyperparameters and train on all data.
if final_choice == "LinearRegression":
    final_pipe = build_preprocessor_and_model(LinearRegression(), outlier_k=3.0)
    final_model_tag = "LinearRegression"
    final_model_config = {"model": "LinearRegression", "outlier_k": 3.0}

elif final_choice == "ElasticNet":
    alpha = _robust_param_from_folds(model_results["ElasticNet"]["best_params"], "model__alpha", agg="median")
    l1_ratio = _robust_param_from_folds(model_results["ElasticNet"]["best_params"], "model__l1_ratio", agg="median")
    final_pipe = build_preprocessor_and_model(
        ElasticNet(alpha=float(alpha), l1_ratio=float(l1_ratio), max_iter=50000, random_state=RANDOM_STATE),
        outlier_k=3.0
    )
    final_model_tag = f"ElasticNet(alpha={alpha}, l1_ratio={l1_ratio})"
    final_model_config = {"model": "ElasticNet", "alpha": float(alpha), "l1_ratio": float(l1_ratio), "outlier_k": 3.0, "random_state": RANDOM_STATE}

elif final_choice == "Lasso":
    alpha = _robust_param_from_folds(model_results["Lasso"]["best_params"], "model__alpha", agg="median")
    final_pipe = build_preprocessor_and_model(
        Lasso(alpha=float(alpha), max_iter=50000, random_state=RANDOM_STATE),
        outlier_k=3.0
    )
    final_model_tag = f"Lasso(alpha={alpha})"
    final_model_config = {"model": "Lasso", "alpha": float(alpha), "outlier_k": 3.0, "random_state": RANDOM_STATE}

elif final_choice == "GradientBoosting":
    bp = model_results["GradientBoosting"]["best_params"]
    bp_mode = pd.Series([str(d) for d in bp]).mode().iloc[0]
    best_params = eval(bp_mode)
    params = {k.replace("model__", ""): v for k, v in best_params.items()}
    final_pipe = build_preprocessor_and_model(
        GradientBoostingRegressor(random_state=RANDOM_STATE, **params),
        outlier_k=3.0
    )
    final_model_tag = f"GradientBoosting({params})"
    final_model_config = {"model": "GradientBoostingRegressor", **params, "outlier_k": 3.0, "random_state": RANDOM_STATE}

elif final_choice == "XGBoost":
    from xgboost import XGBRegressor
    bp = model_results["XGBoost"]["best_params"]
    bp_mode = pd.Series([str(d) for d in bp]).mode().iloc[0]
    best_params = eval(bp_mode)
    params = {k.replace("model__", ""): v for k, v in best_params.items()}
    final_pipe = build_preprocessor_and_model(
        XGBRegressor(
            objective="reg:squarederror",
            random_state=RANDOM_STATE,
            tree_method="hist",
            n_jobs=-1,
            **params
        ),
        outlier_k=3.0
    )
    final_model_tag = f"XGBoost({params})"
    final_model_config = {"model": "XGBRegressor", "objective": "reg:squarederror", "tree_method": "hist", "n_jobs": -1, **params, "outlier_k": 3.0, "random_state": RANDOM_STATE}

else:
    raise ValueError(f"Unknown final_choice: {final_choice}")

# Train final model and generate submission predictions (still in log1p space).
final_pipe.fit(X_final_train_raw_df, y_final_train)
submission_pred_log1p = final_pipe.predict(X_kaggle_test_raw_df)

print(f"[Final model for submission] {final_model_tag} | config={final_model_config}")
print("[Kaggle test] Predicting Kaggle test ONCE for submission output.")


# =============================================================================
# Visualization: Final Model Performance
# - Check fit on training data (Actual vs Predicted).
# - Compare distribution of predictions on Test set vs Actuals on Train set.
# =============================================================================
print("\n=== Visualizing Final Model Performance ===")
# Predict on the full training set to see fit
y_train_pred_log1p = final_pipe.predict(X_final_train_raw_df)

# Convert back to original scale for plotting
y_train_actual = np.expm1(y_final_train)
y_train_pred = np.expm1(y_train_pred_log1p)
y_test_pred = np.expm1(submission_pred_log1p)

plt.figure(figsize=(14, 6))

# 1. Actual vs Predicted (Train)
plt.subplot(1, 2, 1)
plt.scatter(y_train_actual, y_train_pred, alpha=0.5, s=10, color='blue', label='Train Data')
# Perfect prediction line
min_val = min(y_train_actual.min(), y_train_pred.min())
max_val = max(y_train_actual.max(), y_train_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
plt.title(f"Final Model: Actual vs Predicted (Train Set)\nRMSE (log1p): {kaggle_rmse_log1p(y_final_train, y_train_pred_log1p):.5f}")
plt.xlabel("Actual SalePrice")
plt.ylabel("Predicted SalePrice")
plt.legend()
plt.grid(True, alpha=0.3)

# 2. Distribution Comparison (Train vs Test Predictions)
plt.subplot(1, 2, 2)
sns.kdeplot(y_train_actual, label='Train Actual', fill=True, alpha=0.3, color='blue')
sns.kdeplot(y_test_pred, label='Test Predicted', fill=True, alpha=0.3, color='orange')
plt.title("Distribution Comparison: Train Actual vs Test Predicted")
plt.xlabel("SalePrice")
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()


# =============================================================================
# 8) Submission writer (+ metadata)
# - Invert the target transform (expm1) to return to SalePrice space.
# - Validate prediction length, finiteness, and non-negativity.
# - Write submission.csv and a sidecar JSON metadata file describing the run.
# =============================================================================
TARGET_TRANSFORM = "log1p"
INVERSE_TARGET_TRANSFORM = "expm1" if TARGET_TRANSFORM == "log1p" else None

submission_pred_log1p = np.asarray(submission_pred_log1p, dtype=float).reshape(-1)
if submission_pred_log1p.shape[0] != X_kaggle_test_raw_df.shape[0]:
    raise ValueError(
        f"Prediction length mismatch: got {submission_pred_log1p.shape[0]} preds, "
        f"expected {X_kaggle_test_raw_df.shape[0]} (test rows)."
    )

# Convert predictions back to original SalePrice scale for Kaggle submission.
if TARGET_TRANSFORM == "log1p":
    submission_pred = np.expm1(submission_pred_log1p)
else:
    submission_pred = submission_pred_log1p

# Final safety checks: numeric sanity and non-negative house prices.
if not np.all(np.isfinite(submission_pred)):
    raise ValueError("Non-finite values found in submission predictions after inverse transform.")
submission_pred = np.clip(submission_pred, a_min=0.0, a_max=None)

# Build the Kaggle submission DataFrame with required columns.
submission = pd.DataFrame({"Id": test_Id, "SalePrice": submission_pred})
if submission.shape != (X_kaggle_test_raw_df.shape[0], 2):
    raise ValueError(
        f"Submission DataFrame has wrong shape: {submission.shape}, "
        f"expected {(X_kaggle_test_raw_df.shape[0], 2)}"
    )

# Write submission CSV to disk.
sub_path = os.path.join(DATA_DIR, "submission.csv")
submission.to_csv(sub_path, index=False)

# Persist run metadata for traceability (model choice, params, dataset sizes).
meta = {
    "final_model_tag": final_model_tag,
    "final_model_config": final_model_config,
    "target_transform": TARGET_TRANSFORM,
    "inverse_target_transform": INVERSE_TARGET_TRANSFORM,
    "train_rows_used": int(X_final_train_raw_df.shape[0]),
    "test_rows_predicted": int(X_kaggle_test_raw_df.shape[0]),
}
meta_path = os.path.join(DATA_DIR, "submission_metadata.json")
try:
    import json
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
except Exception as e:
    print(f"WARNING: Could not write metadata file: {e}")

print(f"[Submission written] {sub_path}")
print(f"[Submission metadata] {meta_path}")

# Appendix (manual / non-execution):
# - Kaggle submission command (run manually once):
# !kaggle competitions submit -c house-prices-advanced-regression-techniques -f data/submission.csv -m "Pipeline: DEV-CV + holdout sanity + final fit on all train, log1p target"
