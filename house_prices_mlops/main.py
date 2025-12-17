import hydra
from omegaconf import DictConfig
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, KFold, GridSearchCV
from sklearn.linear_model import LinearRegression, Lasso, ElasticNet
from sklearn.ensemble import GradientBoostingRegressor
from house_prices_mlops.data_loading import kaggle_setup_and_download, load_house_prices
from house_prices_mlops.utils import set_global_seed, kaggle_rmse_log1p, report_kaggle_metric
from house_prices_mlops.preprocessing import build_preprocessor_and_model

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
            print(f"XGBoost enabled but not installed: {e}. Disabling XGBoost.")
            enable_xgb = False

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

        # ---- LinearRegression baseline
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
        msg = f"[CV fold {fold}/{n_splits}] LinearRegression KaggleRMSE(log1p)={rmse:.5f}"

        # ---- ElasticNet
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

        # ---- Lasso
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

        # ---- GradientBoostingRegressor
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

        # ---- XGBoost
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

        print(msg)

    # Aggregate CV performance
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

def _robust_param_from_folds(best_params_list, key, agg="median"):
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

import argparse
from omegaconf import OmegaConf

# ... imports ...

# Remove @hydra.main decorator
def main(cfg: DictConfig):
    print(f"Running with config: {cfg}")
    
    # Setup
    GLOBAL_SEED = 42
    set_global_seed(GLOBAL_SEED)

    
    # Data Loading
    # Ensure data exists
    if not os.path.exists(cfg.data.raw.train):
        print(f"Data not found at {cfg.data.raw.train}. Attempting download...")
        kaggle_setup_and_download("house-prices-advanced-regression-techniques", cfg.data.root)
    
    # Load data using config paths
    print(f"Loading data from {cfg.data.raw.train} and {cfg.data.raw.test}")
    train_data = pd.read_csv(cfg.data.raw.train)
    test_data = pd.read_csv(cfg.data.raw.test)
    
    train_data = train_data.copy()
    train_data["SalePrice"] = np.log1p(train_data["SalePrice"])
    
    target_col = "SalePrice"
    X_full_raw_df = train_data.drop(columns=[target_col]).copy()
    y_full = train_data[target_col].to_numpy(dtype=float)
    X_kaggle_test_raw_df = test_data.copy()
    test_Id = test_data["Id"].tolist()
    
    # Split
    HOLDOUT_SIZE = 0.15
    X_dev_raw_df, X_holdout_raw_df, y_dev, y_holdout = train_test_split(
        X_full_raw_df,
        y_full,
        test_size=HOLDOUT_SIZE,
        random_state=GLOBAL_SEED,
    )
    
    print("=== Data separation ===")
    print(f"Full Kaggle train: {X_full_raw_df.shape[0]} rows")
    print(f"Dev (for CV folds): {X_dev_raw_df.shape[0]} rows")
    print(f"Hold-out validation: {X_holdout_raw_df.shape[0]} rows")
    print(f"Kaggle test: {X_kaggle_test_raw_df.shape[0]} rows")
    
    # Evaluation
    model_results, model_summary_df = evaluate_model_hierarchy_kfold_cv(
        X_dev_raw_df,
        y_dev,
        n_splits=3,
        random_state=GLOBAL_SEED,
        outlier_k=3.0,
        enable_elasticnet=True,
        enable_lasso=True,
        enable_gbr=True,
        enable_xgb=True,
    )
    
    print("\n=== Modeling Hierarchy CV Summary on DEV ===")
    print(model_summary_df)
    
    # Selection
    DEFAULT_FINAL_MODEL = "LinearRegression"
    final_choice = DEFAULT_FINAL_MODEL

    if not model_summary_df.empty:
        lr_rows = model_summary_df[model_summary_df["model"] == "LinearRegression"]
        if not lr_rows.empty:
            lr_rmse = float(lr_rows["kaggle_rmse_log1p_mean"].iloc[0])
            best_model_name = str(model_summary_df.iloc[0]["model"])
            best_rmse = float(model_summary_df.iloc[0]["kaggle_rmse_log1p_mean"])

            IMPROVEMENT_THRESHOLD = 0.002
            if best_model_name != "LinearRegression" and (lr_rmse - best_rmse) > IMPROVEMENT_THRESHOLD:
                final_choice = best_model_name
        else:
             final_choice = str(model_summary_df.iloc[0]["model"])

    print(f"\n[Final selection] Chosen='{final_choice}'")
    
    # Final Fit & Submission
    X_final_train_raw_df = pd.concat([X_dev_raw_df, X_holdout_raw_df], axis=0).reset_index(drop=True)
    y_final_train = np.concatenate([y_dev, y_holdout], axis=0)
    
    final_pipe = None
    final_model_tag = None
    
    if final_choice == "LinearRegression":
        final_pipe = build_preprocessor_and_model(LinearRegression(), outlier_k=3.0)
        final_model_tag = "LinearRegression"
    elif final_choice == "ElasticNet":
        alpha = _robust_param_from_folds(model_results["ElasticNet"]["best_params"], "model__alpha")
        l1_ratio = _robust_param_from_folds(model_results["ElasticNet"]["best_params"], "model__l1_ratio")
        final_pipe = build_preprocessor_and_model(
            ElasticNet(alpha=float(alpha), l1_ratio=float(l1_ratio), max_iter=50000, random_state=GLOBAL_SEED),
            outlier_k=3.0
        )
        final_model_tag = f"ElasticNet(alpha={alpha}, l1_ratio={l1_ratio})"
    elif final_choice == "Lasso":
        alpha = _robust_param_from_folds(model_results["Lasso"]["best_params"], "model__alpha")
        final_pipe = build_preprocessor_and_model(
            Lasso(alpha=float(alpha), max_iter=50000, random_state=GLOBAL_SEED),
            outlier_k=3.0
        )
        final_model_tag = f"Lasso(alpha={alpha})"
    elif final_choice == "GradientBoosting":
        bp = model_results["GradientBoosting"]["best_params"]
        bp_mode = pd.Series([str(d) for d in bp]).mode().iloc[0]
        best_params = eval(bp_mode)
        params = {k.replace("model__", ""): v for k, v in best_params.items()}
        final_pipe = build_preprocessor_and_model(
            GradientBoostingRegressor(random_state=GLOBAL_SEED, **params),
            outlier_k=3.0
        )
        final_model_tag = f"GradientBoosting({params})"
    elif final_choice == "XGBoost":
        from xgboost import XGBRegressor
        bp = model_results["XGBoost"]["best_params"]
        bp_mode = pd.Series([str(d) for d in bp]).mode().iloc[0]
        best_params = eval(bp_mode)
        params = {k.replace("model__", ""): v for k, v in best_params.items()}
        final_pipe = build_preprocessor_and_model(
            XGBRegressor(
                objective="reg:squarederror",
                random_state=GLOBAL_SEED,
                tree_method="hist",
                n_jobs=-1,
                **params
            ),
            outlier_k=3.0
        )
        final_model_tag = f"XGBoost({params})"
        
    final_pipe.fit(X_final_train_raw_df, y_final_train)
    submission_pred_log1p = final_pipe.predict(X_kaggle_test_raw_df)
    
    print(f"[Final model] {final_model_tag}")
    
    # Submission
    submission_pred = np.expm1(submission_pred_log1p)
    submission_pred = np.clip(submission_pred, a_min=0.0, a_max=None)
    
    submission = pd.DataFrame({"Id": test_Id, "SalePrice": submission_pred})
    
    # Ensure artifacts dir exists
    os.makedirs(cfg.output.artifacts_dir, exist_ok=True)
    sub_path = os.path.join(cfg.output.artifacts_dir, "submission.csv")
    
    submission.to_csv(sub_path, index=False)
    print(f"[Submission written] {sub_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-dir", default="config")
    parser.add_argument("--config-name", default="default")
    args = parser.parse_args()
    
    config_path = os.path.join(args.config_dir, f"{args.config_name}.yaml")
    if not os.path.exists(config_path):
        # Fallback to default if not found, or raise error
        print(f"Config not found at {config_path}, trying default.yaml")
        config_path = os.path.join(args.config_dir, "default.yaml")
        
    cfg = OmegaConf.load(config_path)
    main(cfg)
