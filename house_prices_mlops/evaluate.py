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
