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
