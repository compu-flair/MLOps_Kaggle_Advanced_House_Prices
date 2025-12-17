# =============================================================================
# Preprocessing + modeling pipeline
# - Define domain-aware mappings for ordinal features (quality/exposure/etc.).
# - Build custom sklearn transformers for:
#   * feature building (cleanups + engineered features)
#   * outlier capping
#   * dtype-based column selection
# - Provide a factory to assemble a full sklearn Pipeline that can be tuned via
#   GridSearchCV without leaking preprocessing across folds.
# =============================================================================

def get_official_ordinal_maps():
    # Map categorical quality/exposure scales to numeric order-preserving values.
    return {
        "ExterQual": {"Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
        "ExterCond": {"Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
        "HeatingQC": {"Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
        "KitchenQual": {"Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},

        "BsmtQual": {"NA": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
        "BsmtCond": {"NA": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
        "FireplaceQu": {"NA": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
        "GarageQual": {"NA": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
        "GarageCond": {"NA": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
        "PoolQC": {"NA": 0, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},

        "BsmtExposure": {"NA": 0, "No": 1, "Mn": 2, "Av": 3, "Gd": 4},
        "BsmtFinType1": {"NA": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6},
        "BsmtFinType2": {"NA": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6},

        "Functional": {"Sal": 1, "Sev": 2, "Maj2": 3, "Maj1": 4, "Mod": 5, "Min2": 6, "Min1": 7, "Typ": 8},

        "GarageFinish": {"NA": 0, "Unf": 1, "RFn": 2, "Fin": 3},

        "LotShape": {"IR3": 0, "IR2": 1, "IR1": 2, "Reg": 3},
        "LandContour": {"Low": 0, "HLS": 1, "Bnk": 2, "Lvl": 3},
        "LandSlope": {"Sev": 0, "Mod": 1, "Gtl": 2},

        "PavedDrive": {"N": 0, "P": 1, "Y": 2},
    }

class HousePriceFeatureBuilder(BaseEstimator, TransformerMixin):
    # Feature engineering transformer applied before imputation/encoding.
    def __init__(self, id_col="Id"):
        self.id_col = id_col
        self.ordinal_maps_ = get_official_ordinal_maps()
        self.ordinal_cols_ = list(self.ordinal_maps_.keys())

    def fit(self, X, y=None):
        # Stateless: all mappings are predefined, no fitting required.
        return self

    def transform(self, X):
        X = X.copy()

        # Drop row identifier to prevent leakage/overfitting to ordering.
        if self.id_col in X.columns:
            X = X.drop(columns=[self.id_col])

        # Treat MSSubClass as categorical (string labels) rather than numeric.
        if "MSSubClass" in X.columns:
            X["MSSubClass"] = X["MSSubClass"].replace({
                20: "SC20", 30: "SC30", 40: "SC40", 45: "SC45", 50: "SC50",
                60: "SC60", 70: "SC70", 75: "SC75", 80: "SC80", 85: "SC85",
                90: "SC90", 120: "SC120", 150: "SC150", 160: "SC160",
                180: "SC180", 190: "SC190",
            }).astype("object")

        # For "absence means NA" features, encode missing as explicit "NA".
        absence_categoricals = [
            "Alley", "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2",
            "FireplaceQu", "GarageType", "GarageFinish", "GarageQual", "GarageCond",
            "PoolQC", "Fence", "MiscFeature", "MasVnrType",
        ]
        for c in absence_categoricals:
            if c in X.columns:
                X[c] = X[c].fillna("NA")

        # Convert ordinal categorical features into ordered numeric scales.
        for col in self.ordinal_cols_:
            if col in X.columns:
                s = X[col].astype(str).fillna("NA")
                X[col] = s.map(self.ordinal_maps_[col]).fillna(-1).astype(int)

        # Drop time/sale-condition fields that are noisy or handled externally.
        drop_cols = []
        if "YrSold" in X.columns:
            drop_cols.append("YrSold")
        if "MoSold" in X.columns:
            drop_cols.append("MoSold")
        # Defensive: drop any already-onehot columns (if present).
        drop_cols += [c for c in X.columns if str(c).startswith("SaleCondition_")]
        if "SaleCondition" in X.columns:
            drop_cols.append("SaleCondition")
        if drop_cols:
            X = X.drop(columns=sorted(set(drop_cols)), errors="ignore")

        # Helper to safely coerce to numeric Series (preserving index).
        def _series(name, default=0.0):
            if name in X.columns:
                return pd.to_numeric(X[name], errors="coerce")
            return pd.Series(default, index=X.index, dtype=float)

        # Create engineered interaction features that often improve linear models.
        if all(c in X.columns for c in ["OverallQual", "OverallCond"]):
            X["OverallGrade"] = _series("OverallQual") * _series("OverallCond")

        if all(c in X.columns for c in ["GarageQual", "GarageCond"]):
            X["GarageGrade"] = _series("GarageQual") * _series("GarageCond")

        if all(c in X.columns for c in ["ExterQual", "ExterCond"]):
            X["ExterGrade"] = _series("ExterQual") * _series("ExterCond")

        if all(c in X.columns for c in ["KitchenAbvGr", "KitchenQual"]):
            X["KitchenScore"] = _series("KitchenAbvGr") * _series("KitchenQual")

        if all(c in X.columns for c in ["Fireplaces", "FireplaceQu"]):
            X["FireplaceScore"] = _series("Fireplaces") * _series("FireplaceQu")

        if all(c in X.columns for c in ["GarageArea", "GarageQual"]):
            X["GarageScore"] = _series("GarageArea") * _series("GarageQual")

        if all(c in X.columns for c in ["PoolArea", "PoolQC"]):
            X["PoolScore"] = _series("PoolArea") * _series("PoolQC")

        # Aggregate multiple bathroom counts into a single "effective baths" feature.
        bath_cols = ["BsmtFullBath", "BsmtHalfBath", "FullBath", "HalfBath"]
        if all(c in X.columns for c in bath_cols):
            X["TotalBath"] = (
                _series("BsmtFullBath").fillna(0)
                + 0.5 * _series("BsmtHalfBath").fillna(0)
                + _series("FullBath").fillna(0)
                + 0.5 * _series("HalfBath").fillna(0)
            )

        # Aggregate living + basement area into a single size feature.
        if all(c in X.columns for c in ["GrLivArea", "TotalBsmtSF"]):
            X["AllSF"] = _series("GrLivArea") + _series("TotalBsmtSF")

        # Total above-ground floor area.
        if all(c in X.columns for c in ["1stFlrSF", "2ndFlrSF"]):
            X["AllFlrsSF"] = _series("1stFlrSF") + _series("2ndFlrSF")

        # Total porch area across multiple porch-related fields.
        porch_cols = ["OpenPorchSF", "EnclosedPorch", "3SsnPorch", "ScreenPorch"]
        if all(c in X.columns for c in porch_cols):
            X["AllPorchSF"] = sum(_series(c).fillna(0) for c in porch_cols)

        # Proxy for bedroom "density" relative to room count and living area.
        if all(c in X.columns for c in ["GrLivArea", "BedroomAbvGr", "TotRmsAbvGrd"]):
            denom = _series("TotRmsAbvGrd").clip(lower=1)
            X["BedCntSize_Local"] = _series("GrLivArea") * _series("BedroomAbvGr") / denom

        # Basement usability adjustment: finished area weighted by exposure/quality.
        if all(c in X.columns for c in ["BsmtFinSF1", "BsmtExposure", "BsmtQual"]):
            X["BsmtLivableAdj"] = (
                _series("BsmtFinSF1").fillna(0)
                * _series("BsmtExposure").fillna(0)
                * _series("BsmtQual").fillna(0)
            )

        return X


class OutlierCapper(BaseEstimator, TransformerMixin):
    # Cap outliers via IQR bounds to reduce sensitivity of linear models.
    def __init__(self, cols=None, k: float = 3.0):
        self.cols = cols
        self.k = float(k)

    def fit(self, X, y=None):
        # Compute per-column clipping bounds using IQR (Q1 - k*IQR, Q3 + k*IQR).
        Xdf = pd.DataFrame(X).copy()
        self.cols_ = list(self.cols) if self.cols is not None else []
        self.bounds_ = {}

        for c in self.cols_:
            if c not in Xdf.columns:
                continue
            x = pd.to_numeric(Xdf[c], errors="coerce")
            q1, q3 = x.quantile(0.25), x.quantile(0.75)
            iqr = (q3 - q1) if (q3 - q1) != 0 else 1.0
            lo, hi = float(q1 - self.k * iqr), float(q3 + self.k * iqr)
            self.bounds_[c] = (lo, hi)
        return self

    def transform(self, X):
        # Apply the precomputed bounds (no data leakage when used inside CV).
        Xdf = pd.DataFrame(X).copy()
        for c, (lo, hi) in getattr(self, "bounds_", {}).items():
            if c in Xdf.columns:
                Xdf[c] = pd.to_numeric(Xdf[c], errors="coerce").clip(lower=lo, upper=hi)
        return Xdf


class DTypeSelector(BaseEstimator, TransformerMixin):
    # Utility transformer used by ColumnTransformer to select columns by dtype.
    def __init__(self, include):
        self.include = include
    def fit(self, X, y=None):
        self.columns_ = pd.DataFrame(X).select_dtypes(include=self.include).columns.tolist()
        return self
    def transform(self, X):
        Xdf = pd.DataFrame(X)
        return Xdf[self.columns_]


def build_preprocessor_and_model(model, *, outlier_k: float = 3.0):
    # Assemble a single end-to-end sklearn Pipeline:
    # 1) feature engineering
    # 2) outlier capping on selected numeric columns
    # 3) numeric imputation + categorical imputation + one-hot encoding
    # 4) scaling (helps linear models; generally OK for tree models too)
    # 5) estimator (LinearRegression/Lasso/ElasticNet/GBR/XGB)
    feature_builder = HousePriceFeatureBuilder(id_col="Id")

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    pre = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, make_column_selector(dtype_include=np.number)),
            ("cat", categorical_transformer, make_column_selector(dtype_include=object)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    # Columns chosen for robust outlier capping.
    outlier_cols = [
        "LotFrontage", "LotArea", "BsmtFinSF1", "TotalBsmtSF", "1stFlrSF", "WoodDeckSF",
        "EnclosedPorch", "MiscVal", "BsmtLivableAdj"
    ]

    pipe = Pipeline(steps=[
        ("features", feature_builder),
        ("outliers", OutlierCapper(cols=outlier_cols, k=outlier_k)),
        ("preprocess", pre),
        ("scale", StandardScaler(with_mean=True, with_std=True)),
        ("model", model),
    ])
    return pipe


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
