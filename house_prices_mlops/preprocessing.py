import os, zipfile, warnings, random, sys, platform
import numpy as np
import pandas as pd

import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.linear_model import LinearRegression, Lasso, ElasticNet
from sklearn.ensemble import GradientBoostingRegressor

warnings.filterwarnings("ignore")



class TotalSFTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, input_cols=None, output_col='TotalSF'):
        self.input_cols = input_cols
        self.output_col = output_col

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if isinstance(X, pd.DataFrame):
            # Simple sum of two columns as per test expectation
            if self.input_cols and len(self.input_cols) >= 2:
                X[self.output_col] = X[self.input_cols[0]] + X[self.input_cols[1]]
        return X

class AgeTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, year=2023, input_col='YearBuilt', output_col='HouseAge'):
        self.year = year
        self.input_col = input_col
        self.output_col = output_col

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if isinstance(X, pd.DataFrame) and self.input_col in X.columns:
            X[self.output_col] = self.year - X[self.input_col]
        return X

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
