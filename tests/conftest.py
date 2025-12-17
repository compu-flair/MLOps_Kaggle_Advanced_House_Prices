"""
pytest fixtures for test data and config for the House Prices MLOps project.
Provides synthetic data generation, data splits, a scikit-learn pipeline
preprocessor + model, and lightweight config fixtures for tests.
"""
import os
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import LinearRegression  # fallback model if needed
from sklearn.impute import SimpleImputer  # in case tests require imputation
from omegaconf import OmegaConf


@pytest.fixture
def seed() -> int:
    return 42


@pytest.fixture
def df_house(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 120

    bedrooms = rng.integers(1, 7, size=n)
    bathrooms = rng.integers(1, 4, size=n)
    sqft_living = rng.integers(400, 4000, size=n)
    floors = rng.integers(1, 3, size=n)
    waterfront = rng.integers(0, 2, size=n)
    view = rng.integers(0, 5, size=n)
    zipcode = rng.choice(['98001', '98002', '98031', '98052'], size=n)
    condition = rng.integers(1, 5, size=n)
    grade = rng.integers(1, 12, size=n)
    yr_built = rng.integers(1950, 2020, size=n)
    yr_renovated = rng.integers(0, 2, size=n)

    df = pd.DataFrame(
        {
            'bedrooms': bedrooms,
            'bathrooms': bathrooms,
            'sqft_living': sqft_living,
            'floors': floors,
            'waterfront': waterfront,
            'view': view,
            'zipcode': zipcode,
            'condition': condition,
            'grade': grade,
            'yr_built': yr_built,
            'yr_renovated': yr_renovated,
        }
    )

    zipcode_bonus = {'98001': 12000, '98002': 5000, '98031': 8000, '98052': 0}
    df['zipcode_bonus'] = df['zipcode'].map(zipcode_bonus)

    df['price'] = (
        75000
        + df['sqft_living'] * 230
        + df['bedrooms'] * 14000
        + df['bathrooms'] * 8000
        + df['floors'] * 8000
        + df['grade'] * 6000
        + df['condition'] * 9000
        + df['view'] * 1500
        + df['zipcode_bonus']
        - (2021 - df['yr_built']) * 1200
        - (df['yr_renovated'] > 0).astype(int) * 5000
    ).astype(float)

    df = df.drop(columns=['zipcode_bonus'])
    return df


@pytest.fixture
def train_val_split(df_house: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    X = df_house.drop(columns=['price'])
    y = df_house['price']
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    return X_train, X_val, y_train, y_val


@pytest.fixture
def pipeline_model() -> Pipeline:
    numeric_features = [
        'bedrooms',
        'bathrooms',
        'sqft_living',
        'floors',
        'waterfront',
        'view',
        'yr_built',
        'yr_renovated',
        'grade',
        'condition',
    ]
    categorical_features = ['zipcode']

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )

    model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=2)

    clf = Pipeline(steps=[('preprocessor', preprocessor),
                         ('model', model)
                        ])
    return clf


@pytest.fixture
def trained_pipeline(pipeline_model: Pipeline, train_val_split: Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]) -> Dict:
    X_train, X_val, y_train, y_val = train_val_split
    clf = pipeline_model
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_val)
    rmse = mean_squared_error(y_val, y_pred, squared=False)
    return {
        'model': clf,
        'rmse': rmse,
        'X_val': X_val,
        'y_val': y_val,
        'y_pred': y_pred
    }


@pytest.fixture
def cfg() -> OmegaConf:
    cfg_dict = {
        'data': {
            'target': 'price',
            'test_size': 0.2,
            'seed': 42
        },
        'model': {
            'name': 'RandomForest',
            'params': {
                'n_estimators': 200,
                'random_state': 42
            }
        }
    }
    return OmegaConf.create(cfg_dict)


@pytest.fixture
def cfg_yaml_path(tmp_path) -> str:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        """
data:
  target: price
  test_size: 0.2
  seed: 42
model:
  name: RandomForest
  params:
    n_estimators: 200
    random_state: 42
"""
    )
    return str(cfg_path)


@pytest.fixture
def cfg_yaml(cfg_yaml_path: str) -> OmegaConf:
    return OmegaConf.load(cfg_yaml_path)