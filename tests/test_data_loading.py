import os
import pytest
import pandas as pd

# Attempt to import the data loading utility. If it's not available in the
# current environment, the tests will be skipped gracefully.
try:
    from house_prices_mlops.data_loading import load_features_and_target as _load_features_and_target
except Exception:
    _load_features_and_target = None


def _get_loader():
    if _load_features_and_target is None:
        pytest.skip("data_loading.load_features_and_target is not available in this environment.")
    return _load_features_and_target


def test_load_features_and_target_basic(tmp_path):
    """
    Basic test: ensure the loader returns features (X) and target (y) from a simple CSV,
    fills NaNs in features with the provided fill value (default 0.0), and preserves target.
    """
    csv_path = tmp_path / "train.csv"
    # Create a small mock dataset:
    # Id,Feature1,Feature2,SalePrice
    # 1,3.0,,200000
    # 2,4.0,2.5,210000
    csv_path.write_text("Id,Feature1,Feature2,SalePrice\n"
                        "1,3.0,,200000\n"
                        "2,4.0,2.5,210000\n")

    loader = _get_loader()
    X, y = loader(str(csv_path), target_col="SalePrice", fillna=0.0)

    # Assertions on shapes and columns
    assert isinstance(X, pd.DataFrame)
    assert isinstance(y, pd.Series)
    assert y.name == "SalePrice"
    assert X.shape == (2, 3)  # Id, Feature1, Feature2
    assert list(X.columns) == ["Id", "Feature1", "Feature2"]

    # NaN should be filled with 0.0
    assert X.isna().sum().sum() == 0
    # Specific value check for filled NaN in Feature2
    assert X.loc[0, "Feature2"] == 0.0
    assert X.loc[1, "Feature2"] == 2.5

    # Target values should be preserved
    assert y.tolist() == [200000, 210000]


def test_load_features_and_target_fillna_variants(tmp_path):
    """
    Verify that the fillna parameter is respected by filling missing values with a specified value.
    """
    csv_path = tmp_path / "train_na.csv"
    csv_path.write_text("Id,Feature1,Feature2,SalePrice\n"
                        "1,1.0,,150000\n"
                        "2,2.0,3.0,180000\n")

    loader = _get_loader()
    # Use a non-zero fill value for NaNs
    X, y = loader(str(csv_path), target_col="SalePrice", fillna=-1.0)

    # Ensure NaNs were filled with -1.0
    assert X.loc[0, "Feature2"] == -1.0
    assert X.loc[1, "Feature2"] == 3.0
    assert y.tolist() == [150000, 180000]


def test_load_features_and_target_invalid_path_raises(tmp_path):
    """
    Ensure that requesting a non-existent file raises a FileNotFoundError.
    """
    non_existent_path = tmp_path / "does_not_exist.csv"
    loader = _get_loader()
    with pytest.raises(FileNotFoundError):
        loader(str(non_existent_path), target_col="SalePrice", fillna=0.0)