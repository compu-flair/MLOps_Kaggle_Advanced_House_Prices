import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline

# These imports assume the project exposes these transformers at this path.
from house_prices_mlops.preprocessing import TotalSFTransformer, AgeTransformer


def _to_dataframe(result, original_df, new_columns=None):
    # Normalizes transformer output to a DataFrame for assertions
    if isinstance(result, pd.DataFrame):
        return result
    else:
        cols = list(original_df.columns) + (new_columns if new_columns else [])
        return pd.DataFrame(result, columns=cols)


def test_total_sf_transformer_adds_total_feature():
    # Dataset with first and second floor square footage
    df = pd.DataFrame({
        '1stFlrSF': [500, 800, 1200],
        '2ndFlrSF': [200, 0, 400]
    })

    transformer = TotalSFTransformer(input_cols=['1stFlrSF', '2ndFlrSF'], output_col='TotalSF')
    result = transformer.fit_transform(df)
    out_df = _to_dataframe(result, df, new_columns=['TotalSF'])

    assert 'TotalSF' in out_df.columns, "TotalSF column was not created by TotalSFTransformer."
    expected = df['1stFlrSF'] + df['2ndFlrSF']
    np.testing.assert_array_equal(out_df['TotalSF'].to_numpy(), expected.to_numpy(),
                                  err_msg="TotalSF is not the sum of input SF features.")


def test_age_transformer_creates_house_age():
    # Dataset with YearBuilt
    df = pd.DataFrame({
        'YearBuilt': [2000, 2010, 1995]
    })

    transformer = AgeTransformer(year=2023, input_col='YearBuilt', output_col='HouseAge')
    result = transformer.fit_transform(df)
    out_df = _to_dataframe(result, df, new_columns=['HouseAge'])

    assert 'HouseAge' in out_df.columns, "HouseAge column was not created by AgeTransformer."
    expected = 2023 - df['YearBuilt']
    np.testing.assert_array_equal(out_df['HouseAge'].to_numpy(), expected.to_numpy(),
                                  err_msg="HouseAge is not correctly computed from YearBuilt.")


def test_preprocessing_transformers_integration():
    # End-to-end integration: apply TotalSF then AgeTransformer sequentially on the same dataframe
    df = pd.DataFrame({
        '1stFlrSF': [600, 750],
        '2ndFlrSF': [150, 200],
        'YearBuilt': [1998, 2008]
    })

    total_sf = TotalSFTransformer(input_cols=['1stFlrSF', '2ndFlrSF'], output_col='TotalSF')
    age_transform = AgeTransformer(year=2023, input_col='YearBuilt', output_col='HouseAge')

    # Apply TotalSFTransformer
    df_after_total = total_sf.fit_transform(df)
    df_after_total = _to_dataframe(df_after_total, df, new_columns=['TotalSF'])

    # Apply AgeTransformer on the transformed data
    df_final = age_transform.fit_transform(df_after_total)
    df_final = _to_dataframe(df_final, df_after_total, new_columns=['HouseAge'])

    assert 'TotalSF' in df_final.columns, "TotalSF should exist after integration."
    assert 'HouseAge' in df_final.columns, "HouseAge should exist after integration."
    # Basic sanity checks
    assert df_final['TotalSF'].dtype != 'object', "TotalSF should be numeric."
    assert df_final['HouseAge'].dtype != 'object', "HouseAge should be numeric."