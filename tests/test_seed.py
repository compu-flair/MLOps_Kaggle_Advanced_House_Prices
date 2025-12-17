import numpy as np
import random
import pandas as pd
from sklearn.model_selection import train_test_split
from house_prices_mlops.utils import set_global_seed as seed_everything

def _dfs_equal(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return a.reset_index(drop=True).equals(b.reset_index(drop=True))

def test_seed_everything_reproducible_numpy_random_and_python_random():
    # Ensure numpy and Python's random are reproducible with the same seed
    seed_everything(123)

    a1 = np.random.rand(8)
    r1 = [random.random() for _ in range(8)]
    d1 = np.random.randint(0, 50, size=4)

    seed_everything(123)

    a2 = np.random.rand(8)
    r2 = [random.random() for _ in range(8)]
    d2 = np.random.randint(0, 50, size=4)

    assert np.allclose(a1, a2), "Numpy random numbers are not reproducible with the same seed"
    assert r1 == r2, "Python random numbers are not reproducible with the same seed"
    assert np.array_equal(d1, d2), "Numpy randint results are not reproducible with the same seed"

def test_seed_everything_deterministic_train_test_split():
    df = pd.DataFrame({
        "feature": range(60),
        "target": [i % 3 for i in range(60)]
    })

    # Use a fixed random_state for deterministic split
    seed_everything(7)
    X = df[["feature"]]
    y = df["target"]
    Xtrain1, Xtest1, ytrain1, ytest1 = train_test_split(X, y, test_size=0.2, random_state=7)

    seed_everything(7)
    Xtrain2, Xtest2, ytrain2, ytest2 = train_test_split(X, y, test_size=0.2, random_state=7)

    assert _dfs_equal(Xtrain1, Xtrain2), "Train splits differ across runs with same seed"
    assert _dfs_equal(Xtest1, Xtest2), "Test splits differ across runs with same seed"

    assert ytrain1.reset_index(drop=True).equals(ytrain2.reset_index(drop=True)), "Training targets differ across runs with same seed"
    assert ytest1.reset_index(drop=True).equals(ytest2.reset_index(drop=True)), "Test targets differ across runs with same seed"