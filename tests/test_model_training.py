import numpy as np
import pytest
from omegaconf import OmegaConf

def test_build_training_pipeline_returns_pipeline():
    # Import locally to keep test lightweight if module structure changes
    from house_prices_mlops.pipeline import build_training_pipeline

    cfg = OmegaConf.create({
        "preprocessing": {"scaler": "StandardScaler"},
        "model": {"type": "ElasticNet", "params": {"alpha": 0.1, "l1_ratio": 0.5}},
        "training": {"dry_run": False}
    })

    pipeline = build_training_pipeline(cfg)
    from sklearn.pipeline import Pipeline
    assert isinstance(pipeline, Pipeline)

def test_run_training_dry_run_does_not_call_fit(monkeypatch):
    # Import the training routine and create a small synthetic dataset
    from house_prices_mlops.training import run_training

    cfg = OmegaConf.create({"training": {"dry_run": True}})
    X = np.random.randn(20, 4)
    y = X @ np.array([1.0, -0.5, 0.3, 0.2]) + np.random.randn(20)

    # Build a simple pipeline with a scaler and a model
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import ElasticNet
    pipeline = Pipeline([("scaler", StandardScaler()), ("model", ElasticNet())])

    # Track whether fit gets called
    call_log = {"fit_called": False}
    def fake_fit(self, X_, y_):
        call_log["fit_called"] = True
        return self

    # Patch the Pipeline.fit method to detect if it's called
    monkeypatch.setattr(Pipeline, "fit", fake_fit, raising=False)

    run_training(pipeline, X, y, cfg)

    # In a dry run, fit should not be invoked
    assert not call_log["fit_called"]