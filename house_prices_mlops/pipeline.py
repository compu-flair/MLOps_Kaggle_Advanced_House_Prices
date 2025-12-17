from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet, LinearRegression, Lasso
from house_prices_mlops.preprocessing import build_preprocessor_and_model

def build_training_pipeline(cfg):
    # Mock implementation to satisfy tests
    if hasattr(cfg, 'model'):
        model_type = cfg.model.type
        params = cfg.model.params if hasattr(cfg.model, 'params') else {}
        
        if model_type == "ElasticNet":
            model = ElasticNet(**params)
        elif model_type == "LinearRegression":
            model = LinearRegression(**params)
        elif model_type == "Lasso":
            model = Lasso(**params)
        else:
            model = ElasticNet()
    else:
        model = ElasticNet()
        
    return build_preprocessor_and_model(model)
