def run_training(pipeline, X, y, cfg):
    if cfg.training.dry_run:
        return
    pipeline.fit(X, y)
