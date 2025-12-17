# Architecture - MLOps for House Prices Prediction

## Purpose
This document describes the high-level MLOps architecture, component responsibilities, data flows, and governance for the House Prices Prediction project. It is intended to guide engineers, data scientists, and operators in building, validating, deploying, and monitoring an end-to-end machine learning system with reproducibility, reliability, and observability.

## System overview
The system orchestrates end-to-end machine learning from raw data to a production-grade model serving endpoint. It emphasizes data quality, feature engineering, model governance, automated pipelines, robust monitoring, and secure, auditable operations. The core data domain is house attributes (e.g., square footage, number of rooms, year built, neighborhood, etc.) used to predict sale prices.

High-level data flow (simplified):
- Data Sources (raw CSVs, external data) → Data Ingestion and Validation → Feature Store / Feature Engineering → Model Training and Evaluation → Model Registry (versions) → Deployment / Serving → Monitoring & Drift Detection → Retraining Triggers

ASCII data flow (simplified):
Data Sources → Ingestion / Validation → Feature Engineering → Training & Evaluation → Model Registry → Deployment → Serving
                        ↘                              ↗
                       Monitoring & Drift Detection

## Architectural layers and component responsibilities

### 1) Data Ingestion and Data Quality
- Responsibilities
  - Ingest raw data (train.csv, test.csv, and any external features) into a stable data lake or artifact store.
  - Capture data lineage and versioning (e.g., dataset 2025-01-v1).
  - Validate schema (columns, data types), basic quality checks (missingness, duplicates, invalid values), and licensing constraints.
  - Notify downstream components on data quality issues.
- Outputs
  - Validated raw datasets and feature-ready datasets for the next steps.
  - Data quality reports and lineage metadata.

### 2) Data Validation and Profiling
- Responsibilities
  - Profile datasets to understand distributions, correlations, and anomalies.
  - Enforce feature completeness and acceptable value ranges.
  - Integrate with a governance framework (e.g., Great Expectations) for reusable, testable data expectations.
- Outputs
  - Validation reports, flagged records, and contract tests that downstream stages can rely on.

### 3) Feature Store and Feature Engineering
- Responsibilities
  - Define, compute, and store features used for model training and inference (e.g., log-transformed features, one-hot encodings for categorical fields, interaction features).
  - Ensure features are consistent between training and serving (schema versioning, naming conventions).
  - Support feature discovery and lineage back to raw data.
- Outputs
  - Feature tables ready for training and low-latency feature retrieval for serving (as needed).
  - Feature metadata and versioning.

### 4) Data Preprocessing and Splitting
- Responsibilities
  - Apply consistent preprocessing across training and inference (scaling, encoding, handling missing values).
  - Create training, validation, and test splits with reproducible seeds and stratification where appropriate.
- Outputs
  - Processed training data, validation data, and test data (arrays or dataframes) ready for model training.

### 5) Model Training and Orchestration
- Responsibilities
  - Train models using configured algorithms (e.g., XGBoost, LightGBM, or other gradient boosting methods).
  - Manage hyperparameters and experiment configurations via Hydra-based config management.
  - Integrate with experiment tracking to record metrics, parameters, and artifacts.
  - Validate models against holdout data and predefined performance thresholds.
- Outputs
  - Trained model artifacts, training metrics, and versioned metadata.

### 6) Model Evaluation and Governance
- Responsibilities
  - Evaluate models with metrics aligned to business goals (e.g., RMSE, MAE, R-squared) and domain-specific considerations.
  - Perform bias and fairness checks where applicable (e.g., ensuring no unintended urban/rural or neighborhood bias).
  - Maintain a Model Registry with versioning, lineage, and approval status (stable/production candidate).
- Outputs
  - Evaluation reports, approved model versions, and deployment readiness signals.

### 7) Model Registry and Governance
- Responsibilities
  - Store model artifacts, associated metadata (parameters, training data version, feature set version), and governance state.
  - Support promotion/demotion workflows (e.g., candidate → staging → production) with traceability.
- Outputs
  - Production-ready model references and artifact accessibility for serving.

### 8) Deployment and Serving
- Responsibilities
  - Containerize the inference service (e.g., REST API) and deploy to a scalable environment (e.g., Kubernetes).
  - Provide low-latency predictions for incoming requests with versioned models.
  - Implement canary or blue/green deployment strategies to minimize risk.
- Outputs
  - Running model service endpoints, health checks, and request/latency metrics.

### 9) Observability, Monitoring, and Drift Detection
- Responsibilities
  - Monitor data drift, feature drift, and model performance in production.
  - Collect telemetry: input feature distributions, prediction distributions, latency, error rates.
  - Alert on anomalies or threshold breaches; support auto-retraining triggers.
- Outputs
  - Monitoring dashboards (Prometheus/Grafana or equivalent), alert rules, drift reports.

### 10) Pipelines, Orchestration, and CI/CD
- Responsibilities
  - Orchestrate end-to-end workflows (ingestion, validation, feature generation, training, evaluation, deployment).
  - Implement CI/CD for data and model artifacts: automated tests, reproducible environments, and versioned releases.
  - Centralize configuration management (via Hydra) and secret management.
- Outputs
  - Reproducible pipelines, execution logs, and automated deployment pipelines.

### 11) Security, Secrets, and Compliance
- Responsibilities
  - Manage access control, secrets (e.g., API keys, database credentials), and compliance requirements.
  - Ensure encrypted data at rest and in transit; audit trails for data and model changes.
- Outputs
  - Secure runtime environments, audit logs, and policy documents.

### 12) Data and Feature Catalog / Metadata Management
- Responsibilities
  - Maintain a catalog of datasets, features, models, and their versions.
  - Provide discoverability and governance for all artifacts.
- Outputs
  - Metadata store entries and lineage graphs.

## Data flow and lifecycle (end-to-end)

1) Data Sources
- House attributes, transaction data, external features (e.g., neighborhood stats).
- Raw files stored in a data lake.

2) Ingestion
- Ingest raw data with versioned snapshots.
- Basic schema validation and de-duplication.

3) Validation & Profiling
- Run data quality checks and feature-level validations.
- Generate profiling reports and expectations.

4) Feature Engineering / Feature Store
- Compute features; store in a central feature store with versioning.
- Ensure parity between training and inference pathways.

5) Preprocessing & Splitting
- Apply transformations; create train/validation/test splits.

6) Training & Evaluation
- Train models; evaluate against holdout sets; capture metrics and artifacts.

7) Model Registry
- Register models; annotate with metadata; promote to production candidate when ready.

8) Deployment & Serving
- Deploy containerized inference service; route traffic to production model.

9) Monitoring & Drift Detection
- Track input and prediction drift; monitor performance; trigger retraining if needed.

10) Retraining & Continuous Improvement
- On drift or scheduled cadence, retrain with updated data; compare with production; promote improvements.

## Interfaces, artifacts, and ownership

- Data sources and ingestion
  - Source systems, data engineers, and data platform team.
- Data validation and profiling
  - Data quality engineers; QA pipelines.
- Feature store and feature engineering
  - ML engineers; feature platform team.
- Model training and evaluation
  - ML research/data science team; experimentation harness.
- Model registry and governance
  - ML platform engineering; governance/compliance.
- Deployment and serving
  - DevOps, SRE, and platform teams; API consumers.
- Observability and monitoring
  - SRE/Platform; ML engineers.
- CI/CD and infrastructure
  - DevOps; platform engineers; security/compliance.

Key artifacts:
- Datasets: raw, validated, and feature-ready datasets with version tags.
- Features: feature definitions, schemas, and metadata stored in the feature store.
- Models: serialized artifacts with parameters, feature set version, and training data version.
- Deployments: container images, deployment manifests, and serving endpoints.
- Metrics and logs: evaluation metrics, drift reports, latency, error rates, and request traces.
- Configuration: Hydra-driven YAML configs for experiments, pipelines, and environments.
- Secrets and policies: access controls, encryption keys, and audit logs.

## Non-functional considerations

- Reproducibility
  - Version all data, features, models, and configurations. Use Hydra for centralized configs and pinned dependencies.
- Observability
  - End-to-end tracing, dashboards for data drift, feature drift, model performance, and deployment health.
- Reliability and fault tolerance
  - Idempotent pipeline stages, retries, and graceful error handling.
- Security and compliance
  - Least-privilege access, secrets management, data residency considerations, and audit trails.
- Scalability
  - Containerized services with horizontal scaling; autoscaling policies for serving and processing pipelines.
- Governance
  - Data contracts, validation expectations, and model lineage documented in the registry.

## Example technology choices (illustrative)

- Orchestration and pipelines: Apache Airflow or Prefect; ML workflow patterns.
- Config and experiment management: Hydra + OmegaConf.
- Feature store: Feast or a lightweight internal store.
- Model training: scikit-learn, XGBoost, LightGBM.
- Experiment tracking: MLflow or an equivalent lightweight tracker.
- Serving: FastAPI or Flask-based REST API; Docker + Kubernetes for deployment.
- Monitoring: Prometheus + Grafana; lineage and drift tooling.
- Data validation: Great Expectations.
- Secrets & secrets management: Vault or cloud provider secret manager.
- Data storage: centralized data lake (Parquet/CSV) and artifact storage (S3/GCS/Azure Blob).

## Domain-specific considerations for House Prices

- Features to emphasize
  - Numerical: square footage, number of rooms, number of bathrooms, year built, lot size, age of house, etc.
  - Categorical: neighborhood, house style, exterior material, condition, year renovated, etc.
  - Temporal: seasonality or year-specific effects if data spans multiple years.
- Data quality guardrails
  - Ensure plausible extreme values (e.g., price > 0, square footage > 0).
  - Validate neighborhood mappings and consistent categorical encoding across train/serve.
- Evaluation targets
  - RMSE and MAE on holdout/test sets; robust cross-validation to capture variability.
- Drift management
  - Monitor changes in input feature distributions and model drift after deployment.

## Quick reference diagram (ASCII)

Data Sources
      |
Ingestion & Validation
      |
Data Validation & Profiling
      |
Feature Store & Engineering
      |
Preprocessing & Train/Validate Split
      |
Model Training & Evaluation
      |
Model Registry (versions, approvals)
      |
Deployment & Serving
      |
Monitoring & Drift Detection
      |
Trigger Retraining (if needed)

This architecture provides a pragmatic, scalable blueprint for the House Prices Prediction project, balancing robust MLOps practices with domain-specific modeling needs. It supports reproducibility, governance, and reliable operation in production.