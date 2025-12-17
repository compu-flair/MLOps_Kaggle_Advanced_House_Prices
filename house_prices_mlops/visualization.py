## For reading online pages
import requests
## For displaying contents
from IPython.display import Markdown, display
## set the color themes of the figures
style = requests.get("https://compu-flair.com/notes/jupyter-color-style/raw").text
exec(style)


# =============================================================================
# - Lightweight inspection of dataset shapes and target distribution.
# =============================================================================
RUN_EDA = True

def run_eda(train_df: pd.DataFrame, test_df: pd.DataFrame, target: str = "SalePrice"):
    print("=== EDA: Shapes ===")
    print("Train:", train_df.shape, "| Test:", test_df.shape)

    print("\n=== EDA: Target distribution ===")
    if target in train_df.columns:
        sp = train_df[target].dropna()
        sp_raw = np.expm1(sp)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        sns.histplot(sp_raw, kde=True, ax=axes[0], bins=40)
        axes[0].set_title("SalePrice distribution (expm1 of stored target)")
        axes[0].set_xlabel("SalePrice")

        sns.histplot(sp, kde=True, ax=axes[1], bins=40)
        axes[1].set_title("log1p(SalePrice) distribution (stored target)")
        axes[1].set_xlabel("log1p(SalePrice)")
        plt.tight_layout()
        plt.show()

        print("\nTarget summary (SalePrice - expm1 of stored target):")
        print(sp_raw.describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]))

        print("\nTarget summary (log1p(SalePrice) - stored target):")
        print(sp.describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]))
    else:
        print(f"Target column '{target}' not found in train_df.")

if RUN_EDA:
    run_eda(train_data, test_data, target="SalePrice")


# =============================================================================
# Visualization: Final Model Performance
# - Check fit on training data (Actual vs Predicted).
# - Compare distribution of predictions on Test set vs Actuals on Train set.
# =============================================================================
print("\n=== Visualizing Final Model Performance ===")
# Predict on the full training set to see fit
y_train_pred_log1p = final_pipe.predict(X_final_train_raw_df)

# Convert back to original scale for plotting
y_train_actual = np.expm1(y_final_train)
y_train_pred = np.expm1(y_train_pred_log1p)
y_test_pred = np.expm1(submission_pred_log1p)

plt.figure(figsize=(14, 6))

# 1. Actual vs Predicted (Train)
plt.subplot(1, 2, 1)
plt.scatter(y_train_actual, y_train_pred, alpha=0.5, s=10, color='blue', label='Train Data')
# Perfect prediction line
min_val = min(y_train_actual.min(), y_train_pred.min())
max_val = max(y_train_actual.max(), y_train_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
plt.title(f"Final Model: Actual vs Predicted (Train Set)\nRMSE (log1p): {kaggle_rmse_log1p(y_final_train, y_train_pred_log1p):.5f}")
plt.xlabel("Actual SalePrice")
plt.ylabel("Predicted SalePrice")
plt.legend()
plt.grid(True, alpha=0.3)

# 2. Distribution Comparison (Train vs Test Predictions)
plt.subplot(1, 2, 2)
sns.kdeplot(y_train_actual, label='Train Actual', fill=True, alpha=0.3, color='blue')
sns.kdeplot(y_test_pred, label='Test Predicted', fill=True, alpha=0.3, color='orange')
plt.title("Distribution Comparison: Train Actual vs Test Predicted")
plt.xlabel("SalePrice")
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
