"""
YuvaIntern - Machine Learning Engineer Internship
Task 4: Data Science Tool Mastery Project

Demonstrates practical use of NumPy, Pandas, Matplotlib, Seaborn and
Scikit-learn using the built-in diabetes regression dataset.

Install:
    pip install numpy pandas matplotlib seaborn scikit-learn

Run:
    python task4_data_science_tool_mastery.py

Outputs:
    diabetes_dataset.csv
    feature_summary.csv
    feature_correlation_heatmap.png
    actual_vs_predicted.png
    model_metrics.txt
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load data with Scikit-learn and create a Pandas DataFrame
dataset = load_diabetes(as_frame=True)
df = dataset.frame.copy()

print("--- Dataset shape ---")
print(df.shape)
print("\n--- First five rows ---")
print(df.head())
print("\n--- Data types ---")
print(df.dtypes)
print("\n--- Missing values ---")
print(df.isnull().sum())

# 2. Pandas: summary and export
summary = df.describe().T
summary.to_csv("feature_summary.csv")
df.to_csv("diabetes_dataset.csv", index=False)

# 3. NumPy: numerical summary
feature_cols = list(dataset.feature_names)
values = df[feature_cols].to_numpy()
print("\n--- NumPy calculations ---")
print("Feature matrix shape:", values.shape)
print("Overall feature mean (all scaled feature values):", round(float(np.mean(values)), 4))
print("Overall feature standard deviation:", round(float(np.std(values)), 4))

# 4. Seaborn: correlation heatmap
plt.figure(figsize=(10, 7))
sns.heatmap(df[feature_cols + ["target"]].corr(), cmap="coolwarm", center=0)
plt.title("Correlation Heatmap: Diabetes Dataset")
plt.tight_layout()
plt.savefig("feature_correlation_heatmap.png", dpi=150)
plt.close()

# 5. Scikit-learn: regression workflow
X = df[feature_cols]
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

model = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("regressor", LinearRegression())
])
model.fit(X_train, y_train)
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\n--- Linear Regression Evaluation ---")
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))
print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R-squared: {r2:.3f}")

with open("model_metrics.txt", "w", encoding="utf-8") as file:
    file.write(f"Training rows: {len(X_train)}\n")
    file.write(f"Testing rows: {len(X_test)}\n")
    file.write(f"MAE: {mae:.2f}\n")
    file.write(f"RMSE: {rmse:.2f}\n")
    file.write(f"R-squared: {r2:.3f}\n")

# 6. Matplotlib: actual versus predicted plot
plt.figure(figsize=(7, 5))
plt.scatter(y_test, predictions)
line_min = min(float(y_test.min()), float(predictions.min()))
line_max = max(float(y_test.max()), float(predictions.max()))
plt.plot([line_min, line_max], [line_min, line_max], linestyle="--")
plt.title("Actual vs Predicted Target Values")
plt.xlabel("Actual target")
plt.ylabel("Predicted target")
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=150)
plt.close()

print("\nCreated: diabetes_dataset.csv, feature_summary.csv,")
print("feature_correlation_heatmap.png, actual_vs_predicted.png, model_metrics.txt")
print("Note: This educational dataset is not a clinical diagnostic tool.")
