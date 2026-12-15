"""
YuvaIntern - Machine Learning Engineer Internship
Task 3: Real-World Dataset Analysis Project

Dataset: Iris flower dataset (150 observations, 4 numeric measurements, 3 species).
Source: UCI Machine Learning Repository; also distributed with scikit-learn.

Install:
    pip install pandas numpy matplotlib seaborn scikit-learn

Run:
    python task3_iris_dataset_analysis.py

The script saves:
    iris_dataset.csv
    iris_summary_statistics.csv
    iris_species_count.png
    iris_feature_scatter.png
    iris_correlation_heatmap.png
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# 1. Load the real-world Iris dataset
iris = load_iris(as_frame=True)
df = iris.frame.copy()
df = df.rename(columns={
    "sepal length (cm)": "sepal_length_cm",
    "sepal width (cm)": "sepal_width_cm",
    "petal length (cm)": "petal_length_cm",
    "petal width (cm)": "petal_width_cm",
    "target": "species_id"
})
df["species"] = df["species_id"].map(dict(enumerate(iris.target_names)))

print("--- Dataset preview ---")
print(df.head())
print("\n--- Shape ---")
print(df.shape)
print("\n--- Data types ---")
print(df.dtypes)
print("\n--- Missing values ---")
print(df.isnull().sum())

# 2. Data quality checks and preprocessing
# Remove exact duplicate rows if any are present.
duplicate_count = int(df.duplicated().sum())
print("\nDuplicate rows found:", duplicate_count)
df = df.drop_duplicates().copy()

# Convert measurement columns to numeric; invalid values would become NaN.
feature_cols = [
    "sepal_length_cm", "sepal_width_cm",
    "petal_length_cm", "petal_width_cm"
]
for col in feature_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Fill any missing numeric values with the column median.
# The standard Iris dataset has no missing values, so this is a safe
# preprocessing demonstration and does not change its measurements.
for col in feature_cols:
    df[col] = df[col].fillna(df[col].median())

df["species"] = df["species"].fillna("Unknown")

print("\n--- Missing values after preprocessing ---")
print(df.isnull().sum())

# 3. Exploratory Data Analysis (EDA)
print("\n--- Descriptive statistics ---")
summary = df[feature_cols].describe()
print(summary)
summary.to_csv("iris_summary_statistics.csv")

print("\n--- Species counts ---")
print(df["species"].value_counts())

print("\n--- Mean measurements by species ---")
print(df.groupby("species")[feature_cols].mean().round(2))

# 4. Save cleaned dataset
df.to_csv("iris_dataset.csv", index=False)

# 5. Visualisation 1: count of each species
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="species")
plt.title("Number of Iris Samples by Species")
plt.xlabel("Species")
plt.ylabel("Number of Samples")
plt.tight_layout()
plt.savefig("iris_species_count.png", dpi=150)
plt.close()

# 6. Visualisation 2: petal length vs petal width
plt.figure(figsize=(7, 5))
sns.scatterplot(
    data=df, x="petal_length_cm", y="petal_width_cm",
    hue="species", s=55
)
plt.title("Petal Length vs Petal Width by Species")
plt.xlabel("Petal length (cm)")
plt.ylabel("Petal width (cm)")
plt.tight_layout()
plt.savefig("iris_feature_scatter.png", dpi=150)
plt.close()

# 7. Visualisation 3: correlation heatmap
plt.figure(figsize=(7, 5))
sns.heatmap(df[feature_cols].corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Between Iris Measurements")
plt.tight_layout()
plt.savefig("iris_correlation_heatmap.png", dpi=150)
plt.close()

# 8. Key findings
species_means = df.groupby("species")[feature_cols].mean()
print("\n--- Key findings ---")
print("Rows after duplicate removal:", len(df))
print("Species represented:", sorted(df["species"].unique()))
print("Strongest feature relationship (correlation matrix):")
corr = df[feature_cols].corr()
corr_pairs = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack()
print(corr_pairs.abs().sort_values(ascending=False).head(3))

print("\nAnalysis complete. CSV files and charts have been saved.")
