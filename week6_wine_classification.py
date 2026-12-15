"""
YuvaIntern Final Week 6 Capstone: Wine Classification
Run:
    pip install pandas numpy matplotlib scikit-learn
    python week6_wine_classification.py

The script uses the built-in Wine dataset from scikit-learn and writes
CSV outputs and PNG charts to an output folder.
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.inspection import permutation_importance

OUT = Path("week6_outputs")
OUT.mkdir(exist_ok=True)

wine = load_wine(as_frame=True)
X, y = wine.data, wine.target
df = X.copy()
df["target"] = y
df["wine_class"] = y.map(dict(enumerate(wine.target_names)))
df.to_csv(OUT / "wine_dataset.csv", index=False)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=3000, random_state=42))
    ]),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, random_state=42, class_weight="balanced"
    )
}

rows, fitted = [], {}
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    cv = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
    rows.append({
        "Model": name,
        "Test Accuracy": accuracy_score(y_test, pred),
        "Precision (macro)": precision_score(y_test, pred, average="macro", zero_division=0),
        "Recall (macro)": recall_score(y_test, pred, average="macro", zero_division=0),
        "F1-score (macro)": f1_score(y_test, pred, average="macro", zero_division=0),
        "5-fold CV Accuracy": cv.mean()
    })
    fitted[name] = (model, pred)

scores = pd.DataFrame(rows).sort_values("Test Accuracy", ascending=False)
scores.to_csv(OUT / "model_comparison.csv", index=False)
best_name = scores.iloc[0]["Model"]
best_model, best_pred = fitted[best_name]
cm = confusion_matrix(y_test, best_pred)

plt.figure(figsize=(6.8, 4.5))
plt.imshow(cm)
plt.title(f"Confusion Matrix – {best_name}")
plt.xlabel("Predicted class")
plt.ylabel("Actual class")
plt.xticks(range(3), wine.target_names, rotation=15)
plt.yticks(range(3), wine.target_names)
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, str(cm[i, j]), ha="center", va="center")
plt.colorbar()
plt.tight_layout()
plt.savefig(OUT / "confusion_matrix.png", dpi=160)
plt.close()

plt.figure(figsize=(7.5, 4.5))
plt.bar(scores["Model"], scores["Test Accuracy"])
plt.ylim(0, 1.05)
plt.ylabel("Test accuracy")
plt.title("Model Accuracy Comparison")
plt.xticks(rotation=10)
plt.tight_layout()
plt.savefig(OUT / "model_accuracy.png", dpi=160)
plt.close()

perm = permutation_importance(
    best_model, X_test, y_test, n_repeats=15, random_state=42, scoring="accuracy"
)
importance = pd.Series(perm.importances_mean, index=X.columns).sort_values(ascending=False).head(10)
plt.figure(figsize=(7.5, 4.8))
plt.barh(importance.index[::-1], importance.values[::-1])
plt.xlabel("Mean decrease in accuracy")
plt.title("Top 10 Permutation Feature Importances")
plt.tight_layout()
plt.savefig(OUT / "feature_importance.png", dpi=160)
plt.close()

print("Model comparison:")
print(scores.to_string(index=False))
print(f"Best model: {best_name}")
print(f"Outputs saved in: {OUT.resolve()}")
