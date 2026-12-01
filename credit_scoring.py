import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

# 1. Load actual dataset
df = pd.read_csv("credit_scoring_dataset.csv")

print("DATASET LOADED SUCCESSFULLY!")
print("Dataset Shape:", df.shape)

# 2. Separate features and target
target = "creditworthy"

X = df.drop(columns=[target])
y = df[target]

# Convert target into numeric labels if needed
if not pd.api.types.is_numeric_dtype(y):
    encoder = LabelEncoder()
    y = pd.Series(encoder.fit_transform(y), index=y.index)

# Check target classes
if y.nunique() != 2:
    raise ValueError(
        "This code requires a binary creditworthy target. "
        f"Found classes: {y.unique()}"
    )

# Convert features to numeric
X = X.apply(pd.to_numeric, errors="coerce")

# Handle missing values if any
X = X.fillna(X.median())

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# 4. Create models
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ]),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )
}

results = []
trained_models = {}

# 5. Train and evaluate models
for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )
    auc = roc_auc_score(y_test, probabilities)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "ROC-AUC": auc
    })

    trained_models[name] = model

    print("\nClassification Report:")
    print(classification_report(
        y_test, predictions, zero_division=0
    ))

    # Confusion Matrix
    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions
    )
    plt.title(name + " - Confusion Matrix")
    plt.savefig(
        name.replace(" ", "_") + "_confusion_matrix.png"
    )
    plt.close()

    # ROC Curve
    RocCurveDisplay.from_predictions(
        y_test, probabilities
    )
    plt.title(name + " - ROC Curve")
    plt.savefig(
        name.replace(" ", "_") + "_roc_curve.png"
    )
    plt.close()

# 6. Compare model performance
results_df = pd.DataFrame(results)

print("\nMODEL PERFORMANCE COMPARISON")
print(results_df.to_string(index=False))

# 7. Select best model using ROC-AUC
best_name = results_df.loc[
    results_df["ROC-AUC"].idxmax(), "Model"
]

best_model = trained_models[best_name]

joblib.dump(best_model, "best_credit_model.pkl")

print("\nBest Model:", best_name)
print("Model saved successfully!")

# 8. Save performance results
results_df.to_csv("model_performance.csv", index=False)

print("\nAll project results saved successfully!")