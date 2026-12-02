"""
train_model.py  —  STEP 1 of the Streamlit deployment (run once).

This repeats EXACTLY the steps in our team notebook (Hotel_Reservations.ipynb):
  - drop Booking_ID, target = booking_status (Canceled = 1, Not_Canceled = 0)
  - fill missing values (mode for text, median for numbers)
  - one-hot encode with drop_first=True
  - 80/20 stratified split, random_state=0
  - RandomForestClassifier(n_estimators=100, random_state=0)
So the numbers printed here match the numbers in our slides.

Then it saves the two files the Streamlit app needs:
  - random_forest_model.pkl.gz  (the trained model, pickled then zipped)
  - data_info.pkl            (column order, dropdown options, slider ranges, scores)

Run it with:   python train_model.py
"""

import gzip
import pickle
import warnings
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")  # hide harmless pandas version warnings

HERE = Path(__file__).parent
DATA_FILE = HERE / "Hotel Reservations.csv"

# ---------------------------------------------------------------- 1. Load
df = pd.read_csv(DATA_FILE)
print("Rows:", df.shape[0], "| Columns:", df.shape[1])

# ---------------------------------------------------------------- 2. Prepare X and y (same as notebook)
X = df.drop(columns=["booking_status", "Booking_ID"])
y = df["booking_status"].map({"Not_Canceled": 0, "Canceled": 1})

X = X.copy()
for column in X.select_dtypes(include=["object"]).columns:
    X[column] = X[column].fillna(X[column].mode()[0])
for column in X.select_dtypes(exclude=["object"]).columns:
    X[column] = X[column].fillna(X[column].median())

categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
numeric_cols = X.select_dtypes(exclude=["object"]).columns.tolist()

X_encoded = pd.get_dummies(X, drop_first=True)

# ---------------------------------------------------------------- 3. Split (same as notebook)
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=0, stratify=y
)

# ---------------------------------------------------------------- 4. Train (same as notebook)
rf_model = RandomForestClassifier(n_estimators=100, random_state=0)
rf_model.fit(X_train, y_train)

# ---------------------------------------------------------------- 5. Evaluate
y_train_pred = rf_model.predict(X_train)
y_test_pred = rf_model.predict(X_test)
y_test_prob = rf_model.predict_proba(X_test)[:, 1]

scores = {
    "train_accuracy": accuracy_score(y_train, y_train_pred),
    "test_accuracy": accuracy_score(y_test, y_test_pred),
    "precision": precision_score(y_test, y_test_pred),
    "recall": recall_score(y_test, y_test_pred),
    "f1": f1_score(y_test, y_test_pred),
    "auc": roc_auc_score(y_test, y_test_prob),
}
cm = confusion_matrix(y_test, y_test_pred)
for k, v in scores.items():
    print(f"{k:15s} {v:.4f}")
print("Confusion matrix [[TN, FP], [FN, TP]]:\n", cm)

importance = (
    pd.Series(rf_model.feature_importances_, index=X_encoded.columns)
    .sort_values(ascending=False)
)

# ---------------------------------------------------------------- 6. Save for Streamlit
# A 100-tree forest is big (~60 MB), and GitHub's website only accepts files up to 25 MB.
# gzip shrinks it (like zipping a file) so it fits. The app un-zips it when it loads.
with gzip.open(HERE / "random_forest_model.pkl.gz", "wb", compresslevel=9) as f:
    pickle.dump(rf_model, f)

data_info = {
    "expected_columns": X_encoded.columns.tolist(),   # exact column order the model was trained on
    "categorical_columns": categorical_cols,
    "numeric_columns": numeric_cols,
    "categorical_options": {c: sorted(X[c].unique().tolist()) for c in categorical_cols},
    "numeric_ranges": {
        c: {"min": float(X[c].min()), "max": float(X[c].max()), "default": float(X[c].median())}
        for c in numeric_cols
    },
    "scores": scores,
    "confusion_matrix": cm.tolist(),
    # like the notebook's final chart: top 10 after leaving out arrival month and date
    "feature_importance": importance.drop(["arrival_month", "arrival_date"]).head(10).to_dict(),
    "n_rows": int(len(df)),
    "class_counts": df["booking_status"].value_counts().to_dict(),
}
with open(HERE / "data_info.pkl", "wb") as f:
    pickle.dump(data_info, f)

print("\nSaved random_forest_model.pkl.gz and data_info.pkl")
