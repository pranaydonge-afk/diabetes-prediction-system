import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score

# 1. Load dataset
DATA_PATH = os.path.join("data", "diabetes_prediction_dataset.csv")
df = pd.read_csv(DATA_PATH, low_memory=False)

# 2. Keep only the 8 valid feature columns + target (drops extra note columns)
FEATURE_COLS = [
    "gender",
    "age",
    "hypertension",
    "heart_disease",
    "smoking_history",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level",
]
TARGET_COL = "diabetes"

df = df[FEATURE_COLS + [TARGET_COL]].dropna()

X = df[FEATURE_COLS]
y = df[TARGET_COL].astype(int)

# 3. Stratified train-test split (essential due to ~8.5% positive class rate)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Preprocessing pipeline
categorical_features = ["gender", "smoking_history"]
numerical_features = [
    "age",
    "hypertension",
    "heart_disease",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level",
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            categorical_features,
        ),
        ("num", "passthrough", numerical_features),
    ]
)

# 5. Full Pipeline with Random Forest
rf_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=150,
                max_depth=12,
                min_samples_split=10,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ]
)

# 6. Train the model
print("Training Random Forest model...")
rf_pipeline.fit(X_train, y_train)

# 7. Evaluate performance
y_pred = rf_pipeline.predict(X_test)
y_prob = rf_pipeline.predict_proba(X_test)[:, 1]

print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"ROC-AUC Score: {roc_auc_score(y_test, y_prob):.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 8. Save the complete pipeline
os.makedirs("saved_models", exist_ok=True)
MODEL_PATH = os.path.join("saved_models", "diabetes_rf_pipeline.pkl")
joblib.dump(rf_pipeline, MODEL_PATH)
print(f"Model pipeline successfully saved to {MODEL_PATH}")
