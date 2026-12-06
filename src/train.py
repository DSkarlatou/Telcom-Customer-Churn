import warnings

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from preprocess import (
    CATEGORICAL,
    MODELS_DIR,
    NUMERIC,
    OVERALL_RATE,
    SEED,
    TARGET,
    TEST_SIZE,
    df,
    eda,
)

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", None)
pd.set_option("display.precision", 3)

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
MAX_ITER = 2000

# ==============================================================================
# EDA SUMMARY REFERENCE
# ==============================================================================
print("EDA Numeric columns:", NUMERIC)
print("EDA Categorical columns:", CATEGORICAL)
print(f"EDA Overall churn rate: {OVERALL_RATE:.1%}")
print(eda[["tenure", "MonthlyCharges", "TotalCharges", "churn_flag"]].describe())
print(df.info())
print(df.isna().sum())

# ==============================================================================
# MODEL TRAINING SETUP & SPLIT
# ==============================================================================
records = pd.DataFrame(columns=["Methodology", "Accuracy", "F1_Churn"])

X = df.drop(columns=[TARGET])
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=SEED,
    shuffle=True,
    stratify=y,
)

numeric_present = [c for c in NUMERIC if c in X_train.columns]
preprocessor = ColumnTransformer(
    transformers=[("num", StandardScaler(), numeric_present)],
    remainder="passthrough",
)

# 1. Baseline Logistic Regression pipeline
lr_baseline = Pipeline(
    steps=[
        ("prep", preprocessor),
        ("model", LogisticRegression(max_iter=MAX_ITER, random_state=SEED)),
    ]
)
lr_baseline.fit(X_train, y_train)

BASELINE_MODEL_PATH = MODELS_DIR / "logistic_regression_baseline.pkl"
joblib.dump(lr_baseline, BASELINE_MODEL_PATH)
print("Saved baseline model to:", BASELINE_MODEL_PATH)

# 2. Balanced Logistic Regression comparison model (for churn class recall/F1)
lr_balanced = Pipeline(
    steps=[
        ("prep", preprocessor),
        (
            "model",
            LogisticRegression(
                max_iter=MAX_ITER,
                class_weight="balanced",
                random_state=SEED,
            ),
        ),
    ]
)
lr_balanced.fit(X_train, y_train)

BALANCED_MODEL_PATH = MODELS_DIR / "logistic_regression_balanced.pkl"
joblib.dump(lr_balanced, BALANCED_MODEL_PATH)
print("Saved balanced comparison model to:", BALANCED_MODEL_PATH)

# Keep `lr` aliased for backward compatibility
lr = lr_baseline