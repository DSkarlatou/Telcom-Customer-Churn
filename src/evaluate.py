import warnings

from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from preprocess import (
    CATEGORICAL,
    DOC_DIR,
    NUMERIC,
    OVERALL_RATE,
    PLOTS_DIR,
    TARGET,
    df,
    eda,
    save_plot,
    saved_figures,
)
from train import X_test, lr_balanced, lr_baseline, records, y_test

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", None)
pd.set_option("display.precision", 3)
plt.rcParams["figure.dpi"] = 100

EVAL_PDF_PATH = DOC_DIR / "evaluation_plots.pdf"

# ==============================================================================
# EDA SUMMARY REFERENCE
# ==============================================================================
print("EDA Numeric columns:", NUMERIC)
print("EDA Categorical columns:", CATEGORICAL)
print(f"EDA Overall churn rate: {OVERALL_RATE:.1%}")
print(df[TARGET].value_counts())
print(eda.groupby(TARGET)[["tenure", "MonthlyCharges", "TotalCharges"]].mean())

# ==============================================================================
# MODEL EVALUATION & BASELINE COMPARISON
# ==============================================================================
models_to_eval = [
    ("Baseline_LogReg_Scaled", lr_baseline, "08_confusion_matrix_baseline.png"),
    ("Balanced_LogReg_Scaled", lr_balanced, "09_confusion_matrix_balanced.png"),
]

for name, model, cm_filename in models_to_eval:
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
    rec = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
    f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)

    print(f"\n--- {name} ---")
    print(f"Test Accuracy : {acc:.4f}")
    print(f"Churn Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")
    print(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No (0)", "Yes (1)"]).plot(
        ax=ax, cmap="Blues", colorbar=False
    )
    ax.set_title(f"Confusion Matrix — {name}")
    save_plot(fig, cm_filename)

    new_record = pd.DataFrame(
        [
            {
                "Methodology": name,
                "Accuracy": round(acc, 4),
                "F1_Churn": round(f1, 4),
            }
        ]
    )
    records = pd.concat([records, new_record], ignore_index=True)

print("\nComparison Table:")
print(records.to_string(index=False))

with PdfPages(EVAL_PDF_PATH) as pdf:
    for fig in saved_figures:
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

saved_figures.clear()
print(f"Saved evaluation plots to {PLOTS_DIR} and combined PDF to {EVAL_PDF_PATH}")