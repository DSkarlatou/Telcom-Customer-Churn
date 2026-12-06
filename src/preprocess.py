from pathlib import Path
import shutil
import warnings

import matplotlib

matplotlib.use("Agg")  # Prevent interactive plot windows from blocking execution

from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", None)
pd.set_option("display.precision", 3)
sns.set_theme(style="whitegrid", palette="Set2")
plt.rcParams["figure.dpi"] = 100

# ==============================================================================
# CONFIGURATION & DATA LOADING
# ==============================================================================
ROOT = Path.cwd()
while not (ROOT / "README.md").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent

DATA_DIR = ROOT / "data"
FILENAME = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
RAW_PATH = DATA_DIR / FILENAME
CLEAN_PATH = DATA_DIR / "telco_churn_clean.csv"
MODELS_DIR = ROOT / "models"
DOC_DIR = ROOT / "documentation"
PLOTS_DIR = DOC_DIR / "plots"
EDA_PDF_PATH = DOC_DIR / "eda_plots.pdf"
KAGGLE_DATASET = "blastchar/telco-customer-churn"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Churn"
ID_COLUMN = "customerID"
ADDONS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]
SERVICE_NO_MAP = {
    "No internet service": "No",
    "No phone service": "No",
}
BINARY_MAP = {
    "No": 0,
    "Yes": 1,
    "Male": 0,
    "Female": 1,
}

SEED = 42
TEST_SIZE = 0.2

saved_figures = []


def save_plot(fig, filename: str):
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / filename, dpi=150, bbox_inches="tight")
    saved_figures.append(fig)


if not RAW_PATH.exists():
    import kagglehub

    cache_dir = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(cache_dir / FILENAME, RAW_PATH)
    print("Downloaded from Kaggle")

df_raw = pd.read_csv(RAW_PATH)

print("Loaded from:", RAW_PATH)
print("Shape:", df_raw.shape)
print(df_raw.head())
df_raw.info()

# ==============================================================================
# EXPLORATORY DATA ANALYSIS (EDA) & SERVICE CONSISTENCY CHECKS
# ==============================================================================
print("Missing values (NaN):", df_raw.isna().sum().sum())
print(df_raw.isna().sum())
print(df_raw.describe())

print("Duplicate rows:", df_raw.duplicated().sum())
print("Duplicate customerIDs:", df_raw[ID_COLUMN].duplicated().sum())
print(
    "Duplicate rows ignoring customerID:",
    df_raw.drop(columns=ID_COLUMN).duplicated().sum(),
)

print(df_raw[df_raw["MultipleLines"] == "No phone service"].index)
print(
    set(df_raw[df_raw["MultipleLines"] == "No phone service"].index)
    == set(df_raw[df_raw["MultipleLines"] == "No phone service"].index)
)
print(
    set(df_raw[df_raw["InternetService"] == "No"].index)
    == set(df_raw[df_raw["OnlineBackup"] == "No internet service"].index)
)
print(
    set(df_raw[df_raw["InternetService"] == "No"].index)
    == set(df_raw[df_raw["OnlineSecurity"] == "No internet service"].index)
)
print(
    set(df_raw[df_raw["InternetService"] == "No"].index)
    == set(df_raw[df_raw["OnlineBackup"] == "No internet service"].index)
)

for col in df_raw.columns:
    if df_raw[col].nunique() <= 5:
        print(f"{col:18s} {df_raw[col].unique().tolist()}")

for column in df_raw.columns:
    print("Column :", column)
    print(df_raw[column].value_counts())

bad_total = pd.to_numeric(df_raw["TotalCharges"], errors="coerce").isna()
print("Non-numeric TotalCharges:", bad_total.sum())
print(
    df_raw.loc[
        bad_total, [ID_COLUMN, "tenure", "MonthlyCharges", "TotalCharges", TARGET]
    ]
)
print(df_raw[df_raw["tenure"] == 1])
print(df_raw[df_raw["MonthlyCharges"] == 0])
print(df_raw[df_raw["TotalCharges"] == " "])

# ==============================================================================
# UNIFIED CLEANING & ENCODING (Retaining tenure == 0, TotalCharges -> 0.0)
# ==============================================================================
df = df_raw.copy()

# 1. Strip whitespace in all text/string columns
text_cols = df.select_dtypes(include=["object", "string"]).columns
df[text_cols] = df[text_cols].apply(lambda s: s.str.strip())

# 2. Convert TotalCharges to numeric and fill blanks/NaNs with 0.0 (keeps tenure == 0)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)

# 3. Map SeniorCitizen 0/1 -> No/Yes first so binary encoding handles it consistently
df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

# 4. Collapse "No internet service" and "No phone service" -> "No"
for col in df.select_dtypes(include=["object", "string"]).columns:
    df[col] = df[col].replace(SERVICE_NO_MAP)

# 5. Keep a readable snapshot for EDA/plots before converting binary strings to 0/1
eda = df.copy()
eda["churn_flag"] = eda[TARGET].map({"No": 0, "Yes": 1}).astype("int8")

# 6. Drop customerID for modeling table
df = df.drop(columns=[ID_COLUMN])

# 7. Convert all Yes/No and Female/Male columns to 0/1 (int8)
for col in df.columns:
    unique_vals = set(df[col].dropna().unique())
    if unique_vals.issubset({"Yes", "No"}) or unique_vals.issubset({"Female", "Male"}):
        df[col] = df[col].map(BINARY_MAP).astype("int8")

# 8. One-hot encode remaining multi-category string columns
multi_cat_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
df = pd.get_dummies(df, columns=multi_cat_cols, drop_first=True)

assert df.isna().sum().sum() == 0
assert df["TotalCharges"].dtype == "float64"
print("Shape after cleaning & encoding:", df.shape)
print(df.dtypes)
print(df.describe())

df.to_csv(CLEAN_PATH, index=False)
print("Saved:", CLEAN_PATH)

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [
    c for c in eda.columns if c not in NUMERIC + [ID_COLUMN, TARGET, "churn_flag"]
]
OVERALL_RATE = eda["churn_flag"].mean()

print(f"{len(NUMERIC)} numeric: {NUMERIC}")
print(f"{len(CATEGORICAL)} categorical: {CATEGORICAL}")
print(f"Overall churn rate: {OVERALL_RATE:.1%}")

# ==============================================================================
# EXPLORATORY PLOTS (SAVED TO PNGs + COMBINED PDF, NO POP-UP WINDOWS)
# ==============================================================================

# 1. Target distribution
counts = eda[TARGET].value_counts()
fig, ax = plt.subplots(figsize=(5, 4))
sns.countplot(data=eda, x=TARGET, order=["No", "Yes"], ax=ax)
for i, label in enumerate(["No", "Yes"]):
    ax.text(
        i,
        counts[label] + 50,
        f"{counts[label]} ({counts[label] / len(eda):.1%})",
        ha="center",
    )
ax.set_title("Churn distribution")
save_plot(fig, "01_churn_distribution.png")

# 2. Numeric features
fig, axes = plt.subplots(2, 3, figsize=(16, 8))
for i, col in enumerate(NUMERIC):
    sns.histplot(
        data=eda,
        x=col,
        hue=TARGET,
        hue_order=["No", "Yes"],
        bins=30,
        kde=True,
        stat="density",
        common_norm=False,
        ax=axes[0, i],
    )
    axes[0, i].set_title(f"{col} distribution by churn")
    sns.boxplot(data=eda, x=TARGET, y=col, order=["No", "Yes"], ax=axes[1, i])
    axes[1, i].set_title(f"{col} by churn")
save_plot(fig, "02_numeric_features_by_churn.png")

print("\nMedian numeric values by churn:")
print(eda.groupby(TARGET)[NUMERIC].median().round(1))

# Churn rate by tenure group
eda["tenure_group"] = pd.cut(
    eda["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=["0-12", "13-24", "25-48", "49-72"],
)
rate_by_tenure = eda.groupby("tenure_group", observed=True)["churn_flag"].mean()

fig, ax = plt.subplots(figsize=(6, 4))
rate_by_tenure.plot(kind="bar", ax=ax, rot=0, color="#66c2a5")
ax.axhline(OVERALL_RATE, color="red", ls="--", label=f"Overall {OVERALL_RATE:.1%}")
ax.bar_label(ax.containers[0], labels=[f"{v:.0%}" for v in rate_by_tenure])
ax.set(title="Churn rate by tenure (months)", xlabel="Tenure group", ylabel="Churn rate")
ax.legend()
save_plot(fig, "03_churn_rate_by_tenure_group.png")

# Tenure vs MonthlyCharges scatter
fig, ax = plt.subplots(figsize=(8, 5))
sns.scatterplot(
    data=eda,
    x="tenure",
    y="MonthlyCharges",
    hue=TARGET,
    hue_order=["No", "Yes"],
    alpha=0.5,
    s=15,
    ax=ax,
)
ax.set_title("Tenure vs MonthlyCharges")
save_plot(fig, "04_tenure_vs_monthly_charges.png")

# 3. Categorical features: churn rate per category
n_cols = 4
n_rows = int(np.ceil(len(CATEGORICAL) / n_cols))
fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 4.5 * n_rows))
axes = axes.flatten()

for ax, col in zip(axes, CATEGORICAL):
    rates = eda.groupby(col)["churn_flag"].mean().sort_values(ascending=False)
    sns.barplot(x=rates.index, y=rates.values, ax=ax, color="#fc8d62")
    ax.axhline(OVERALL_RATE, color="red", ls="--", lw=1)
    ax.bar_label(ax.containers[0], labels=[f"{v:.0%}" for v in rates.values], fontsize=9)
    ax.set_title(col, fontweight="bold")
    ax.set(xlabel="", ylabel="Churn rate", ylim=(0, 0.6))
    ax.tick_params(axis="x", rotation=20)

for ax in axes[len(CATEGORICAL) :]:
    ax.set_visible(False)
fig.suptitle("Churn rate per category (red line = overall rate)", fontsize=16, y=1.0)
save_plot(fig, "05_churn_rate_per_category.png")

# Highest-risk segments: every (feature, value) pair ranked by churn rate
segments = []
for col in CATEGORICAL:
    g = (
        eda.groupby(col)["churn_flag"]
        .agg(churn_rate="mean", customers="size")
        .reset_index()
    )
    g = g.rename(columns={col: "value"})
    g.insert(0, "feature", col)
    segments.append(g)

segments = pd.concat(segments, ignore_index=True)
segments["lift_vs_overall"] = segments["churn_rate"] / OVERALL_RATE
top_segments = segments.sort_values("churn_rate", ascending=False).head(12)
print("\nTop 12 highest-risk segments:")
print(top_segments.to_string(index=False))


# Association with Churn (Cramér's V)
def cramers_v(x, y):
    table = pd.crosstab(x, y)
    n = table.to_numpy().sum()
    expected = np.outer(table.sum(axis=1), table.sum(axis=0)) / n
    chi2 = ((table.to_numpy() - expected) ** 2 / expected).sum()
    return np.sqrt(chi2 / (n * (min(table.shape) - 1)))


assoc = pd.Series({c: cramers_v(eda[c], eda[TARGET]) for c in CATEGORICAL}).sort_values()
fig, ax = plt.subplots(figsize=(7, 6))
assoc.plot(kind="barh", ax=ax, color="#8da0cb")
ax.set(title="Association with Churn (Cramér's V)", xlabel="Cramér's V")
save_plot(fig, "06_cramers_v_association.png")

# 4. Correlations (numeric features)
corr = eda[NUMERIC + ["churn_flag"]].corr()
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
ax.set_title("Correlation matrix")
save_plot(fig, "07_numeric_correlation_matrix.png")

# Export all EDA figures into a single combined PDF and close them
with PdfPages(EDA_PDF_PATH) as pdf:
    for fig in saved_figures:
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

saved_figures.clear()
print(f"Saved EDA plots to {PLOTS_DIR} and combined PDF to {EDA_PDF_PATH}")