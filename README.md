
# Telco Customer Churn Prediction

**Authors:** Anagnostis Thomas, Carlis Vassilis, Skarlatou Danae

An end-to-end machine learning project that investigates customer churn in the telecommunications industry. The goal is to develop and evaluate classification models that identify customers who are likely to discontinue their services.

<p align="center"> <strong>7,043 Customers</strong> &nbsp;·&nbsp; <strong>26.5% Churn Rate</strong> &nbsp;·&nbsp; <strong>2 Models Evaluated</strong> </p>

----------
## Overview

Customer churn is an important challenge for telecommunications companies. Identifying customers who are likely to leave can help businesses better understand customer behavior and improve retention strategies.

This project builds a reproducible machine learning pipeline using the **Telco Customer Churn dataset**, covering:

-   Exploratory Data Analysis (EDA)
    
-   Data cleaning and preprocessing
    
-   Feature encoding and transformation
    
-   Classification model development
    
-   Model evaluation and comparison
    

## Machine Learning Workflow

```
Raw Dataset
     │
     ▼
Data Exploration & Cleaning
     │
     ▼
Feature Engineering & Encoding
     │
     ▼
Train / Test Split
     │
     ▼
Model Training
     │
     ▼
Model Evaluation
     │
     ▼
Results & Visualizations
```


## Dataset

The project uses the `WA_Fn-UseC_-Telco-Customer-Churn.csv` dataset.

| Property | Value |
|:---|---:|
| Total Records | 7,043 |
| Overall Churn Rate | 26.5% |
| Test Set | 1,409 records |
| Target Variable | `Churn` |

The target variable indicates whether a customer has discontinued their service (`Yes`) or remained with the company (`No`).

## Data Preprocessing

Several preprocessing steps are applied to prepare the dataset for model training.

**Missing values**

-   Convert `TotalCharges` to a numeric data type.
    
-   Replace blank `TotalCharges` values with `0.0` for customers with `tenure == 0`.
    
-   Preserve all 7,043 records, including the 11 new customers.
    

**Categorical normalization**

-   Replace `No internet service` with `No`.
    
-   Replace `No phone service` with `No`.
    

**Feature encoding**

-   Convert binary categorical variables (`Yes`/`No`, `Female`/`Male`) into numerical values (`1`/`0`) using `int8`.
    
-   Apply one-hot encoding to remaining categorical variables with `drop_first=True`.
    
-   Remove `customerID` before training.
    

## Models

Two Logistic Regression approaches are implemented to establish a baseline and investigate the effect of class imbalance.

**01 — Baseline Logistic Regression**

`Baseline_LogReg_Scaled`

Uses `LogisticRegression` with `StandardScaler` for numerical features inside a scikit-learn `Pipeline`.

This model provides an interpretable baseline against which further experiments can be compared.

**02 — Balanced Logistic Regression**

`Balanced_LogReg_Scaled`

Uses `class_weight="balanced"` to account for the unequal distribution of churn and non-churn customers.

This approach places greater emphasis on the minority class, aiming to improve the identification of customers likely to churn.


## Results

Models are evaluated on the same held-out test set of **1,409 customers**, using a fixed random seed (`SEED = 42`).

| Model | Accuracy | Churn F1-Score |
|:---|:---:|:---:|
| Baseline Logistic Regression | 80.5% | 0.603 |
| Balanced Logistic Regression | 74.1% | 0.618 |
| **Target** | **≥ 82%** | **≥ 0.68** |

*F1-score is calculated for the positive class (`Churn = 1`).*

### Key Findings

-   The baseline model achieves **80.5% accuracy** and a churn F1-score of **0.603**.
    
-   Class weighting improves churn F1-score to **0.618**.
    
-   This improvement comes with a reduction in accuracy to **74.1%**.
    
-   Neither model currently meets the project's performance targets.
    

The results highlight the trade-off between overall accuracy and minority-class detection.

### Future Improvements

Potential directions for further experimentation include:

-   Classification threshold optimization.
    
-   Random Forest and Gradient Boosting models.
    
-   Hyperparameter tuning and cross-validation.
    
-   Alternative class-imbalance strategies.
    

----------

## Getting Started

### Installation

Clone the repository:

```
git clone <repository-url>
cd <repository-folder>
```

Install the required dependencies:

```
pip install -r requirements.txt
```

### Run the Project

```
python evaluate.py
```

## Project Structure

```
├── data/
├── documentation/
│   ├── architecture.md
│   ├── plots/
│   └── combined_report.pdf
├── models/
│   └── *.pkl
├── preprocess.py
├── train.py
├── evaluate.py
├── requirements.txt
└── README.md
```

## Reproducibility

To maintain consistent experimental results, the pipeline uses:

-   **Random seed:**  `42`
    
-   **Dataset:** Telco Customer Churn
    
-   **Test set:** 1,409 records
    
-   **Missing values:** Handled during preprocessing
    
-   **Evaluation:** Accuracy, precision, recall, F1-score, and confusion matrices
    

## Documentation

Additional materials can be found in the `documentation/` directory:

-   `architecture.md` — Pipeline architecture.
    
-   `plots/` — EDA and evaluation visualizations.
    
-   `combined_report.pdf` — Consolidated project report.
    

## Tech Stack

`Python` · `Pandas` · `NumPy` · `Scikit-learn` · `Matplotlib` · `Seaborn` · `Joblib`

----------

_This project explores the application of machine learning to customer retention, with a particular focus on evaluating model performance under class imbalance._