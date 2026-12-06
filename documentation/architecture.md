# Pipeline & Model Architecture

## System Flow

```mermaid
flowchart TD
    A["Raw Dataset<br/>WA_Fn-UseC_-Telco-Customer-Churn.csv<br/>(7,043 rows × 21 cols)"] --> B["Cleaning & Standardization<br/>- Strip text whitespace<br/>- TotalCharges -> numeric, fill blanks/NaNs with 0.0 (keep tenure == 0)<br/>- Map SeniorCitizen 0/1 to No/Yes<br/>- Map 'No internet/phone service' to 'No'"]
    B --> C["EDA & Plot Export<br/>- Generate EDA charts & Cramér's V / correlation summaries<br/>- Save PNGs to /documentation/plots and combined PDF"]
    B --> D["Feature Encoding<br/>- Drop customerID<br/>- Map Yes/No & Female/Male to 1/0 (int8)<br/>- One-hot encode multi-category columns (drop_first=True)"]
    D --> E["Stratified Train/Test Split<br/>80% Train (5,634) / 20% Test (1,409), SEED = 42"]
    E --> F["Model Training<br/>Baseline: LogisticRegression (max_iter=2000)"]
    F --> G["Saved Model Artifact<br/>/models/*.pkl"]
    F --> H["Evaluation<br/>Accuracy, Precision, Recall, F1, Classification Report"]