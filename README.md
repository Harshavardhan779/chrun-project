# 🛡️ ChurnGuard: Telecom Customer Churn Prediction Pipeline

An end-to-end machine learning and data engineering pipeline designed to identify telecom subscribers who are likely to cancel their subscriptions. This repository contains a modular workflow that handles raw data ingestion, structural data cleaning, feature encoding, model training, and a real-time command-line interface (CLI) for customer risk assessment.

---

## 📊 Pipeline Architecture

The project is structured into four progressive modules to ensure clean code separation, data integrity, and easy deployment:
[ Raw Messy Data ] ──> (Task 1: Exploration) ──> (Task 2: Precision Cleaning)
│
┌──────────────────────────────────────────────────────┘
▼
(Task 3: Modeling & Validation) ──> [ 80/20 Train-Test Split ]
│
└──> (Task 4: Interactive CLI) ──> [ Live User Inference Engine ]


---

## 🛠️ Module Breakdowns

### 🔍 Task 1: Data Exploration & Quality Diagnostics
* **Script:** `task1_load_explore.py`
* **Functionality:** Establishes initial dataset dimensions, captures system data types (`.info()`), tracks missing data matrices, evaluates row duplication, and catches anomalies/casing issues within categorical features.

### 🧹 Task 2: Data Engineering & Sanitization
* **Script:** `task2_clean_data.py`
* **Data Rectifications:**
  * Drops uninformative unique tracking values (`customerID`).
  * Trims accidental string whitespaces and forces binary strings to uniform `Title Case`.
  * Standardizes mismatched textual strings into explicit, predefined categories for `Contract` and `InternetService`.
  * Coerces mixed-type/junk characters in `TotalCharges` into clean numerical floats.
  * Prunes impossible business boundaries (`tenure <= 0` and `MonthlyCharges` outside the \$10–\$200 range).
  * Employs statistical imputation using calculated means for billing fields and the local median for tenure.

### 🧠 Task 3: Optimization & Model Validation
* **Script:** `task3_train_model.py`
* **Functionality:** Formats target binaries (`0` for Stay, `1` for Churn) and builds sparse dummy matrices via one-hot encoding (`drop_first=True`) to prevent multi-collinearity. Partitions data via an 80/20 train-test split and trains an error-minimizing `LogisticRegression` algorithm, outputting comprehensive evaluation metrics.

### 🔮 Task 4: Interactive Production Inference Engine
* **Script:** `task4_predict.py`
* **Functionality:** Retrains the classification model on the entire cleaned dataset using its primary numerical and ordinal dimensions. Launches an interactive CLI prompt allowing customer success representatives to manually input customer metrics and receive an instant risk assessment.

---

## 📈 System Requirements & Local Setup

### Prerequisite Dependencies
Ensure you have Python 3.8+ installed along with the required standard data science library suite:
```bash
pip install pandas numpy scikit-learn
