import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split


def load_and_clean_data(file_path="churnguard_data.csv"):
    """Applies all standardizing and cleaning operations established in Task 2."""
    df = pd.read_csv(file_path)

    # Remove identifier and redundant copies
    df = df.drop(columns=["customerID"])
    df = df.drop_duplicates()

    # Whitespace cleanup
    df["gender"] = df["gender"].astype(str).str.strip()
    df["PaymentMethod"] = df["PaymentMethod"].astype(str).str.strip()

    # Standardize binary field casing
    for field in ["Churn", "PhoneService", "PaperlessBilling"]:
        df[field] = df[field].astype(str).str.strip().str.title()

    # Align Contract string names
    def map_contract(x):
        s = str(x).lower().replace(" ", "").replace("-", "")
        if "month" in s:
            return "Month-to-month"
        if "two" in s or "2" in s:
            return "Two year"
        if "one" in s or "1" in s:
            return "One year"
        return np.nan

    df["Contract"] = df["Contract"].apply(map_contract)

    # Align InternetService string names
    def map_internet(x):
        s = str(x).lower().replace(" ", "").replace("_", "")
        if "dsl" in s:
            return "DSL"
        if "fiber" in s or "fibre" in s:
            return "Fiber optic"
        if "no" in s or "none" in s:
            return "No"
        return np.nan

    df["InternetService"] = df["InternetService"].apply(map_internet)

    # Enforce numeric types and drop invalid ranges
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df[df["tenure"] > 0]
    df = df[(df["MonthlyCharges"] >= 10) & (df["MonthlyCharges"] <= 200)]

    # Compute descriptive statistics for imputation
    mean_monthly = df["MonthlyCharges"].mean()
    mean_total = df["TotalCharges"].mean()
    median_tenure = int(round(df["tenure"].median()))

    # Apply missing values imputation
    df["MonthlyCharges"] = df["MonthlyCharges"].fillna(mean_monthly)
    df["TotalCharges"] = df["TotalCharges"].fillna(mean_total)
    df["tenure"] = df["tenure"].fillna(median_tenure)

    return df


def execute_model_pipeline():
    """Performs encoding, data division, training, and model metric generation."""
    # 1. Ingest clean data footprint
    data = load_and_clean_data("churnguard_data.csv")

    # 2. Binary mapping of target variable
    data["Churn"] = data["Churn"].map({"Yes": 1, "No": 0})

    # 3. Dummy encoding for feature matrices to remove structural multicollinearity
    feature_columns = [
        "gender",
        "PhoneService",
        "InternetService",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
    ]
    data_encoded = pd.get_dummies(
        data, columns=feature_columns, drop_first=True
    )

    # 4. Separate target marker from data dimensions
    X = data_encoded.drop(columns=["Churn"])
    y = data_encoded["Churn"]

    # 5. Partition matrix arrays into training and testing spaces
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    # 6. Fit Logistic Regression solver setup
    classifier = LogisticRegression(max_iter=1000)
    classifier.fit(X_train, y_train)

    # 7. Collect evaluation data
    model_accuracy = classifier.score(X_test, y_test)
    y_predictions = classifier.predict(X_test)

    # 8. Render output logs
    print("==================================================")
    print("LOGISTIC REGRESSION PERFORMANCE")
    print("==================================================")
    print(f"Test Set Accuracy Score: {model_accuracy:.4f}")
    print("\n==================================================")
    print("DETAILED CLASSIFICATION ANALYSIS")
    print("==================================================")
    print(
        classification_report(
            y_test, y_predictions, target_names=["Stay", "Churn"]
        )
    )
    print("==================================================")


if __name__ == "__main__":
    execute_model_pipeline()