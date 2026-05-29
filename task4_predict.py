import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


def extract_and_clean_full_data(source_file="churnguard_data.csv"):
    """Loads and sanitizes the dataset according to all preceding clean-up

    requirements.
    """
    df = pd.read_csv(source_file)

    # Clean and drop rows based on previous rules
    df = df.drop(columns=["customerID"], errors="ignore")
    df = df.drop_duplicates()

    df["gender"] = df["gender"].astype(str).str.strip()
    df["PaymentMethod"] = df["PaymentMethod"].astype(str).str.strip()

    for flag_col in ["Churn", "PhoneService", "PaperlessBilling"]:
        df[flag_col] = df[flag_col].astype(str).str.strip().str.title()

    def clean_contract(v):
        s = str(v).lower().replace(" ", "").replace("-", "")
        if "month" in s:
            return "Month-to-month"
        if "two" in s or "2" in s:
            return "Two year"
        if "one" in s or "1" in s:
            return "One year"
        return np.nan

    df["Contract"] = df["Contract"].apply(clean_contract)

    def clean_internet(v):
        s = str(v).lower().replace(" ", "").replace("_", "")
        if "dsl" in s:
            return "DSL"
        if "fiber" in s or "fibre" in s:
            return "Fiber optic"
        if "no" in s or "none" in s:
            return "No"
        return np.nan

    df["InternetService"] = df["InternetService"].apply(clean_internet)

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df[df["tenure"] > 0]
    df = df[(df["MonthlyCharges"] >= 10) & (df["MonthlyCharges"] <= 200)]

    # Missing value imputation
    avg_month = df["MonthlyCharges"].mean()
    avg_total = df["TotalCharges"].mean()
    med_tenure = int(round(df["tenure"].median()))

    df["MonthlyCharges"] = df["MonthlyCharges"].fillna(avg_month)
    df["TotalCharges"] = df["TotalCharges"].fillna(avg_total)
    df["tenure"] = df["tenure"].fillna(med_tenure)

    return df


def execute_prediction_tool():
    """Trains a production classifier on specific numeric/ordinal metrics and

    provides an interactive interface for assessing single-user churn risk.
    """
    # 1. Retrieve the complete, cleaned data footprint
    working_df = extract_and_clean_full_data("churnguard_data.csv")

    # 2. Binary mapping of target target classes
    working_df["Churn"] = working_df["Churn"].map({"Yes": 1, "No": 0})

    # 3. Convert Contract categories to standard ordinal numeric encodings
    # Mapping rule aligns with user prompt inputs (0: Month-to-month, 1: One year, 2: Two year)
    contract_numeric_map = {
        "Month-to-month": 0,
        "One year": 1,
        "Two year": 2,
    }
    working_df["Contract"] = working_df["Contract"].map(contract_numeric_map)

    # 4. Filter features down to the 5 designated numeric/ordinal modeling elements
    target_features = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "SeniorCitizen",
        "Contract",
    ]

    # Ensure any rows with unmappable contract strings are cleanly removed
    working_df = working_df.dropna(subset=target_features + ["Churn"])

    X_full = working_df[target_features]
    y_full = working_df["Churn"]

    # 5. Train the final classifier on the holistic data set
    production_model = LogisticRegression(max_iter=1000)
    production_model.fit(X_full, y_full)

    # 6. Interactive runtime collection interface
    print("\n==================================================")
    print("      CHURNGUARD CUSTOMER RISK ASSESSMENT TOOL    ")
    print("==================================================")

    try:
        user_tenure = int(input("Enter tenure (months): ").strip())
        user_monthly = float(input("Enter Monthly Charges: ").strip())
        user_total = float(input("Enter Total Charges: ").strip())
        user_senior = int(input("Senior Citizen? (1 = Yes, 0 = No): ").strip())
        user_contract = int(
            input(
                "Contract type (0 = Month-to-month, 1 = One year, 2 = Two year): "
            ).strip()
        )
    except ValueError:
        print("\n[Input Error]: Please verify you enter numbers only.")
        return

    # 7. Package inputs into an ordered array matching training sequence
    customer_profile = np.array(
        [[user_tenure, user_monthly, user_total, user_senior, user_contract]]
    )

    # 8. Inference and reporting
    risk_prediction = production_model.predict(customer_profile)[0]

    print("\n--------------------------------------------------")
    if risk_prediction == 1:
        print("Prediction: This customer is likely to CHURN.")
    else:
        print("Prediction: This customer is likely to STAY.")
    print("--------------------------------------------------\n")


if __name__ == "__main__":
    execute_prediction_tool()