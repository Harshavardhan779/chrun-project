import numpy as np
import pandas as pd


def process_and_clean_telecom_data(input_file="churnguard_data.csv"):
    """Loads, cleans, and standardizes the telecom churn dataset according to

    strict processing pipeline requirements.
    """
    # 1. Load the raw dataset
    try:
        raw_df = pd.read_csv(input_file)
    except FileNotFoundError:
        print(
            f"Execution Error: '{input_file}' must be present in the execution folder."
        )
        return

    # 2. Drop the uninformative customerID column
    cleaned_df = raw_df.drop(columns=["customerID"])

    # 3. Remove identical duplicate rows
    cleaned_df = cleaned_df.drop_duplicates()

    # 4. Strip whitespace from gender and PaymentMethod
    cleaned_df["gender"] = cleaned_df["gender"].astype(str).str.strip()
    cleaned_df["PaymentMethod"] = (
        cleaned_df["PaymentMethod"].astype(str).str.strip()
    )

    # 5. Standardise casing to Title Case for boolean-like text categories
    for boolean_col in ["Churn", "PhoneService", "PaperlessBilling"]:
        cleaned_df[boolean_col] = (
            cleaned_df[boolean_col].astype(str).str.strip().str.title()
        )

    # 6. Fix Contract — Map all erratic text variations to standardized terms
    # Rules match substrings safely via a custom function or mapping logic
    def standardize_contract(val):
        val_str = str(val).lower().replace(" ", "").replace("-", "")
        if "month" in val_str:
            return "Month-to-month"
        elif "two" in val_str or "2" in val_str:
            return "Two year"
        elif "one" in val_str or "1" in val_str:
            return "One year"
        return np.nan

    cleaned_df["Contract"] = cleaned_df["Contract"].apply(standardize_contract)

    # 7. Fix InternetService — Standardize provider types and handle typos
    def standardize_internet(val):
        val_str = str(val).lower().replace(" ", "").replace("_", "")
        if "dsl" in val_str:
            return "DSL"
        elif "fiber" in val_str or "fibre" in val_str:
            return "Fiber optic"
        elif "no" in val_str or "none" in val_str:
            return "No"
        return np.nan

    cleaned_df["InternetService"] = cleaned_df["InternetService"].apply(
        standardize_internet
    )

    # 8. Fix TotalCharges — Coerce alpha/junk string values into proper float NaNs
    cleaned_df["TotalCharges"] = pd.to_numeric(
        cleaned_df["TotalCharges"], errors="coerce"
    )

    # 9. Remove rows where tenure contains zero or negative values
    cleaned_df = cleaned_df[cleaned_df["tenure"] > 0]

    # 10. Remove rows where MonthlyCharges violate business boundaries (< 10 or > 200)
    cleaned_df = cleaned_df[
        (cleaned_df["MonthlyCharges"] >= 10)
        & (cleaned_df["MonthlyCharges"] <= 200)
    ]

    # 11. Fill missing values (Imputation steps)
    # Average numeric billing characteristics
    avg_monthly_charges = cleaned_df["MonthlyCharges"].mean()
    cleaned_df["MonthlyCharges"] = cleaned_df["MonthlyCharges"].fillna(
        avg_monthly_charges
    )

    avg_total_charges = cleaned_df["TotalCharges"].mean()
    cleaned_df["TotalCharges"] = cleaned_df["TotalCharges"].fillna(
        avg_total_charges
    )

    # Median tenure rounded to integer value
    median_tenure_int = int(round(cleaned_df["tenure"].median()))
    cleaned_df["tenure"] = cleaned_df["tenure"].fillna(median_tenure_int)

    # 12. Output verification results
    print("=========================================")
    print("CLEANED DATAFRAME PROPERTIES")
    print("=========================================")
    print(
        f"Final Rows: {cleaned_df.shape[0]}, Final Columns: {cleaned_df.shape[1]}"
    )
    print("\n=========================================")
    print("MISSING VALUE MATRIX VERIFICATION")
    print("=========================================")
    print(cleaned_df.isnull().sum())
    print("=========================================")

    # Keep a copy of the cleaned dataset for potential down-stream script usage
    # cleaned_df.to_csv("task2_cleaned_output.csv", index=False)


if __name__ == "__main__":
    process_and_clean_telecom_data()