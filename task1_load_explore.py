import pandas as pd


def execute_data_exploration(source_filename="churnguard_data.csv"):
    """Loads a telecom churn dataset and evaluates its structural integrity,

    identifying missing entries, duplicates, and formatting inconsistencies.
    """
    # Step 1: Ingest the CSV data into a pandas DataFrame DataFrame
    try:
        telecom_dataset = pd.read_csv(source_filename)
    except FileNotFoundError:
        print(
            f"Execution Error: '{source_filename}' must be placed in the current directory."
        )
        return

    # Step 2: Display dataset dimensionality
    total_rows, total_cols = telecom_dataset.shape
    print("=========================================")
    print(f"1. DATASET DIMENSIONS")
    print("=========================================")
    print(f"Total Rows: {total_rows}")
    print(f"Total Columns: {total_cols}\n")

    # Step 3: Display initial records
    print("=========================================")
    print(f"2. INITIAL 5 RECORDS")
    print("=========================================")
    print(telecom_dataset.head(5))
    print("\n")

    # Step 4: Display column identifiers and data schemas
    print("=========================================")
    print(f"3. COLUMN NAMES & DATA TYPES (.info())")
    print("=========================================")
    telecom_dataset.info()
    print("\n")

    # Step 5: Evaluate missing data counts across features
    print("=========================================")
    print(f"4. MISSING VALUES PER COLUMN")
    print("=========================================")
    null_summary = telecom_dataset.isnull().sum()
    print(null_summary)
    print("\n")

    # Step 6: Identify row-level duplications
    print("=========================================")
    print(f"5. DUPLICATE ROW COUNT")
    print("=========================================")
    duplicated_rows_count = telecom_dataset.duplicated().sum()
    print(f"Identified Duplicate Records: {duplicated_rows_count}\n")

    # Step 7: Inspect target variable frequency for anomalies
    print("=========================================")
    print(f"6. VALUE COUNTS: 'Churn' TARGET COLUMN")
    print("=========================================")
    churn_frequency = telecom_dataset["Churn"].value_counts(dropna=False)
    print(churn_frequency)
    print("\n")

    # Step 8: Inspect categorical text entries for typos
    print("=========================================")
    print(f"7. UNIQUE VALUES: 'Contract' COLUMN")
    print("=========================================")
    distinct_contracts = telecom_dataset["Contract"].unique()
    print(distinct_contracts)
    print("=========================================")


if __name__ == "__main__":
    execute_data_exploration()