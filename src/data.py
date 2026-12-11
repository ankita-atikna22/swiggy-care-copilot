import pandas as pd


def read_orders(path):
    return pd.read_csv(path)


def read_tickets(path):
    return pd.read_csv(path)
def audit_orders(df):
    audit = {
        "shape": df.shape,
        "data_types": df.dtypes,
        "missing_values": df.isnull().sum(),
        "duplicate_rows": df.duplicated().sum(),
        "summary_statistics": df.describe()
    }

    return audit
def save_audit_report(audit, path):

    overview = pd.DataFrame({
        "Metric": [
            "Total rows",
            "Total columns",
            "Duplicate rows"
        ],
        "Value": [
            audit["shape"][0],
            audit["shape"][1],
            audit["duplicate_rows"]
        ]
    })

    column_details = pd.DataFrame({
        "Data Type": audit["data_types"],
        "Missing Values": audit["missing_values"]
    })

    with open(path, "w", encoding="utf-8") as f:

        f.write("# Data Audit Report\n\n")

        f.write("## 1. Dataset Overview\n\n")
        f.write(overview.to_markdown(index=False))

        f.write("\n\n## 2. Data Types and Missing Values\n\n")
        f.write(column_details.to_markdown())

        f.write("\n\n## 3. Summary Statistics\n\n")
        f.write(audit["summary_statistics"].to_markdown())

    print("Audit report saved successfully")