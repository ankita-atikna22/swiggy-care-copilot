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
    
def five_number_summary(df):

    columns = [
        "order_value_inr",
        "delivery_distance_km",
        "actual_delivery_min",
        "restaurant_rating"
    ]

    summary = df[columns].describe().loc[
        ["min", "25%", "50%", "75%", "max"]
    ]

    return summary

def outlier_analysis(df):

    columns = [
        "order_value_inr",
        "delivery_distance_km",
        "actual_delivery_min",
        "restaurant_rating"
    ]

    results = []

    for col in columns:

        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)

        IQR = Q3 - Q1

        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        outliers = df[
            (df[col] < lower) |
            (df[col] > upper)
        ]

        results.append({
            "Column": col,
            "Q1": Q1,
            "Q3": Q3,
            "IQR": IQR,
            "Lower Fence": lower,
            "Upper Fence": upper,
            "Outlier Count": len(outliers)
        })

    return pd.DataFrame(results)
def correlation_analysis(df):

    numeric_df = df.select_dtypes(include="number")

    correlation_matrix = numeric_df.corr()

    target_corr = correlation_matrix["refund_requested"]

    target_corr = target_corr.drop("refund_requested")

    sorted_corr = target_corr.sort_values(
        key=abs,
        ascending=False
    )

    return sorted_corr
def refund_rate_analysis(df):

    categories = [
        "city_tier",
        "payment_mode",
        "weather"
    ]

    results = {}

    for col in categories:

        summary = df.groupby(col)["refund_requested"].agg(
            ["count", "sum", "mean"]
        )

        summary.columns = [
            "Total Orders",
            "Refund Requests",
            "Refund Rate (%)"
        ]

        summary["Refund Rate (%)"] *= 100

        results[col] = summary

    return results

def skewness_analysis(df):

    columns = [
        "order_value_inr",
        "delivery_distance_km",
        "actual_delivery_min",
        "restaurant_rating"
    ]

    return df[columns].skew()

def save_eda_report(df, path):

    summary = five_number_summary(df)
    skewness = skewness_analysis(df)
    outliers = outlier_analysis(df)
    correlations = correlation_analysis(df)
    rates = refund_rate_analysis(df)

    with open(path, "w", encoding="utf-8") as f:

        f.write("# Exploratory Data Analysis\n\n")

        f.write("Analysis of the raw synthetic orders dataset, including duplicates.\n\n")

        f.write("## 1. Five-Number Summary\n\n")
        f.write(summary.to_markdown())

        f.write("\n\n## 2. Skewness Analysis\n\n")
        f.write(skewness.to_frame("Skewness").to_markdown())

        f.write("\n\nOrder value is the most skewed variable because extremely expensive orders create a long right tail.\n")

        f.write("\n## 3. Outlier Analysis\n\n")
        f.write(outliers.to_markdown(index=False))

        f.write("\n\n## 4. Correlation Analysis\n\n")
        f.write(correlations.to_frame("Correlation").to_markdown())

        f.write("\n\n## 5. Refund Rate Analysis\n\n")

        for category, table in rates.items():

            f.write(f"\n### Refund Rate by {category}\n\n")
            f.write(table.to_markdown())
            f.write("\n")

        f.write("\n## 6. Key Business Findings\n\n")

        f.write("- Actual delivery time has the strongest observed linear association with refund requests.\n")

        f.write("- Higher restaurant ratings are associated with fewer refund requests.\n")

        f.write("- Tier-2 cities have a higher refund request rate than metro cities.\n")

        f.write("- Cash on Delivery has the highest refund request rate among payment modes.\n")

        f.write("- Rainy weather is associated with a higher refund request rate than clear weather.\n")

        f.write("- Correlation does not imply causation.\n")

    print("EDA report saved successfully")

def clean_orders(df):

    # Step 1: Preserve the original dataset
    clean_df = df.copy()

    # Step 2: Remove exact duplicate rows
    clean_df = clean_df.drop_duplicates(keep="first")

    # Step 3: Convert order date to datetime
    clean_df["order_date"] = pd.to_datetime(
        clean_df["order_date"],
        format="%d-%m-%Y"
    )

    # Step 4: Calculate imputation values
    rating_median = clean_df["restaurant_rating"].median()
    age_median = clean_df["customer_age"].median()

    # Step 5: Fill missing values
    clean_df["restaurant_rating"] = clean_df["restaurant_rating"].fillna(
        rating_median
    )

    clean_df["customer_age"] = clean_df["customer_age"].fillna(
        age_median
    )

    # Step 6: Calculate IQR fences
    Q1 = clean_df["order_value_inr"].quantile(0.25)
    Q3 = clean_df["order_value_inr"].quantile(0.75)

    IQR = Q3 - Q1

    lower_fence = Q1 - 1.5 * IQR
    upper_fence = Q3 + 1.5 * IQR

    # Step 7: Flag order value outliers
    clean_df["is_high_value_order"] = (
        (clean_df["order_value_inr"] < lower_fence) |
        (clean_df["order_value_inr"] > upper_fence)
    )

    return clean_df

def save_cleaning_report(df, clean_df, path):

    unique_df = df.drop_duplicates(keep="first")

    summary = pd.DataFrame({
        "Metric": [
            "Original rows",
            "Duplicate rows removed",
            "Restaurant ratings imputed",
            "Customer ages imputed",
            "Restaurant rating median",
            "Customer age median",
            "High-value orders flagged",
            "High-value orders (%)",
            "Final rows",
            "Final columns",
            "Remaining missing values",
            "Duplicate order IDs"
        ],
        "Value": [
            len(df),
            len(df) - len(unique_df),
            unique_df["restaurant_rating"].isnull().sum(),
            unique_df["customer_age"].isnull().sum(),
            unique_df["restaurant_rating"].median(),
            unique_df["customer_age"].median(),
            clean_df["is_high_value_order"].sum(),
            clean_df["is_high_value_order"].mean() * 100,
            clean_df.shape[0],
            clean_df.shape[1],
            clean_df.isnull().sum().sum(),
            clean_df["order_id"].duplicated().sum()
        ]
    })

    with open(path, "a", encoding="utf-8") as f:

        f.write("\n\n## 4. Data Cleaning Results\n\n")
        f.write(summary.to_markdown(index=False))

        f.write("\n\n## 5. Cleaning Justifications\n\n")

        f.write("- Exact duplicate rows were removed while retaining the first occurrence.\n")

        f.write("- Order dates were converted to datetime using the explicit DD-MM-YYYY format.\n")

        f.write("- Restaurant rating was imputed using the median because it is robust to extreme ratings and provides a representative value.\n")

        f.write("- Customer age was imputed using the median because it is robust to extreme values and preserves a whole-year age value in this dataset.\n")

        f.write("- Order value outliers were flagged using the 1.5 x IQR rule rather than deleted because expensive orders may represent legitimate customer purchases.\n")

        f.write("- Removing these outliers would discard useful business information and reduce the representativeness of the dataset.\n")

        f.write("- Imputation statistics and IQR fences were calculated on the complete deduplicated dataset as part of the required data preparation. This is a limitation for subsequent model evaluation.\n")

    print("Cleaning report saved successfully")