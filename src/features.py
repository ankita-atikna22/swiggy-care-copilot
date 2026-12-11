import pandas as pd


def build_features(df):

    # Step 1: Preserve the original DataFrame
    features_df = df.copy()

    # Step 2: Ensure order_date is datetime
    features_df["order_date"] = pd.to_datetime(
        features_df["order_date"],
        format="%Y-%m-%d"
    )

    # Step 3: Datetime features
    features_df["order_month"] = (
        features_df["order_date"].dt.month
    )

    features_df["order_dayofweek"] = (
        features_df["order_date"].dt.day_of_week
    )

    features_df["is_weekend"] = (
        features_df["order_dayofweek"] >= 5
    )

    # Step 4: Derived numerical features
    features_df["delay_min"] = (
        features_df["actual_delivery_min"] -
        features_df["promised_eta_min"]
    )

    features_df["delay_ratio"] = (
        features_df["delay_min"] /
        features_df["promised_eta_min"]
    )

    features_df["value_per_item"] = (
        features_df["order_value_inr"] /
        features_df["items_count"]
    )

    # Step 5: Distance binning
    bins = [0, 3, 6, 10, float("inf")]

    labels = ["Short", "Medium", "Long", "Very Long"]

    features_df["distance_band"] = pd.cut(
        features_df["delivery_distance_km"],
        bins=bins,
        labels=labels,
        include_lowest=True
    )

    # Step 6: Ordinal encoding
    membership_mapping = {
        "Basic": 0,
        "Silver": 1,
        "Gold": 2
    }

    features_df["membership_level_code"] = (
        features_df["membership_level"].map(
            membership_mapping
        )
    )

    # Step 7: Define nominal categories
    nominal_categories = {
        "city_tier": ["Metro", "Tier-2"],

        "cuisine_category": [
            "Biryani",
            "Chinese",
            "Desserts",
            "Fast Food",
            "North Indian",
            "South Indian"
        ],

        "payment_mode": [
            "Card",
            "Cash on Delivery",
            "UPI",
            "Wallet"
        ],

        "weather": ["Clear", "Rain"]
    }

    nominal_df = features_df[
        list(nominal_categories.keys())
    ].copy()

    # Step 8: Ensure consistent categories
    for col, categories in nominal_categories.items():

        if not nominal_df[col].isin(categories).all():
            raise ValueError(
                f"Invalid category in {col}"
            )

        nominal_df[col] = pd.Categorical(
            nominal_df[col],
            categories=categories
        )

    # Step 9: One-hot encoding
    encoded_df = pd.get_dummies(
        nominal_df,
        dtype=int
    )

    # Step 10: Combine all features
    features_df = pd.concat(
        [features_df, encoded_df],
        axis=1
    )

    return features_df

def save_feature_report(features_df, path):

    summary = pd.DataFrame({
        "Metric": [
            "Total rows",
            "Total columns",
            "Missing values",
            "Duplicate column names",
            "Weekend orders",
            "Weekend orders (%)"
        ],
        "Value": [
            features_df.shape[0],
            features_df.shape[1],
            features_df.isnull().sum().sum(),
            features_df.columns.duplicated().sum(),
            features_df["is_weekend"].sum(),
            features_df["is_weekend"].mean() * 100
        ]
    })

    distance_counts = (
        features_df["distance_band"]
        .value_counts()
        .to_frame("Total Orders")
    )

    membership_table = features_df[[
        "membership_level",
        "membership_level_code"
    ]].drop_duplicates().sort_values(
        "membership_level_code"
    )

    correlations = features_df[[
        "actual_delivery_min",
        "delay_min",
        "delay_ratio",
        "value_per_item",
        "refund_requested"
    ]].corr()["refund_requested"].drop(
        "refund_requested"
    )

    with open(path, "a", encoding="utf-8") as f:

        f.write("\n\n## 6. Feature Engineering Results\n\n")
        f.write(summary.to_markdown(index=False))

        f.write("\n\n### Distance Binning\n\n")
        f.write(distance_counts.to_markdown())

        f.write("\n\nBin edges in km: 0, 3, 6, 10, infinity.\n")
        f.write("Intervals: [0, 3], (3, 6], (6, 10], (10, infinity).\n")
        f.write("These bands provide interpretable delivery distance categories.\n")

        f.write("\n\n### Ordinal Encoding\n\n")
        f.write(membership_table.to_markdown(index=False))

        f.write("\n\nAlphabetical encoding would incorrectly rank Silver above Gold. ")
        f.write("The explicit mapping preserves the business hierarchy Basic < Silver < Gold.\n")

        f.write("\n\n### Derived Feature Correlations\n\n")
        f.write(correlations.to_frame("Correlation").to_markdown())

        f.write("\n\n### One-Hot Encoding\n\n")
        f.write("City tier, cuisine category, payment mode and weather are nominal variables without a natural hierarchy. ")
        f.write("Fixed categories ensure consistent feature columns during training and single-order prediction.\n")

        f.write("\n\n### Scaling and Data Leakage\n\n")
        f.write("Scaling is deferred until Part B so that the modelling scaler is fitted only on training data. ")
        f.write("This prevents test-set statistics from influencing the scaling process.\n")
        f.write("Cleaning and customer segmentation statistics are computed on all rows by assignment design, which is a known simplification.\n")

        f.write("\n\n### Prediction Timing Limitation\n\n")
        f.write("Delivery delay features require actual delivery time, so the model is intended for risk assessment when that information is available.\n")

    print("Feature engineering report saved successfully")