import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import joblib


SEGMENT_FEATURES = [
    "orders_last_90d",
    "avg_order_value_inr",
    "customer_tenure_days"
]

OPTIMAL_K = 3

SEGMENT_NAMES = {
    0: "New & Occasional",
    1: "Loyal Regulars",
    2: "Premium Spenders"
}

def build_customer_table(df):

    columns = ["customer_id"] + SEGMENT_FEATURES

    customer_df = df[columns].copy()

    if customer_df.isnull().any().any():
        raise ValueError("Missing customer information")

    consistency = customer_df.groupby(
        "customer_id"
    ).nunique()

    if (consistency > 1).any().any():
        raise ValueError("Inconsistent customer attributes")

    customer_df = customer_df.drop_duplicates(
        subset="customer_id",
        keep="first"
    ).reset_index(drop=True)

    return customer_df


def scale_customer_features(customer_df):

    X = customer_df[SEGMENT_FEATURES]

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    return X_scaled, scaler


def evaluate_clusters(X_scaled):

    results = []

    for k in range(2, 7):

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        model.fit(X_scaled)

        results.append({
            "K": k,
            "Inertia": model.inertia_,
            "Silhouette Score": silhouette_score(
                X_scaled,
                model.labels_
            )
        })

    return pd.DataFrame(results)


def train_segmenter(X_scaled, k=OPTIMAL_K):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    model.fit(X_scaled)

    return model

def attach_segments(df, customer_df, model):

    customer_df = customer_df.copy()

    customer_df["segment"] = model.labels_

    customer_segments = customer_df[[
        "customer_id",
        "segment"
    ]].copy()

    orders_model = df.merge(
        customer_segments,
        on="customer_id",
        how="left",
        validate="many_to_one"
    )

    if orders_model["segment"].isnull().any():
        raise ValueError("Some orders have no segment")

    return orders_model, customer_segments

def build_segment_profile(
    customer_df,
    customer_segments,
    orders_model
):

    customers = customer_df.merge(
        customer_segments,
        on="customer_id",
        validate="one_to_one"
    )

    profile = customers.groupby("segment").agg(
        customer_count=("customer_id", "count"),
        avg_orders_90d=("orders_last_90d", "mean"),
        avg_order_value=("avg_order_value_inr", "mean"),
        avg_tenure_days=("customer_tenure_days", "mean")
    )

    profile["segment_name"] = (
        profile.index.map(SEGMENT_NAMES)
    )

    refund_stats = orders_model.groupby(
        "segment"
    )["refund_requested"].agg(
        ["count", "sum", "mean"]
    )

    refund_stats.columns = [
        "Total Orders",
        "Refund Requests",
        "Refund Rate (%)"
    ]

    refund_stats["Refund Rate (%)"] *= 100

    final_profile = profile.join(refund_stats)

    return final_profile

def save_segmentation_outputs(
    orders_model,
    customer_segments,
    scaler,
    model
):

    orders_model.to_csv(
        "data/processed/orders_model.csv",
        index=False
    )

    customer_segments.to_csv(
        "data/processed/customer_segments.csv",
        index=False
    )

    segmenter = {
        "scaler": scaler,
        "model": model,
        "features": SEGMENT_FEATURES,
        "segment_names": SEGMENT_NAMES
    }

    joblib.dump(
        segmenter,
        "models/segmenter.pkl"
    )

    print("Segmentation outputs saved successfully")

def save_segmentation_report(
    results_df,
    final_profile,
    path
):

    with open(path, "w", encoding="utf-8") as f:

        f.write("# Modelling Report\n\n")

        f.write("## 1. Customer Segmentation\n\n")

        f.write(
            "Customer segmentation was performed "
            "using three standardised customer features.\n\n"
        )

        f.write("### 1.1 K-Means Evaluation\n\n")

        f.write(
            results_df.round(4).to_markdown(index=False)
        )

        f.write("\n\n### 1.2 Optimal K Selection\n\n")

        f.write(
            "K=3 was selected because the elbow curve "
            "shows a substantial reduction in inertia "
            "from 1473.6338 at K=2 to 465.9061 at K=3, "
            "followed by diminishing improvements. "
            "K=3 also achieves the highest silhouette "
            "score of 0.7000, indicating strong cluster "
            "cohesion and separation relative to the "
            "other tested configurations. Therefore, "
            "three clusters provide a suitable balance "
            "between statistical quality and business "
            "interpretability.\n\n"
        )

        f.write("### 1.3 Customer Segment Profiles\n\n")

        f.write(final_profile.round(2).to_markdown())

        f.write("\n\n### 1.4 Business Findings\n\n")

        f.write(
            "- Loyal Regulars generate the largest "
            "share of orders and have the lowest "
            "refund request rate.\n"
        )

        f.write(
            "- Premium Spenders have the highest "
            "average order value and refund request rate.\n"
        )

        f.write(
            "- New & Occasional customers have the "
            "shortest tenure and lowest order frequency.\n"
        )

        f.write("\n### 1.5 Limitations\n\n")

        f.write(
            "- The scaler and K-Means model were fitted "
            "on the complete customer dataset before "
            "the supervised train-test split. This is "
            "a simplification of the project workflow.\n"
        )

        f.write(
            "- Segment-level refund rates are descriptive "
            "associations and do not establish causation.\n"
        )

        f.write(
            "- Cluster labels are arbitrary and business "
            "names must be reviewed if the model is retrained "
            "on different data.\n"
        )

    print("Segmentation report saved successfully")    

def run_segmentation():

    df = pd.read_csv(
        "data/processed/orders_features.csv"
    )

    customer_df = build_customer_table(df)

    X_scaled, scaler = scale_customer_features(
        customer_df
    )

    results_df = evaluate_clusters(X_scaled)

    model = train_segmenter(X_scaled)

    orders_model, customer_segments = attach_segments(
        df,
        customer_df,
        model
    )

    final_profile = build_segment_profile(
        customer_df,
        customer_segments,
        orders_model
    )

    assert len(customer_segments) == 1048

    assert customer_segments["customer_id"].is_unique

    assert orders_model.shape == (4000, 45)

    assert orders_model["order_id"].is_unique

    assert orders_model["segment"].notna().all()

    assert orders_model["refund_requested"].sum() == 427

    assert final_profile["customer_count"].sum() == 1048

    assert final_profile["Total Orders"].sum() == 4000

    assert final_profile["Refund Requests"].sum() == 427

    print("All segmentation checks passed")

    save_segmentation_outputs(
        orders_model,
        customer_segments,
        scaler,
        model
    )

    save_segmentation_report(
        results_df,
        final_profile,
        "docs/modelling_report.md"
    )

    print("\nK-Means Evaluation:")

    print(results_df.round(4).to_string(index=False))

    print("\nCustomer Segment Profiles:")

    print(final_profile.round(2).to_string())    

if __name__ == "__main__":
    run_segmentation()    