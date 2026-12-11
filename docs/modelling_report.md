# Modelling Report

## 1. Customer Segmentation

Customer segmentation was performed using three standardised customer features.

### 1.1 K-Means Evaluation

|   K |   Inertia |   Silhouette Score |
|----:|----------:|-------------------:|
|   2 |  1473.63  |             0.5337 |
|   3 |   465.906 |             0.7    |
|   4 |   362.448 |             0.5825 |
|   5 |   305.302 |             0.577  |
|   6 |   260.357 |             0.4918 |

### 1.2 Optimal K Selection

K=3 was selected because the elbow curve shows a substantial reduction in inertia from 1473.6338 at K=2 to 465.9061 at K=3, followed by diminishing improvements. K=3 also achieves the highest silhouette score of 0.7000, indicating strong cluster cohesion and separation relative to the other tested configurations. Therefore, three clusters provide a suitable balance between statistical quality and business interpretability.

### 1.3 Customer Segment Profiles

|   segment |   customer_count |   avg_orders_90d |   avg_order_value |   avg_tenure_days | segment_name     |   Total Orders |   Refund Requests |   Refund Rate (%) |
|----------:|-----------------:|-----------------:|------------------:|------------------:|:-----------------|---------------:|------------------:|------------------:|
|         0 |              366 |             2.22 |            325.95 |             60.99 | New & Occasional |            675 |                77 |             11.41 |
|         1 |              412 |            14    |            278.58 |            704.57 | Loyal Regulars   |           2605 |               258 |              9.9  |
|         2 |              270 |             5.12 |            740    |            510.99 | Premium Spenders |            720 |                92 |             12.78 |

### 1.4 Business Findings

- Loyal Regulars generate the largest share of orders and have the lowest refund request rate.
- Premium Spenders have the highest average order value and refund request rate.
- New & Occasional customers have the shortest tenure and lowest order frequency.

### 1.5 Limitations

- The scaler and K-Means model were fitted on the complete customer dataset before the supervised train-test split. This is a simplification of the project workflow.
- Segment-level refund rates are descriptive associations and do not establish causation.
- Cluster labels are arbitrary and business names must be reviewed if the model is retrained on different data.
