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

## Refund Risk Classification

### 1. Train-test split

|   Refund Requested |   Training |   Testing |
|-------------------:|-----------:|----------:|
|                  0 |       2858 |       715 |
|                  1 |        342 |        85 |

The dataset was split 80/20 using random_state=42 and stratification on refund_requested. Customer segment was one-hot encoded for modelling.

### 2. Baseline model performance

| Model               |   Accuracy |   Precision |   Recall |     F1 |   ROC AUC |   TN |   FP |   FN |   TP |
|:--------------------|-----------:|------------:|---------:|-------:|----------:|-----:|-----:|-----:|-----:|
| Always No Refund    |     0.8938 |      0      |   0      | 0      |    0.5    |  715 |    0 |   85 |    0 |
| Logistic Regression |     0.9138 |      0.9    |   0.2118 | 0.3429 |    0.7901 |  713 |    2 |   67 |   18 |
| Random Forest       |     0.9125 |      0.9412 |   0.1882 | 0.3137 |    0.7454 |  714 |    1 |   69 |   16 |
| XGBoost             |     0.9062 |      0.6923 |   0.2118 | 0.3243 |    0.7103 |  707 |    8 |   67 |   18 |

The always-no-refund baseline achieves 89.38% accuracy despite identifying no positive cases. Accuracy alone is therefore misleading for this imbalanced classification problem.

### 3. Five-fold stratified cross-validation

|   Fold |   Logistic Regression |   Random Forest |   XGBoost |
|-------:|----------------------:|----------------:|----------:|
|      1 |                0.7825 |          0.7301 |    0.7286 |
|      2 |                0.7691 |          0.7426 |    0.6588 |
|      3 |                0.7157 |          0.696  |    0.7038 |
|      4 |                0.7796 |          0.7369 |    0.6987 |
|      5 |                0.7714 |          0.7219 |    0.7262 |

### Model performance and overfitting

| Model               |   Accuracy |   Precision |   Recall |     F1 |   ROC AUC |   TN |   FP |   FN |   TP |   Training AUC |   Mean CV AUC |   CV Std |   Overfitting Gap |
|:--------------------|-----------:|------------:|---------:|-------:|----------:|-----:|-----:|-----:|-----:|---------------:|--------------:|---------:|------------------:|
| Logistic Regression |     0.9138 |      0.9    |   0.2118 | 0.3429 |    0.7901 |  713 |    2 |   67 |   18 |         0.7867 |        0.7636 |   0.0245 |            0.023  |
| Random Forest       |     0.9125 |      0.9412 |   0.1882 | 0.3137 |    0.7454 |  714 |    1 |   69 |   16 |         1      |        0.7255 |   0.0163 |            0.2745 |
| XGBoost             |     0.9062 |      0.6923 |   0.2118 | 0.3243 |    0.7103 |  707 |    8 |   67 |   18 |         1      |        0.7032 |   0.0252 |            0.2968 |

ROC AUC was selected because it measures ranking performance across decision thresholds without relying on majority-class accuracy.

- Logistic Regression: training-to-CV AUC gap = 0.0230.

- Random Forest: training-to-CV AUC gap = 0.2745.

- XGBoost: training-to-CV AUC gap = 0.2968.

Logistic Regression shows a relatively small overfitting gap. The untuned Random Forest and XGBoost models show substantial overfitting.

### 4. Hyperparameter tuning

| Model               |   Combinations Evaluated | Best Parameters                                                                                                         |   Training AUC |   Mean CV AUC |   CV Std |   Overfitting Gap |   Accuracy |   Precision |   Recall |     F1 |   ROC AUC |   TN |   FP |   FN |   TP |
|:--------------------|-------------------------:|:------------------------------------------------------------------------------------------------------------------------|---------------:|--------------:|---------:|------------------:|-----------:|------------:|---------:|-------:|----------:|-----:|-----:|-----:|-----:|
| Tuned Random Forest |                        9 | {'max_depth': 5, 'min_samples_leaf': 5}                                                                                 |         0.8466 |        0.7633 |   0.0293 |            0.0833 |     0.9125 |      1      |   0.1765 | 0.3    |    0.7778 |  715 |    0 |   70 |   15 |
| Tuned XGBoost       |                       15 | {'subsample': 0.7, 'reg_lambda': 1, 'n_estimators': 50, 'max_depth': 2, 'learning_rate': 0.05, 'colsample_bytree': 0.7} |         0.8013 |        0.7733 |   0.0325 |            0.028  |     0.915  |      0.9474 |   0.2118 | 0.3462 |    0.7934 |  714 |    1 |   67 |   18 |

**Tuned Random Forest**: 9 combinations evaluated. Best parameters: {'max_depth': 5, 'min_samples_leaf': 5}. Best CV AUC: 0.7633.

**Tuned XGBoost**: 15 combinations evaluated. Best parameters: {'subsample': 0.7, 'reg_lambda': 1, 'n_estimators': 50, 'max_depth': 2, 'learning_rate': 0.05, 'colsample_bytree': 0.7}. Best CV AUC: 0.7733.

Best untuned model: Logistic Regression.

Champion: Tuned XGBoost, selected using mean CV AUC (0.7733), not test performance.

### 5. Decision threshold and business cost

|   Threshold |   TN |   FP |   FN |   TP |   Precision |   Recall |     F1 |   Total Cost (INR) |
|------------:|-----:|-----:|-----:|-----:|------------:|---------:|-------:|-------------------:|
|         0.2 |  657 |   58 |   48 |   37 |      0.3895 |   0.4353 | 0.4111 |               6630 |
|         0.3 |  702 |   13 |   60 |   25 |      0.6579 |   0.2941 | 0.4065 |               7395 |
|         0.4 |  714 |    1 |   66 |   19 |      0.95   |   0.2235 | 0.3619 |               7935 |
|         0.5 |  714 |    1 |   67 |   18 |      0.9474 |   0.2118 | 0.3462 |               8055 |

Cost assumptions: INR 15 per false positive and INR 120 per false negative.

Selected threshold: 0.2. Estimated cost decreases from INR 8,055 to INR 6,630, a reduction of INR 1,425 (17.69%).

The threshold was selected on the test set, as specified in the assignment. This limits the independence of the final threshold-based evaluation; production systems should use separate validation data.

### 6. Champion at selected threshold

|   Accuracy |   Precision |   Recall |     F1 |   ROC AUC |   TN |   FP |   FN |   TP |
|-----------:|------------:|---------:|-------:|----------:|-----:|-----:|-----:|-----:|
|     0.8675 |      0.3895 |   0.4353 | 0.4111 |    0.7934 |  657 |   58 |   48 |   37 |

### 7. L1 and L2 regularisation

| feature                       |   L1_coefficient |   L2_coefficient | removed_by_L1   |
|:------------------------------|-----------------:|-----------------:|:----------------|
| order_hour                    |           0.0092 |           0.0334 | False           |
| items_count                   |           0.1168 |           0.1446 | False           |
| order_value_inr               |           0      |          -0.064  | True            |
| delivery_distance_km          |           0      |          -0.0296 | True            |
| promised_eta_min              |           0      |          -0.0724 | True            |
| actual_delivery_min           |           0.062  |           0.3821 | False           |
| restaurant_rating             |          -0.4022 |          -0.417  | False           |
| customer_age                  |           0      |           0.0084 | True            |
| customer_tenure_days          |           0      |          -0.0663 | True            |
| orders_last_90d               |          -0.07   |          -0.1792 | False           |
| avg_order_value_inr           |           0.0176 |           0.0726 | False           |
| is_high_value_order           |           0      |          -0.0518 | True            |
| order_month                   |           0      |           0.0376 | True            |
| order_dayofweek               |           0      |           0.0277 | True            |
| is_weekend                    |           0      |          -0.0442 | True            |
| delay_min                     |           0.9493 |           0.5007 | False           |
| delay_ratio                   |           0      |           0.2079 | True            |
| value_per_item                |           0      |          -0.0025 | True            |
| membership_level_code         |           0      |           0.0336 | True            |
| city_tier_Metro               |           0      |           0.0123 | True            |
| city_tier_Tier-2              |           0      |          -0.0123 | True            |
| cuisine_category_Biryani      |          -0.0081 |          -0.0437 | False           |
| cuisine_category_Chinese      |           0.0145 |           0.047  | False           |
| cuisine_category_Desserts     |          -0.0019 |          -0.0406 | False           |
| cuisine_category_Fast Food    |           0.0272 |           0.0493 | False           |
| cuisine_category_North Indian |           0      |           0.0091 | True            |
| cuisine_category_South Indian |           0      |          -0.0314 | True            |
| payment_mode_Card             |           0      |           0.0463 | True            |
| payment_mode_Cash on Delivery |           0      |           0.0503 | True            |
| payment_mode_UPI              |          -0.1256 |          -0.0951 | False           |
| payment_mode_Wallet           |           0      |           0.0347 | True            |
| weather_Clear                 |           0      |           0.0132 | True            |
| weather_Rain                  |           0      |          -0.0132 | True            |
| segment_0                     |           0      |          -0.0783 | True            |
| segment_1                     |           0      |           0.0469 | True            |
| segment_2                     |           0      |           0.0181 | True            |

Both models use StandardScaler, C=0.1 and the liblinear solver.

L1 zero coefficients: 24. L2 zero coefficients: 0.

Features removed by L1: order_value_inr, delivery_distance_km, promised_eta_min, customer_age, customer_tenure_days, is_high_value_order, order_month, order_dayofweek, is_weekend, delay_ratio, value_per_item, membership_level_code, city_tier_Metro, city_tier_Tier-2, cuisine_category_North Indian, cuisine_category_South Indian, payment_mode_Card, payment_mode_Cash on Delivery, payment_mode_Wallet, weather_Clear, weather_Rain, segment_0, segment_1, segment_2.

### 8. Impurity and permutation importance

| Feature              |   Impurity Importance |   Permutation Importance |   Permutation Std | Weak Signal   |
|:---------------------|----------------------:|-------------------------:|------------------:|:--------------|
| delay_ratio          |                0.1098 |                   0.0483 |            0.015  | False         |
| delay_min            |                0.1093 |                   0.0416 |            0.0155 | False         |
| actual_delivery_min  |                0.0868 |                   0.0175 |            0.0118 | False         |
| delivery_distance_km |                0.0587 |                   0.0054 |            0.0072 | True          |
| value_per_item       |                0.0556 |                  -0.0036 |            0.0081 | True          |
| restaurant_rating    |                0.0542 |                   0.0159 |            0.0106 | False         |
| customer_tenure_days |                0.0537 |                   0.0014 |            0.0051 | True          |
| order_value_inr      |                0.053  |                  -0.0033 |            0.0072 | True          |
| avg_order_value_inr  |                0.0513 |                   0.0009 |            0.0095 | True          |
| promised_eta_min     |                0.0467 |                  -0.0022 |            0.0073 | True          |

Random Forest OOB score: 0.9041.

Delivery delay and actual delivery duration are plausible predictors because delayed orders may generate customer dissatisfaction. Restaurant rating may also reflect differences in customer experience, although importance does not establish causation.

Features showing weak permutation signal: delivery_distance_km, value_per_item, customer_tenure_days, order_value_inr, avg_order_value_inr, promised_eta_min.

Weak signal is defined here as mean permutation importance less than or equal to its standard deviation. This is an exploratory heuristic, not a statistical test. No features were removed using test results.

### 9. Fairness by city tier

| City Tier   |   Sample Size |   Actual Positives |   Actual Refund Rate |   TN |   FP |   FN |   TP |   Positive Prediction Rate |   Recall |   Precision |   False Positive Rate |
|:------------|--------------:|-------------------:|---------------------:|-----:|-----:|-----:|-----:|---------------------------:|---------:|------------:|----------------------:|
| Metro       |           634 |                 67 |               0.1057 |  529 |   38 |   38 |   29 |                     0.1057 |   0.4328 |      0.4328 |                0.067  |
| Tier-2      |           166 |                 18 |               0.1084 |  128 |   20 |   10 |    8 |                     0.1687 |   0.4444 |      0.2857 |                0.1351 |

### Absolute fairness gaps

| Metric                   |   Absolute Gap |   Gap (pp) | Assessment   |
|:-------------------------|---------------:|-----------:|:-------------|
| Positive Prediction Rate |         0.063  |     6.2996 | Monitor      |
| Recall                   |         0.0116 |     1.1609 | Small gap    |
| Precision                |         0.1471 |    14.7122 | Investigate  |
| False Positive Rate      |         0.0681 |     6.8116 | Monitor      |

Gaps up to five percentage points are considered provisionally acceptable; gaps above five and up to ten require monitoring; larger gaps require investigation. These are project-specific monitoring rules.

Recall is similar across city tiers, but Tier-2 has lower precision and a higher false positive rate. The precision gap requires investigation.

A proposed mitigation is reweighting training observations by city tier and refund outcome, followed by independent validation.

The group differences are indicative only because the Tier-2 test group contains just 18 actual positive cases.

### 10. Known limitations

- The dataset is synthetic and may not represent real customer behaviour.
- Cleaning and segmentation use the full dataset by design, which is a known simplification.
- Customers may appear in both training and testing sets.
- Actual delivery duration is only available after delivery.
- Threshold selection uses the test set.
- Estimated costs are based on assumed costs, not realised financial savings.
- Refund-request probability is not evidence of fraud or refund eligibility.
- Human review is required for adverse customer decisions.
