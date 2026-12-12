# Model Registry

## Refund Risk Prediction Models

Training dataset: data/processed/orders_model.csv

Target variable: refund_requested

Training samples: 3200
Test samples: 800
Number of model features: 36

| Version | File | Training Data | Model Type | Key Hyperparameters | Test ROC AUC | Test F1 (Threshold 0.5) | Date |
|---|---|---|---|---|---|---|---|
| v1 | model_v1.pkl | orders_model.csv | Logistic Regression with StandardScaler | C=1.0, L2, max_iter=1000 | 0.7901 | 0.3429 | 2026-12-12 |
| v2 | model_v2.pkl | orders_model.csv | Tuned XGBoost | n_estimators=50, max_depth=2, learning_rate=0.05, subsample=0.7, colsample_bytree=0.7, reg_lambda=1 | 0.7934 | 0.3462 | 2026-12-12 |

## Model Selection

Version 1 is the best untuned model, selected using
mean five-fold stratified cross-validation ROC AUC
of 0.7636.

Version 2 is the champion model, selected using
mean cross-validation ROC AUC of 0.7733 rather
than test-set performance.

## Champion Decision Threshold

- Risk threshold: 0.2
- Test precision: 0.3895
- Test recall: 0.4353
- Test F1: 0.4111
- Estimated test-set cost: INR 6630
- Default threshold cost: INR 8055
- Estimated cost reduction: 17.69%

## Responsible Use

The model predicts the likelihood of a refund request.
It does not determine fraud or refund eligibility.

Predictions should support proactive customer assistance
and must not automatically deny legitimate refunds.

## Limitations

- Models were trained using synthetic data.
- The decision threshold was selected on the test set
  according to the capstone workflow.
- Fairness findings are indicative because of limited
  positive samples in the Tier-2 group.
- Actual delivery duration is required for prediction.
- Production deployment requires independent validation
  and ongoing performance and fairness monitoring.