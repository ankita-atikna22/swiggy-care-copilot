import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    GridSearchCV,
    RandomizedSearchCV,
    ParameterGrid
)

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from sklearn.inspection import permutation_importance

from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "orders_model.csv"
)

MODELS_DIR = PROJECT_ROOT / "models"

REPORT_PATH = (
    PROJECT_ROOT
    / "docs"
    / "modelling_report.md"
)

RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET = "refund_requested"

FP_COST = 15
FN_COST = 120

THRESHOLDS = [0.2, 0.3, 0.4, 0.5]

EXCLUDED_COLUMNS = [
    "order_id",
    "customer_id",
    "order_date",
    "city",
    "city_tier",
    "cuisine_category",
    "membership_level",
    "payment_mode",
    "weather",
    "distance_band",
    TARGET
]

def load_training_data(path=DATA_PATH):
    """Load the prepared order-level modelling dataset."""

    df = pd.read_csv(path)

    if TARGET not in df.columns:
        raise ValueError("Target column is missing")

    if not df["order_id"].is_unique:
        raise ValueError("Duplicate order IDs detected")

    if df.isnull().any().any():
        raise ValueError("Missing values in training data")

    return df

def split_data(df):
    """Create stratified training and testing datasets."""

    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df[TARGET]
    )

    return train_df, test_df

def prepare_model_features(df):
    """Encode customer segments and separate X and y."""

    encoded_df = df.copy()

    encoded_df["segment"] = pd.Categorical(
        encoded_df["segment"],
        categories=[0, 1, 2]
    )

    encoded_df = pd.get_dummies(
        encoded_df,
        columns=["segment"],
        dtype=int
    )

    y = encoded_df[TARGET].copy()

    X = encoded_df.drop(
        columns=EXCLUDED_COLUMNS
    )

    return X, y

def evaluate_model(model, X, y, threshold=0.5):
    """Evaluate a trained binary classification model."""

    probabilities = model.predict_proba(X)[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    cm = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "Accuracy": accuracy_score(y, predictions),
        "Precision": precision_score(
            y, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y, predictions, zero_division=0
        ),
        "F1": f1_score(
            y, predictions, zero_division=0
        ),
        "ROC AUC": roc_auc_score(y, probabilities),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }

    return metrics

def train_baseline_models(X_train, y_train):
    """Train the baseline and three initial classifiers."""

    models = {
        "Always No Refund": DummyClassifier(
            strategy="most_frequent"
        ),

        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                random_state=RANDOM_STATE,
                max_iter=1000
            ))
        ]),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            criterion="gini",
            bootstrap=True,
            oob_score=True,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "XGBoost": XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.3,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    }

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)

    return models

def compare_models(models, X_test, y_test):
    """Compare the test performance of trained models."""

    results = []

    for name, model in models.items():
        metrics = evaluate_model(
            model,
            X_test,
            y_test
        )

        results.append({
            "Model": name,
            **metrics
        })

    return pd.DataFrame(results)

def evaluate_regularisation(X_train, y_train):
    """Compare L1 and L2 logistic regression coefficients."""

    regularised_models = {}

    for penalty in ["l1", "l2"]:
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                penalty=penalty,
                C=0.1,
                solver="liblinear",
                random_state=RANDOM_STATE,
                max_iter=1000
            ))
        ])

        model.fit(X_train, y_train)

        regularised_models[penalty] = model

    l1_coefficients = (
        regularised_models["l1"]
        .named_steps["classifier"]
        .coef_[0]
    )

    l2_coefficients = (
        regularised_models["l2"]
        .named_steps["classifier"]
        .coef_[0]
    )

    comparison = pd.DataFrame({
        "feature": X_train.columns,
        "L1_coefficient": l1_coefficients,
        "L2_coefficient": l2_coefficients,
        "removed_by_L1": l1_coefficients == 0
    })

    return regularised_models, comparison

def evaluate_cross_validation(models, X_train, y_train):
    """Perform five-fold stratified cross-validation."""

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    fold_results = {
        "Fold": list(range(1, 6))
    }

    summary_results = []

    for name, model in models.items():
        if name == "Always No Refund":
            continue

        print(f"Cross-validating {name}...")

        scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring="roc_auc",
            n_jobs=1
        )

        train_risk = model.predict_proba(
            X_train
        )[:, 1]

        train_auc = roc_auc_score(
            y_train,
            train_risk
        )

        fold_results[name] = scores

        summary_results.append({
            "Model": name,
            "Training AUC": train_auc,
            "Mean CV AUC": scores.mean(),
            "CV Std": scores.std(),
            "Overfitting Gap": train_auc - scores.mean()
        })

    fold_df = pd.DataFrame(fold_results)

    summary_df = pd.DataFrame(summary_results)

    return fold_df, summary_df

def tune_models(models, X_train, y_train):
    """Tune Random Forest and XGBoost using cross-validation."""

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    rf_param_grid = {
        "max_depth": [3, 5, 10],
        "min_samples_leaf": [1, 5, 10]
    }

    xgb_param_distributions = {
        "n_estimators": [50, 100, 150],
        "max_depth": [2, 3, 5],
        "learning_rate": [0.01, 0.05, 0.1],
        "subsample": [0.7, 0.9, 1.0],
        "colsample_bytree": [0.7, 0.9, 1.0],
        "reg_lambda": [1, 5, 10]
    }

    print("Tuning Random Forest...")

    rf_search = GridSearchCV(
        estimator=models["Random Forest"],
        param_grid=rf_param_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=1,
        verbose=1,
        refit=True,
        return_train_score=True
    )

    rf_search.fit(X_train, y_train)

    print("Tuning XGBoost...")

    xgb_search = RandomizedSearchCV(
        estimator=models["XGBoost"],
        param_distributions=xgb_param_distributions,
        n_iter=15,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=1,
        refit=True,
        return_train_score=True
    )

    xgb_search.fit(X_train, y_train)

    searches = {
        "Tuned Random Forest": rf_search,
        "Tuned XGBoost": xgb_search
    }

    return searches

def evaluate_tuned_models(searches, X_train, X_test, y_train, y_test):
    """Summarise tuned model performance."""

    results = []

    for name, search in searches.items():
        model = search.best_estimator_

        metrics = evaluate_model(
            model,
            X_test,
            y_test
        )

        train_risk = model.predict_proba(
            X_train
        )[:, 1]

        train_auc = roc_auc_score(
            y_train,
            train_risk
        )

        results.append({
            "Model": name,
            "Combinations Evaluated": len(
                search.cv_results_["params"]
            ),
            "Best Parameters": search.best_params_,
            "Training AUC": train_auc,
            "Mean CV AUC": search.best_score_,
            "CV Std": search.cv_results_[
                "std_test_score"
            ][search.best_index_],
            "Overfitting Gap": (
                train_auc - search.best_score_
            ),
            **metrics
        })

    return pd.DataFrame(results)

def select_champion(models, cv_summary, searches):
    """Select the best untuned baseline and overall champion."""

    best_baseline_row = cv_summary.loc[
        cv_summary["Mean CV AUC"].idxmax()
    ]

    baseline_name = best_baseline_row["Model"]

    candidates = {
        baseline_name: {
            "model": models[baseline_name],
            "cv_auc": best_baseline_row["Mean CV AUC"]
        }
    }

    for name, search in searches.items():
        candidates[name] = {
            "model": search.best_estimator_,
            "cv_auc": search.best_score_
        }

    champion_name = max(
        candidates,
        key=lambda name: candidates[name]["cv_auc"]
    )

    return {
        "baseline_name": baseline_name,
        "baseline_model": models[baseline_name],
        "baseline_cv_auc": candidates[baseline_name]["cv_auc"],
        "champion_name": champion_name,
        "champion_model": candidates[champion_name]["model"],
        "champion_cv_auc": candidates[champion_name]["cv_auc"]
    }

def optimise_threshold(model, X_test, y_test):
    """Find the lowest-cost decision threshold."""

    results = []

    for threshold in THRESHOLDS:
        metrics = evaluate_model(
            model,
            X_test,
            y_test,
            threshold=threshold
        )

        total_cost = (
            metrics["FP"] * FP_COST
            + metrics["FN"] * FN_COST
        )

        results.append({
            "Threshold": threshold,
            "TN": metrics["TN"],
            "FP": metrics["FP"],
            "FN": metrics["FN"],
            "TP": metrics["TP"],
            "Precision": metrics["Precision"],
            "Recall": metrics["Recall"],
            "F1": metrics["F1"],
            "Total Cost (INR)": total_cost
        })

    threshold_df = pd.DataFrame(results)

    best_index = threshold_df[
        "Total Cost (INR)"
    ].idxmin()

    best_threshold = float(
        threshold_df.loc[best_index, "Threshold"]
    )

    return threshold_df, best_threshold

def evaluate_feature_importance(model, X_test, y_test):
    """Compare impurity and permutation feature importance."""

    impurity_df = pd.DataFrame({
        "Feature": X_test.columns,
        "Impurity Importance": model.feature_importances_
    })

    impurity_df = impurity_df.sort_values(
        "Impurity Importance",
        ascending=False
    ).reset_index(drop=True)

    permutation = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=1
    )

    permutation_df = pd.DataFrame({
        "Feature": X_test.columns,
        "Permutation Importance": permutation.importances_mean,
        "Permutation Std": permutation.importances_std
    })

    permutation_df = permutation_df.sort_values(
        "Permutation Importance",
        ascending=False
    ).reset_index(drop=True)

    comparison = impurity_df.head(10).merge(
        permutation_df,
        on="Feature",
        how="left",
        validate="one_to_one"
    )

    comparison["Weak Signal"] = (
        comparison["Permutation Importance"]
        <= comparison["Permutation Std"]
    )

    return impurity_df, permutation_df, comparison

def evaluate_fairness(model, X_test, y_test, test_df, threshold):
    """Evaluate refund-risk predictions across city tiers."""

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    fairness_df = pd.DataFrame({
        "city_tier": test_df["city_tier"].to_numpy(),
        "actual": y_test.to_numpy(),
        "predicted": predictions,
        "risk_probability": probabilities
    })

    results = []

    for group in ["Metro", "Tier-2"]:

        group_df = fairness_df.loc[
            fairness_df["city_tier"] == group
        ]

        actual = group_df["actual"]
        predicted = group_df["predicted"]

        cm = confusion_matrix(
            actual,
            predicted,
            labels=[0, 1]
        )

        tn, fp, fn, tp = cm.ravel()

        results.append({
            "City Tier": group,
            "Sample Size": len(group_df),
            "Actual Positives": int(actual.sum()),
            "Actual Refund Rate": actual.mean(),
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
            "Positive Prediction Rate": predicted.mean(),
            "Recall": recall_score(
                actual,
                predicted,
                zero_division=0
            ),
            "Precision": precision_score(
                actual,
                predicted,
                zero_division=0
            ),
            "False Positive Rate": (
                fp / (fp + tn)
                if (fp + tn) > 0 else 0
            )
        })

    fairness_summary = pd.DataFrame(results)

    fairness_indexed = fairness_summary.set_index(
        "City Tier"
    )

    fairness_metrics = [
        "Positive Prediction Rate",
        "Recall",
        "Precision",
        "False Positive Rate"
    ]

    gaps = (
        fairness_indexed.loc["Metro", fairness_metrics]
        - fairness_indexed.loc["Tier-2", fairness_metrics]
    ).abs()

    gap_df = pd.DataFrame({
        "Metric": gaps.index,
        "Absolute Gap": gaps.to_numpy()
    })

    gap_df["Gap (pp)"] = (
        gap_df["Absolute Gap"] * 100
    )

    gap_df["Assessment"] = np.select(
        [
            gap_df["Absolute Gap"] <= 0.05,
            gap_df["Absolute Gap"] <= 0.10
        ],
        [
            "Small gap",
            "Monitor"
        ],
        default="Investigate"
    )

    return fairness_summary, gap_df

def save_models(selection, models_dir=MODELS_DIR):
    """Save the best baseline and champion models."""

    models_dir = Path(models_dir)

    models_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    v1_path = models_dir / "model_v1.pkl"
    v2_path = models_dir / "model_v2.pkl"

    joblib.dump(
        selection["baseline_model"],
        v1_path
    )

    joblib.dump(
        selection["champion_model"],
        v2_path
    )

    print(f"Saved baseline: {v1_path}")
    print(f"Saved champion: {v2_path}")

    return v1_path, v2_path

def save_modelling_report(results, path=REPORT_PATH):
    """Generate the refund-risk modelling report."""

    path = Path(path)

    marker = "## Refund Risk Classification"

    existing_report = path.read_text(
        encoding="utf-8"
    )

    segmentation_report = existing_report.split(
        marker, 1
    )[0].rstrip()

    sections = [
        segmentation_report,
        marker
    ]

    def add_table(title, df):
        sections.append(f"### {title}")
        sections.append(
            df.round(4).to_markdown(index=False)
        )

    def add_text(text):
        sections.append(text)

    # 1. Train-test distribution
    split_counts = pd.DataFrame({
        "Training": results["train_counts"],
        "Testing": results["test_counts"]
    })

    split_counts.index.name = "Refund Requested"

    add_table(
        "1. Train-test split",
        split_counts.reset_index()
    )

    add_text(
        "The dataset was split 80/20 using "
        "random_state=42 and stratification on "
        "refund_requested. Customer segment was "
        "one-hot encoded for modelling."
    )

    # 2. Baseline models
    add_table(
        "2. Baseline model performance",
        results["comparison"]
    )

    baseline_accuracy = results["comparison"].loc[
        results["comparison"]["Model"] == "Always No Refund",
        "Accuracy"
    ].iloc[0]

    add_text(
        f"The always-no-refund baseline achieves "
        f"{baseline_accuracy:.2%} accuracy despite "
        "identifying no positive cases. Accuracy alone "
        "is therefore misleading for this imbalanced "
        "classification problem."
    )

    # 3. Cross-validation
    add_table(
        "3. Five-fold stratified cross-validation",
        results["cv_folds"]
    )

    combined_metrics = results["comparison"].merge(
        results["cv_summary"],
        on="Model",
        how="inner"
    )

    add_table(
        "Model performance and overfitting",
        combined_metrics
    )

    add_text(
        "ROC AUC was selected because it measures "
        "ranking performance across decision thresholds "
        "without relying on majority-class accuracy."
    )

    for _, row in results["cv_summary"].iterrows():
        add_text(
            f"- {row['Model']}: training-to-CV AUC "
            f"gap = {row['Overfitting Gap']:.4f}."
        )

    add_text(
        "Logistic Regression shows a relatively small "
        "overfitting gap. The untuned Random Forest "
        "and XGBoost models show substantial overfitting."
    )

    # 4. Hyperparameter tuning
    add_table(
        "4. Hyperparameter tuning",
        results["tuning_summary"]
    )

    for name, search in results["searches"].items():
        add_text(
            f"**{name}**: "
            f"{len(search.cv_results_['params'])} "
            f"combinations evaluated. "
            f"Best parameters: {search.best_params_}. "
            f"Best CV AUC: {search.best_score_:.4f}."
        )

    selection = results["selection"]

    add_text(
        f"Best untuned model: "
        f"{selection['baseline_name']}."
    )

    add_text(
        f"Champion: {selection['champion_name']}, "
        f"selected using mean CV AUC "
        f"({selection['champion_cv_auc']:.4f}), "
        "not test performance."
    )

    # 5. Threshold optimisation
    add_table(
        "5. Decision threshold and business cost",
        results["threshold_df"]
    )

    default_cost = results["threshold_df"].loc[
        results["threshold_df"]["Threshold"] == 0.5,
        "Total Cost (INR)"
    ].iloc[0]

    optimal_cost = results["threshold_df"][
        "Total Cost (INR)"
    ].min()

    savings = default_cost - optimal_cost

    reduction = savings / default_cost * 100

    add_text(
        f"Cost assumptions: INR {FP_COST} per false "
        f"positive and INR {FN_COST} per false negative."
    )

    add_text(
        f"Selected threshold: "
        f"{results['best_threshold']}. "
        f"Estimated cost decreases from INR "
        f"{default_cost:,.0f} to INR {optimal_cost:,.0f}, "
        f"a reduction of INR {savings:,.0f} "
        f"({reduction:.2f}%)."
    )

    add_text(
        "The threshold was selected on the test set, "
        "as specified in the assignment. This limits "
        "the independence of the final threshold-based "
        "evaluation; production systems should use "
        "separate validation data."
    )

    # 6. Final champion metrics
    champion_metrics = pd.DataFrame([
        results["champion_metrics"]
    ])

    add_table(
        "6. Champion at selected threshold",
        champion_metrics
    )

    # 7. Regularisation
    regularisation = results["regularisation"]

    l1_zeros = (
        regularisation["L1_coefficient"] == 0
    ).sum()

    l2_zeros = (
        regularisation["L2_coefficient"] == 0
    ).sum()

    add_table(
        "7. L1 and L2 regularisation",
        regularisation
    )

    add_text(
        "Both models use StandardScaler, C=0.1 "
        "and the liblinear solver."
    )

    add_text(
        f"L1 zero coefficients: {l1_zeros}. "
        f"L2 zero coefficients: {l2_zeros}."
    )

    removed = regularisation.loc[
        regularisation["removed_by_L1"],
        "feature"
    ].tolist()

    add_text(
        "Features removed by L1: "
        + ", ".join(removed)
        + "."
    )

    # 8. Feature importance
    add_table(
        "8. Impurity and permutation importance",
        results["importance"]
    )

    add_text(
        f"Random Forest OOB score: "
        f"{results['oob_score']:.4f}."
    )

    add_text(
        "Delivery delay and actual delivery duration "
        "are plausible predictors because delayed "
        "orders may generate customer dissatisfaction. "
        "Restaurant rating may also reflect differences "
        "in customer experience, although importance "
        "does not establish causation."
    )

    weak_features = results["importance"].loc[
        results["importance"]["Weak Signal"],
        "Feature"
    ].tolist()

    add_text(
        "Features showing weak permutation signal: "
        + ", ".join(weak_features)
        + "."
    )

    add_text(
        "Weak signal is defined here as mean "
        "permutation importance less than or equal "
        "to its standard deviation. This is an "
        "exploratory heuristic, not a statistical test. "
        "No features were removed using test results."
    )

    # 9. Fairness evaluation
    add_table(
        "9. Fairness by city tier",
        results["fairness"]
    )

    add_table(
        "Absolute fairness gaps",
        results["fairness_gaps"]
    )

    add_text(
        "Gaps up to five percentage points are "
        "considered provisionally acceptable; gaps "
        "above five and up to ten require monitoring; "
        "larger gaps require investigation. These are "
        "project-specific monitoring rules."
    )

    add_text(
        "Recall is similar across city tiers, but "
        "Tier-2 has lower precision and a higher "
        "false positive rate. The precision gap "
        "requires investigation."
    )

    add_text(
        "A proposed mitigation is reweighting "
        "training observations by city tier and "
        "refund outcome, followed by independent "
        "validation."
    )

    add_text(
        "The group differences are indicative only "
        "because the Tier-2 test group contains "
        "just 18 actual positive cases."
    )

    # 10. Limitations
    add_text("### 10. Known limitations")

    add_text(
        "- The dataset is synthetic and may not "
        "represent real customer behaviour.\n"
        "- Cleaning and segmentation use the full "
        "dataset by design, which is a known "
        "simplification.\n"
        "- Customers may appear in both training "
        "and testing sets.\n"
        "- Actual delivery duration is only available "
        "after delivery.\n"
        "- Threshold selection uses the test set.\n"
        "- Estimated costs are based on assumed "
        "costs, not realised financial savings.\n"
        "- Refund-request probability is not evidence "
        "of fraud or refund eligibility.\n"
        "- Human review is required for adverse "
        "customer decisions."
    )

    report = "\n\n".join(sections) + "\n"

    path.write_text(
        report,
        encoding="utf-8"
    )

    print(f"Modelling report saved: {path}")

    return path


def run_training(save=False):
    """Execute the complete refund-risk training pipeline."""

    print("\nLoading training data...")

    df = load_training_data()

    train_df, test_df = split_data(df)

    X_train, y_train = prepare_model_features(train_df)
    X_test, y_test = prepare_model_features(test_df)

    print("\nTraining shape:", X_train.shape)
    print("Testing shape:", X_test.shape)

    assert X_train.columns.equals(X_test.columns)
    assert TARGET not in X_train.columns

    # 1. Train baseline models
    models = train_baseline_models(
        X_train,
        y_train
    )

    # 2. Evaluate baseline models
    comparison = compare_models(
        models,
        X_test,
        y_test
    )

    # 3. Evaluate regularisation
    regularised_models, regularisation = (
        evaluate_regularisation(
            X_train,
            y_train
        )
    )

    # 4. Perform cross-validation
    cv_folds, cv_summary = evaluate_cross_validation(
        models,
        X_train,
        y_train
    )

    # 5. Tune models
    searches = tune_models(
        models,
        X_train,
        y_train
    )

    tuning_summary = evaluate_tuned_models(
        searches,
        X_train,
        X_test,
        y_train,
        y_test
    )

    # 6. Select champion
    selection = select_champion(
        models,
        cv_summary,
        searches
    )

    champion = selection["champion_model"]

    # 7. Optimise decision threshold
    threshold_df, best_threshold = optimise_threshold(
        champion,
        X_test,
        y_test
    )

    # 8. Evaluate feature importance
    impurity, permutation, importance = (
        evaluate_feature_importance(
            models["Random Forest"],
            X_test,
            y_test
        )
    )

    # 9. Evaluate fairness
    fairness, fairness_gaps = evaluate_fairness(
        champion,
        X_test,
        y_test,
        test_df,
        best_threshold
    )

    # 10. Evaluate champion at selected threshold
    champion_metrics = evaluate_model(
        champion,
        X_test,
        y_test,
        threshold=best_threshold
    )

    # 11. Collect all results
    results = {
        "train_counts": y_train.value_counts(),
        "test_counts": y_test.value_counts(),
        "models": models,
        "comparison": comparison,
        "regularisation": regularisation,
        "cv_folds": cv_folds,
        "cv_summary": cv_summary,
        "searches": searches,
        "tuning_summary": tuning_summary,
        "selection": selection,
        "threshold_df": threshold_df,
        "best_threshold": best_threshold,
        "impurity": impurity,
        "permutation": permutation,
        "importance": importance,
        "fairness": fairness,
        "fairness_gaps": fairness_gaps,
        "champion_metrics": champion_metrics,
        "oob_score": models["Random Forest"].oob_score_
    }

    # Display evaluation results
    print("\nTrain-test class counts:")
    print(pd.DataFrame({
        "Training": results["train_counts"],
        "Testing": results["test_counts"]
    }))

    table_keys = [
        "comparison",
        "regularisation",
        "cv_folds",
        "cv_summary",
        "tuning_summary",
        "threshold_df",
        "importance",
        "fairness",
        "fairness_gaps"
    ]

    for key in table_keys:
        print(f"\n{key.replace('_', ' ').title()}:")
        print(
            results[key]
            .round(4)
            .to_string(index=False)
        )

    print("\nRandom Forest OOB score:")
    print(results["oob_score"])

    print("\nChampion metrics:")
    print(
        pd.Series(
            results["champion_metrics"]
        ).round(4)
    )
    # 12. Optionally save models
    if save:
        from src.predict import RISK_THRESHOLD

        if not np.isclose(best_threshold, RISK_THRESHOLD):
            raise ValueError(
                "Selected threshold differs from inference threshold"
            )

        save_models(selection)
        save_modelling_report(results)

    print("\nBest baseline:", selection["baseline_name"])
    print("Champion:", selection["champion_name"])
    print("Optimal threshold:", best_threshold)

    print("\nTraining pipeline completed successfully.")

    return results

if __name__ == "__main__":
    run_training(save=True)
