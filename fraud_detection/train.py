
import pandas as pd
import numpy as np
import joblib
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix
)


# ----------------------------------
# 1. Load the dataset
# ----------------------------------

project_root = Path(__file__).resolve().parent.parent
data_path = project_root / "data" / "creditcard.csv"
results_dir = Path(__file__).resolve().parent / "results"

if not data_path.exists():
    raise SystemExit(f"Dataset not found. Put creditcard.csv at: {data_path}")

df = pd.read_csv(
    r"C:\Users\user\Downloads\PayGuard full project\data\creditcard.csv"
)
# Clean column names
df.columns = df.columns.str.strip()

print("\nActual column names:")
print(df.columns.tolist())

print("\nDataset shape:")
print(df.shape)

print("\nFirst 5 rows:")
print(df.head())

print("Dataset shape:", df.shape)
print("Missing values:", df.isnull().sum().sum())
print("\nFraud distribution:")
print(df["Class"].value_counts())

print(
    "Fraud percentage:",
    round(df["Class"].mean() * 100, 3),
    "%"
)


# ----------------------------------
# 2. Sort transactions by time
# ----------------------------------

df = df.sort_values("Time").reset_index(drop=True)

# Keep Amount for business cost calculation
amounts = df["Amount"]

# Remove Time and Class from model features
X = df.drop(columns=["Class", "Time"])

# Target column
Y = df["Class"]


# ----------------------------------
# 3. Split into train, validation, test
# ----------------------------------

Train_end = int(len(df) * 0.70)
val_end = int(len(df) * 0.85)

X_train = X.iloc[:Train_end]
X_val = X.iloc[Train_end:val_end]
X_test = X.iloc[val_end:]

Y_train = Y.iloc[:Train_end]
Y_val = Y.iloc[Train_end:val_end]
Y_test = Y.iloc[val_end:]

# Amount values for validation and test
amount_val = amounts.iloc[Train_end:val_end]
amount_test = amounts.iloc[val_end:]


# Display split information
for name, target in [
    ("Train", Y_train),
    ("Validation", Y_val),
    ("Test", Y_test)
]:
    print(f"\n{name} set")
    print("Total transactions:", len(target))
    print("Fraud transactions:", target.sum())
    print("Fraud percentage:", round(target.mean() * 100, 3), "%")


# ----------------------------------
# 4. Train Naive Bayes baseline
# ----------------------------------

naive_model = make_pipeline(
    StandardScaler(),
    GaussianNB()
)

naive_model.fit(X_train, Y_train)

nb_scores = naive_model.predict_proba(X_val)[:, 1]

print("\nNaive Bayes Baseline")
print(
    "Average Precision:",
    average_precision_score(Y_val, nb_scores)
)


# ----------------------------------
# 5. Train Logistic Regression
# ----------------------------------

logistic_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    )
)

logistic_model.fit(X_train, Y_train)

lr_scores = logistic_model.predict_proba(X_val)[:, 1]


# ----------------------------------
# 6. Train Random Forest
# ----------------------------------

random_forest_model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

random_forest_model.fit(X_train, Y_train)

rf_scores = random_forest_model.predict_proba(X_val)[:, 1]


# ----------------------------------
# 7. Compare model performance
# ----------------------------------

print("\n===== MODEL COMPARISON =====")

print(
    "Naive Bayes AP:",
    round(average_precision_score(Y_val, nb_scores), 4)
)

print(
    "Logistic Regression AP:",
    round(average_precision_score(Y_val, lr_scores), 4)
)

print(
    "Random Forest AP:",
    round(average_precision_score(Y_val, rf_scores), 4)
)


# ----------------------------------
# 8. Select threshold using business cost
# ----------------------------------

# Illustrative assumptions, NOT actual PayGuard figures.
# Every alert (true or false) has to be reviewed by an analyst.
REVIEW_COST_PER_ALERT = 5.0
REVIEW_MINUTES_PER_ALERT = 5


def calculate_business_cost(
    actual,
    predictions,
    amounts,
    review_cost_per_alert
):

    alerts = predictions == 1
    false_positives = alerts & (actual == 0)

    # Fraudulent transactions that were missed
    false_negatives = (predictions == 0) & (actual == 1)

    missed_fraud_amount = amounts[false_negatives].sum()

    total_cost = (
        missed_fraud_amount +
        (alerts.sum() * review_cost_per_alert)
    )

    return (
        total_cost,
        false_positives.sum(),
        false_negatives.sum(),
        missed_fraud_amount
    )


# Test different thresholds on validation data

# ----------------------------------
# 8. Cost sensitivity analysis
# ----------------------------------

thresholds = np.arange(0.01, 1.00, 0.01)

models = {
    "Logistic Regression": (logistic_model, lr_scores),
    "Random Forest": (random_forest_model, rf_scores)
}

# Different assumed costs for reviewing one alert
review_cost_scenarios = [1, 5, 10, 25, 50]

best_model = None
best_model_name = None
best_threshold = None
lowest_cost = float("inf")

print("\n===== COST SENSITIVITY ANALYSIS =====")
print("Do nothing (no alerts) validation cost:",
      round(float(amount_val[Y_val == 1].sum()), 2))
sensitivity_rows = []

for review_cost in review_cost_scenarios:

    print(f"\nReview cost per alert: {review_cost}")

    scenario_results = []

    for model_name, (model, scores) in models.items():

        model_best_cost = float("inf")
        model_best_threshold = None

        for threshold in thresholds:

            predictions = (scores >= threshold).astype(int)

            cost, fp, fn, missed_amount = calculate_business_cost(
                Y_val,
                predictions,
                amount_val,
                review_cost
            )

            if cost < model_best_cost:
                model_best_cost = cost
                model_best_threshold = threshold

        scenario_results.append(
            (model_name, model, model_best_threshold, model_best_cost)
        )

        sensitivity_rows.append({
            "review_cost": review_cost,
            "model": model_name,
            "threshold": round(float(model_best_threshold), 2),
            "validation_cost": round(float(model_best_cost), 2)
        })

        print(
            f"{model_name}: "
            f"Best Threshold = {model_best_threshold:.2f}, "
            f"Estimated Cost = {model_best_cost:.2f}"
        )

        # Use review cost 5 as our original example assumption
        if review_cost == 5 and model_best_cost < lowest_cost:

            lowest_cost = model_best_cost
            best_model = model
            best_model_name = model_name
            best_threshold = model_best_threshold


print("\n===== SELECTED MODEL USING REVIEW COST 5 =====")
print("Model:", best_model_name)
print("Threshold:", best_threshold)
print("Validation estimated cost:", lowest_cost)

# ----------------------------------
# 9. Final test evaluation
# ----------------------------------

print("\n===== SELECTED MODEL =====")
print("Model:", best_model_name)
print("Selected threshold:", best_threshold)
print("Validation estimated cost:", lowest_cost)

# Generate predictions on untouched test data
test_scores = best_model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_scores >= best_threshold
).astype(int)

print("\n===== FINAL TEST RESULTS =====")

print("Accuracy:", accuracy_score(Y_test, test_predictions))

print(
    "Precision:",
    precision_score(Y_test, test_predictions, zero_division=0)
)

print(
    "Recall:",
    recall_score(Y_test, test_predictions, zero_division=0)
)

print(
    "F1 Score:",
    f1_score(Y_test, test_predictions, zero_division=0)
)

print(
    "Average Precision:",
    average_precision_score(Y_test, test_scores)
)


# Display confusion matrix
cm = confusion_matrix(
    Y_test,
    test_predictions,
    labels=[0, 1]
)

print("\nTest Confusion Matrix:")
print(cm)

tn, fp, fn, tp = cm.ravel()

print("True Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)


# ----------------------------------
# Business view of the test result
# ----------------------------------

test_cost, test_fp, test_fn, missed_amount = calculate_business_cost(
    Y_test,
    test_predictions,
    amount_test,
    REVIEW_COST_PER_ALERT
)

y = Y_test.to_numpy()
pred = test_predictions
amt = amount_test.to_numpy()

total_fraud_amount = float(amt[y == 1].sum())
caught_amount = float(amt[(y == 1) & (pred == 1)].sum())
alerts = int(pred.sum())
test_time = df["Time"].iloc[val_end:]
window_hours = float((test_time.max() - test_time.min()) / 3600)
analyst_hours = alerts * REVIEW_MINUTES_PER_ALERT / 60

# Bootstrap 95% ranges: resample the test transactions
rng = np.random.default_rng(42)
recalls, missed_amounts = [], []
for _ in range(2000):
    i = rng.integers(0, len(y), len(y))
    fraud = y[i] == 1
    if fraud.sum() == 0:
        continue
    recalls.append(pred[i][fraud].mean())
    missed_amounts.append(amt[i][fraud & (pred[i] == 0)].sum())

recall_range = np.percentile(recalls, [2.5, 97.5])
missed_range = np.percentile(missed_amounts, [2.5, 97.5])


def missed_profile(actual, predictions, amounts):
    missed = np.sort(
        amounts.to_numpy()[(actual.to_numpy() == 1) & (predictions == 0)]
    )[::-1]
    total = float(missed.sum())
    return {
        "missed_count": int(len(missed)),
        "missed_amount": round(total, 2),
        "three_largest": [round(float(v), 2) for v in missed[:3]],
        "share_of_three_largest":
            round(float(missed[:3].sum()) / total, 3) if total else 0.0
    }


val_scores = best_model.predict_proba(X_val)[:, 1]
val_predictions = (val_scores >= best_threshold).astype(int)

summary = {
    "assumptions": {
        "review_cost_per_alert": REVIEW_COST_PER_ALERT,
        "review_minutes_per_alert": REVIEW_MINUTES_PER_ALERT,
        "amount_note": "Dataset amount units; no stated currency. Exposure, not confirmed loss."
    },
    "model": best_model_name,
    "threshold": round(float(best_threshold), 2),
    "test": {
        "frauds": int((y == 1).sum()),
        "caught": int(((y == 1) & (pred == 1)).sum()),
        "missed": int(test_fn),
        "alerts": alerts,
        "false_alerts": int(test_fp),
        "total_fraud_amount": round(total_fraud_amount, 2),
        "caught_amount": round(caught_amount, 2),
        "missed_amount": round(float(missed_amount), 2),
        "cost_with_model": round(float(test_cost), 2),
        "cost_doing_nothing": round(total_fraud_amount, 2),
        "net_benefit": round(total_fraud_amount - float(test_cost), 2),
        "window_hours": round(window_hours, 1),
        "analyst_hours": round(analyst_hours, 1),
        "recall_95_range": [round(float(v), 3) for v in recall_range],
        "missed_amount_95_range": [round(float(v), 2) for v in missed_range],
        "average_precision": round(float(average_precision_score(Y_test, test_scores)), 4)
    },
    "missed_fraud_validation": missed_profile(Y_val, val_predictions, amount_val),
    "missed_fraud_test": missed_profile(Y_test, test_predictions, amount_test),
    "naive_bayes_check": {
        "validation_average_precision": round(float(average_precision_score(Y_val, nb_scores)), 4),
        "random_guess_average_precision": round(float(Y_val.mean()), 4),
        "share_of_scores_exactly_0_or_1": round(float(np.mean((nb_scores == 0) | (nb_scores == 1))), 3)
    },
    "validation_average_precision": {
        "Logistic Regression": round(float(average_precision_score(Y_val, lr_scores)), 4),
        "Random Forest": round(float(average_precision_score(Y_val, rf_scores)), 4)
    },
    "sensitivity": sensitivity_rows
}

results_dir.mkdir(exist_ok=True)
(results_dir / "fraud_results.json").write_text(json.dumps(summary, indent=2))

# Cost against threshold, validation data only
plt.figure(figsize=(7, 4))
for name, scores in [("Logistic Regression", lr_scores), ("Random Forest", rf_scores)]:
    costs = [
        calculate_business_cost(
            Y_val, (scores >= t).astype(int), amount_val, REVIEW_COST_PER_ALERT
        )[0]
        for t in thresholds
    ]
    plt.plot(thresholds, costs, label=name)
plt.axhline(amount_val[Y_val == 1].sum(), linestyle="--", color="gray", label="Do nothing")
plt.axvline(best_threshold, linestyle=":", color="black", label="Selected threshold")
plt.yscale("log")
plt.xlabel("Alert threshold")
plt.ylabel("Estimated cost (log scale)")
plt.title("Validation cost by threshold")
plt.legend()
plt.tight_layout()
plt.savefig(results_dir / "cost_curve.png", dpi=150)

print("\n===== BUSINESS SUMMARY (copy this back) =====")
print(json.dumps(summary, indent=2))


# ----------------------------------
# 10. Save the final model
# ----------------------------------

model_dir = Path(__file__).resolve().parent / "models"
model_dir.mkdir(parents=True, exist_ok=True)

model_path = model_dir / "fraud_model.joblib"

joblib.dump(
    {
        "model": best_model,
        "threshold": best_threshold,
        "feature_columns": X_train.columns.tolist()
    },
    model_path
)

print("\nFinal model saved successfully!")
print("Model location:", model_path)
