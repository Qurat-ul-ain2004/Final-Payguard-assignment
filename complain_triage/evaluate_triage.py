
import pandas as pd
from pathlib import Path
from rules import SENSITIVE_TERMS, matched_terms

# Find the data folder
project_root = Path(__file__).resolve().parent.parent
data_folder = project_root / "data"

# Load AI predictions and human labels
results = pd.read_csv(data_folder / "cfpb_triage_results.csv")
expected = pd.read_csv(data_folder / "human_labeling_sheet.csv")

# Check for duplicate complaint IDs
if expected["complaint_id"].duplicated().any():
    raise ValueError("Duplicate complaint IDs found in human_labeling_sheet.csv")

# Keep only successfully processed complaints
results = results[results["status"] == "success"].copy()

# Match AI predictions with human labels
df = results.merge(
    expected,
    on="complaint_id",
    how="inner",
    validate="one_to_one"
)

# Check whether all human-labelled complaints were matched
if len(df) != len(expected):
    missing = set(expected["complaint_id"]) - set(df["complaint_id"])

    raise ValueError(
        f"{len(missing)} labelled complaints are missing "
        f"from successful AI results: {missing}"
    )

if len(df) == 0:
    raise ValueError("No matching complaints available for evaluation.")


# Standardize category text
def clean_category(value):
    return (
        str(value)
        .strip()
        .lower()
        .replace("_", " ")
    )


# Convert AI's seven categories into four broad categories
category_mapping = {
    "payments billing": "billing refunds",
    "account services": "account access",
    "fraud security": "fraud security",
    "credit reporting": "general support",
    "debt collection": "general support",
    "loans mortgages": "general support",
    "general other": "general support"
}

# Clean AI categories
df["predicted_category_clean"] = (
    df["category"].apply(clean_category)
)

# Clean human categories
df["expected_category_clean"] = (
    df["expected_category"].apply(clean_category)
)

# Map AI categories into four broad categories
df["predicted_category_clean"] = (
    df["predicted_category_clean"].map(category_mapping)
)

# Map human categories into the same four broad categories
expected_mapping = {
    "billing refunds": "billing refunds",
    "account access": "account access",
    "fraud security": "fraud security",
    "general support": "general support",
    "debt collection": "general support",
    "loans mortgages": "general support",
    "credit reporting": "general support"
}

df["expected_category_clean"] = (
    df["expected_category_clean"].map(expected_mapping)
)

# Check for labels that could not be mapped
if df["predicted_category_clean"].isna().any():
    raise ValueError("Some AI categories could not be mapped.")

if df["expected_category_clean"].isna().any():
    raise ValueError("Some human categories could not be mapped.")

# Compare broad categories
df["routing_correct"] = (
    df["predicted_category_clean"] ==
    df["expected_category_clean"]
)

routing_accuracy = df["routing_correct"].mean()


# Convert values into True or False
def to_bool(value):

    if isinstance(value, bool):
        return value

    if str(value).strip().lower() == "true":
        return True

    if str(value).strip().lower() == "false":
        return False

    raise ValueError(f"Invalid human review value: {value}")


# Find complaints with missing human review labels
missing_labels = df[df["expected_human_review"].isna()]

if len(missing_labels) > 0:
    print("\nComplaints with missing human review labels:")
    print(
        missing_labels[
            ["complaint_id", "expected_category"]
        ].to_string(index=False)
    )
    raise ValueError("Please complete the missing human review labels.")

# Convert AI and human review decisions
df["predicted_review"] = df["requires_human"].apply(to_bool)
df["expected_review"] = df["expected_human_review"].apply(to_bool)


# Calculate confusion matrix values
tp = (
    df["predicted_review"] & df["expected_review"]
).sum()

fn = (
    ~df["predicted_review"] & df["expected_review"]
).sum()

fp = (
    df["predicted_review"] & ~df["expected_review"]
).sum()

tn = (
    ~df["predicted_review"] & ~df["expected_review"]
).sum()


# Calculate precision and recall
review_recall = tp / (tp + fn) if (tp + fn) else 0
review_precision = tp / (tp + fp) if (tp + fp) else 0


# Display evaluation results
print("\n===== PAYGUARD TRIAGE EVALUATION =====")

print("Human-labelled complaints:", len(expected))
print("Successfully evaluated complaints:", len(df))

print(f"Routing Accuracy: {routing_accuracy:.2%}")
print(f"Human Review Recall: {review_recall:.2%}")
print(f"Human Review Precision: {review_precision:.2%}")

print("\nHuman Review Confusion Matrix:")
print("True Positives:", tp)
print("False Negatives:", fn)
print("False Positives:", fp)
print("True Negatives:", tn)


# Show category-wise routing performance
print("\n===== CATEGORY-WISE ROUTING RESULTS =====")

category_results = df.groupby("expected_category_clean")[
    "routing_correct"
].agg(["count", "mean"])

category_results = category_results.rename(
    columns={
        "count": "complaints",
        "mean": "accuracy"
    }
)

print(category_results.to_string())


# Show incorrect routing decisions
print("\n===== INCORRECTLY ROUTED COMPLAINTS =====")

wrong = df[~df["routing_correct"]]

if len(wrong) > 0:
    print(
        wrong[
            [
                "complaint_id",
                "category",
                "expected_category"
            ]
        ].to_string(index=False)
    )
else:
    print("No incorrect routing decisions.")


# Show complaints that should have been reviewed but were not
print("\n===== MISSED HUMAN REVIEW CASES =====")

missed = df[
    df["expected_review"] & ~df["predicted_review"]
]

if len(missed) > 0:
    print(
        missed[
            [
                "complaint_id",
                "category",
                "urgency",
                "requires_human"
            ]
        ].to_string(index=False)
    )
else:
    print("No missed human-review cases.")


# ----------------------------------
# Compared with what?
# ----------------------------------

def wilson(successes, total, z=1.96):
    """95% range for a proportion from a small sample."""
    p = successes / total
    d = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / d
    half = z * ((p * (1 - p) / total + z * z / (4 * total ** 2)) ** 0.5) / d
    return centre - half, centre + half


def review_row(name, flags):
    flags = flags.astype(bool)
    caught = int((flags & df["expected_review"]).sum())
    total = int(df["expected_review"].sum())
    flagged = int(flags.sum())
    precision = caught / flagged if flagged else 0
    return {
        "approach": name,
        "caught": f"{caught} of {total}",
        "precision": f"{precision:.1%}",
        "flagged": f"{flagged} of {len(df)}"
    }


narratives = df["Consumer complaint narrative"]
rows = [
    review_row("Flag everything", pd.Series(True, index=df.index)),
    review_row("Keyword list only", narratives.apply(lambda t: bool(matched_terms(t)))),
    review_row("LLM + rules (current)", df["predicted_review"])
]

if "model_requires_human" in df.columns and df["model_requires_human"].notna().all():
    rows.insert(2, review_row("LLM only", df["model_requires_human"].apply(to_bool)))

print("\n===== HUMAN REVIEW BASELINES =====")
print(pd.DataFrame(rows).to_string(index=False))

low, high = wilson(int(tp), int(tp + fn))
print(f"\nReview recall 95% range: {low:.0%} to {high:.0%}")
low, high = wilson(int(df["routing_correct"].sum()), len(df))
print(f"Routing accuracy 95% range: {low:.0%} to {high:.0%}")

top = df["expected_category_clean"].value_counts()
print(f"Always guessing '{top.index[0]}': {top.iloc[0] / len(df):.2%} routing accuracy")

print("\nModel category (columns: label) for the labelled complaints:")
print(pd.crosstab(df["category"], df["expected_category_clean"]).to_string())

print("\n===== KEYWORD MATCHES (helpful / unnecessary) =====")
for term in SENSITIVE_TERMS:
    hit = narratives.str.lower().str.contains(term, regex=False)
    if hit.any():
        print(f"{term}: {int((hit & df['expected_review']).sum())} / "
              f"{int((hit & ~df['expected_review']).sum())}")

# Measured token cost (needs results produced by the current batch script)
all_results = pd.read_csv(data_folder / "cfpb_triage_results.csv")
if "input_tokens" in all_results.columns and all_results["input_tokens"].notna().any():
    measured = all_results.dropna(subset=["input_tokens", "output_tokens"])
    mean_in = measured["input_tokens"].mean()
    mean_out = measured["output_tokens"].mean()
    # Check these against the provider's current price list
    per_complaint = (mean_in * 0.075 + mean_out * 0.30) / 1_000_000
    print(f"\nMeasured tokens per complaint: {mean_in:.0f} in, {mean_out:.0f} out")
    print(f"API cost for 50,000 complaints: ${per_complaint * 50_000:.2f}")
else:
    print("\nToken usage not recorded in these results; API cost is still an assumption.")


# Save detailed comparison results
evaluation_path = data_folder / "triage_evaluation_details.csv"

df.to_csv(evaluation_path, index=False)

print("\nDetailed evaluation saved to:", evaluation_path)
