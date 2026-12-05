
import pandas as pd
from pathlib import Path

# Find project data folder
project_root = Path(__file__).resolve().parent.parent
data_folder = project_root / "data"

# Never overwrite human labels
output_path = data_folder / "human_labeling_sheet.csv"
if output_path.exists():
    raise SystemExit(
        f"{output_path.name} already exists and holds human labels. "
        "Rename it first if you really want a new blank sheet."
    )

# Read original complaints and AI results
complaints = pd.read_csv(data_folder / "cfpb_sample_400.csv")
results = pd.read_csv(data_folder / "cfpb_triage_results.csv")

# Keep only successfully processed complaints
results = results[results["status"] == "success"]

# Match complaints with their AI results
df = complaints.merge(
    results,
    left_on="Complaint ID",
    right_on="complaint_id",
    how="inner"
)

# Select 60 complaints randomly
sample = df.sample(
    n=min(60, len(df)),
    random_state=42
)

# Create a sheet for independent human labelling
labeling_sheet = sample[
    [
        "complaint_id",
        "Consumer complaint narrative"
    ]
].copy()

# Add empty columns for human decisions
labeling_sheet["expected_category"] = ""
labeling_sheet["expected_human_review"] = ""

# Save the labelling sheet
labeling_sheet.to_csv(output_path, index=False)

print("Human labelling sheet created!")
print("Complaints to label:", len(labeling_sheet))
print("Saved to:", output_path)
