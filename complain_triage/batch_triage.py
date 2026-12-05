
import pandas as pd
import sys
import time
from pathlib import Path
from triage import triage_complaint

# Find project folders and file locations
project_root = Path(__file__).resolve().parent.parent

input_path = project_root / "data" / "cfpb_sample_400.csv"
output_path = project_root / "data" / "cfpb_triage_results.csv"

# "--fresh" backs up earlier results and processes everything again
if "--fresh" in sys.argv and output_path.exists():
    backup = output_path.with_name(f"cfpb_triage_results_{int(time.time())}.csv")
    output_path.rename(backup)
    print("Earlier results moved to:", backup.name)

# Number of complaints to process in this batch
BATCH_SIZE = 100

# Delay between API requests
REQUEST_DELAY = 2

# Read the prepared complaints
df = pd.read_csv(input_path)

# Select the first 100 complaints from the prepared sample
df = df.head(BATCH_SIZE)

# Store previous results so completed work is not lost
if output_path.exists():

    previous_results = pd.read_csv(output_path)

    # Keep only successful results for skipping
    results = previous_results.to_dict("records")

    completed_ids = set(
        previous_results.loc[
            previous_results["status"] == "success",
            "complaint_id"
        ].astype(str)
    )

    print("Previous results found:", len(previous_results))

else:

    results = []
    completed_ids = set()

# Keep results in a dictionary using complaint ID
results_by_id = {
    str(result["complaint_id"]): result
    for result in results
}

# Process each complaint
for index, row in df.iterrows():

    complaint_id = str(row["Complaint ID"])
    complaint = row["Consumer complaint narrative"]

    # Skip complaints that were already processed successfully
    if complaint_id in completed_ids:
        print(f"Skipping completed complaint {complaint_id}")
        continue

    print(
        f"\nProcessing complaint {complaint_id} "
        f"({index + 1}/{len(df)})..."
    )

    start_time = time.perf_counter()

    try:

        # Send complaint to the triage model
        result = triage_complaint(complaint)

        status = "success"

    except Exception as error:

        print(f"Failed: {type(error).__name__}: {error}")

        # Send failed complaints to human review
        result = {
            "category": "general_other",
            "urgency": "high",
            "summary": "Automated triage unavailable.",
            "requires_human": True,
            "confidence_note": (
                "API or validation failure; "
                "manual review required."
            )
        }

        result.update(getattr(error, "usage", {}))

        status = "fallback"

    # Calculate processing time
    latency = time.perf_counter() - start_time

    # Store the result
    result_row = {
        "complaint_id": complaint_id,
        "category": result["category"],
        "urgency": result["urgency"],
        "summary": result["summary"],
        "requires_human": result["requires_human"],
        "confidence_note": result["confidence_note"],
        "status": status,
        "latency_seconds": round(latency, 2),
        "model_requires_human": result.get("model_requires_human"),
        "model_urgency": result.get("model_urgency"),
        "input_tokens": result.get("input_tokens"),
        "output_tokens": result.get("output_tokens"),
        "attempts": result.get("attempts")
    }

    # Update the saved results
    results_by_id[complaint_id] = result_row

    # Save after every complaint
    pd.DataFrame(
        results_by_id.values()
    ).to_csv(output_path, index=False)

    print("Result saved.")

    # Pause before the next API request
    time.sleep(REQUEST_DELAY)


# Convert all saved results into a DataFrame
final_results = pd.DataFrame(results_by_id.values())

# Save the final results
final_results.to_csv(output_path, index=False)

# Calculate processing statistics
successful = sum(
    result["status"] == "success"
    for result in results_by_id.values()
)

fallbacks = sum(
    result["status"] == "fallback"
    for result in results_by_id.values()
)

print("\nBatch processing complete!")

print("Total saved results:", len(final_results))
print("Successful:", successful)
print("Fallbacks:", fallbacks)
print("Results saved to:", output_path)
