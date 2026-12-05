
import pandas as pd
from pathlib import Path


data_folder = Path(__file__).resolve().parent.parent / "data"

df = pd.read_csv(
    data_folder / "CCDB_Export_15_January_2026_through_February_2026.csv",
    usecols=[
        "Complaint ID",
        "Date received",
        "Product",
        "Issue",
        "Consumer complaint narrative"
    ]
)

print("Original rows:", len(df))

df = df.dropna(subset=["Consumer complaint narrative"])

df["Consumer complaint narrative"] = (
    df["Consumer complaint narrative"].str.strip()
)


df = df[df["Consumer complaint narrative"].str.len() >= 30]

print("After removing empty and short narratives:", len(df))


df = df.drop_duplicates(subset=["Complaint ID"])

print("After removing duplicate IDs:", len(df))


df = df.drop_duplicates(subset=["Consumer complaint narrative"])

print("After removing duplicate narratives:", len(df))

if len(df) == 0:
    raise ValueError("No valid complaints found. Check the dataset and filtering.")

sample_size = min(400, len(df))

sample = df.sample(n=sample_size, random_state=42)


sample.to_csv(data_folder / "cfpb_sample_400.csv", index=False)

print("\nSample saved successfully!")
print("Selected complaints:", len(sample))
print("Available valid complaints:", len(df))

print(
    "Selected sample date range:",
    sample["Date received"].min(),
    "to",
    sample["Date received"].max()
)

if len(sample) < 100:
    print("WARNING: Fewer than 100 complaints are available.")
    print("Check the dataset and filtering before proceeding.")
