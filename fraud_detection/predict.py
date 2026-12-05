import joblib 
import pandas as pd
from pathlib import Path



model_path = Path(__file__).resolve().parent / "models" / "fraud_model.joblib"
saved_data = joblib.load(model_path)
model = saved_data["model"]
threshold = saved_data["threshold"]
features = saved_data["feature_columns"]

data_path = Path(__file__).resolve().parent.parent / "data" / "creditcard.csv"
df = pd.read_csv(data_path)

# Use held-out test rows only (the last 15% by time), never training rows
df = df.sort_values("Time").reset_index(drop=True)
test = df.iloc[int(len(df) * 0.85):].copy()
test["score"] = model.predict_proba(test[features])[:, 1]

# Show up to 5 flagged and 25 unflagged transactions
flagged = test[test["score"] >= threshold].nlargest(5, "score")
unflagged = test[test["score"] < threshold].head(25)
df = pd.concat([flagged, unflagged]).reset_index(drop=True)

sample = df[features]

fraud_scores = model.predict_proba(sample)[:, 1]
predictions = (fraud_scores >= threshold).astype(int)
results = pd.DataFrame({
    "Transaction Amount": df["Amount"],
    "Actual Class": df["Class"],
    "Fraud Score": fraud_scores,
    "Prediction": predictions
})

results["Actual Class"] = results["Actual Class"].map({
    0: "Genuine",
    1: "Fraud"
})

results["Prediction"] = results["Prediction"].map({
    0: "Genuine",
    1: "Suspicious"
})

print("Fraud Detection Results for Sample Transactions:")
print(results.to_string(index=False))