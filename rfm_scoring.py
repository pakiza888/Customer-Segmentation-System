
import pandas as pd
import numpy as np

# Load RFM dataset
rfm = pd.read_csv(
    "dataset/rfm_customers.csv",
    index_col="CustomerID"
)

# Calculate percentile-based scores
# Recency: lower value is better
rfm["R_Score"] = 5 - np.ceil(
    rfm["Recency"].rank(pct=True, method="average") * 4
)

# Frequency: higher value is better
rfm["F_Score"] = np.ceil(
    rfm["Frequency"].rank(pct=True, method="average") * 4
)

# Monetary: higher value is better
rfm["M_Score"] = np.ceil(
    rfm["Monetary"].rank(pct=True, method="average") * 4
)

# Convert scores to integers
score_columns = ["R_Score", "F_Score", "M_Score"]

rfm[score_columns] = rfm[score_columns].astype(int)

# Combine scores
rfm["RFM_Score"] = (
    rfm["R_Score"].astype(str) +
    rfm["F_Score"].astype(str) +
    rfm["M_Score"].astype(str)
)

# Assign customer segments
def segment_customer(row):

    if row["R_Score"] >= 3 and row["F_Score"] >= 3 and row["M_Score"] >= 3:
        return "Champions"

    elif row["F_Score"] >= 3 and row["R_Score"] >= 2:
        return "Loyal Customers"

    elif row["R_Score"] >= 3 and row["F_Score"] >= 2:
        return "Potential Loyalists"

    elif row["R_Score"] <= 2 and row["F_Score"] >= 2:
        return "At Risk"

    elif row["R_Score"] <= 2 and row["F_Score"] <= 2:
        return "Needs Attention"

    else:
        return "Regular Customers"


rfm["Segment"] = rfm.apply(segment_customer, axis=1)

# Display results
print("===== RFM SCORING RESULTS =====")
print(rfm.head(10))

print("\n===== CUSTOMER SEGMENT COUNTS =====")
print(rfm["Segment"].value_counts())

# Save scored dataset
rfm.to_csv("dataset/rfm_scored.csv")

print("\nRFM SCORING COMPLETED!")
print("Total Customers:", len(rfm))
print("Saved: dataset/rfm_scored.csv")
