
import pandas as pd

# Load cleaned dataset
df = pd.read_csv(
    "dataset/cleaned_retail.csv"
)

# Convert InvoiceDate into datetime
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

# Set reference date (one day after last transaction)
reference_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

# Calculate RFM values for each customer
rfm = df.groupby("CustomerID").agg({

    "InvoiceDate": lambda x: (reference_date - x.max()).days,

    "InvoiceNo": "nunique",

    "TotalPrice": "sum"

})

# Rename columns
rfm.rename(columns={
    "InvoiceDate": "Recency",
    "InvoiceNo": "Frequency",
    "TotalPrice": "Monetary"
}, inplace=True)

# Display RFM results
print("===== RFM ANALYSIS =====")
print(rfm.head(10))

print("\n===== RFM SUMMARY =====")
print(rfm.describe())

# Save RFM dataset
rfm.to_csv("dataset/rfm_customers.csv")

print("\nRFM analysis completed successfully!")
print("Total Customers:", len(rfm))
print("Saved: dataset/rfm_customers.csv")
