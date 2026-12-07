
import pandas as pd
import os

# Load original dataset
df = pd.read_csv(
    "dataset/Online_Retail.csv",
    encoding="latin1"
)

print("Original Dataset Shape:", df.shape)

# 1. Remove missing CustomerID
df = df.dropna(subset=["CustomerID"])
print("After removing missing CustomerID:", df.shape)

# 2. Remove duplicate records
df = df.drop_duplicates()
print("After removing duplicates:", df.shape)

# 3. Remove cancelled invoices
df = df[~df["InvoiceNo"].str.startswith("C", na=False)]
print("After removing cancelled invoices:", df.shape)

# 4. Remove zero and negative quantities
df = df[df["Quantity"] > 0]
print("After removing invalid quantities:", df.shape)

# 5. Remove zero and negative prices
df = df[df["UnitPrice"] > 0]
print("After removing invalid prices:", df.shape)

# 6. Convert InvoiceDate into datetime
df["InvoiceDate"] = pd.to_datetime(
    df["InvoiceDate"],
    format="%m/%d/%Y %H:%M",
    errors="coerce"
)

df = df.dropna(subset=["InvoiceDate"])

# 7. Calculate total transaction value
df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]

# 8. Save cleaned dataset
os.makedirs("dataset", exist_ok=True)

df.to_csv(
    "dataset/cleaned_retail.csv",
    index=False
)

print("\n===== CLEANING COMPLETED =====")
print("Final Dataset Shape:", df.shape)
print("Missing Values:")
print(df.isnull().sum())

print("\nFirst Five Records:")
print(df.head())

print("\nCleaned dataset saved successfully!")
