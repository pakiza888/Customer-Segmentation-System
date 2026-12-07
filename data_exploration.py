
import pandas as pd

# Load dataset
df = pd.read_csv(
    "dataset/Online_Retail.csv",
    encoding="latin1"
)

# 1. Display dataset information
print("\n===== DATASET OVERVIEW =====")
print("Dataset Shape:", df.shape)

# 2. Display first five records
print("\n===== FIRST FIVE RECORDS =====")
print(df.head())

# 3. Display column names
print("\n===== COLUMN NAMES =====")
print(df.columns.tolist())

# 4. Check data types and missing values
print("\n===== DATASET INFORMATION =====")
df.info()

# 5. Check missing values
print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

# 6. Check duplicate records
print("\n===== DUPLICATE RECORDS =====")
print(df.duplicated().sum())

# 7. Statistical summary
print("\n===== STATISTICAL SUMMARY =====")
print(df.describe())

# 8. Check unique customers and countries
print("\n===== UNIQUE VALUES =====")
print("Unique Customers:", df["CustomerID"].nunique())
print("Unique Countries:", df["Country"].nunique())

print("\nDATA EXPLORATION COMPLETED!")
