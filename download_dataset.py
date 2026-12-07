import pandas as pd

df = pd.read_csv(
    "dataset/Online_Retail.csv",
    encoding="latin1"
)

print("Dataset loaded successfully!")
print("Shape:", df.shape)
print(df.head())