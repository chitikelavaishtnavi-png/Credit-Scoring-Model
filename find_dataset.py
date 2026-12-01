import pandas as pd

file_name = "credit_scoring_dataset.csv"

df = pd.read_csv(file_name)

print("DATASET LOADED SUCCESSFULLY!")

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Information:")
df.info()