import pandas as pd

# Read the dataset
df = pd.read_csv("data/house_prices.csv")

# Show first 5 rows
print("\n========== FIRST 5 ROWS ==========\n")
print(df.head())

# Dataset information
print("\n========== DATASET INFO ==========\n")
print(df.describe())
