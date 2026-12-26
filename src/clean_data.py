import pandas as pd

df = pd.read_csv("data/sales.csv", parse_dates=["date"])
print("Before:", df.shape)
print("Missing values:", df["units_sold"].isna().sum())

df = df.drop_duplicates(subset=["date", "product"])
df = df.sort_values(["product", "date"])
df["units_sold"] = df.groupby("product")["units_sold"].transform(
    lambda x: x.fillna(x.median()))

df["day_of_week"] = df["date"].dt.dayofweek
df["month"] = df["date"].dt.month
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

df.to_csv("data/sales_clean.csv", index=False)
print("After:", df.shape)
print("Missing values:", df["units_sold"].isna().sum())