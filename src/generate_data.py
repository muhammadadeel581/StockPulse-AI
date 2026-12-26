import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
products = {"Apple": 40, "Banana": 60, "Tomato": 55, "Potato": 70,
            "Milk": 50, "Bread": 45, "Rice": 30, "Cooking Oil": 25}
vendors = ["Vendor_A", "Vendor_B", "Vendor_C"]
dates = pd.date_range(end="2026-12-22", periods=365)

sales = []
for name, base in products.items():
    for d in dates:
        weekend = 1.3 if d.dayofweek >= 5 else 1.0
        sales.append([d.date(), name, rng.poisson(base * weekend)])
pd.DataFrame(sales, columns=["date", "product", "units_sold"]).to_csv(
    "data/sales.csv", index=False)

inventory = [[p, int(rng.integers(20, 400)), int(rng.integers(100, 900)),
              int(rng.integers(2, 30)), str(rng.choice(vendors))]
             for p in products]
pd.DataFrame(inventory, columns=["product", "stock", "price",
             "days_to_expiry", "vendor"]).to_csv("data/inventory.csv", index=False)

deliveries = []
for _ in range(600):
    vendor = str(rng.choice(vendors))
    qty = int(rng.integers(50, 500))
    distance = int(rng.integers(5, 300))
    risk = 0.1 + (0.3 if vendor == "Vendor_C" else 0) + distance / 1000 + qty / 2000
    deliveries.append([vendor, qty, distance, int(rng.random() < risk)])
pd.DataFrame(deliveries, columns=["vendor", "quantity", "distance_km",
             "delayed"]).to_csv("data/deliveries.csv", index=False)

print("Data created successfully")


# make data dirty (missing values + duplicates)
df = pd.read_csv("data/sales.csv")
missing = rng.choice(df.index, 100, replace=False)
df.loc[missing, "units_sold"] = np.nan
df = pd.concat([df, df.sample(50, random_state=1)])
df.to_csv("data/sales.csv", index=False)
print("Dirty rows added:", len(df))