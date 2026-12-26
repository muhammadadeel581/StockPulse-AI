import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

df = pd.read_csv("data/sales_clean.csv", parse_dates=["date"])
df = df.sort_values(["product", "date"])

df["product_code"] = df["product"].astype("category").cat.codes
group = df.groupby("product")["units_sold"]
df["lag_1"] = group.shift(1)
df["lag_7"] = group.shift(7)
df["avg_7"] = group.transform(lambda x: x.shift(1).rolling(7).mean())
df = df.dropna()

features = ["product_code", "day_of_week", "month", "is_weekend",
            "lag_1", "lag_7", "avg_7"]

split = df["date"].max() - pd.Timedelta(days=30)
train, test = df[df["date"] <= split], df[df["date"] > split]

model = RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                              random_state=42)
model.fit(train[features], train["units_sold"])

pred = model.predict(test[features])
print("MAE:", round(mean_absolute_error(test["units_sold"], pred), 2))

joblib.dump(model, "models/demand_model.pkl")
print("Model saved")