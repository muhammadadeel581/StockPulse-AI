import joblib
import pandas as pd
from fastapi import FastAPI

app = FastAPI(title="StockPulse AI API")
demand = joblib.load("models/demand_model.pkl")
risk = joblib.load("models/risk_model.pkl")


@app.get("/forecast")
def forecast():
    sales = pd.read_csv("data/sales_clean.csv", parse_dates=["date"])
    day = sales["date"].max() + pd.Timedelta(days=1)
    result = {}
    for code, (name, g) in enumerate(sales.groupby("product")):
        x = g.sort_values("date")["units_sold"]
        row = pd.DataFrame([{
            "product_code": code, "day_of_week": day.day_of_week,
            "month": day.month, "is_weekend": int(day.day_of_week >= 5),
            "lag_1": x.iloc[-1], "lag_7": x.iloc[-7],
            "avg_7": x.tail(7).mean()}])
        result[name] = round(float(demand.predict(
            row[demand.feature_names_in_])[0]))
    return result


@app.get("/risk")
def delay_risk(vendor: str, quantity: int, distance_km: int = 100):
    row = pd.DataFrame([{"vendor": vendor, "quantity": quantity,
                         "distance_km": distance_km}])
    return {"delay_risk": round(float(risk.predict_proba(row)[0, 1]), 2)}
