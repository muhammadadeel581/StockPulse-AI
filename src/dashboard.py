import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="StockPulse AI", layout="wide")
st.title("StockPulse AI")

sales = pd.read_csv("data/sales_clean.csv", parse_dates=["date"])
inv = pd.read_csv("data/inventory.csv")
model = joblib.load("models/demand_model.pkl")

next_day = sales["date"].max() + pd.Timedelta(days=1)
rows = []
for code, (name, g) in enumerate(sales.groupby("product")):
    x = g.sort_values("date")["units_sold"]
    rows.append({"product": name, "product_code": code,
                 "day_of_week": next_day.dayofweek, "month": next_day.month,
                 "is_weekend": int(next_day.dayofweek >= 5),
                 "lag_1": x.iloc[-1], "lag_7": x.iloc[-7],
                 "avg_7": x.tail(7).mean()})
f = pd.DataFrame(rows)
f["forecast"] = model.predict(f[model.feature_names_in_]).round()

table = inv.merge(f[["product", "forecast"]], on="product")
table["days_left"] = (table["stock"] / table["forecast"]).round(1)
table["status"] = table["days_left"].apply(
    lambda d: "LOW STOCK" if d < 3 else "OK")

c1, c2, c3 = st.columns(3)
c1.metric("Products", len(table))
c2.metric("Low stock", int((table["status"] == "LOW STOCK").sum()))
c3.metric("Forecast units", int(table["forecast"].sum()))

st.subheader("Inventory and forecast")
st.dataframe(table, hide_index=True)

st.subheader("Sales trend")
product = st.selectbox("Product", table["product"])
st.line_chart(sales[sales["product"] == product].set_index("date")["units_sold"])


# fruit quality check
import numpy as np
import tensorflow as tf
from PIL import Image

CLASSES = ["freshapples", "freshbanana", "freshoranges",
           "rottenapples", "rottenbanana", "rottenoranges"]


@st.cache_resource
def load_fruit_model():
    return tf.keras.models.load_model("models/fruit_model.keras")


st.subheader("Fruit quality check")
photo = st.file_uploader("Upload apple, banana or orange photo",
                         type=["jpg", "jpeg", "png"])
if photo:
    img = Image.open(photo).convert("RGB")
    x = np.array(img.resize((224, 224)), dtype="float32")[None]
    prob = load_fruit_model().predict(x)[0]
    st.image(img, width=300)
    st.success(f"{CLASSES[prob.argmax()]} ({prob.max():.0%})")



# purchase orders and agent report
import json
import os

st.subheader("Purchase orders")
if os.path.exists("reports/orders.json"):
    with open("reports/orders.json", encoding="utf-8") as file:
        orders = pd.DataFrame(json.load(file))
    if orders.empty:
        st.info("No orders needed.")
    else:
        st.dataframe(orders.drop(columns="contract", errors="ignore"),
                     hide_index=True)
else:
    st.info("No orders file yet.")

st.subheader("AI agent report")
if os.path.exists("reports/agent_report.md"):
    with open("reports/agent_report.md", encoding="utf-8") as file:
        report = file.read()
    with st.expander("Show report"):
        st.markdown(report)
else:
    st.info("No agent report yet.")