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
st.caption("This model checks only apple, banana and orange: fresh or rotten.")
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

    

# contract search (RAG)
import glob
import re
import faiss
from fastembed import TextEmbedding
from pypdf import PdfReader


@st.cache_resource
def load_contracts():
    embedder = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2")
    chunks = []
    for path in sorted(glob.glob("data/contracts/*.pdf")):
        vendor = os.path.basename(path).replace(".pdf", "")
        text = "\n".join(p.extract_text() for p in PdfReader(path).pages)
        for clause in re.split(r"\n\s*(?=[1-5]\. [A-Z])", text)[1:]:
            chunks.append((vendor, " ".join(clause.split())))
    vectors = np.array(list(embedder.embed([f"{v}: {c}" for v, c in chunks])),
                       dtype="float32")
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return embedder, chunks, index


st.subheader("Contract search (RAG)")
vendor_choice = st.selectbox("Vendor", ["All vendors", "Vendor_A",
                                        "Vendor_B", "Vendor_C"])
question = st.text_input("Ask about delivery, penalty or returns",
                         "What is the late delivery penalty?")
if question:
    embedder, chunks, index = load_contracts()
    q = np.array(list(embedder.embed([question])), dtype="float32")
    faiss.normalize_L2(q)
    _, ids = index.search(q, len(chunks))
    results = [chunks[i] for i in ids[0]]
    if vendor_choice != "All vendors":
        results = [r for r in results if r[0] == vendor_choice]
    for vendor, clause in results[:3]:
        st.info(f"**{vendor}:** {clause}")

        

# dead and slow stock
st.subheader("Dead and slow stock")
limit = st.slider("Slow if stock lasts more than (days)", 5, 30, 10)

last_30 = sales[sales["date"] > sales["date"].max() - pd.Timedelta(days=30)]
sold = last_30.groupby("product")["units_sold"].sum()
dead = inv[["product", "stock"]].copy()
dead["sold_30_days"] = dead["product"].map(sold).fillna(0).astype(int)
dead["stock_days"] = (dead["stock"] / (dead["sold_30_days"] / 30)).round(1)
dead["type"] = np.where(dead["sold_30_days"] == 0, "DEAD", "SLOW")
dead = dead[(dead["sold_30_days"] == 0) | (dead["stock_days"] > limit)]

if dead.empty:
    st.success("No dead or slow stock.")
else:
    st.dataframe(dead, hide_index=True)
    st.warning("Suggestion: give a discount or stop reordering these items.")

    

# Ramzan and Eid planner
st.subheader("Ramzan and Eid planner")
boosts = {
    "Ramzan": {"Banana": 1.8, "Apple": 1.5, "Milk": 1.5, "Potato": 1.4,
               "Cooking Oil": 1.6},
    "Eid ul-Fitr": {"Milk": 2.0, "Rice": 1.5, "Cooking Oil": 1.4,
                    "Apple": 1.3},
    "Eid ul-Adha": {"Tomato": 1.8, "Potato": 1.4, "Rice": 1.6,
                    "Cooking Oil": 1.7},
}
combos = {
    "Ramzan": "Iftar pack: Banana + Apple + Milk",
    "Eid ul-Fitr": "Sweet dish pack: Milk + Rice",
    "Eid ul-Adha": "BBQ and biryani pack: Rice + Tomato + Cooking Oil",
}
festival = st.selectbox("Festival", list(boosts))
days = st.slider("Days to plan", 3, 30, 7)

recent = sales[sales["date"] > sales["date"].max() - pd.Timedelta(days=30)]
daily = recent.groupby("product")["units_sold"].mean()
plan = inv[["product", "stock"]].copy()
plan["normal_per_day"] = plan["product"].map(daily).round(1)
plan["boost"] = plan["product"].map(boosts[festival]).fillna(1.0)
if festival == "Ramzan" and os.path.exists("data/ramzan_items.csv"):
    extra = pd.read_csv("data/ramzan_items.csv")
    plan = pd.concat([plan, extra], ignore_index=True)
plan["needed"] = (plan["normal_per_day"] * plan["boost"] * days).round().astype(int)
plan["order_qty"] = (plan["needed"] - plan["stock"]).clip(lower=0).astype(int)
st.dataframe(plan, hide_index=True)
st.info(combos[festival])
st.caption("Boost values are assumptions, not learned from past festival data.")

# new product detection
st.subheader("New product detection")
names = inv["product"].tolist()
if os.path.exists("data/ramzan_items.csv"):
    names += pd.read_csv("data/ramzan_items.csv")["product"].tolist()
history = sales.groupby("product")["date"].nunique()
new = pd.DataFrame({"product": names})
new["sales_history_days"] = new["product"].map(history).fillna(0).astype(int)
new = new[new["sales_history_days"] < 30]
if new.empty:
    st.success("No new products.")
else:
    st.dataframe(new, hide_index=True)
    st.warning("New items: order small quantities first and review sales weekly.")


# damage and returns
st.subheader("Damage and returns")
dr = pd.read_csv("data/damage_returns.csv")
dr["loss"] = dr["quantity"] * dr["product"].map(inv.set_index("product")["price"])
d1, d2 = st.columns(2)
d1.metric("Damaged or returned units", int(dr["quantity"].sum()))
d2.metric("Estimated loss", f"{dr['loss'].sum():,.0f}")
st.dataframe(dr, hide_index=True)
st.bar_chart(dr.groupby("product")["loss"].sum())
st.caption("Sample records for demonstration.")


# vendor late delivery
st.subheader("Vendor late delivery")
deliveries = pd.read_csv("data/deliveries.csv")
score = deliveries.groupby("vendor")["delayed"].agg(["count", "sum"]).reset_index()
score.columns = ["vendor", "deliveries", "late"]
score["reliability_score"] = (100 * (1 - score["late"] / score["deliveries"])).round(1)
st.dataframe(score.sort_values("reliability_score", ascending=False), hide_index=True)

late_vendor = st.selectbox("Delivery vendor", score["vendor"])
day = st.slider("Day of month", 1, 31, 12)
delay = st.slider("Delay (days)", 0, 10, 1)

if delay == 0:
    st.success(f"{late_vendor}: delivery on time, no action.")
elif delay >= 4 or day >= 15:
    st.error(f"{late_vendor}: cancel warning, reassign the order to another vendor.")
elif day == 12 and delay <= 2:
    st.info(f"{late_vendor}: first follow-up (day 12).")
elif day >= 14 or delay >= 2:
    st.warning(f"{late_vendor}: second reminder and alert the owner.")
else:
    st.info(f"{late_vendor}: first follow-up.")


# expiry alert and discount
st.subheader("Expiry alert and discount")
exp = table[["product", "stock", "days_to_expiry", "days_left", "price"]].copy()
exp["discount_%"] = np.where(exp["days_to_expiry"] <= 10, 20,
                             np.where(exp["days_to_expiry"] <= 14, 10, 0))
exp = exp[(exp["discount_%"] > 0) & (exp["days_left"] >= 3)]
exp["new_price"] = (exp["price"] * (1 - exp["discount_%"] / 100)).round()
if exp.empty:
    st.success("No item needs a discount.")
else:
    st.dataframe(exp.sort_values("days_to_expiry"), hide_index=True)
    st.caption("20% if expiry is within 10 days, 10% within 14 days. Low stock items get no discount.")


# best sellers and revenue
st.subheader("Best sellers and revenue (last 30 days)")
month = sales[sales["date"] > sales["date"].max() - pd.Timedelta(days=30)]
best = month.groupby("product")["units_sold"].sum().reset_index()
best["price"] = best["product"].map(inv.set_index("product")["price"])
best["revenue"] = best["units_sold"] * best["price"]
best = best.sort_values("revenue", ascending=False)
b1, b2 = st.columns(2)
b1.metric("Most sold", best.loc[best["units_sold"].idxmax(), "product"])
b2.metric("Total revenue", f"{best['revenue'].sum():,.0f}")
st.dataframe(best, hide_index=True)
st.bar_chart(best.set_index("product")["revenue"])


# supermarket categories
st.subheader("Supermarket categories")
catalog = pd.read_csv("data/catalog.csv")
category = st.selectbox("Category", ["All"] + sorted(catalog["category"].unique()))
level = st.slider("Low stock if stock is below", 5, 50, 15)
shown = catalog if category == "All" else catalog[catalog["category"] == category]
shown = shown.assign(status=np.where(shown["stock"] < level, "LOW STOCK", "OK"))
k1, k2, k3 = st.columns(3)
k1.metric("Items", len(shown))
k2.metric("Low stock items", int((shown["stock"] < level).sum()))
k3.metric("Stock value", f"{(shown['stock'] * shown['price']).sum():,.0f}")
st.dataframe(shown, hide_index=True)
st.caption("Sample catalog. The demand model is trained on 8 products only.")


# download lists
st.subheader("Download lists (Excel)")
low = shown[shown["status"] == "LOW STOCK"]
st.download_button("Download low stock list",
                   low.to_csv(index=False).encode("utf-8-sig"),
                   "low_stock.csv", "text/csv")
if os.path.exists("reports/orders.json"):
    with open("reports/orders.json", encoding="utf-8") as file:
        order_list = pd.DataFrame(json.load(file))
    st.download_button("Download purchase orders",
                       order_list.to_csv(index=False).encode("utf-8-sig"),
                       "purchase_orders.csv", "text/csv")


# ai chatbot
from dotenv import load_dotenv
from google import genai

load_dotenv()
st.subheader("AI chatbot")
with st.form("chat_form"):
    query = st.text_input("Ask about stock, sales or vendors")
    asked = st.form_submit_button("Ask")

if asked and query.strip():
    key = os.getenv("GEMINI_API_KEY")
    count = st.session_state.get("asked_count", 0)
    if not key:
        st.warning("GEMINI_API_KEY is not set.")
    elif count >= 10:
        st.warning("Question limit reached for this session.")
    else:
        prompt = f"""You are the assistant of a retail store.
Answer only from the data below, in a few short sentences.
If the data does not have the answer, say you do not know.
Reply in the language of the question.

INVENTORY AND FORECAST:
{table.to_csv(index=False)}
BEST SELLERS, LAST 30 DAYS:
{best.to_csv(index=False)}
VENDORS:
{score.to_csv(index=False)}
SAMPLE CATALOG:
{catalog.to_csv(index=False)}
QUESTION: {query[:300]}"""
        try:
            st.session_state["asked_count"] = count + 1
            client = genai.Client(api_key=key)
            names = ["gemini-3.6-flash"]
            skip = ["image", "tts", "audio", "live", "embedding"]
            others = [m.name.split("/")[-1] for m in client.models.list()
                      if "flash" in m.name
                      and "generateContent" in (m.supported_actions or [])
                      and not any(word in m.name for word in skip)]
            names += [n for n in sorted(others, reverse=True) if n not in names][:4]
            problem = ""
            with st.spinner("Thinking..."):
                for name in names:
                    try:
                        reply = client.models.generate_content(
                            model=name, contents=prompt)
                        st.info(reply.text or "No answer. Try another question.")
                        st.caption(f"Model: {name}")
                        break
                    except Exception as error:
                        problem = f"{type(error).__name__} {getattr(error, 'code', '')}"
                else:
                    st.error(f"AI is busy ({problem}). Try again in a few minutes.")
        except Exception as error:
            st.error(f"AI is not available right now ({type(error).__name__} {getattr(error, 'code', '')}).")


# shelf item scan
import io
from google.genai import types

st.subheader("Shelf item scan")
shelf = st.file_uploader("Upload a shelf or basket photo",
                         type=["jpg", "jpeg", "png"], key="shelf_photo")
if shelf:
    picture = Image.open(shelf).convert("RGB")
    picture.thumbnail((1600, 1600))
    st.image(picture, width=400)
    if st.button("Scan items"):
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            st.warning("GEMINI_API_KEY is not set.")
        else:
            buffer = io.BytesIO()
            picture.save(buffer, format="JPEG")
            ask = ('List the store products visible in this photo. Return only a JSON list '
                   'like [{"item": "Cooking Oil", "count": 3}]. Count only what is visible. '
                   'Ignore people. Return [] if there are no products.')
            try:
                client = genai.Client(api_key=key,
                                      http_options=types.HttpOptions(timeout=30000))
                skip = ["image", "tts", "audio", "live", "embedding"]
                others = [m.name.split("/")[-1] for m in client.models.list()
                          if "flash" in m.name
                          and "generateContent" in (m.supported_actions or [])
                          and not any(word in m.name for word in skip)]
                names = ["gemini-flash-lite-latest", "gemini-3.6-flash"]
                names += [n for n in sorted(others, reverse=True) if n not in names][:1]
                found, problem = None, ""
                with st.spinner("Scanning..."):
                    for name in names:
                        try:
                            reply = client.models.generate_content(
                                model=name,
                                contents=[types.Part.from_bytes(data=buffer.getvalue(),
                                                                mime_type="image/jpeg"), ask],
                                config=types.GenerateContentConfig(
                                    response_mime_type="application/json"))
                            found = pd.DataFrame(json.loads(reply.text), columns=["item", "count"])
                            break
                        except Exception as error:
                            problem = f"{type(error).__name__} {getattr(error, 'code', '')}"
                if found is None:
                    st.error(f"AI is busy ({problem}). Try again in a few minutes.")
                elif found.empty:
                    st.info("No products found in this photo.")
                else:
                    st.session_state["shelf_result"] = (shelf.file_id, found, name)
            except Exception as error:
                st.error(f"AI is not available right now ({type(error).__name__} {getattr(error, 'code', '')}).")

    saved = st.session_state.get("shelf_result")
    if saved and saved[0] == shelf.file_id:
        st.dataframe(saved[1], hide_index=True, width="content")
        st.caption(f"Model: {saved[2]}. Counts are approximate, please check them.")
        st.download_button("Download shelf list",
                           saved[1].to_csv(index=False).encode("utf-8-sig"),
                           "shelf_items.csv", "text/csv")


# bill scanner
from langchain_core.output_parsers import JsonOutputParser

st.subheader("Bill scanner")
bill = st.file_uploader("Upload a vendor bill photo",
                        type=["jpg", "jpeg", "png"], key="bill_photo")
if bill:
    page_image = Image.open(bill).convert("RGB")
    page_image.thumbnail((2000, 2000))
    st.image(page_image, width=400)
    if st.button("Read bill"):
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            st.warning("GEMINI_API_KEY is not set.")
        else:
            buffer = io.BytesIO()
            page_image.save(buffer, format="JPEG")
            parser = JsonOutputParser()
            ask = ('Read this shop bill. Return only a JSON list like '
                   '[{"item": "Rice", "quantity": 2, "unit_price": 350}]. '
                   'Use numbers only for quantity and unit_price. Do not include total lines. '
                   'Do not guess: use null if a value cannot be read. Return [] if this is not a bill.')
            try:
                client = genai.Client(api_key=key,
                                      http_options=types.HttpOptions(timeout=30000))
                rows, problem = None, ""
                with st.spinner("Reading..."):
                    for name in ["gemini-flash-lite-latest", "gemini-3.6-flash"]:
                        try:
                            reply = client.models.generate_content(
                                model=name,
                                contents=[types.Part.from_bytes(data=buffer.getvalue(),
                                                                mime_type="image/jpeg"), ask])
                            rows = pd.DataFrame(parser.parse(reply.text),
                                                columns=["item", "quantity", "unit_price"])
                            break
                        except Exception as error:
                            problem = f"{type(error).__name__} {getattr(error, 'code', '')}"
                if rows is None:
                    st.error(f"Could not read the bill ({problem}). Try again in a few minutes.")
                elif rows.empty:
                    st.info("No bill items found in this photo.")
                else:
                    st.session_state["bill_result"] = (bill.file_id, rows)
            except Exception as error:
                st.error(f"AI is not available right now ({type(error).__name__} {getattr(error, 'code', '')}).")

    result = st.session_state.get("bill_result")
    if result and result[0] == bill.file_id:
        st.write("Check the values. You can correct them in the table.")
        edited = st.data_editor(result[1], hide_index=True, width="content",
                                key=f"bill_{bill.file_id}")
        amount = (pd.to_numeric(edited["quantity"], errors="coerce")
                  * pd.to_numeric(edited["unit_price"], errors="coerce"))
        st.metric("Bill total", f"{amount.sum():,.0f}")
        if amount.isna().any():
            st.warning("Some values are missing, so the total is not complete.")
        st.download_button("Download bill list",
                           edited.assign(amount=amount).to_csv(index=False).encode("utf-8-sig"),
                           "bill_items.csv", "text/csv")


# fruit counter
import time
from PIL import ImageOps

st.subheader("Fruit counter (photo)")
basket = st.file_uploader("Upload a photo of fruits",
                          type=["jpg", "jpeg", "png"], key="counter_file")
if basket:
    is_video = basket.name.lower().endswith((".mp4", ".mov"))
    if is_video:
        st.video(basket)
    else:
        view = ImageOps.exif_transpose(Image.open(basket)).convert("RGB")
        view.thumbnail((1600, 1600))
        st.image(view, width=500)
    if st.button("Count fruits"):
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            st.warning("GEMINI_API_KEY is not set.")
        elif is_video and basket.size > 100 * 1024 * 1024:
            st.warning("This video is too big. Please upload a video under 100 MB.")
        else:
            ask = ('Identify every kind of fruit visible here. Check the whole picture so that '
                   'no fruit is missed. In a video, do not count the same fruit twice. '
                   'Bananas: count single bananas, unit piece. Grapes: count bunches, unit bunch, '
                   'never single grapes. Cut slices: unit slice. All other fruits: unit piece. '
                   'Return only a JSON list like [{"fruit": "Banana", "count": 12, "unit": "piece"}]. '
                   'Return [] if there are no fruits.')
            try:
                client = genai.Client(api_key=key,
                                      http_options=types.HttpOptions(timeout=120000))
                found, problem = None, ""
                with st.spinner("Looking at your fruits..."):
                    uploaded = None
                    if is_video:
                        kind = "video/quicktime" if basket.name.lower().endswith(".mov") else "video/mp4"
                        uploaded = client.files.upload(file=io.BytesIO(basket.getvalue()),
                                                       config={"mime_type": kind})
                        for _ in range(60):
                            if uploaded.state.name != "PROCESSING":
                                break
                            time.sleep(2)
                            uploaded = client.files.get(name=uploaded.name)
                        media = uploaded
                    else:
                        buffer = io.BytesIO()
                        view.save(buffer, format="JPEG")
                        media = types.Part.from_bytes(data=buffer.getvalue(),
                                                      mime_type="image/jpeg")
                    for name in ["gemini-flash-lite-latest", "gemini-3.6-flash"]:
                        try:
                            reply = client.models.generate_content(
                                model=name, contents=[media, ask],
                                config=types.GenerateContentConfig(
                                    response_mime_type="application/json"))
                            found = pd.DataFrame(json.loads(reply.text), columns=["fruit", "count", "unit"])
                            break
                        except Exception as error:
                            problem = f"{type(error).__name__} {getattr(error, 'code', '')}"
                    if uploaded:
                        try:
                            client.files.delete(name=uploaded.name)
                        except Exception:
                            pass
                if found is None:
                    st.error(f"AI is busy ({problem}). Try again in a few minutes.")
                else:
                    st.session_state["counter_result"] = (basket.file_id, found)
            except Exception as error:
                st.error(f"AI is not available right now ({type(error).__name__} {getattr(error, 'code', '')}).")

    answer = st.session_state.get("counter_result")
    if answer and answer[0] == basket.file_id:
        if answer[1].empty:
            st.info("No fruits found.")
        else:
            rows = []
            for fruit, count, unit in answer[1].itertuples(index=False):
                number = pd.to_numeric(count, errors="coerce")
                if pd.isna(number):
                    text = "not sure"
                else:
                    number = int(number)
                    dozens = round(number / 12)
                    if "banana" in str(fruit).lower() and dozens and abs(number - 12 * dozens) <= 2:
                        text = f"{dozens} dozen" if number == 12 * dozens else f"about {dozens} dozen"
                    else:
                        word = unit if unit in ["piece", "bunch", "slice"] else "piece"
                        if number != 1:
                            word += "es" if word == "bunch" else "s"
                        text = f"{number} {word}"
                rows.append({"fruit": fruit, "quantity": text})
            result_table = pd.DataFrame(rows).groupby("fruit", sort=False, as_index=False)["quantity"].agg(", ".join)
            st.metric("Kinds of fruit", len(result_table))
            st.dataframe(result_table, hide_index=True, width="content")
            st.caption("Counts are approximate, hidden fruits can be missed. Please check them.")
            st.download_button("Download fruit list",
                               result_table.to_csv(index=False).encode("utf-8-sig"),
                               "fruit_count.csv", "text/csv")
