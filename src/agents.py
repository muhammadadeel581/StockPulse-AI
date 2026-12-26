import json
import joblib
import pandas as pd
from dotenv import load_dotenv
from crewai import LLM, Agent, Crew, Process, Task
from rag import search

load_dotenv()
llm = LLM(model="gemini/gemini-3.6-flash")

sales = pd.read_csv("data/sales_clean.csv", parse_dates=["date"])
inv = pd.read_csv("data/inventory.csv")
demand = joblib.load("models/demand_model.pkl")
risk = joblib.load("models/risk_model.pkl")

# forecast
next_day = sales["date"].max() + pd.Timedelta(days=1)
rows = []
for code, (name, g) in enumerate(sales.groupby("product")):
    x = g.sort_values("date")["units_sold"]
    rows.append({"product": name, "product_code": code,
                 "day_of_week": next_day.day_of_week, "month": next_day.month,
                 "is_weekend": int(next_day.day_of_week >= 5),
                 "lag_1": x.iloc[-1], "lag_7": x.iloc[-7],
                 "avg_7": x.tail(7).mean()})
f = pd.DataFrame(rows)
f["forecast"] = demand.predict(f[demand.feature_names_in_]).round()
table = inv.merge(f[["product", "forecast"]], on="product")
table["days_left"] = (table["stock"] / table["forecast"]).round(1)

# orders for low stock
orders = []
for _, r in table[table["days_left"] < 3].iterrows():
    qty = int(r["forecast"] * 7 - r["stock"])
    d = pd.DataFrame([{"vendor": r["vendor"], "quantity": qty,
                       "distance_km": 100}])
    clauses = [c for _, c in search("delivery time and late penalty",
                                    r["vendor"], k=2)]
    orders.append({"product": r["product"], "vendor": r["vendor"],
                   "quantity": qty,
                   "delay_risk": round(float(risk.predict_proba(d)[0, 1]), 2),
                   "contract": clauses, "status": "PENDING APPROVAL"})

with open("reports/orders.json", "w") as file:
    json.dump(orders, file, indent=2)

# discount rule (no discount on low stock items)
table["discount"] = table["days_to_expiry"].apply(
    lambda d: 20 if d <= 10 else (10 if d <= 14 else 0))
promo = table[(table["discount"] > 0) & (table["days_left"] >= 3)]
promo = promo[["product", "days_to_expiry", "discount"]]


def agent(role, goal):
    return Agent(role=role, goal=goal, llm=llm, verbose=True,
                 backstory=f"You are a retail {role}. Use only the given data.")


a1 = agent("Inventory Analyst", "Report low stock items")
a2 = agent("Vendor Follow-Up Officer", "Draft short vendor emails")
a3 = agent("Pricing and Promo Officer", "Suggest discounts")
a4 = agent("Store Manager", "Summarize actions for the owner")

t1 = Task(description="Only days_left below 3 is low stock. Report briefly:\n"
          + table[["product", "stock", "forecast", "days_left"]].to_string(index=False),
          expected_output="Short list of low stock items", agent=a1)
t2 = Task(description="Draft one short order email per vendor order:\n"
          + json.dumps(orders),
          expected_output="Short emails", agent=a2)
t3 = Task(description="Write a short promo note for these discounts:\n"
          + promo.to_string(index=False),
          expected_output="Short discount list", agent=a3)
t4 = Task(description="Summarize the actions in under 150 words. "
          "Orders need human approval.",
          expected_output="Short action summary", agent=a4,
          context=[t1, t2, t3])

crew = Crew(agents=[a1, a2, a3, a4], tasks=[t1, t2, t3, t4],
            process=Process.sequential, max_rpm=5)
result = crew.kickoff()

with open("reports/agent_report.md", "w", encoding="utf-8") as file:
    for out in result.tasks_output:
        file.write(f"## {out.agent}\n\n{out.raw}\n\n")

print(result.raw)
print("Saved: reports/orders.json and reports/agent_report.md")