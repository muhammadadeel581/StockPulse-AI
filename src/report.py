import json
from datetime import date
import pandas as pd
from fpdf import FPDF

inv = pd.read_csv("data/inventory.csv")
with open("reports/orders.json") as file:
    orders = json.load(file)
with open("reports/agent_report.md", encoding="utf-8") as file:
    text = file.read()

summary = text.split("## Store Manager")[-1]
summary = summary.replace("*", "").replace("#", "")
summary = summary.encode("latin-1", "replace").decode("latin-1")

pdf = FPDF()
pdf.add_page()


def line(txt, size=11, bold=""):
    pdf.set_font("Helvetica", bold, size)
    pdf.multi_cell(0, 7, txt, new_x="LMARGIN", new_y="NEXT")


line(f"StockPulse Report - {date.today()}", 16, "B")
line("Inventory", 13, "B")
for _, r in inv.iterrows():
    line(f"{r['product']}: stock {r['stock']}, price {r['price']}, "
         f"expiry {r['days_to_expiry']} days, {r['vendor']}")
line("Vendor Orders", 13, "B")
for o in orders:
    line(f"{o['product']}: {o['quantity']} units from {o['vendor']}, "
         f"delay risk {o['delay_risk']}, {o['status']}")
line("Manager Summary (written before approval)", 13, "B")
line(summary.strip())

pdf.output("reports/StockPulse_Report.pdf")
print("PDF created")