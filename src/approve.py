import json
import os
import requests
from dotenv import load_dotenv

load_dotenv()
url = os.getenv("N8N_WEBHOOK_URL")
if not url:
    raise SystemExit("N8N_WEBHOOK_URL not found. Check and save .env")

with open("reports/orders.json") as file:
    orders = json.load(file)

for order in orders:
    if order["status"] != "PENDING APPROVAL":
        continue
    print(f"\n{order['product']} | {order['vendor']} | "
          f"{order['quantity']} units | delay risk {order['delay_risk']}")
    if input("Approve? (y/n): ").strip().lower() != "y":
        order["status"] = "REJECTED"
        continue
    r = requests.post(url, json={
        "event_type": "purchase_order", "sku": order["product"],
        "vendor_id": order["vendor"], "quantity": order["quantity"],
        "delay_risk": order["delay_risk"]}, timeout=30)
    order["status"] = "SENT" if r.ok else "PENDING APPROVAL"
    print("Response:", r.status_code)

with open("reports/orders.json", "w") as file:
    json.dump(orders, file, indent=2)

# logging
import logging

os.makedirs("logs", exist_ok=True)
logging.basicConfig(filename="logs/stockpulse.log", level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
for order in orders:
    logging.info("Order %s | %s | %s units | %s", order["product"],
                 order["vendor"], order["quantity"], order["status"])
print("Log saved: logs/stockpulse.log")
