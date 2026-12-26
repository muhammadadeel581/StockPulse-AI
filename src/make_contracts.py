import os
from fpdf import FPDF

os.makedirs("data/contracts", exist_ok=True)

vendors = {"Vendor_A": (2, 5, 7), "Vendor_B": (3, 3, 5), "Vendor_C": (5, 2, 3)}

for name, (days, penalty, returns) in vendors.items():
    text = f"""SUPPLY AGREEMENT - {name}

1. Delivery: {name} must deliver all orders within {days} days of the order date.

2. Late penalty: {name} pays a penalty of {penalty} percent of the order value for each day of delay.

3. Quality: Damaged or rotten goods can be returned within {returns} days of delivery.

4. Payment: The store pays {name} within 30 days of receiving the invoice.

5. Termination: Either party can end this agreement with 30 days written notice.
"""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.multi_cell(0, 8, text)
    pdf.output(f"data/contracts/{name}.pdf")

print("Contracts created")