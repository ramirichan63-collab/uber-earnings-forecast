import csv
import os
import random
from datetime import date, timedelta

from fpdf import FPDF

random.seed(20261203)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "data", "demo_statements")
os.makedirs(OUT, exist_ok=True)

DRIVER = "ALEX DEMO"
PHONE = "+1 (555) 010-1234"
EMAIL = "demo.driver@example.com"

FIRST_MONDAY = date(2026, 6, 8)
N_WEEKS = 25

def money(x):
    return f"CA${x:,.2f}"



def fmt_day(d):
    return d.strftime("%b %-d")


def fmt_period(d0, d1):
    return f"{d0.strftime('%b %-d, %Y')} 4 AM - {d1.strftime('%b %-d, %Y')} 4 AM"


class Statement(FPDF):
    def header(self):
        pass

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "", 8)
        self.cell(0, 8, f"{DRIVER}  -  Page {self.page_no()}/{{nb}}", align="C")


def build_week(idx):
    start = FIRST_MONDAY + timedelta(days=7 * idx)
    end = start + timedelta(days=7)
    n_trips = random.randint(5, 60)

    amounts = [round(random.uniform(5, 28), 2) for _ in range(n_trips)]
    fares = round(sum(amounts), 2)
    promo = random.choice([0.0, 8.0, 8.0, 16.0])
    tips = round(random.uniform(0, 35), 2)
    tax_fee = round(fares * 0.04, 2)
    tax_service = round(fares * 0.025, 2)
    taxes = round(tax_fee + tax_service, 2)
    earnings = round(fares + promo + tips - taxes, 2)
    refunds = round(random.choice([0.0, 0.0, 9.80, 4.50]), 2)
    prev = round(random.choice([0.0, 0.0, 1.0, 3.0, 12.40, 28.75]), 2)
    start_bal = round(random.uniform(0, 600), 2)
    payouts = start_bal
    end_bal = round(start_bal + earnings + refunds + prev - payouts, 2)


    trips = []
    for amt in amounts:
        day = start + timedelta(days=random.randint(0, 6))
        hour = random.randint(6, 23)
        minute = random.choice([0, 5, 12, 18, 22, 31, 37, 44, 49, 55])
        ampm = "AM" if hour < 12 else "PM"
        h12 = hour % 12 or 12
        kind = random.choice(["UberX", "UberX", "UberX", "Comfort", "Uber Pet"])
        trips.append((day, hour, minute,
                      f"{kind} {fmt_day(day)} {h12}:{minute:02d} {ampm}", amt))
    trips.sort(key=lambda t: (t[0], t[1], t[2]))

    pdf = Statement("P", "mm", "Letter")
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(True, margin=20)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Weekly Statement", ln=True)
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 7, fmt_period(start, end), ln=True)
    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, DRIVER, ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, f"{PHONE}    {EMAIL}", ln=True)
    pdf.ln(6)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Weekly Summary", ln=True)
    rows = [
        ("Starting balance at " + start.strftime("%a, %b %-d, %-I:%M %p"), start_bal),
        ("Your earnings", earnings),
        ("Refunds & Expenses", refunds),
        ("Events from previous weeks", prev),
        ("Payouts", payouts),
        ("Ending balance at " + end.strftime("%a, %b %-d, %-I:%M %p"), end_bal),
    ]
    pdf.set_font("Helvetica", "", 10)
    for label, val in rows:
        pdf.cell(140, 6, label)
        pdf.cell(0, 6, money(val), ln=True, align="R")
    pdf.ln(6)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Breakdown of Your earnings", ln=True)
    pdf.set_font("Helvetica", "", 10)
    for label, val in [
        ("Fares", fares),
        ("Promotion", promo),
        ("Taxes", -taxes),
        ("Tax on intermediary passthrough fees", -tax_fee),
        ("Tax on Service Fee", -tax_service),
        ("Tips", tips),
        ("Your earnings", earnings),
    ]:
        pdf.cell(140, 6, label)
        pdf.cell(0, 6, money(val), ln=True, align="R")
    pdf.ln(6)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Transactions", ln=True)
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(40, 6, "Processed")
    pdf.cell(90, 6, "Event")
    pdf.cell(0, 6, "Your earnings", ln=True, align="R")
    pdf.set_font("Helvetica", "", 10)
    for day, hour, minute, label, amt in trips:
        pdf.cell(40, 6, day.strftime("%a, %b %-d"))
        pdf.cell(90, 6, label)
        pdf.cell(0, 6, money(amt), ln=True, align="R")
    if tips:
        pdf.cell(40, 6, end.strftime("%a, %b %-d"))
        pdf.cell(90, 6, f"Tips {fmt_day(end - timedelta(days=1))}")
        pdf.cell(0, 6, money(tips), ln=True, align="R")

    fname = f"statement_{end.strftime('%b %-d')}, 4_00 AM.pdf".replace(" ", "_")

    fname = f"statement_{end.strftime('%b %d')}, 4_00 AM.pdf"
    fname = fname.replace(" 0", " ")
    path = os.path.join(OUT, fname)
    pdf.output(path)
    return {
        "file": fname,
        "week_start": start.isoformat(),
        "week_end": end.isoformat(),
        "trips": n_trips,
        "earnings_cad": earnings,
        "fares_cad": fares,
        "tips_cad": tips,
        "refunds_cad": refunds,
    }


def main():
    summary = [build_week(i) for i in range(N_WEEKS)]
    csv_path = os.path.join(os.path.dirname(OUT), "demo_weekly_summary.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    total = round(sum(r["earnings_cad"] for r in summary), 2)
    trips = sum(r["trips"] for r in summary)
    print(f"weeks: {len(summary)}  trips: {trips}  total earnings: {total}")
    print(f"files in {OUT}")


if __name__ == "__main__":
    main()
