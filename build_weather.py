import csv
import json
import os
import urllib.request
from datetime import date, timedelta

import trips
import generate_extra_demo_weeks as gen

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
DEMO_DIR = os.path.join(DATA, "demo_statements")

API_URL = (
    "https://archive-api.open-meteo.com/v1/archive"
    "?latitude=45.57&longitude=-73.65"
    "&start_date=2026-05-25&end_date=2026-12-02"
    "&daily=temperature_2m_mean,precipitation_sum,snowfall_sum"
    "&timezone=America%2FToronto"
)
FIRST_NEW_START = date(2026, 12, 7)

def fetch_daily():
    with urllib.request.urlopen(API_URL, timeout=60) as r:
        payload = json.load(r)
    d = payload["daily"]
    rows = []
    for t, temp, precip, snow in zip(
            d["time"], d["temperature_2m_mean"],
            d["precipitation_sum"], d["snowfall_sum"]):
        rows.append({"date": t, "temperature_2m_mean": temp,
                     "precipitation_sum": precip, "snowfall_sum": snow})
    return rows



def aggregate(days):
    temps = [r["temperature_2m_mean"] for r in days
             if r["temperature_2m_mean"] is not None]
    precip = [r["precipitation_sum"] or 0.0 for r in days]
    snow = [r["snowfall_sum"] or 0.0 for r in days]
    return {
        "temp_mean_c": round(sum(temps) / len(temps), 2) if temps else None,
        "precip_mm": round(sum(precip), 1),
        "snow_cm": round(sum(snow), 1),
        "rainy_days": sum(1 for p in precip if p > 1.0),
    }


def main():
    daily = fetch_daily()
    print(f"daily rows fetched: {len(daily)} "
          f"({daily[0]['date']} .. {daily[-1]['date']})")
    with open(os.path.join(DATA, "weather_daily.csv"), "w",
              newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(daily[0].keys()))
        w.writeheader()
        w.writerows(daily)

    by_date = {r["date"]: r for r in daily}

    def week_weather(start: date, end: date):
        days = []
        d = start
        while d < end:
            row = by_date.get(d.isoformat())
            if row is not None:
                days.append(row)
            d += timedelta(days=1)
        return aggregate(days)

    templates = gen.load_templates()
    print(f"templates: {len(templates)}")
    template_weather = {
        t["start"]: week_weather(t["start"], t["end"]) for t in templates
    }


    weeks = []
    for fname in sorted(os.listdir(DEMO_DIR)):
        if not fname.endswith(".pdf"):
            continue
        p = trips.parse_statement(
            open(os.path.join(DEMO_DIR, fname), "rb").read(), fname)
        weeks.append((p["week_start"].date(), p["week_end"].date()))
    weeks = sorted(set(weeks))
    print(f"statement weeks: {len(weeks)} "
          f"({weeks[0][0]} .. {weeks[-1][0]})")

    rows = []
    for ws, we in weeks:
        if ws < FIRST_NEW_START:
            agg = week_weather(ws, we)
            source = "real (Open-Meteo archive, Laval)"
        else:
            i = (ws - FIRST_NEW_START).days // 7
            tpl = templates[i % len(templates)]
            agg = template_weather[tpl["start"]]
            source = (f"template week {tpl['start']} "
                      f"(synthetic week — not real future weather)")
        rows.append({"week_start": ws.isoformat(), **agg,
                     "weather_source": source})

    with open(os.path.join(DATA, "weather_weekly.csv"), "w",
              newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["week_start", "temp_mean_c", "precip_mm",
                           "snow_cm", "rainy_days", "weather_source"])
        w.writeheader()
        w.writerows(rows)
    print(f"weekly rows written: {len(rows)}")
    real = sum(1 for r in rows if r["weather_source"].startswith("real"))
    print(f"  real-weather weeks: {real}, "
          f"template-weather weeks: {len(rows) - real}")
    for r in rows[:3] + rows[-2:]:
        print(" ", r)


if __name__ == "__main__":
    main()
