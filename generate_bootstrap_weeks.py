import csv
import os
import random
import sys
from collections import Counter
from datetime import date, timedelta

import trips

SEED = 20261205
BASE = os.path.dirname(os.path.abspath(__file__))
DEMO_DIR = os.path.join(BASE, "data", "demo_statements")
OUT_PATH = os.path.join(BASE, "data", "bootstrap_weeks.csv")
WEATHER_CSV = os.path.join(BASE, "data", "weather_weekly.csv")

FIRST_REAL_CUTOFF = date(2026, 12, 7)
FIRST_BOOTSTRAP_START = date(2028, 11, 6)

N_DEFAULT = 100

def load_day_pool():
    parsed = []
    for fname in sorted(os.listdir(DEMO_DIR)):
        if not fname.endswith(".pdf"):
            continue
        p = trips.parse_statement(
            open(os.path.join(DEMO_DIR, fname), "rb").read(), fname)
        if p["week_start"].date() < FIRST_REAL_CUTOFF and p["total"] > 0:
            parsed.append(p)
    assert len(parsed) == 26, f"expected 26 real-pattern weeks, got {len(parsed)}"
    rows = trips.merge_rows(parsed)
    daily = trips.analyze_days(rows)
    pool_by_weekday = {w: [] for w in range(7)}
    for d in daily:
        pool_by_weekday[d["weekday"]].append(d)
    for w in pool_by_weekday:
        pool_by_weekday[w].sort(key=lambda d: d["date"])

    weeks = {}
    for d in daily:
        dt = date.fromisoformat(d["date"])
        monday = dt - timedelta(days=dt.weekday())
        weeks.setdefault(monday, []).append(d)
    assert len(weeks) == 26, f"expected 26 weeks in pool, got {len(weeks)}"
    days_per_week = [len(v) for v in weeks.values()]
    weekday_worked = Counter()
    for ds in weeks.values():
        for d in ds:
            weekday_worked[d["weekday"]] += 1
    return pool_by_weekday, days_per_week, weekday_worked, len(daily)



def load_real_weather():
    real = []
    with open(WEATHER_CSV, newline="") as f:
        for r in csv.DictReader(f):
            if r["weather_source"].startswith("real"):
                ws = date.fromisoformat(r["week_start"])
                real.append((ws.isocalendar()[1], ws, r))
    real.sort()
    return real


def weather_for(week_start, real_weather):
    iso = week_start.isocalendar()[1]
    exact = [r for r in real_weather if r[0] == iso]
    if exact:
        return exact[0]
    def dist(r):
        return min(abs(r[0] - iso), 52 - abs(r[0] - iso))
    return min(real_weather, key=dist)


def sample_weekdays(rng, n, weekday_worked):
    remaining = list(range(7))
    weights = [weekday_worked[w] for w in remaining]
    chosen = []
    for _ in range(n):
        pick = rng.choices(remaining, weights=weights, k=1)[0]
        i = remaining.index(pick)
        chosen.append(pick)
        del remaining[i], weights[i]
    return sorted(chosen)


def main():
    n_weeks = int(sys.argv[1]) if len(sys.argv) > 1 else N_DEFAULT
    rng = random.Random(SEED)
    pool, days_per_week, weekday_worked, n_days = load_day_pool()
    print(f"day pool: {n_days} real days")
    print(f"days/week distribution: {dict(sorted(Counter(days_per_week).items()))}")
    print(f"weekday worked (of 26 weeks): {dict(sorted(weekday_worked.items()))}")
    print(f"weekday pool sizes: { {w: len(pool[w]) for w in range(7)} }")
    real_weather = load_real_weather()
    print(f"real-weather 2026 weeks: {len(real_weather)} "
          f"(ISO weeks {real_weather[0][0]}..{real_weather[-1][0]})")

    if os.path.exists(OUT_PATH):
        print(f"WARNING: overwriting existing {OUT_PATH}")

    rows = []
    seen_sets = set()
    for i in range(n_weeks):
        ws = FIRST_BOOTSTRAP_START + timedelta(days=7 * i)
        we = ws + timedelta(days=7)



        for _attempt in range(200):
            n = rng.choice(days_per_week)
            weekdays = sample_weekdays(rng, n, weekday_worked)
            days = [rng.choice(pool[w]) for w in weekdays]


            assert len({d["date"] for d in days}) == len(days)
            key = tuple(sorted(d["date"] for d in days))
            if key not in seen_sets:
                break
        else:
            raise RuntimeError(f"could not sample a new week {i}")
        seen_sets.add(key)
        iso_w, src_ws, wrow = weather_for(ws, real_weather)
        rows.append({
            "week_start": ws.isoformat(),
            "week_end": we.isoformat(),
            "earnings_cad": f"{sum(d['total'] for d in days):.2f}",
            "trips": sum(d["trips"] for d in days),
            "trip_hours": f"{sum(d['trip_hours'] for d in days):.2f}",
            "work_hours": f"{sum(d['work_hours'] for d in days):.2f}",
            "days_worked": len(days),
            "tips_cad": f"{sum(d['tips'] for d in days):.2f}",
            "temp_mean_c": wrow["temp_mean_c"],
            "precip_mm": wrow["precip_mm"],
            "snow_cm": wrow["snow_cm"],
            "rainy_days": wrow["rainy_days"],
            "weather_source": (
                f"same ISO week {iso_w} of 2026 ({src_ws.isoformat()}) "
                f"(bootstrap — not real future weather)"),
            "source": "bootstrap",
        })

    with open(OUT_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"wrote {len(rows)} bootstrap weeks to {OUT_PATH}")
    print(f"range: {rows[0]['week_start']} -> {rows[-1]['week_end']}")
    earns = [float(r["earnings_cad"]) for r in rows]
    print(f"earnings: mean CA${sum(earns)/len(earns):,.2f}, "
          f"min CA${min(earns):,.2f}, max CA${max(earns):,.2f}")
    print(f"days/week: mean {sum(int(r['days_worked']) for r in rows)/len(rows):.2f}")
    print(f"trips/week: mean {sum(int(r['trips']) for r in rows)/len(rows):.1f}")
    print("first 3 rows:")
    for r in rows[:3]:
        print(" ", r)


if __name__ == "__main__":
    main()
