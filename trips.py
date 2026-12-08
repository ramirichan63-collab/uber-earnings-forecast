
import re
from datetime import datetime, timedelta, timezone

import pymupdf

MON = {"Jan": 0, "Feb": 1, "Mar": 2, "Apr": 3, "May": 4, "Jun": 5,
       "Jul": 6, "Aug": 7, "Sep": 8, "Oct": 9, "Nov": 10, "Dec": 11}

_T = r"(\d{1,2})[^\d]{0,3}?(\d{2}) ([AP]M)"
L1_RE = re.compile(
    r"^\w{3}, (\w{3} \d+) (.+?) "
    r"(-?CA\$[\d,]+\.\d{2}(?: -?CA\$[\d,]+\.\d{2})*)$"
)
L2_RE = re.compile(r"^" + _T + r"(?: (\w{3} \d+) " + _T + r")?")
PERIOD_RE = re.compile(
    r"(\w{3}) (\d+), (\d{4}) \d+ [AP]M\s*-\s*"
    r"(\w{3}) (\d+), (\d{4}) \d+ [AP]M"
)
EARNINGS_RE = re.compile(r"Your earnings\s+(-?CA\$[\d,]+\.\d{2})")

RIDES = {
    "UberX", "UberXL", "UberX Priority", "UberX Share", "Comfort",
    "Electric", "Comfort Electric", "Uber Pet", "Courier",
    "Courier Saver", "EATS Delivery",
}

                                                                       
DEFAULT_GAP_MIN = 45
                                                                      
                                                                     
DEFAULT_RETURN_HOME_MIN = 30
                                        
WORKDAY_START_HOUR = 4
                                                             
CHECK_TOLERANCE = 0.02


def _minutes(year: int, month0: int, day: int, hour: int = 0, minute: int = 0) -> int:
    dt = datetime(year, month0 + 1, day, hour, minute, tzinfo=timezone.utc)
    return int(dt.timestamp() // 60)


def _h24(hour: str, ampm: str) -> int:
    return (int(hour) % 12) + (12 if ampm == "PM" else 0)


def _money(text: str) -> float:
    return float(re.sub(r"[^\d.\-]", "", text))


def _classify(event: str):
    if event in RIDES:
        return event
    if event == "Tips":
        return "Tips"
    if event.startswith("Other - Deduction"):
        return "Deduction"
    if event.startswith("Support Adjustment"):
        return "Adjustment"
    if event.startswith("QST - Quest"):
        return "Quest bonus"
    return None


def pdf_lines(data: bytes) -> list:
    doc = pymupdf.open(stream=data, filetype="pdf")
    out = []
    for page in doc:
        rows = []                                            
        for x0, y0, _x1, _y1, word, _b, _l, _w in page.get_text("words"):
            if not word.strip():
                continue
            row = next((r for r in rows if abs(r["y"] - y0) < 2.5), None)
            if row is None:
                row = {"y": y0, "items": []}
                rows.append(row)
            row["items"].append((x0, word))
        rows.sort(key=lambda r: r["y"])
        for row in rows:
            row["items"].sort(key=lambda it: it[0])
            line = " ".join(w for _x, w in row["items"])
            line = line.replace("CA$ ", "CA$").replace("- CA$", "-CA$")
            line = re.sub(r"\s+", " ", line).strip()
            if line:
                out.append(line)
    return out


def parse_statement(data: bytes, filename: str) -> dict:
    lines = pdf_lines(data)
    full = " ".join(lines)
    pm = PERIOD_RE.search(full)
    if not pm:
        raise ValueError("No weekly statement period found.")
    sy, ey = int(pm[3]), int(pm[6])
    s0 = _minutes(sy, MON[pm[1]], int(pm[2]))
    e0 = _minutes(ey, MON[pm[4]], int(pm[5]))
    start_min = s0 + WORKDAY_START_HOUR * 60

    def year_of(md: str) -> int:
        mo, d = md.split(" ")
        for y in (sy, ey):
            t = _minutes(y, MON[mo], int(d))
            if s0 - 1440 <= t <= e0 + 1440:
                return y
        return ey

    st = EARNINGS_RE.search(full)
    total = _money(st.group(1)) if st else 0.0

    rows = []
    for i, ln in enumerate(lines):
        m = L1_RE.match(ln)
        if not m:
            continue
        ev = _classify(m.group(2))
        if not ev:
            continue
        earn = _money(m.group(3).split(" ")[0])
        pr = ts = None
        m2 = L2_RE.match(lines[i + 1] if i + 1 < len(lines) else "")
        if m2:
            mo, d = m.group(1).split(" ")
            pr = _minutes(year_of(m.group(1)), MON[mo], int(d),
                          _h24(m2.group(1), m2.group(3)), int(m2.group(2)))
            if m2.group(4):
                mo2, d2 = m2.group(4).split(" ")
                ts = _minutes(year_of(m2.group(4)), MON[mo2], int(d2),
                              _h24(m2.group(5), m2.group(7)), int(m2.group(6)))
        rows.append({
            "ev": ev, "earn": earn, "ts": ts, "pr": pr,
            "late": ev == "Tips" and ts is not None and ts < start_min,
        })

    check_sum = sum(r["earn"] for r in rows if not r["late"])
    return {
        "file": filename,
        "label": pm.group(0),
        "week_start": datetime.fromtimestamp(s0 * 60, tz=timezone.utc),
        "week_end": datetime.fromtimestamp(e0 * 60, tz=timezone.utc),
        "rows": rows,
        "total": total,
        "check_sum": check_sum,
        "check_diff": check_sum - total,
        "check_ok": abs(check_sum - total) < CHECK_TOLERANCE,
        "n_lines": len(rows),
    }


def day_key(minutes: int) -> str:
    dt = datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(
        minutes=minutes - WORKDAY_START_HOUR * 60)
    return dt.strftime("%Y-%m-%d")


def _finish(day: dict) -> dict:
    day["work_hours"] = (day["trip_hours"] + day["search_hours"]
                         + day.get("return_hours", 0.0))
    day["total"] = day["earn"] + day["tips"]
    day["per_hour"] = (day["total"] / day["work_hours"]
                       if day["work_hours"] > 0 else None)
    day["utilization"] = (day["trip_hours"] / day["work_hours"]
                          if day["work_hours"] > 0 else None)
    return day


def analyze_days(rows: list, gap_minutes: int = DEFAULT_GAP_MIN,
                 return_home_minutes: int = DEFAULT_RETURN_HOME_MIN) -> list:
    days = {}
    for r in rows:
        if r["ev"] in ("Deduction", "Adjustment", "Quest bonus"):
            continue
        when = r["ts"] if r["ts"] is not None else r["pr"]
        if when is None:
            continue
        key = day_key(when)
        bucket = days.setdefault(key, {"trips": [], "tips": []})
        bucket["tips" if r["ev"] == "Tips" else "trips"].append(r)

    daily = []
    for key in sorted(days):
        g = days[key]
        trips = [r for r in g["trips"]
                 if r["ts"] is not None and r["pr"] is not None
                 and r["pr"] >= r["ts"]]
        trips.sort(key=lambda r: r["ts"])
        act = sea = brk = 0.0
        end = None
        for r in trips:
            if end is None:
                act += r["pr"] - r["ts"]
                end = r["pr"]
                continue
            gap = r["ts"] - end
            if gap > 0:
                if gap < gap_minutes:
                    sea += gap
                else:
                    brk += gap
            act += max(0, r["pr"] - max(r["ts"], end))
            end = max(end, r["pr"])
        dt = datetime.strptime(key, "%Y-%m-%d")
        daily.append(_finish({
            "date": key,
            "weekday": dt.weekday(),                             
            "trips": len(g["trips"]),
            "earn": sum(r["earn"] for r in g["trips"]),
            "tips": sum(r["earn"] for r in g["tips"]),
            "tip_count": len(g["tips"]),
            "trip_hours": act / 60,
            "search_hours": sea / 60,
            "break_hours": brk / 60,
            "return_hours": (return_home_minutes / 60.0) if trips else 0.0,
        }))
    return daily


def group_weekly(daily: list) -> list:
    weeks = {}
    for d in daily:
        dt = datetime.strptime(d["date"], "%Y-%m-%d")
        monday = (dt - timedelta(days=d["weekday"])).strftime("%Y-%m-%d")
        w = weeks.setdefault(monday, {
            "week": monday, "days": 0, "trips": 0, "earn": 0.0,
            "tips": 0.0, "tip_count": 0, "trip_hours": 0.0,
            "search_hours": 0.0, "break_hours": 0.0, "return_hours": 0.0,
        })
        for f in ("trips", "earn", "tips", "tip_count", "trip_hours",
                  "search_hours", "break_hours", "return_hours"):
            w[f] += d[f]
        w["days"] += 1
    return [_finish(w) for w in (weeks[k] for k in sorted(weeks))]


def group_weekday(daily: list) -> list:
    groups = {}
    for d in daily:
        g = groups.setdefault(d["weekday"], {
            "weekday": d["weekday"], "days": 0, "trips": 0, "earn": 0.0,
            "tips": 0.0, "tip_count": 0, "trip_hours": 0.0,
            "search_hours": 0.0, "break_hours": 0.0, "return_hours": 0.0,
        })
        for f in ("trips", "earn", "tips", "tip_count", "trip_hours",
                  "search_hours", "break_hours", "return_hours"):
            g[f] += d[f]
        g["days"] += 1
    return [_finish(g) for g in (groups[k] for k in sorted(groups))]


def merge_rows(parsed_files: list) -> list:
    seen, out = set(), []
    for parsed in parsed_files:
        for r in parsed["rows"]:
            key = (r["ev"], r["earn"], r["ts"], r["pr"])
            if key in seen:
                continue
            seen.add(key)
            out.append(r)
    return out
