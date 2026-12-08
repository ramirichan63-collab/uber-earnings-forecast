import csv
import os
import random
import re
from datetime import date, timedelta

import pymupdf

import trips

SEED = 20261204
random.seed(SEED)

BASE = os.path.dirname(os.path.abspath(__file__))
DEMO_DIR = os.path.join(BASE, "data", "demo_statements")
CSV_PATH = os.path.join(BASE, "data", "demo_weekly_summary.csv")

N_NEW_WEEKS = 100
FIRST_NEW_START = date(2026, 12, 7)

MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
       "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MON_IDX = {m: i + 1 for i, m in enumerate(MON)}
WD_FULL = ["Monday", "Tuesday", "Wednesday", "Thursday",
           "Friday", "Saturday", "Sunday"]

MONEY_RE = re.compile(r"^(-?)CA\$([\d,]+\.\d{2})$")

MD_RE = re.compile(
    r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) "
    r"(\d{1,2})(?:, (\d{4}))?\b")
ISO_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
ISO_HEAD_RE = re.compile(r"^(\d{4})-$")
ISO_TAIL_RE = re.compile(r"^(\d{2})-(\d{2})$")
QUEST_TAIL_RE = re.compile(
    r"^\((Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday) "
    r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)$")
QUEST_HEAD_RE = re.compile(r"^(\d{1,2}), (\d{4})$")

def fmt_money(v):
    return f"{v:,.2f}"



def shift_date(d, delta_days):
    return d + timedelta(days=delta_days)



def load_templates():
    out = []
    for fname in sorted(os.listdir(DEMO_DIR)):
        if not fname.endswith(".pdf"):
            continue
        data = open(os.path.join(DEMO_DIR, fname), "rb").read()
        p = trips.parse_statement(data, fname)
        if p["week_start"].date() >= FIRST_NEW_START:
            continue
        if p["total"] == 0:
            continue
        if (p["week_end"] - p["week_start"]).days != 7:
            continue
        out.append({
            "file": fname,
            "start": p["week_start"].date(),
            "end": p["week_end"].date(),
            "total": p["total"],
            "late": sum(1 for r in p["rows"] if r["late"]),
        })
    out.sort(key=lambda t: t["start"])
    assert len(out) == 25, f"expected 25 full-week templates, got {len(out)}"
    return out



def page_lines(page):
    rows = []
    for x0, y0, x1, y1, word, _b, _l, _w in page.get_text("words"):
        if not word.strip():
            continue
        row = next((r for r in rows if abs(r["y"] - y0) < 2.5), None)
        if row is None:
            row = {"y": y0, "items": []}
            rows.append(row)
        row["items"].append({"x0": x0, "y0": y0, "x1": x1, "y1": y1,
                             "text": word})
    rows.sort(key=lambda r: r["y"])
    for r in rows:
        r["items"].sort(key=lambda it: it["x0"])
    return rows


def page_spans(page):
    spans = []
    for b in page.get_text("dict")["blocks"]:
        if b["type"] != 0:
            continue
        for line in b["lines"]:
            spans.extend(line["spans"])
    return spans


def span_for(spans, rect):
    for s in spans:
        sb = s["bbox"]
        if (sb[0] - 1 <= rect[0] and sb[1] - 1 <= rect[1]
                and sb[2] + 1 >= rect[2] and sb[3] + 1 >= rect[3]):
            return s
    return None


def fit_size(text, size, max_width, fontname="helv"):
    w = pymupdf.Font(fontname).text_length(text, fontsize=size)
    if w > max_width:
        size = max(4.0, size * max_width / w)
    return size



def resolve_bare_year(mon_abbr, day, period_start, period_end):
    for y in (period_start.year, period_end.year):
        try:
            d = date(y, MON_IDX[mon_abbr], day)
        except ValueError:
            continue
        if period_start - timedelta(days=60) <= d <= period_end + timedelta(days=1):
            return d
    return None


def process(src_path, dst_path, factor, delta_days,
            period_start, period_end):
    doc = pymupdf.open(src_path)
    doc.set_metadata({"title": "Weekly Statement (Demo)",
                      "author": "Alex Demo", "creator": "", "producer": ""})
    unresolved = []


    tpl = trips.parse_statement(open(src_path, "rb").read(),
                                os.path.basename(src_path))
    trows = tpl["rows"]
    scaled_sum = sum(round(r["earn"] * factor, 2)
                     for r in trows if not r["late"])
    printed = round(tpl["total"] * factor, 2)
    drift = round(scaled_sum - printed, 2)
    adjust_idx = None
    if abs(drift) >= 0.005:
        cands = [(i, r) for i, r in enumerate(trows) if not r["late"]]
        adjust_idx = max(cands, key=lambda p: abs(p[1]["earn"]))[0]



    l1_total = 0
    for page in doc:
        for line in page_lines(page):
            text = " ".join(w["text"] for w in line["items"])
            lm = trips.L1_RE.match(text)
            if lm and trips._classify(lm.group(2)) is not None:
                l1_total += 1
    if l1_total != len(trows):
        print(f"  WARNING {os.path.basename(src_path)}: L1 lines "
              f"{l1_total} != parsed rows {len(trows)}; "
              f"drift adjustment disabled for this file")
        adjust_idx = None
    l1_seen = [0]
    adjusted = False

    for page in doc:
        spans = page_spans(page)
        lines = page_lines(page)
        jobs = []

        def add_job(rect, new_text, align):
            s = span_for(spans, rect)
            if s is not None:
                size, base_y = s["size"], s["origin"][1]
            else:
                size = max(4.0, (rect[3] - rect[1]) * 0.84)
                base_y = rect[3] - size * 0.25
            if align == "left":
                size = fit_size(new_text, size, rect[2] - rect[0])
            jobs.append((rect, new_text, size, base_y, align))

        def words_to_rect(items, i0, i1):
            sel = items[i0:i1 + 1]
            return pymupdf.Rect(min(w["x0"] for w in sel),
                                min(w["y0"] for w in sel),
                                max(w["x1"] for w in sel),
                                max(w["y1"] for w in sel))


        for li, line in enumerate(lines):
            items = line["items"]
            text = " ".join(w["text"] for w in items)

            offs, pos = [], 0
            for w in items:
                offs.append((pos, pos + len(w["text"])))
                pos += len(w["text"]) + 1

            def words_for(mstart, mend):
                idx = [i for i, (a, b) in enumerate(offs)
                       if a < mend and b > mstart]
                return idx


            for m in MD_RE.finditer(text):
                mon, day = m.group(1), int(m.group(2))
                if m.group(3):
                    old = date(int(m.group(3)), MON_IDX[mon], day)
                else:
                    old = resolve_bare_year(mon, day,
                                            period_start, period_end)
                    if old is None:
                        unresolved.append((src_path, text, m.group(0)))
                        continue
                new = shift_date(old, delta_days)
                new_text = f"{MON[new.month - 1]} {new.day}"
                if m.group(3):
                    new_text += f", {new.year}"
                idx = words_for(m.start(), m.end())
                if not idx:
                    continue
                add_job(words_to_rect(items, idx[0], idx[-1]),
                        new_text, "left")


            for m in ISO_RE.finditer(text):
                old = date(int(m.group(1)), int(m.group(2)),
                           int(m.group(3)))
                new = shift_date(old, delta_days)
                idx = words_for(m.start(), m.end())
                if not idx:
                    continue
                add_job(words_to_rect(items, idx[0], idx[-1]),
                        new.strftime("%Y-%m-%d"), "left")








            if items and ISO_HEAD_RE.match(items[-1]["text"]):
                nxt = lines[li + 1]["items"] if li + 1 < len(lines) else []
                if nxt and ISO_TAIL_RE.match(nxt[0]["text"]):
                    y0 = int(ISO_HEAD_RE.match(items[-1]["text"]).group(1))
                    mm, dd = (int(v) for v in
                              ISO_TAIL_RE.match(nxt[0]["text"]).groups())
                    old = date(y0, mm, dd)
                    new = shift_date(old, delta_days)
                    w = items[-1]
                    add_job(pymupdf.Rect(w["x0"], w["y0"], w["x1"], w["y1"]),
                            f"{new.year}-", "left")
                    w2 = nxt[0]
                    add_job(pymupdf.Rect(w2["x0"], w2["y0"],
                                         w2["x1"], w2["y1"]),
                            new.strftime("%m-%d"), "left")
                elif (nxt and re.match(r"^\d{2}-\d", nxt[0]["text"])):


                    starts = [m for m in ISO_RE.finditer(text)]
                    if starts:
                        m0 = starts[0]
                        start_d = date(int(m0.group(1)),
                                       int(m0.group(2)), int(m0.group(3)))
                        new_end = shift_date(start_d + timedelta(days=7),
                                             delta_days)
                        w = items[-1]
                        add_job(pymupdf.Rect(w["x0"], w["y0"],
                                             w["x1"], w["y1"]),
                                f"{new_end.year}-", "left")
                        w2 = nxt[0]
                        add_job(pymupdf.Rect(w2["x0"], w2["y0"],
                                             w2["x1"], w2["y1"]),
                                new_end.strftime("%m-%d"), "left")
                    else:
                        unresolved.append(
                            (src_path, text, items[-1]["text"]))






            for j in range(len(items) - 1):
                if QUEST_TAIL_RE.match(items[j]["text"] + " "
                                       + items[j + 1]["text"]):
                    nxt = (lines[li + 1]["items"]
                           if li + 1 < len(lines) else [])
                    for k in range(len(nxt) - 1):
                        if QUEST_HEAD_RE.match(
                                nxt[k]["text"] + " " + nxt[k + 1]["text"]):
                            mon = items[j + 1]["text"]
                            day = int(nxt[k]["text"].rstrip(","))
                            year = int(nxt[k + 1]["text"])
                            old = date(year, MON_IDX[mon], day)
                            new = shift_date(old, delta_days)
                            w = items[j + 1]
                            add_job(pymupdf.Rect(w["x0"], w["y0"],
                                                 w["x1"], w["y1"]),
                                    MON[new.month - 1], "left")
                            w2 = nxt[k]
                            add_job(pymupdf.Rect(w2["x0"], w2["y0"],
                                                 w2["x1"], w2["y1"]),
                                    f"{new.day},", "left")
                            w3 = nxt[k + 1]
                            add_job(pymupdf.Rect(w3["x0"], w3["y0"],
                                                 w3["x1"], w3["y1"]),
                                    str(new.year), "left")
                            break



            l1_row = None
            lm = trips.L1_RE.match(text)
            if lm and trips._classify(lm.group(2)) is not None:
                l1_row = l1_seen[0]
                l1_seen[0] += 1


            first_money_done = False
            for w in items:
                m = MONEY_RE.match(w["text"])
                if not m:
                    continue
                neg, num = m.group(1), m.group(2)
                new = round(float(num.replace(",", "")) * factor, 2)
                if l1_row is not None and not first_money_done:
                    first_money_done = True
                    if l1_row == adjust_idx:
                        new = round(new - drift, 2)
                        assert new > 0, "drift adjustment went negative"
                        adjusted = True
                rect = pymupdf.Rect(w["x0"], w["y0"], w["x1"], w["y1"])
                jobs.append((rect, f"{neg}CA${fmt_money(new)}",
                             *job_font(spans, rect), "right"))

        if not jobs:
            continue
        for rect, _t, _s, _b, _a in jobs:
            page.add_redact_annot(rect, fill=(1, 1, 1))
        page.apply_redactions(images=0, graphics=0)
        for rect, new_text, size, base_y, align in jobs:
            if align == "right":
                width = pymupdf.Font("helv").text_length(new_text,
                                                         fontsize=size)
                x = rect.x1 - width
            else:
                x = rect.x0
            page.insert_text(pymupdf.Point(x, base_y), new_text,
                             fontsize=size, fontname="helv", color=(0, 0, 0))

    doc.save(dst_path, garbage=4, deflate=True)
    doc.close()
    return unresolved, drift, adjusted


def job_font(spans, rect):
    s = span_for(spans, rect)
    if s is not None:
        return s["size"], s["origin"][1]
    size = max(4.0, (rect[3] - rect[1]) * 0.84)
    return size, rect[3] - size * 0.25


def main():
    templates = load_templates()
    print(f"templates: {len(templates)} full weeks")
    for t in templates:
        print(f"  {t['start']} -> {t['end']}: {t['file']} "
              f"total={t['total']} late={t['late']}")





    boundary_idx = [i for i in range(N_NEW_WEEKS)
                    if (FIRST_NEW_START + timedelta(days=7 * i)).year
                    != (FIRST_NEW_START + timedelta(days=7 * i + 7)).year]
    print("year-boundary new weeks (index, start):",
          [(i, FIRST_NEW_START + timedelta(days=7 * i))
           for i in boundary_idx])

    existing = []
    with open(CSV_PATH, newline="") as f:
        existing = list(csv.DictReader(f))
    print(f"existing CSV rows: {len(existing)}")

    new_rows = []
    all_unresolved = []
    drifts = []
    n_adjusted = 0
    for i in range(N_NEW_WEEKS):
        new_start = FIRST_NEW_START + timedelta(days=7 * i)
        new_end = new_start + timedelta(days=7)
        template = templates[i % len(templates)]
        if i in boundary_idx:
            assert template["late"] == 0, (
                f"week {i} ({new_start}) spans a year boundary but its "
                f"template {template['file']} has {template['late']} "
                f"late rows")
        delta = (new_start - template["start"]).days
        assert delta % 7 == 0 and delta > 0, (i, delta)
        factor = round(random.uniform(0.7, 1.6), 4)
        earnings = round(template["total"] * factor, 2)
        fname = (f"statement_{MON[new_end.month - 1]} {new_end.day}, "
                 f"4_00 AM.pdf")
        dst = os.path.join(DEMO_DIR, fname)
        assert not os.path.exists(dst), f"would overwrite {fname}"
        unresolved, drift, adjusted = process(
            os.path.join(DEMO_DIR, template["file"]),
            dst, factor, delta,
            template["start"], template["end"])
        all_unresolved.extend(unresolved)
        drifts.append(drift)
        n_adjusted += 1 if adjusted else 0
        new_rows.append({"file": fname, "scale_factor": factor,
                         "earnings_cad": f"{earnings:.2f}"})
        if i % 10 == 0 or i in boundary_idx:
            print(f"week {i}: {new_start} <- {template['file']} "
                  f"factor={factor} earnings={earnings:.2f}")

    with open(CSV_PATH, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "scale_factor",
                                          "earnings_cad"])
        w.writerows(new_rows)

    print(f"new files: {len(new_rows)}")
    print(f"range: {FIRST_NEW_START} -> "
          f"{FIRST_NEW_START + timedelta(days=7 * N_NEW_WEEKS)}")
    print(f"new fake total: "
          f"{sum(float(r['earnings_cad']) for r in new_rows):,.2f}")
    print(f"pre-adjustment drift: min {min(drifts):.2f} / "
          f"max {max(drifts):.2f} / "
          f"files with |drift| > 0.03: "
          f"{sum(1 for d in drifts if abs(d) > 0.03)}; "
          f"drift absorbed into largest trip in {n_adjusted} files")
    print(f"unresolved bare dates: {len(all_unresolved)}")
    for u in all_unresolved[:10]:
        print("  UNRESOLVED:", u)


if __name__ == "__main__":
    main()
