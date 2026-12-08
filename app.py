import io
import re
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pymupdf
import streamlit as st

import model
import ocr as ocr_layer
import trips

BASE_DIR = Path(__file__).resolve().parent
DEMO_DIR = BASE_DIR / "data" / "demo_statements"
DEMO_CSV = BASE_DIR / "data" / "demo_weekly_summary.csv"

PERIOD_RE = re.compile(
    r"([A-Z][a-z]{2} \d{1,2}, \d{4} \d{1,2} [AP]M)\s*-\s*"
    r"([A-Z][a-z]{2} \d{1,2}, \d{4} \d{1,2} [AP]M)"
)
MONEY_RE = re.compile(r"^-?CA\$([\d,]+\.\d{2})$")
TRIP_WORDS = {"UberX", "Comfort", "Courier", "Electric"}


def parse_statement(data: bytes, filename: str) -> dict:
    doc = pymupdf.open(stream=data, filetype="pdf")
    if len(doc) == 0:
        raise ValueError("Empty PDF.")
                                                                        
                                                                        
                                                                    
                                                                      
                                                                   
    lines = trips.pdf_lines(data)
    text = "\n".join(lines)
    m = PERIOD_RE.search(text)
    if not m:
        raise ValueError("No 'Weekly Statement' period found on page 1.")
    week_start = datetime.strptime(m.group(1), "%b %d, %Y %I %p")
    week_end = datetime.strptime(m.group(2), "%b %d, %Y %I %p")

                                                                        
                                            
    earnings = None
    for line in lines:
        if "Your earnings" in line:
            for tok in line.split():
                mm = MONEY_RE.match(tok)
                if mm:
                    earnings = float(mm.group(1).replace(",", ""))
                    break
            if earnings is not None:
                break
    if earnings is None:
        raise ValueError("Could not find the 'Your earnings' amount.")

                                                                       
                                                                
    n_trips = 0
    for page in doc:
        wt = [w[4] for w in page.get_text("words")]
        n_trips += sum(wt.count(t) for t in TRIP_WORDS)
        n_trips += sum(1 for a, b in zip(wt, wt[1:]) if a == "Uber" and b == "Pet")

    partial = (week_end - week_start).days != 7
    return {
        "file": filename,
        "week_start": week_start,
        "week_end": week_end,
        "earnings_cad": earnings,
        "trips": n_trips,
        "partial": partial,
    }


@st.cache_data
def load_demo_data() -> pd.DataFrame:
    summary = pd.read_csv(DEMO_CSV)
    rows = []
    for _, r in summary.iterrows():
        if pd.isna(r["earnings_cad"]):
            continue                                    
        path = DEMO_DIR / str(r["file"])
        parsed = parse_statement(path.read_bytes(), str(r["file"]))
                                                                    
        assert abs(parsed["earnings_cad"] - float(r["earnings_cad"])) < 0.01, r["file"]
        parsed["source"] = "demo"
        rows.append(parsed)
    df = pd.DataFrame(rows).sort_values("week_start").reset_index(drop=True)
    return df


def forecast(df_full: pd.DataFrame) -> dict:
    y = df_full["earnings_cad"].to_numpy(dtype=float)
    x = np.arange(len(y), dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    fitted = slope * x + intercept
    mae = float(np.mean(np.abs(y - fitted)))
    trend_next = max(0.0, float(slope * len(y) + intercept))
    ma3_next = float(np.mean(y[-3:])) if len(y) >= 3 else float(np.mean(y))
    return {
        "trend": trend_next,
        "moving_average_3w": ma3_next,
        "mae": mae,
        "n_weeks": len(y),
        "slope": float(slope),
    }


@st.cache_data
def load_demo_trips() -> list:
    parsed = []
    for path in sorted(DEMO_DIR.glob("*.pdf")):
        try:
            parsed.append(trips.parse_statement(path.read_bytes(), path.name))
        except ValueError:
            continue
    return parsed


@st.cache_data
def train_mlp_cached(full: pd.DataFrame, daily: list) -> dict | None:
    return model.train_mlp_model(full, daily)


@st.cache_data
def train_mlp_weather_cached(full: pd.DataFrame, daily: list) -> dict | None:
    return model.train_mlp_model(full, daily, use_weather=True)


@st.cache_data
def train_mlp_bootstrap_cached(full: pd.DataFrame, daily: list) -> dict | None:
    return model.train_mlp_model(full, daily, use_bootstrap=True)


                                                                     
st.set_page_config(page_title="Uber Earnings Reader & Forecaster", layout="wide")
st.title("Uber Weekly Earnings — Reader & Forecaster")

df = load_demo_data()
trip_parsed = load_demo_trips()

                                                                      
st.subheader("1. Add your own statements (optional)")
uploaded = st.file_uploader(
    "Upload one or more Uber weekly statement PDFs",
    type=["pdf"],
    accept_multiple_files=True,
    help="Each file is parsed in your browser session only. Nothing is "
    "uploaded to a server or stored. A file for a week that is already "
    "in the table replaces that week's row.",
)
uploaded_trip_parsed = []
uploaded_bytes = {}
if uploaded:
    added, replaced, failed = 0, 0, []
    for f in uploaded:
        try:
            data = f.read()
            uploaded_bytes[f.name] = data
            row = parse_statement(data, f.name)
            row["source"] = "uploaded"
            same_week = df["week_start"] == row["week_start"]
            if same_week.any():
                idx = df.index[same_week][0]
                for k, v in row.items():
                    df.at[idx, k] = v
                replaced += 1
            else:
                df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
                added += 1
            try:
                uploaded_trip_parsed.append(
                    trips.parse_statement(data, f.name))
            except Exception as e:                                     
                failed.append(f"{f.name} (daily breakdown): {e}")
        except Exception as e:                                           
            failed.append(f"{f.name}: {e}")
    df = df.sort_values("week_start").reset_index(drop=True)
    if uploaded_trip_parsed:
        replaced_weeks = {p["week_start"].date()
                          for p in uploaded_trip_parsed}
        trip_parsed = [p for p in trip_parsed
                       if p["week_start"].date() not in replaced_weeks]
        trip_parsed = sorted(trip_parsed + uploaded_trip_parsed,
                             key=lambda p: p["week_start"])
    if added:
        st.success(f"Added {added} new week(s) from your files.")
    if replaced:
        st.info(f"Replaced {replaced} week(s) already in the table.")
    for msg in failed:
        st.warning(f"Could not parse — {msg}")

full = df[~df["partial"]].reset_index(drop=True)                         
partial = df[df["partial"]]

                                                                        
total = float(df["earnings_cad"].sum())
avg = float(full["earnings_cad"].mean()) if len(full) else 0.0
                                                                   
                                                              
sd = float(full["earnings_cad"].std()) if len(full) > 1 else 0.0
best = full.loc[full["earnings_cad"].idxmax()] if len(full) else None

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total earnings (shown weeks)", f"CA${total:,.2f}")
c2.metric("Average / full week", f"CA${avg:,.2f}")
c3.metric("Standard deviation (SD)", f"CA${sd:,.2f}",
          "typical swing vs the average")
c4.metric("Weeks loaded", f"{len(df)} ({len(full)} full)")
if best is not None:
    c5.metric(
        "Best week",
        f"CA${best['earnings_cad']:,.2f}",
        f"{best['week_start'].date()} – {best['week_end'].date()}",
    )

                                                                        
st.subheader("2. Weekly earnings")
fc = forecast(full) if len(full) >= 4 else None

df["week_type"] = np.where(df["partial"], "Partial week", "Full week")

                                                             
                                                                     
                                  
fig = go.Figure()
for label, color in (("Full week", "#1f77b4"), ("Partial week", "#ff7f0e")):
    sub = df[df["week_type"] == label]
    hover = (
        "Week starting: %{x|%Y-%m-%d}<br>Earnings: CA$%{y:,.2f}"
        "<br>Trips: %{customdata[0]}<br>Week ends: %{customdata[1]}"
        "<extra></extra>"
    )
    custom = [[int(t), d.date().isoformat()]
              for t, d in zip(sub["trips"], sub["week_end"])]
    if label == "Full week":
        fig.add_trace(go.Scatter(
            x=sub["week_start"], y=sub["earnings_cad"], name=label,
            mode="lines", line=dict(color=color, width=2),
            hovertemplate=hover, customdata=custom,
        ))
    else:
        fig.add_trace(go.Scatter(
            x=sub["week_start"], y=sub["earnings_cad"], name=label,
            mode="markers", marker=dict(color=color, size=10),
            hovertemplate=hover, customdata=custom,
        ))
if len(full) >= 3:
    ma3 = full["earnings_cad"].rolling(3).mean()
    fig.add_trace(go.Scatter(
        x=full["week_start"], y=ma3, mode="lines",
        name="3-week moving average", line=dict(color="#2ca02c", width=2),
    ))
if fc is not None:
                                                                        
                      
    next_week = full["week_end"].max()
    fig.add_trace(go.Scatter(
        x=[next_week], y=[fc["trend"]], mode="markers",
        name="Next-week forecast (trend)",
        marker=dict(color="#d62728", size=13, symbol="star"),
    ))
fig.update_layout(showlegend=True, xaxis_title="Week starting",
                  yaxis_title="Earnings (CA$)",
                  legend=dict(orientation="h", y=-0.18, x=0.5, xanchor="center"),
                  xaxis=dict(dtick="M1", tickformat="%b %Y"),
                  height=450)
st.plotly_chart(fig, width="stretch")

                                                                         
st.subheader("3. Daily breakdown")
gap = st.number_input(
    "Break if the gap between two trips is at least (minutes)",
    min_value=5, max_value=240, value=45, step=5,
    help="Same 45-minute split as the original analyzer: a shorter gap "
    "means you were still out looking for the next ride.",
)
ret_home = st.number_input(
    "Drive home after the last trip, per workday (minutes)",
    min_value=0, max_value=120, value=30, step=5,
    help="Added once to work hours on each day with at least one trip, "
    "for the drive back home after the last ride. It is not driving "
    "with a passenger and not search time.",
)
trip_rows = trips.merge_rows(trip_parsed)
daily = trips.analyze_days(trip_rows, gap_minutes=int(gap),
                           return_home_minutes=int(ret_home))
if daily:
    total_work_hours = sum(d["work_hours"] for d in daily)
    total_earned = sum(d["total"] for d in daily)
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Work days", f"{len(daily)}")
    d2.metric("Trips", f"{sum(d['trips'] for d in daily)}")
    d3.metric("Work hours", f"{total_work_hours:,.1f}")
    d4.metric("Average $/hour",
              f"CA${total_earned / total_work_hours:,.2f}"
              if total_work_hours > 0 else "–")
    weekday_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    daily_df = pd.DataFrame([{
        "Date": d["date"],
        "Weekday": weekday_names[d["weekday"]],
        "Trips": d["trips"],
        "Ride earnings (CA$)": round(d["earn"], 2),
        "Tips (CA$)": round(d["tips"], 2),
        "Total (CA$)": round(d["total"], 2),
        "Trip hours": round(d["trip_hours"], 2),
        "Search hours": round(d["search_hours"], 2),
        "Break hours": round(d["break_hours"], 2),
        "Work hours": round(d["work_hours"], 2),
        "$/hour": round(d["per_hour"], 2) if d["per_hour"] is not None else None,
        "Utilization": (f"{d['utilization']:.0%}"
                        if d["utilization"] is not None else None),
    } for d in daily])
    st.dataframe(daily_df, width="stretch")
    st.download_button(
        "Download the daily breakdown as CSV",
        daily_df.to_csv(index=False).encode("utf-8"),
        file_name="uber_daily_breakdown.csv",
        mime="text/csv",
    )
    dfig = go.Figure()
    dfig.add_trace(go.Bar(
        x=daily_df["Date"], y=daily_df["Total (CA$)"],
        name="Daily earnings (CA$)", marker_color="#1f77b4",
        hovertemplate="Date: %{x}<br>Earnings: CA$%{y:,.2f}<extra></extra>",
    ))
    dfig.add_trace(go.Scatter(
        x=daily_df["Date"], y=daily_df["Work hours"],
        mode="lines+markers", name="Work hours",
        yaxis="y2", line=dict(color="#d62728", width=2),
        hovertemplate="Date: %{x}<br>Work hours: %{y:.2f}<extra></extra>",
    ))
    dfig.update_layout(
        showlegend=True, xaxis_title="Date",
        yaxis=dict(title="Earnings (CA$)"),
        yaxis2=dict(title="Work hours", overlaying="y", side="right"),
        legend=dict(orientation="h", y=-0.22, x=0.5, xanchor="center"),
        height=450,
    )
    st.plotly_chart(dfig, width="stretch")
else:
    st.info("No trips found in the loaded statements.")

with st.expander("Statement self-checks ($0.02 rule)"):
    check_df = pd.DataFrame([{
        "Statement": p["label"],
        "Parsed sum (CA$)": round(p["check_sum"], 2),
        "Printed total (CA$)": round(p["total"], 2),
        "Difference (CA$)": round(p["check_diff"], 2),
        "Rows parsed": p["n_lines"],
        "Check": "✓" if p["check_ok"] else "✗",
    } for p in trip_parsed])
    st.dataframe(check_df, width="stretch")

                                                                         
st.subheader("4. OCR cross-check (reads the page image)")
if not ocr_layer.tesseract_available():
    st.warning(
        "Tesseract OCR is not installed in this environment, so the OCR "
        "check is unavailable here. To enable it, install the Tesseract "
        "binary (Debian/Ubuntu: `sudo apt install tesseract-ocr`) and "
        "the Python package (`pip install pytesseract`). The text-layer "
        "reading above still works without it."
    )
else:
    ocr_sample = []
    for p in sorted(trip_parsed, key=lambda p: -p["n_lines"]):
        if p["n_lines"] == 0:
            continue
        name = p["file"]
        if name in uploaded_bytes:
            ocr_sample.append((name, uploaded_bytes[name]))
        else:
            path = DEMO_DIR / name
            if path.exists():
                ocr_sample.append((name, path.read_bytes()))
        if len(ocr_sample) == 3:
            break
    if st.button("Run OCR check on 3 sample statements"):
        with st.spinner("Reading page images with Tesseract OCR — "
                        "this takes a while…"):
            results = []
            for name, data in ocr_sample:
                text_parse = next(p for p in trip_parsed
                                  if p["file"] == name)
                ocr_parse = ocr_layer.ocr_statement(data, name)
                cmp = ocr_layer.compare_ocr_vs_text(text_parse, ocr_parse)
                cmp["ocr_mean_conf"] = round(ocr_parse["mean_conf"], 1)
                results.append(cmp)
            st.session_state["ocr_check"] = results
    if "ocr_check" in st.session_state:
        ocr_df = pd.DataFrame([{
            "Statement": r["file"],
            "Period match": "✓" if r["period_match"] else "✗",
            "Text total (CA$)": round(r["text_total"], 2),
            "OCR total (CA$)": round(r["ocr_total"], 2),
            "Text rows": r["text_rows"],
            "OCR rows": r["ocr_rows"],
            "Amounts matched": (f"{r['amounts_matched']}/"
                                f"{r['text_rows']}"),
            "OCR mean confidence": r["ocr_mean_conf"],
            "OCR self-check": "✓" if r["ocr_check_ok"] else "✗",
        } for r in st.session_state["ocr_check"]])
        st.dataframe(ocr_df, width="stretch")

                                                                         
st.subheader("5. Next-week forecast (simple baselines)")
if fc is not None:
    f1, f2, f3 = st.columns(3)
    f1.metric("Linear trend forecast", f"CA${fc['trend']:,.2f}")
    f2.metric("3-week average forecast", f"CA${fc['moving_average_3w']:,.2f}")
    f3.metric("Trend error (MAE)", f"CA${fc['mae']:,.2f}",
              f"on {fc['n_weeks']} full weeks")
else:
    st.info("Load at least 4 full weeks to see a forecast.")

                                                                         
st.subheader("5b. Trained model forecast (scikit-learn Ridge regression)")
model_fc = model.train_model(full, daily)
if model_fc is not None:
    m1, m2, m3 = st.columns(3)
    m1.metric("Trained model forecast", f"CA${model_fc['next_prediction']:,.2f}")
    m2.metric("Training error (MAE)", f"CA${model_fc['train_mae']:,.2f}")
    m3.metric(
        "Walk-forward error (MAE)",
        f"CA${model_fc['walk_forward_mae']:,.2f}"
        if model_fc["walk_forward_mae"] is not None else "–",
    )
    with st.expander("What the model learned (coefficients)"):
        st.dataframe(
            pd.DataFrame(
                {"feature": model_fc["feature_names"],
                 "coefficient": [model_fc["coefficients"][f]
                                 for f in model_fc["feature_names"]]},
            )
        )
                                                                     
                                                                    
else:
    st.info("The trained-model forecast needs at least 6 full weeks.")

                                                                           
st.subheader("5c. Neural network forecast (MLP — multilayer perceptron)")
mlp_fc = train_mlp_cached(full, daily)
if mlp_fc is not None:
    n1, n2, n3 = st.columns(3)
    n1.metric("Neural network forecast", f"CA${mlp_fc['next_prediction']:,.2f}")
    n2.metric("Training error (MAE)", f"CA${mlp_fc['train_mae']:,.2f}")
    n3.metric(
        "Walk-forward error (MAE)",
        f"CA${mlp_fc['walk_forward_mae']:,.2f}"
        if mlp_fc["walk_forward_mae"] is not None else "–",
    )
                                                             
                                                                    
                                                                  
                                                                  
                                                                     
                                                
else:
    st.info("The neural-network forecast needs at least 6 full weeks.")

                                                                         
st.subheader("6. Weeks")
show = df[["week_start", "week_end", "earnings_cad", "trips", "partial", "source"]].copy()
                                                                   
                                                                   
                                                              
                                      
wx_by_start, _wx_means = model.load_weather()
if wx_by_start:
    for _c, _label in (("temp_mean_c", "Temp (°C)"),
                       ("precip_mm", "Rain (mm)"),
                       ("snow_cm", "Snow (cm)"),
                       ("rainy_days", "Rainy days")):
        show[_label] = [(wx_by_start.get(d.date()) or {}).get(_c)
                        for d in show["week_start"]]
show["week_start"] = show["week_start"].dt.date
show["week_end"] = show["week_end"].dt.date
                                                               
                                                                  
                                                                  
boot = model.load_bootstrap()
if boot is not None:
    brow = pd.DataFrame({
        "week_start": boot["week_start"].dt.date,
        "week_end": boot["week_end"].dt.date,
        "earnings_cad": boot["earnings_cad"],
        "trips": boot["trips"],
        "partial": False,
        "source": "bootstrap",
        "Temp (°C)": boot["temp_mean_c"],
        "Rain (mm)": boot["precip_mm"],
        "Snow (cm)": boot["snow_cm"],
        "Rainy days": boot["rainy_days"],
    })
    show = pd.concat([show, brow], ignore_index=True)
st.dataframe(show, width="stretch")
st.download_button(
    "Download this table as CSV",
    df.to_csv(index=False).encode("utf-8"),
    file_name="uber_weekly_earnings.csv",
    mime="text/csv",
)


