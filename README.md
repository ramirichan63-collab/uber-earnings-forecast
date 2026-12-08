# Uber Weekly Earnings — Reader & Forecaster

I drive for Uber and I got tired of the weekly statement PDF hiding the
interesting numbers, so I built this: a Streamlit app that reads the
statement PDFs, breaks each week down day by day, and tries to predict
next week's earnings.

It reads every statement two ways — the PDF text layer, and OCR over the
page image — so the two can be checked against each other. Then it trains
two models (Ridge regression and a small neural net) on the weeks and
forecasts the next one. Everything runs in English.

The app ships with fake demo data only — weekly totals are capped at CA$1,200, so no single synthetic week dwarfs the rest. Upload your own statements and
they get parsed in your session, nothing is stored.

> **Live demo:** [uber-earnings-forecast.streamlit.app](https://uber-earnings-forecast.streamlit.app/)

## Screenshots

![Overview and headline numbers](docs/screenshots/01-overview.png)

![Weekly chart and daily breakdown](docs/screenshots/02-weekly-chart-daily-breakdown.png)

![Daily table and daily earnings / work-hours chart](docs/screenshots/03-daily-table-chart.png)

![Forecast baselines and the trained model](docs/screenshots/04-forecast-trained-model.png)

![Weeks table](docs/screenshots/05-weeks-table.png)

## Results at a glance (demo data)

| Measure | Value |
| --- | --- |
| Weeks loaded | 126 (125 full + 1 partial) |
| Total earnings (full weeks) | CA$61,790.29 |
| Average / full week | CA$494.32 |
| Standard deviation (SD) of weekly earnings | CA$323.03 |
| Best week | CA$1,200.00 (29 Jun – 6 Jul 2026) |
| Work days | 493 |
| Trips | 4,109 |
| Work hours | 2,196.6 |
| Average $/hour | CA$28.33 |
| **Trained-model forecast, next week (Ridge)** | **CA$487.10** |
| Trained-model walk-forward error (MAE) | CA$250.53 / week |
| **Neural network forecast, next week (MLP)** | **CA$539.32** |
| Neural network walk-forward error (MAE) | CA$207.51 / week |
| Trend-baseline forecast | CA$517.96 (MAE CA$254.36) |
| 3-week-average forecast | CA$395.06 |

A typical week lands roughly CA$171–CA$817 around the average — weekly
earnings swing by hundreds of dollars, so the forecast is a rough guide,
not a promise.

## How it reads a statement

Each ride is two lines in the transactions table:

```
Line 1:  Fri, Jul 3 Comfort CA$20.18
Line 2:  11:41 PM Jul 3 11:00 PM
```

Line 1 has the trip type and the amounts (the first amount is the trip's
earnings). Line 2 has the processed time and the trip time. Trip time is
the start; processed time is the approximate end, since Uber processes a
trip a few minutes after it ends. So trip duration is processed time
minus trip time.

A workday starts at 4:00 AM — a trip at 1:40 AM counts toward the
previous day. Gaps between trips under 45 minutes count as search
time; longer gaps count as breaks. Work hours are trip hours + search
hours + 30 minutes driving home after the last trip of each workday.
The 30 minutes and the 45-minute threshold are both adjustable in the
app. Tips go to the day of the trip they belong to, and overlapping
trips are clipped so their time is never counted twice.

Every file gets a self-check: the parsed amounts are summed and compared
with the printed "Your earnings" figure, and the file only passes if
they match within $0.02.

## The OCR cross-check

Each statement page can also be rendered to an image and read with
Tesseract OCR, the way a vision model reads a screenshot — no text
layer involved. The same fields are extracted and compared with the
text-layer parse, so the app shows how far the image reading agrees
with the exact reading. That matters when a statement arrives as a
photo or a scan with no text layer at all.

Measured on 3 demo statements (Tesseract 5.3.4 at 200 dpi): the week
period matched 3/3, "Your earnings" was exact 3/3, trip amounts
matched 329/330 (99.7%), and OCR invented 0 amounts. It is slow
(62–79 s per statement), so the app runs it on demand over 3 sample
statements, not on every load. The text layer is the exact reference;
OCR is the backup for images.

## The forecast

Two simple baselines first — a linear trend and the mean of the last
three full weeks — then the trained models. Both models predict next
week's earnings from 5 features: earnings 1 week ago, earnings 2 weeks
ago, trips this week, trip hours this week, work hours this week.

Validation is walk-forward: for each week from the 4th onward the model
is trained only on earlier weeks and asked to predict that week. So the
MAE is an out-of-sample error, not an in-sample one.

| Model | Next-week forecast | Error (MAE) |
| --- | --- | --- |
| **Neural network MLP (trained)** | **CA$539.32** | **CA$207.51 walk-forward** (training MAE CA$168.66) |
| **Ridge regression (trained)** | **CA$487.10** | **CA$250.53 walk-forward** (training MAE CA$233.90) |
| Linear trend (baseline) | CA$517.96 | CA$254.36 (in-sample) |
| 3-week average (baseline) | CA$395.06 | — |

Why Ridge and not plain LinearRegression? Trip hours and work hours are
nearly the same thing (work = trip + search), so plain least squares
goes unstable on this data — on the first 25 weeks it scored a
walk-forward MAE of CA$422.91, while Ridge scored CA$231.27 on the same
weeks. The app also shows Ridge's coefficients in plain dollars, so you
can see what it learned.

The MLP wins on the demo data (CA$207.51 vs CA$250.53), but only with
the target standardized — without target scaling the same network
collapses (forecast CA$71.98, MAE CA$353.90). Early stopping is off on
purpose: the earliest walk-forward folds have only 3–10 samples, too
few for a validation split. More detail is in
[docs/model-comparison.md](docs/model-comparison.md).

### Weather: mixed

Rain and cold plausibly change how much people ride, so weekly weather
(mean temperature, precipitation, snowfall, rainy days, from the
Open-Meteo Archive API for Laval) was tried as 4 extra features. It
made Ridge slightly worse (MAE CA$250.53 → CA$256.90) but the MLP
better (CA$207.51 → CA$189.88) — the MLP's training error also fell
(CA$168.66 → CA$92.56), so the improvement is real out-of-sample, not
just memorization. But the two weather models disagree wildly on next
week — Ridge says CA$423.62, the MLP says CA$770.99 — so the headline
forecasts stay the no-weather models. The weather signal is a lead to
check with more real weeks, not a new headline yet.

### More weeks, recombined

The demo ships with 100 extra synthetic weeks on top of the first 26,
and another 1,000 weeks made by recombining real work days into new
weeks (same method, seed 20261205). Adding weeks this way helps Ridge
a lot on paper (MAE CA$250.53 → CA$241.14 with 100, CA$212.21 with
1,000) but not the MLP (CA$227.31 with 100, CA$213.01 with 1,000 —
both slightly worse than its CA$207.51 without them). Most of that
improvement is the recombined weeks clustering closer to the average
than real weeks do, not the model getting smarter — so the headline
forecasts stay the models trained without them. The full numbers are
in [docs/model-comparison.md](docs/model-comparison.md).

## Trained on real data too

The demo numbers above are for trying the app. I also trained the same
models, the same way, on 26 weeks of real Uber statements (843 trips,
103 days, CA$11,153.73 total). That is where the difference shows:

| Model | Demo data (126 wks) | Real data (26 wks) |
| --- | --- | --- |
| Ridge walk-forward MAE | CA$250.53 | **CA$228.01** |
| Ridge forecast, next week | CA$487.10 | CA$377.23 |
| MLP walk-forward MAE | CA$207.51 | **CA$242.31** |
| MLP forecast, next week | CA$539.32 | CA$373.58 |

On real data Ridge beats the MLP, the other way round from the demo.
And the error is a good chunk smaller than on the demo data. One week
as an example: for 30 Nov – 7 Dec 2026 the model forecast CA$430.23
and the week actually came in at CA$325.88 (24 trips, 13.22 work
hours) — off by about CA$104 that week, which is better than the
average error of about CA$228/week.

The real statements are not in this repo and never will be — only the
demo data ships here. But the point stands: the model gets better with
real weeks, not with more copies of the same demo weeks.

## Using your own statements

Upload your weekly statement PDFs in the app (there is an upload box
at the top). A few things worth knowing first:

- **One file trains nothing.** The model needs history. It will not
  run at all with fewer than 6 full weeks, and the forecast only
  starts to be useful around 25 weeks. Aim for a lot — around 100
  weekly statements is a good target if you drive regularly. The
  bundled demo has 126 weeks for a reason.
- **Hours are estimates.** Statements have no login/logout times.
  Trip length is processed time minus trip time, and the app assumes
  you were online from the first trip to the last trip of the day,
  plus 30 minutes driving home.
- **It only reads Uber weekly statements.** Other formats (Lyft, for
  example) need their own parser.

## Project structure

```
uber-ocr-forecast/
├── app.py                  # Streamlit app (charts are Plotly)
├── trips.py                # Text-layer parser + per-day stats
├── ocr.py                  # OCR layer: page image -> Tesseract -> cross-check
├── model.py                # Ridge regression + MLP neural network,
│                           # both walk-forward validated
├── requirements.txt        # streamlit, pymupdf, pandas, numpy, plotly,
│                           # pytesseract, pillow, scikit-learn
├── .gitignore              # keeps private real statements out of the repo
├── generate_extra_demo_weeks.py # +100 synthetic demo weeks
├── verify_extra_demo.py        # verifies all 128 demo files
├── build_weather.py            # fetches Open-Meteo archive weather
├── generate_bootstrap_weeks.py # +1000 recombined-day training weeks
├── data/
│   ├── demo_statements/        # 128 synthetic demo statements
│   ├── demo_weekly_summary.csv # earnings per demo week
│   ├── bootstrap_weeks.csv     # 1000 recombined-day training weeks
│   ├── weather_daily.csv       # daily Laval weather
│   └── weather_weekly.csv      # weekly weather features
└── docs/
    └── screenshots/            # the screenshots shown above
```

## Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the address Streamlit prints (usually http://localhost:8501).

For the OCR cross-check you also need the Tesseract binary
(pytesseract alone is only a wrapper):

```bash
sudo apt install tesseract-ocr        # Debian/Ubuntu
brew install tesseract                # macOS
```

Without it the app still works — reading, daily breakdown and forecast
all run — but the OCR section reports Tesseract as unavailable.

## Deploying (free)

Push this folder to a public GitHub repo and connect it to
[Streamlit Community Cloud](https://streamlit.io/cloud) — it installs
`requirements.txt` and runs `app.py`, giving you a free
`*.streamlit.app` link. A custom domain is optional (~$15/year).
`packages.txt` (containing `tesseract-ocr`) makes Streamlit Cloud
install the Tesseract binary too, so the OCR cross-check works on the
deployed site as well.

## Limitations

- **Hours are estimates** (see above — no login/logout times in the
  statements).
- **The forecast error is large** — about CA$208–251/week on demo
  data, about CA$228–242/week on the 26 real weeks. Weekly earnings
  swing by hundreds of dollars, and 26 weeks is not a lot of training
  data. More real weeks would help most.
- **OCR is slow** (62–79 s per statement), so it runs on demand over
  samples, not on every load.
- **Next steps:** more real weeks, a per-day forecast, and trying
  gradient boosting once there are enough weeks.

## Tech stack

Python, Streamlit, PyMuPDF, Tesseract OCR (via pytesseract), pandas,
NumPy, Plotly, scikit-learn.

---

*Demo data only. This project is a learning portfolio piece, not
financial advice.*
