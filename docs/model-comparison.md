# Model comparison — every model tried, what changed, and why

All errors below are walk-forward MAE (mean absolute error, in CA$ per
week) unless I say otherwise. Walk-forward means: for each week from the
4th onward, the model is trained only on earlier weeks and asked to
predict that week. A random train/test split would leak the future into
the past, which is wrong for time-ordered data, so I didn't use one.

Data: 126 demo weeks (125 full + 1 partial). All demo data is synthetic.
Nothing here is proof about real driving weeks — it is a demo of how to
train, validate and compare models. The real-data numbers are in the
README.

---

## 1. The baselines — what "good" has to beat

| Baseline | Forecast | Walk-forward MAE |
| --- | --- | --- |
| Linear trend (`numpy.polyfit`) | CA$517.96 | CA$254.36 |
| Mean of the last 3 full weeks | CA$395.06 | — |

The trend line extrapolates the recent slope; the 3-week average just
repeats the recent level. They use no trips, no hours, no learning. Any
trained model that can't beat CA$254.36/week isn't worth having.

## 2. Plain LinearRegression vs Ridge — why Ridge

Same 5 features (see §6). The only difference is regularization.

| Model (first 25 weeks, 22 samples) | Walk-forward MAE |
| --- | --- |
| Plain LinearRegression | CA$422.91 |
| Ridge, alpha = 10, standardized features | CA$231.27 |

Trip hours and work hours are nearly the same thing (work = trip +
search), so plain least squares sees two almost-identical columns,
fits huge coefficients of opposite signs that cancel in-sample and
explode on unseen weeks. Ridge adds a penalty on the size of the
coefficients, which forces the model to share the weight instead. The
app shows Ridge's coefficients converted back to plain dollars, so you
can read what it learned.

## 3. More data — the 100 synthetic weeks

| Training data | Ridge forecast | Ridge walk-forward MAE |
| --- | --- | --- |
| First 25 weeks only | CA$430.53 | CA$231.27 |
| All 126 weeks | CA$487.10 | CA$250.53 |

Adding 100 weeks made the error *worse* by about CA$19/week. That
makes sense once you see how the weeks were made: each extra week is a
rescaled copy of one of the first 25 (same shape, amounts multiplied
by a factor 0.7–1.6), with weekly totals capped at CA$1,200. They add variance but no new information — no new
driving patterns, no new seasons. The model now has to fit a wider
spread of the same 25 patterns, so its average miss grows.

Lesson: more data only helps if it is *new* data. 100 copies of what
you already have is not 100 weeks of learning. Real weeks from a real
driver would be the thing that actually improves the model — and on the
26 real weeks in the README, Ridge scores CA$228.01, better than on
any demo set here.

## 4. Ridge vs the neural network (MLP)

Same 5 features, same target (next week's earnings), same walk-forward
checks, so the two errors are directly comparable.

| Model (126 weeks) | Forecast | Training MAE | Walk-forward MAE |
| --- | --- | --- | --- |
| **MLP (16,) ReLU, target standardized** | **CA$539.32** | **CA$168.66** | **CA$207.51** |
| Ridge, alpha = 10 | CA$487.10 | CA$233.90 | CA$250.53 |

The MLP wins by about CA$43/week. A neural net can learn non-linear
combinations of the features (say, "many trips *and* long hours" means
something different from the sum of the two), while Ridge can only add
the features up with fixed weights. On this data that flexibility pays
off.

But the win is fragile. The MLP only works with the target
standardized — without target scaling the same network collapses
(forecast around CA$72, MAE around CA$354). Early stopping is off on
purpose: the earliest walk-forward folds have only 3–10 samples, too
few for a validation split. Regularization comes from the small hidden
layer and alpha=1.0 instead, with `max_iter=2000` and a fixed
`random_state=42`.

Ridge stays in the app anyway: the MLP's win is measured on synthetic
demo data, and its result swings a lot with setup. Ridge is boring and
stable — the reliable reference. The comparison is the point, not the
winner.

## 5. Weather as a feature — mixed

Hypothesis: rain, cold and snow change how much people ride, so weekly
weather should help predict weekly earnings. Weather is real: daily
temperature, precipitation and snowfall for Laval (45.57, −73.65) from
the Open-Meteo Archive API (ERA5 reanalysis), aggregated to the app's
weeks into 4 features: mean temperature (°C), total precipitation
(mm), total snowfall (cm), rainy days. The extra synthetic weeks reuse
their template week's weather, since they're future dates with no real
weather yet — that is stated in the data file, not hidden.

| Model | Without weather | With weather | Change |
| --- | --- | --- | --- |
| Ridge | MAE CA$250.53, forecast CA$487.10 | MAE CA$256.90, forecast CA$423.62 | **CA$6.37 worse** |
| MLP | MAE CA$207.51, forecast CA$539.32 | MAE **CA$189.88**, forecast CA$770.99 | **CA$17.63 better** |

For both models the *training* MAE improved with weather (Ridge
CA$233.90 → CA$226.79; MLP CA$168.66 → CA$92.56). For Ridge the
walk-forward MAE still got worse — classic overfitting: the model
uses the 4 new features to fit the training weeks better, but the
fit doesn't generalize to unseen weeks. For the MLP the walk-forward
MAE got better too (CA$207.51 → CA$189.88), so the weather signal
is real for the MLP, not just memorization. But the two weather
models disagree wildly on next week — Ridge CA$423.62 against MLP
CA$770.99, a gap of over CA$340 — while the no-weather forecasts
sit close together (CA$487.10 and CA$539.32). So the headline
forecasts stay the no-weather models, and the weather result stays
in the project as a lead to check with more real weeks.

## 6. The features — what the models actually see

Each week is one sample; the target is next week's earnings.

| # | Feature | Meaning |
| --- | --- | --- |
| 1 | Earnings 1 week ago | Last week's total (lag 1) |
| 2 | Earnings 2 weeks ago | The week before (lag 2) |
| 3 | Trips this week | Number of trips completed |
| 4 | Trip hours this week | Driving time, from trip start to processed time |
| 5 | Work hours this week | Trip hours + search/waiting hours (gaps < 45 min) + 30 min drive home per workday |
| 6–9 | Weather (optional) | Mean temp, precipitation, snowfall, rainy days |

Features 1–2 carry momentum ("a good week tends to follow a good
week"). Features 3–5 carry effort (more trips and more hours → more
earnings). Features 6–9 were the weather experiment (§5). What's
missing and would probably help most: hours online (Uber statements
don't contain it) and real future weeks instead of synthetic copies.

## 7. Text layer vs OCR — the other comparison in the project

| Method | Result (measured on demo statements) |
| --- | --- |
| PDF text layer (parsing) | 121 of 128 files within CA$0.02 of the printed total, the other 7 off by CA$0.02–0.03 (demo-rebuild rounding) |
| Tesseract OCR (render page → image → read) | Period matched 3/3 statements, "Your earnings" total exact 3/3, trip amounts matched 329/330 (99.7%), 0 amounts invented, mean confidence 90.6–92.2, 62–79 s per statement |

OCR is slower and noisier, so it runs on demand over 3 sample
statements as a cross-check, while the text layer does the real work.
The comparison is the point: it proves the parser is right by an
independent method.

## 8. Bootstrap weeks — recombined days

The rescaled weeks in §3 added length but no new patterns, so the next
experiment recombined the data at the **day** level: each new week is a
fresh combination of real work days from the pool of 101 work days
(the first 25 template weeks). Days per week sampled from the observed
distribution (mean 3.9); weekdays sampled without replacement, weighted
by how often each was worked (Thu 21/26, Sat 2/26); each chosen weekday
contributes one real day from that weekday's pool; weekly totals are
the exact sums of the sampled days. No PDFs, no rescaling, seed
20261205 (`generate_bootstrap_weeks.py` → `data/bootstrap_weeks.csv`,
1,000 weeks).

| Model | No bootstrap | +100 bootstrap weeks | +1,000 bootstrap weeks |
| --- | --- | --- | --- |
| Ridge walk-forward MAE | CA$250.53 | CA$241.14 | **CA$212.21** |
| Ridge forecast | CA$487.10 | CA$482.14 | CA$481.64 |
| MLP walk-forward MAE | CA$207.51 | CA$227.31 | CA$213.01 |
| MLP forecast | CA$539.32 | CA$528.10 | CA$490.20 |

Two things matter. First, the models disagree: with 100 weeks Ridge
improved (CA$241.14) and the MLP got worse (CA$227.31), so the
experiment was scaled to 1,000, where Ridge improves a lot more
(CA$212.21) and the MLP comes back to about its no-bootstrap level
(CA$213.01) — still slightly worse than the CA$207.51 it scores
without them. Second, most of the improvement is the data getting
easier, not the model getting smarter: bootstrap weeks are sums of
~4 randomly drawn days, so their earnings spread (SD about CA$255)
is far smaller than real weeks'. Split the errors apart and the
picture is clear — on the bootstrap weeks alone Ridge scores about
CA$208, barely better than predicting the average week. The
bootstrap run is a useful scale test of the pipeline (1,125 weeks
end to end), not proof of accuracy on real unseen weeks.

## 9. Final scoreboard

| Comparison | Winner | Walk-forward MAE |
| --- | --- | --- |
| Trend baseline | — | CA$254.36 |
| LinearRegression | loses to Ridge | CA$422.91 (25 wks) |
| Ridge (25 wks) | beats LinearRegression | CA$231.27 |
| Ridge (126 wks) | loses to its 25-week self | CA$250.53 |
| **MLP (126 wks)** | **best no-weather model** | **CA$207.51** |
| Ridge + weather | loses to Ridge alone | CA$256.90 |
| MLP + weather | beats MLP alone | CA$189.88 |
| Ridge + 1,000 bootstrap wks | beats Ridge alone | CA$212.21 |
| MLP + 1,000 bootstrap wks | loses to MLP alone | CA$213.01 |

**Bottom line:** the best walk-forward error is the MLP with weather
(CA$189.88/week), but its next-week forecast (CA$770.99) is far above
the recent level, so the headline forecast stays the small MLP without
weather (CA$207.51/week) and Ridge is the stable reference
(CA$250.53/week). All of this is measured on synthetic demo data with
122 samples. The next real improvement won't come from a new
architecture — it'll come from more real weeks.
