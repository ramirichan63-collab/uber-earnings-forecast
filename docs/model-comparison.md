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
| Linear trend (`numpy.polyfit`) | CA$562.05 | CA$315.25 |
| Mean of the last 3 full weeks | CA$395.06 | — |

The trend line extrapolates the recent slope; the 3-week average just
repeats the recent level. They use no trips, no hours, no learning. Any
trained model that can't beat CA$315.25/week isn't worth having.

## 2. Plain LinearRegression vs Ridge — why Ridge

Same 5 features (see §6). The only difference is regularization.

| Model (first 25 weeks, 22 samples) | Walk-forward MAE |
| --- | --- |
| Plain LinearRegression | CA$725.68 |
| Ridge, alpha = 10, standardized features | CA$260.60 |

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
| First 25 weeks only | CA$456.31 | CA$260.60 |
| All 126 weeks | CA$506.23 | CA$328.99 |

Adding 100 weeks made the error *worse* by about CA$68/week. That
makes sense once you see how the weeks were made: each extra week is a
rescaled copy of one of the first 25 (same shape, amounts multiplied
by a factor 0.7–1.6). They add variance but no new information — no new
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
| **MLP (16,) ReLU, target standardized** | **CA$535.07** | **CA$209.25** | **CA$247.24** |
| Ridge, alpha = 10 | CA$506.23 | CA$311.25 | CA$328.99 |

The MLP wins by about CA$82/week. A neural net can learn non-linear
combinations of the features (say, "many trips *and* long hours" means
something different from the sum of the two), while Ridge can only add
the features up with fixed weights. On this data that flexibility pays
off.

But the win is fragile. The MLP only works with the target
standardized — without target scaling the same network collapses
(forecast around CA$59, MAE around CA$401). Early stopping is off on
purpose: the earliest walk-forward folds have only 3–10 samples, too
few for a validation split. Regularization comes from the small hidden
layer and alpha=1.0 instead, with `max_iter=2000` and a fixed
`random_state=42`.

Ridge stays in the app anyway: the MLP's win is measured on synthetic
demo data, and its result swings a lot with setup. Ridge is boring and
stable — the reliable reference. The comparison is the point, not the
winner.

## 5. Weather as a feature — it didn't help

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
| Ridge | MAE CA$328.99, forecast CA$506.23 | MAE **CA$337.37**, forecast CA$358.97 | **CA$8.38 worse** |
| MLP | MAE CA$247.24, forecast CA$535.07 | MAE **CA$254.92**, forecast CA$734.14 | **CA$7.68 worse** |

For both models the *training* MAE improved with weather (Ridge
CA$311.25 → CA$301.16; MLP CA$209.25 → CA$134.74) while the
walk-forward MAE got worse. Classic overfitting: the model uses the 4
new features to fit the training weeks better, but the fit doesn't
generalize to unseen weeks. With only 122 samples, 4 extra features
are 4 extra ways to memorize noise.

The weather features stay in the project as a written-down negative
result, and the headline forecasts stay the no-weather models. A
negative result written down is worth more than a positive result
nobody checked.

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
| Tesseract OCR (render page → image → read) | Period matched 3/3 statements, "Your earnings" total exact 3/3, trip amounts matched 240/254 (94.5%), 0 amounts invented, mean confidence 89.8–92.5, 44–86 s per statement |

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
| Ridge walk-forward MAE | CA$328.99 | CA$288.74 | **CA$223.18** |
| Ridge forecast | CA$506.23 | CA$452.54 | CA$476.65 |
| MLP walk-forward MAE | CA$247.24 | CA$257.17 | **CA$225.50** |
| MLP forecast | CA$535.07 | CA$505.64 | CA$488.54 |

Two things matter. First, the stages disagree: with 100 weeks Ridge
improved and the MLP got worse, so the experiment was scaled to 1,000,
where Ridge improves a lot more (CA$223.18) and the MLP improves too
(CA$225.50), just behind Ridge. Second, most of the improvement is the data getting easier,
not the model getting smarter: bootstrap weeks are sums of ~4 randomly
drawn days, so their earnings spread (SD about CA$255) is far smaller
than real weeks'. Split the errors apart and the picture is clear —
on the bootstrap weeks alone Ridge scores about CA$211, barely better
than predicting the average week. The bootstrap run is a useful scale
test of the pipeline (1,125 weeks end to end), not proof of accuracy
on real unseen weeks.

## 9. Final scoreboard

| Comparison | Winner | Walk-forward MAE |
| --- | --- | --- |
| Trend baseline | — | CA$315.25 |
| LinearRegression | loses to Ridge | CA$725.68 (25 wks) |
| Ridge (25 wks) | beats LinearRegression | CA$260.60 |
| Ridge (126 wks) | loses to its 25-week self | CA$328.99 |
| **MLP (126 wks)** | **best trained model** | **CA$247.24** |
| Ridge + weather | loses to Ridge alone | CA$337.37 |
| MLP + weather | loses to MLP alone | CA$254.92 |
| Ridge + 1,000 bootstrap wks | beats Ridge alone | CA$223.18 |
| MLP + 100 bootstrap wks | loses to MLP alone | CA$257.17 |

**Bottom line:** the best model is the small MLP without weather
(CA$247.24/week), Ridge is the stable reference (CA$328.99/week), and
all of this is measured on synthetic demo data with 122 samples. The
next real improvement won't come from a new architecture — it'll come
from more real weeks.
