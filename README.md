# Hawkes Order Flow: Do Market Orders Trigger Each Other Like Aftershocks?

Earthquakes cluster: a large shock is followed by aftershocks, which trigger aftershocks of their own. The self-exciting point process that seismologists use for this, the Hawkes process, applies just as well to market orders.

This project fits Hawkes processes by maximum likelihood to every hour of 7 days of Binance BTCUSDT and ETHUSDT market orders: 17.7 million orders in 336 one-hour windows, 1 to 7 December 2026. For each hour it reports:
- **the branching ratio:** how many orders each order triggers;
- **the memory kernel:** how long an order keeps triggering others;
- **the Ogata residual test:** does the model actually explain the timing?

All numbers come from `outputs/metrics.json`.

![Python](https://img.shields.io/badge/python-3670A0?style=flat-square&logo=python&logoColor=ffdd54)
![JavaScript](https://img.shields.io/badge/javascript-%23323330.svg?style=flat-square&logo=javascript&logoColor=%23F7DF1E)
![Plotly](https://img.shields.io/badge/Plotly-%233F4F75.svg?style=flat-square&logo=plotly&logoColor=white)

![Two minutes of order flow](outputs/06_intensity_two_minutes.png)

**What the numbers show:**
- **Yes, they self-excite.**
  - The median branching ratio is 0.87 (BTCUSDT 0.86, ETHUSDT 0.88), and 80% of hours fall between 0.77 and 0.96. Each market order directly triggers 0.87 more on average.
  - Roughly 87% of all orders are endogenous (reactions to earlier orders); only about 13% arrive "from outside".
  - 106 of the 336 hours are above 0.9, and 3 ETHUSDT hours touch 1, the critical point where activity sustains itself.
- **The memory decays like Omori's law for aftershocks.**
  - The fitted kernel falls as a power law, roughly t^-1.18 for BTCUSDT and t^-1.17 for ETHUSDT.
  - It holds from 0.1 millisecond to about a minute. Omori's law for earthquakes has an exponent close to 1.
- **A single exponential gets the story wrong.** It finds a half-life of 1.1 ms and a branching ratio of only 0.57. It sees the millisecond echo and misses the slow tail.
  - The multi-exponential kernel (7 time scales, 0.1 ms to 100 s) beats it in all 336 hours, with a median likelihood-ratio statistic of 12,333.
  - Even the one-exponential model beats Poisson, with a median statistic of 138,340.
- **The Ogata test shows the improvement and the limits.**
  - Rescaled by the fitted model, the time between orders should be pure Exp(1) noise. The median Kolmogorov-Smirnov distance falls from 0.50 (Poisson) to 0.072 (one exponential) to 0.032 (multi-exponential).
  - With tens of thousands of orders an hour, the test still rejects every hour, so the model explains most of the clustering but not all of it.
- **Buys trigger buys and sells trigger sells.** In a model with separate buy and sell streams, 90% of the excitation is same-side.
  - On BTCUSDT a sell triggers 0.82 sells but only 0.09 buys.
- **Fitting a whole day at once inflates the result.** One 24-hour fit gives branching ratios of 0.84 to 1.00, against 0.79 to 0.93 for the hourly fits of the same days, because the daily swing in activity looks like self-excitation.

![Branching ratio by hour](outputs/01_branching_ratio_by_hour.png)

---

## Why this project

The textbook arrival model is Poisson: orders arrive independently at a constant rate. Real order flow comes in bursts, and how much of it is self-generated decides:
- how execution algorithms should slice orders;
- how quickly liquidity dries up;
- how close a market is to a flash crash.

The Hawkes branching ratio measures exactly that fraction. Bouchaud and co-authors found it close to 1 for futures, the "critical market" hypothesis. This project tests the same idea on crypto spot markets with public data, and checks the fit formally with the Ogata residual test instead of only quoting a parameter.

It follows my [event-driven-backtester](https://github.com/tomasalarcon10/event-driven-backtester) and [options-payoff-visualizer](https://github.com/tomasalarcon10/options-payoff-visualizer) into market microstructure.

## Data

**Source:** Binance spot aggregated trades from `data.binance.vision`, the bulk version of the public REST endpoint `/api/v3/aggTrades`. No API key is needed, and every daily file is checked against Binance's SHA-256 checksum.

**One aggTrade is one taker (market) order filled at one price.** A market order that walks several price levels appears as several aggTrades with the same microsecond timestamp and side; those are merged into one event.

**The pipeline:**
- 31.5 million aggTrades become 17.7 million market orders; 4.3 million orders hit more than one price level.
- 4,310 events still share a microsecond with an order on the other side. Each gets a uniform offset inside that microsecond, from a fixed seed, so event times are strictly increasing.

**Windows:** each hour is fitted separately, which keeps the baseline rate roughly constant inside a window. Activity varies more than tenfold across the week (1.9 to 94 orders per second).

| Symbol | Hours | Market orders | Median orders/s | Branching ratio, median (10th to 90th percentile) | One-exponential n | Half-life, one exponential | Same-side share of excitation |
|---|---|---|---|---|---|---|---|
| BTCUSDT | 168 | 10,702,311 | 13.1 | 0.860 (0.750 to 0.947) | 0.544 | 1.12 ms | 0.897 |
| ETHUSDT | 168 | 7,006,921 | 7.8 | 0.883 (0.798 to 0.962) | 0.584 | 1.08 ms | 0.907 |

![3D surface](outputs/02_branching_surface_3d.png)

## The memory kernel

![Kernel](outputs/03_kernel_loglog.png)

**How to read the chart:**
- The solid line is the median of the 168 hourly kernels for each symbol; the dotted line is an Omori-type power law, K / (c + t)^(1 + theta), fitted to it.
- The two lines agree over six decades of time.
- Fitted hour by hour, the Omori exponent is less stable: in 64 of 336 hours it runs to the bound of the fit, because a single hour has too few late aftershocks to pin the tail down.

## Ogata residual test

**The test (time-rescaling theorem).** If the model is right, the integrated intensity between consecutive orders, tau_i = Lambda(t_i) - Lambda(t_{i-1}), is independent Exp(1) noise. Two checks:
- a Kolmogorov-Smirnov test of tau against Exp(1);
- the lag-1 autocorrelation of tau.

| Model | Median KS distance | Hours passing KS at 5% | Median lag-1 autocorrelation of residuals |
|---|---|---|---|
| Poisson | 0.498 | 0 of 336 | 0.241 |
| Hawkes, one exponential | 0.072 | 0 of 336 | 0.180 |
| Hawkes, multi-exponential (7 scales) | 0.032 | 0 of 336 | 0.123 |
| Hawkes, 16 scales from 10 µs to 5 min (robustness) | 0.030 | | |

**Reading it:**
- **The improvement is large:** the Poisson QQ plot bends far from the diagonal and the Hawkes one hugs it.
- **The formal verdict is still a rejection.** With tens of thousands of orders an hour, the KS test detects deviations of under one percentage point.
- **What is left.** The residual autocorrelation that remains points to what a linear Hawkes model leaves out:
  - a baseline that drifts inside the hour;
  - inhibition (some orders make others less likely);
  - excitation that depends on order size.

![Ogata test](outputs/04_ogata_test.png)

## Buys and sells

The bivariate model gives a 2 × 2 branching matrix:

| Median across hours | From a sell | From a buy |
|---|---|---|
| BTCUSDT, sells triggered | 0.816 | 0.060 |
| BTCUSDT, buys triggered | 0.089 | 0.734 |
| ETHUSDT, sells triggered | 0.825 | 0.055 |
| ETHUSDT, buys triggered | 0.091 | 0.806 |

- **Spectral radius:** the matrix's spectral radius (the bivariate branching ratio) has a median of 0.88 for BTCUSDT and 0.90 for ETHUSDT.
- **What drives it:** orders are dominated by same-side follow-ups such as order splitting, momentum algorithms and stop cascades, not by the other side reacting.

![Buy and sell branching](outputs/05_buy_sell_branching_matrix.png)

## Checks against false self-excitation

- **Null calibration.** I simulated 10 memoryless Poisson hours per symbol at the median observed rate and fitted the same model.
  - The median branching ratio is 0.01 and the largest likelihood-ratio statistic against Poisson is 4.4. On real hours the median statistic is 138,000.
  - One simulated ETHUSDT hour shows n = 0.51 with a likelihood-ratio statistic of only 3.0. That is the slowest (100 s) component soaking up noise without improving the fit, which is why the likelihood ratio and the Ogata test are reported next to n.
- **Choice of time scales.** Refitting every hour with 16 time scales instead of 7 changes the branching ratio by a median of 0.0005.
- **Window length.** Fitting each whole day at once raises n on every day, as much as from 0.904 to 0.996 (BTCUSDT, 4 December): a reason to trust the hourly fits.

![Window length](outputs/07_window_length_bias.png)

## Methodology (`src/hawkes.py`)

**Model.** The intensity is lambda(t) = mu + sum over earlier events t_i of phi(t − t_i), with the kernel phi(s) = sum over j of a_j beta_j exp(−beta_j s).
- Each a_j is the expected number of direct children per event through time scale j.
- The branching ratio is n = sum of a_j, and in a stationary process mu / (1 − n) is the average rate.

**Likelihood:**
- log L = sum of log lambda(t_i), minus mu T, minus sum over i and j of a_j (1 − exp(−beta_j (T − t_i))).
- The excitation at each event is computed with the O(n) recursion R_j(i) = exp(−beta_j (t_i − t_{i−1})) (1 + R_j(i−1)), compiled with numba.

**Fitting:**
- **Multi-exponential.** The decay rates are fixed at 1/0.1 ms, 1/1 ms, ..., 1/100 s. The intensity is then linear in (mu, a), so the log-likelihood is concave and the maximum is unique. It is found with L-BFGS-B under non-negativity bounds, using an analytic gradient.
- **One exponential.** For each beta the same concave problem gives (mu, a); beta is then profiled with a grid search plus a bounded golden-section search on log beta.
- **Bivariate.** The same fixed grid, with weights a_{m,k,j} for type k exciting type m. The likelihood separates by the type of the triggered event, so each half is again concave.

**Ogata residuals:** tau_i = mu Δt_i + sum over j of a_j S_j (1 − exp(−beta_j Δt_i)), where S_j is the excitation state just after the previous event.

**Omori fit:** a least-squares fit of log phi(t) against log(K / (c + t)^(1 + theta)) on 80 log-spaced lags from 0.1 ms to 300 s.

**Simulation (tests and dashboard):** Ogata's thinning algorithm, driven by a small seeded generator (mulberry32) implemented identically in Python and JavaScript.

## The dashboard (`dashboard.html`)

1. **Explore the fits.** Pick any symbol, day and hour to see:
   - the branching ratio through the day;
   - the fitted kernel against the one-exponential kernel;
   - the Ogata QQ plot;
   - the parameter table and the buy/sell branching matrix.
2. **Two minutes of real order flow.** The busiest two minutes of the median-activity BTCUSDT hour: 3,811 orders with the fitted intensity recomputed in the browser.
3. **Simulate it yourself.** Set the baseline rate, branching ratio and memory, and compare the Hawkes path with a Poisson path at the same rate: event times, counts per second and Fano factors.

## Files

| Path | What it is |
|---|---|
| `data/config.json` | Symbols, days and the source URL |
| `data/raw/` | Downloaded trades (not committed; run `src/download.py`) |
| `src/download.py` | Downloads and checksums the Binance daily files and keeps time, side, size and price |
| `src/data.py` | aggTrades to market-order events, tie handling, one-hour windows |
| `src/hawkes.py` | Likelihood, fits, branching ratio, residuals, Ogata test, simulation, Omori fit |
| `src/report.py` | Fits all 336 windows in parallel and writes `outputs/metrics.json` |
| `src/charts.py` | Charts and `dashboard.html` |
| `src/dashboard_template.html` | The dashboard |
| `tests/` | Python tests and the dashboard parity test |

## Reproduce

```
pip install -r requirements.txt
python src/download.py           # about 470 MB of zips, no API key
python src/report.py             # about 3 minutes on 2 cores
python src/charts.py
pytest -q tests/test_hawkes.py
node tests/dashboard_test.js     # Playwright
```

## Verification

**11 tests pass.** They cover:
- the recursive likelihood against a brute-force double sum;
- the concave fit against the closed-form exponential likelihood;
- recovery of simulated parameters: a one-exponential process (mu 1.0, n 0.6, beta 5), a three-scale process with weights 0.3 / 0.2 / 0.2, and a bivariate process with only self-excitation;
- no significant self-excitation found in Poisson data;
- the Ogata test accepting the true model and rejecting Poisson;
- the compensator adding up;
- the seeded generator against the JavaScript mulberry32 reference values;
- order merging and tie-breaking on a hand-made example;
- the Omori fit recovering the exponent of a power-law kernel.

**Dashboard parity:** the JavaScript reproduces Python on 40,292 values, worst relative gap 1.9e-12. It checks:
- the intensity on a 2,401-point grid and the residuals of the real two-minute slice;
- every hourly kernel at 80 lags;
- four seeded simulated paths, event by event.

## Limitations

- **Spot only, two symbols, one week.** Perpetual futures, which trade more, and other weeks may differ. The first week of December 2026 had both quiet days (1, 2, 6 and 7 December) and very active ones (3 to 5 December).
- **A linear Hawkes model.** It has no inhibition and no marks (size), and it holds the baseline constant within each hour. The Ogata rejections say these matter at this sample size.
- **What a market order is.** It is the taker side of aggTrades; several orders from one participant cannot be told apart from reactions by others.
- **The fixed grid of time scales.** It approximates the kernel rather than fitting a parametric power law. The 16-scale check suggests the branching ratio is insensitive to this choice.

## Sources

- Hawkes, A. (1971). Spectra of some self-exciting and mutually exciting point processes. *Biometrika* 58(1).
- Ogata, Y. (1981). On Lewis' simulation method for point processes. *IEEE Transactions on Information Theory* 27(1).
- Ogata, Y. (1988). Statistical models for earthquake occurrences and residual analysis for point processes. *Journal of the American Statistical Association* 83(401).
- Utsu, T., Ogata, Y. and Matsu'ura, R. (1995). The centenary of the Omori formula for a decay law of aftershock activity. *Journal of Physics of the Earth* 43(1).
- Filimonov, V. and Sornette, D. (2012). Quantifying reflexivity in financial markets: toward a prediction of flash crashes. *Physical Review E* 85.
- Hardiman, S., Bercot, N. and Bouchaud, J.-P. (2013). Critical reflexivity in financial markets: a Hawkes process analysis. *European Physical Journal B* 86.
- Bacry, E., Mastromatteo, I. and Muzy, J.-F. (2015). Hawkes processes in finance. *Market Microstructure and Liquidity* 1(1).
- Binance public market data: `https://data.binance.vision` (spot aggTrades), and the REST API documentation for `/api/v3/aggTrades`.

## Development process and use of AI

I chose the problem from my portfolio list and decided on the scope:
- real exchange data rather than simulations;
- comparing kernels;
- a buy/sell model;
- checks against spurious self-excitation.

I built it with Claude (Anthropic) as a coding assistant. Claude wrote:
- the Hawkes engine and its JavaScript twin;
- the data pipeline;
- the charts;
- the tests.

I ran the data download on my own machine.

**The first kernel grid stopped at 1 ms.** The Ogata test showed a worse fit than expected: many orders on Binance follow each other within 10 to 100 microseconds. Adding a 0.1 ms time scale cut the median KS distance from 0.055 to 0.032 and left the branching ratio almost unchanged.

**A per-hour Omori fit overflowed on hours with a flat tail.** It now runs with bounds, and the headline exponent comes from the median kernel.
