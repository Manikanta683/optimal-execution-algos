# optimal-execution-algos

A Python library for optimal trade execution: Almgren–Chriss optimal
trajectories, TWAP / VWAP / POV schedules, permanent + temporary market
impact, the square-root impact law, and implementation-shortfall
measurement — with a simulation harness that prices every strategy on
the same order, over the same market path, so cost differences come
only from the schedule.

## What is implemented

- **Almgren–Chriss (2001)** — closed-form optimal trajectory
  `x(t) = X · sinh(κ(T−t)) / sinh(κT)`, `κ = √(λσ²/η)`, plus the
  efficient frontier (expected cost vs. standard deviation) computed
  by walking the trajectory through the impact model. `λ = 0` reduces
  exactly to TWAP.
- **TWAP, VWAP, POV** — equal slices; slices proportional to a
  (U-shaped) volume profile; a fixed participation rate of market
  volume per step, remainder in the final step.
- **Market impact** — linear permanent impact (`γ · cumulative
  shares`) and linear temporary impact (`η · trading rate`), plus the
  square-root law (`c · σ · √(rate / ADV)`), which is concave in size
  where the linear model is not.
- **Implementation shortfall (Perold 1988)** — execution cost vs.
  arrival price, in dollars and basis points, plus VWAP slippage.
- **Simulation harness** — synthetic GBM price paths and U-shaped
  volume profiles; an optional Yahoo Finance loader (`data.py`) for
  real closes, used only when reachable. Every demo labels its data
  source.

## Structure

```
src/execution/
  impact.py         permanent / temporary / square-root impact
  almgren_chriss.py closed-form trajectory, expected cost, variance, frontier
  strategies.py     TWAP, VWAP, POV, Almgren-Chriss schedules
  shortfall.py      implementation shortfall, VWAP slippage
  simulation.py     GBM paths, volume profiles, execution simulator
  comparison.py     head-to-head comparison on identical orders
  data.py           optional yfinance loader (real closes, if reachable)
tests/              pytest suite (62 tests)
examples/           run_comparison.py — runnable end-to-end demo
```

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python examples/run_comparison.py                 # synthetic GBM, seed 42
python examples/run_comparison.py --seed 7
python examples/run_comparison.py --symbol AAPL   # real closes, if reachable
python -m pytest -q
```

## The model

Execution price of a buy child order at step `t`:

```
p(t) = mid(t) + γ · (shares traded before t) + η · (shares traded at t)
```

or, with the square-root law, the last term becomes
`c · σ · √(rate / ADV)`. The Almgren–Chriss trajectory balances the
two costs of trading: trade fast and you pay more temporary impact;
trade slow and the remaining position is exposed to price variance.
Default demo parameters: buy 100,000 shares over 39 ten-minute steps,
arrival $100, γ = 1e-7, η = 2e-6, σ = 0.3% per step.

## Results — measured, not promised

Demo run, single synthetic GBM path (seed 42), buy 100,000 shares:

| Strategy | Avg price | Shortfall | Shortfall (bp) |
|----------|-----------|-----------|----------------|
| POV-10%  | $99.6598  | −$34,021  | −34.02 |
| AC λ=1e-4 | $99.8788 | −$12,122  | −12.12 |
| AC λ=1e-6 | $99.8981 | −$10,189  | −10.19 |
| TWAP     | $99.8983  | −$10,168  | −10.17 |
| VWAP     | $99.9244  | −$7,562   | −7.56 |

**Read this table honestly: it does not rank the strategies.** Every
shortfall here is negative because of how each schedule's timing
interacted with this one path's shape: the price dipped to ~$98.99
by step 10 and recovered to ~$100.25, and POV — which follows the
U-shaped volume profile — put ~45% of the order in the first 5 steps,
near the dip. That is timing luck, not execution quality. The same
run on real AAPL closes (9 Dec 2026, arrival $342.70, price rallying
through the window) flips the table the other way: POV-10% is again
"cheapest" at +44.52 bp vs TWAP at +149.33 bp — because it
front-loaded before the rally, not because it executes better.

The comparison that isolates execution: the same order over **20
synthetic paths** (seeds 0–19), mean implementation shortfall:

| Strategy | Mean shortfall (bp) | Median (bp) | Std dev (bp) |
|----------|--------------------|-------------|--------------|
| TWAP     | −9.79  | −6.74  | 101.37 |
| VWAP     | −11.73 | −7.92  | 99.83 |
| POV-10%  | −4.71  | −11.31 | 51.35 |
| AC λ=1e-6 | −9.78 | −6.76  | 101.32 |
| AC λ=1e-4 | −8.94 | −8.54  | 96.17 |

The mean differences (a few bp) are far smaller than the run-to-run
noise (standard error ≈ 22 bp): **no strategy demonstrates a cost
edge in this demo**. The impact-only expected cost tells the same
story — TWAP's expected impact cost on the demo order is $1,000 on
$10M notional (1.0 bp), and the Almgren–Chriss frontier barely moves
it:

| λ | Expected impact cost | Std dev of cost |
|---|---------------------|-----------------|
| 0 | $1,000.00 | $1,102.44 |
| 1e-6 | $1,000.00 | $1,101.96 |
| 1e-5 | $1,000.05 | $1,097.64 |
| 1e-4 | $1,004.59 | $1,057.48 |

Raising risk aversion from 0 to 1e-4 buys a ~4% cut in cost
volatility for ~$5 of extra expected cost. At these impact and
volatility levels the frontier is nearly flat — the model is working
as theory says, but the economic magnitude is small. No trading
signal or live edge is claimed; this is an execution-cost library,
not a strategy that makes money.

## Limitations

- Impact coefficients are illustrative (γ = 1e-7, η = 2e-6), not
  calibrated to any real stock's order book.
- The simulator assumes impact is additive and the mid-price path is
  exogenous (GBM) — it does not model other traders reacting to the
  order, queue position, or hidden liquidity.
- Real-data mode needs network access to Yahoo Finance; when it is
  unreachable the demo falls back to synthetic GBM and says so.
