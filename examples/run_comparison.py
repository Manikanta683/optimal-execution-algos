"""End-to-end demo: same order, same market, five strategies.

Uses synthetic GBM prices and a synthetic U-shaped volume profile
(the demo labels this explicitly). Pass --symbol SYM to try real
Yahoo Finance closes first; if the download fails it falls back to
synthetic data and says so.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from execution import ImpactParams, compare_strategies, frontier_table
from execution.data import load_real_closes
from execution.simulation import gbm_price_path, synthetic_volume_profile

N_STEPS = 39  # 10-minute buckets across a 6.5h session
TOTAL_SHARES = 100_000.0
S0 = 100.0
SIGMA_STEP = 0.003  # ~0.3% per step


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default=None, help="try real closes for SYM first")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    source = "synthetic GBM"
    if args.symbol:
        try:
            closes, source = load_real_closes(args.symbol)
            # Use the last N_STEPS+1 closes as the price path.
            prices = closes[-(N_STEPS + 1):]
            if len(prices) < N_STEPS + 1:
                raise RuntimeError("not enough closes")
            print(f"Real data: {args.symbol} closes from Yahoo Finance")
        except RuntimeError as exc:
            print(f"Real data unavailable ({exc}); falling back to synthetic GBM")
            prices = gbm_price_path(S0, N_STEPS, sigma=SIGMA_STEP, seed=args.seed)
            source = "synthetic GBM (fallback)"
    else:
        prices = gbm_price_path(S0, N_STEPS, sigma=SIGMA_STEP, seed=args.seed)

    volumes = synthetic_volume_profile(N_STEPS, seed=args.seed)
    params = ImpactParams(gamma=1e-7, eta=2e-6, sigma=SIGMA_STEP, adv=float(volumes.sum()))

    results = compare_strategies(TOTAL_SHARES, prices, volumes, params, SIGMA_STEP, params.eta)
    print(f"\nOrder: buy {TOTAL_SHARES:,.0f} shares, arrival ${prices[0]:.2f}, "
          f"{N_STEPS} steps, data: {source}")
    print(f"{'Strategy':<12} {'Avg price':>10} {'Shortfall $':>12} {'Shortfall bp':>12} {'VWAP slip':>10}")
    for r in results:
        print(f"{r.strategy:<12} ${r.avg_price:>9.4f} ${r.shortfall:>11,.2f} {r.shortfall_bps:>11.2f} "
              f"${r.vwap_slippage:>9.4f}")
    best, worst = results[0], results[-1]
    print(f"\nCheapest on this single path: {best.strategy} — shortfall "
          f"${best.shortfall:,.2f} ({best.shortfall_bps:.2f} bp), "
          f"${worst.shortfall - best.shortfall:,.2f} less than the most "
          f"expensive ({worst.strategy}). Single-path shortfall is "
          f"dominated by price drift, not execution skill — see the "
          f"multi-seed comparison in the README before ranking strategies.")

    print("\nAlmgren-Chriss efficient frontier (expected cost vs std dev):")
    for row in frontier_table(TOTAL_SHARES, N_STEPS, SIGMA_STEP, params.eta, params.gamma,
                              [0.0, 1e-7, 1e-6, 1e-5, 1e-4]):
        print(f"  lam={row['lam']:<8g} E[cost]=${row['expected_cost']:>10,.2f}  "
              f"std=${row['std']:>10,.2f}")


if __name__ == "__main__":
    main()
