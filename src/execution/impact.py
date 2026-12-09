"""Market impact models.

Two standard components (Almgren & Chriss 2001; Almgren et al. 2005):

* Permanent impact — trading moves the mid-price permanently, in
  proportion to the shares traded so far: ``gamma * cumulative_shares``.
* Temporary impact — each child order pays a transient premium that
  depends only on its own trading rate: ``eta * rate``.

The square-root law (Bouchaud et al.) is the empirical alternative:
impact grows with the square root of the participation rate, not
linearly. All impacts are quoted in dollars per share for a BUY;
flip the sign for a sell.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ImpactParams:
    """Impact coefficients for one stock.

    gamma: permanent impact, $ per share traded (per share of cumulative
        volume). eta: temporary impact, $ per share per (shares/step)
        trading rate. sigma: per-step price volatility in $. adv: average
        daily volume in shares (used by the square-root law).
    """

    gamma: float = 1e-7
    eta: float = 1e-6
    sigma: float = 0.30
    adv: float = 1_000_000.0

    def __post_init__(self) -> None:
        if self.gamma < 0 or self.eta < 0 or self.sigma < 0 or self.adv <= 0:
            raise ValueError("impact coefficients must be non-negative and adv > 0")


def permanent_impact(cumulative_shares: float, gamma: float) -> float:
    """Permanent price shift ($) after trading ``cumulative_shares``."""
    if cumulative_shares < 0:
        raise ValueError("cumulative_shares must be non-negative")
    if gamma < 0:
        raise ValueError("gamma must be non-negative")
    return gamma * cumulative_shares


def temporary_impact(rate: float, eta: float) -> float:
    """Temporary price concession ($) for trading at ``rate`` shares/step."""
    if rate < 0:
        raise ValueError("rate must be non-negative")
    if eta < 0:
        raise ValueError("eta must be non-negative")
    return eta * rate


def sqrt_impact(rate: float, sigma: float, adv: float, coeff: float = 0.10) -> float:
    """Square-root law impact ($): ``coeff * sigma * sqrt(rate / adv)``.

    ``rate`` and ``adv`` must be in the same per-step units. The law
    says impact is concave in size — doubling the rate raises impact
    by ~41%, not 100% as the linear model implies.
    """
    if rate < 0:
        raise ValueError("rate must be non-negative")
    if sigma < 0 or adv <= 0 or coeff < 0:
        raise ValueError("sigma/coeff must be non-negative and adv > 0")
    return coeff * sigma * float(np.sqrt(rate / adv))


def execution_price(
    mid: float,
    cumulative_before: float,
    rate: float,
    params: ImpactParams,
    use_sqrt: bool = False,
) -> float:
    """Price paid for a buy child order at this step.

    mid + permanent impact from everything traded before + temporary
    impact of this child order (linear, or square-root if requested).
    """
    temp = sqrt_impact(rate, params.sigma, params.adv) if use_sqrt else temporary_impact(rate, params.eta)
    return mid + permanent_impact(cumulative_before, params.gamma) + temp
