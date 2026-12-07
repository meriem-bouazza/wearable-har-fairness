"""Equivalence test (TOST logic with bootstrap CIs) and power simulations for two groups.

Data model for all simulations: residuals of the observed per-person scores, centred on
their own group median (so the observed gap is not built in), pooled over both groups and
resampled with replacement. Group a gets +delta/2 and group b -delta/2. This keeps the
observed spread and skew. Limitation: F1 is capped at 1, but shifted values are not
clipped, so for large delta some simulated scores can exceed 1.
"""

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from har_fairness.fairness import bootstrap_group_differences


def equivalence_check(
    a: np.ndarray, b: np.ndarray, margin: float, n_boot: int = 10_000, seed: int = 42, ci: float = 0.90
) -> pd.DataFrame:
    """TOST-style equivalence check of a - b with percentile bootstrap CIs.

    For the median and the mean difference: "equivalent" if the whole ``ci`` interval
    lies strictly inside (-margin, +margin), otherwise "not shown". A 90 % CI corresponds
    to two one-sided tests at alpha = 0.05. The row "both" is "equivalent" only if the
    median and the mean are equivalent.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    boot = bootstrap_group_differences(a, b, n_boot=n_boot, seed=seed, ci=ci)
    rows = []
    for stat, estimate in (("median", np.median(a) - np.median(b)), ("mean", a.mean() - b.mean())):
        low, high = boot[f"{stat}_diff_ci_low"], boot[f"{stat}_diff_ci_high"]
        inside = bool(-margin < low and high < margin)
        rows.append({"statistic": f"{stat}_diff", "estimate": float(estimate), "ci_level": ci,
                     "ci_low": low, "ci_high": high, "margin": margin,
                     "result": "equivalent" if inside else "not shown"})
    both = all(r["result"] == "equivalent" for r in rows)
    rows.append({"statistic": "both", "ci_level": ci, "margin": margin,
                 "result": "equivalent" if both else "not shown"})
    return pd.DataFrame(rows).assign(n_boot=n_boot, boot_seed=seed)


def centered_residuals(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pool both groups after subtracting each group's own median."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return np.concatenate([a - np.median(a), b - np.median(b)])


def expected_rank_biserial(residuals: np.ndarray, delta: float) -> float:
    """r of a vs. b when a = residual + delta and b = residual (all residual pairs, ties count half)."""
    r = np.asarray(residuals, dtype=float)
    diff = (r[:, None] + delta) - r[None, :]
    return float(2 * ((diff > 0).mean() + 0.5 * (diff == 0).mean()) - 1)


def simulate_mw_power(
    residuals: np.ndarray, n_a: int, n_b: int, deltas: np.ndarray, n_sim: int = 4000,
    seed: int = 42, alpha: float = 0.05,
) -> pd.DataFrame:
    """Power of the two-sided Mann-Whitney U test for each true shift delta (a - b).

    The same resampling indices are used for every delta (common random numbers),
    so the power curve is smooth. Returns delta, power, Monte Carlo SE and the
    expected rank-biserial r for that shift.
    """
    residuals = np.asarray(residuals, dtype=float)
    rng = np.random.default_rng(seed)
    idx_a = rng.integers(0, len(residuals), size=(n_sim, n_a))
    idx_b = rng.integers(0, len(residuals), size=(n_sim, n_b))
    rows = []
    for delta in deltas:
        a = residuals[idx_a] + delta / 2
        b = residuals[idx_b] - delta / 2
        _, p = mannwhitneyu(a, b, alternative="two-sided", axis=1)
        power = float(np.mean(p < alpha))
        rows.append({"delta": float(delta), "power": power, "mc_se": float(np.sqrt(power * (1 - power) / n_sim)),
                     "expected_rank_biserial": expected_rank_biserial(residuals, float(delta))})
    return pd.DataFrame(rows)


def minimal_detectable_effect(power_curve: pd.DataFrame, target: float = 0.8) -> pd.Series | None:
    """First row of a power curve (sorted by delta) with power >= target, or None."""
    hit = power_curve[power_curve["power"] >= target].sort_values("delta")
    return None if hit.empty else hit.iloc[0]


def simulate_equivalence_power(
    residuals: np.ndarray, n_per_group: int, margin: float, n_sim: int = 500, n_boot: int = 1000,
    seed: int = 42, ci: float = 0.90, true_diff: float = 0.0,
) -> dict[str, float]:
    """Share of simulated studies (n per group, true difference ``true_diff``) in which the
    bootstrap ``ci`` interval lies strictly inside +-margin, for the median, the mean and both.
    """
    residuals = np.asarray(residuals, dtype=float)
    rng = np.random.default_rng([seed, n_per_group])
    lo, hi = 100 * (1 - ci) / 2, 100 * (1 + ci) / 2
    hits = {"median": 0, "mean": 0, "both": 0}
    for _ in range(n_sim):
        a = residuals[rng.integers(0, len(residuals), n_per_group)] + true_diff / 2
        b = residuals[rng.integers(0, len(residuals), n_per_group)] - true_diff / 2
        boot_a = a[rng.integers(0, n_per_group, size=(n_boot, n_per_group))]
        boot_b = b[rng.integers(0, n_per_group, size=(n_boot, n_per_group))]
        ok = {}
        for stat, fn in (("median", np.median), ("mean", np.mean)):
            d = fn(boot_a, axis=1) - fn(boot_b, axis=1)
            low, high = np.percentile(d, [lo, hi])
            ok[stat] = -margin < low and high < margin
        hits["median"] += ok["median"]
        hits["mean"] += ok["mean"]
        hits["both"] += ok["median"] and ok["mean"]
    out = {"n_per_group": n_per_group, "n_sim": n_sim, "n_boot": n_boot}
    for k, v in hits.items():
        p = v / n_sim
        out[f"power_{k}"] = p
        out[f"mc_se_{k}"] = float(np.sqrt(p * (1 - p) / n_sim))
    return out


def required_n_for_equivalence(
    residuals: np.ndarray, margin: float, target: float = 0.8, coarse: tuple[int, ...] = tuple(range(20, 401, 20)),
    fine_step: int = 5, n_sim: int = 500, n_boot: int = 1000, seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, int | None]]:
    """Persons per group needed to show equivalence with power >= target.

    Coarse grid first, then a finer grid below the first coarse n that reaches the
    target. Returns all grid results and the smallest n per statistic (None if the
    target is not reached within the grid).
    """
    def run(ns):
        return [simulate_equivalence_power(residuals, n, margin, n_sim, n_boot, seed) for n in ns]

    rows = run(coarse)
    for stat in ("median", "mean", "both"):
        first = next((r["n_per_group"] for r in rows if r[f"power_{stat}"] >= target), None)
        if first is not None:
            done = {r["n_per_group"] for r in rows}
            fine = [n for n in range(max(fine_step, first - (coarse[1] - coarse[0]) + fine_step), first, fine_step)
                    if n not in done]
            rows += run(fine)
    grid = pd.DataFrame(rows).sort_values("n_per_group", ignore_index=True)
    needed = {}
    for stat in ("median", "mean", "both"):
        hit = grid[grid[f"power_{stat}"] >= target]
        needed[stat] = None if hit.empty else int(hit["n_per_group"].iloc[0])
    return grid, needed
