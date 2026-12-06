"""Fit bounded replacement probabilities using only training window labels and owners."""

import numpy as np
import pandas as pd

STRATEGIES = {
    "A": "bearing_balanced", "B": "uniform_windows",
    "C": "rul_balanced", "D": "bearing_rul_hybrid",
}


def capped_probabilities(weights, caps, mass=1.0):
    """Allocate mass with p[i] = min(cap[i], multiplier * weight[i])."""
    weights = np.asarray(weights, dtype=float)
    caps = np.broadcast_to(np.asarray(caps, dtype=float), weights.shape)
    if (not len(weights) or not np.isfinite(weights).all() or (weights <= 0).any()
            or not np.isfinite(caps).all() or (caps <= 0).any() or mass <= 0
            or caps.sum() < mass - 1e-12):
        raise ValueError("Infeasible capped sampling weights")
    if np.isclose(caps.sum(), mass, rtol=0, atol=1e-14):
        return caps.copy()
    low, high = 0.0, float(np.max(caps / weights))
    for _ in range(60):
        mid = (low + high) / 2
        if np.minimum(caps, mid * weights).sum() < mass:
            low = mid
        else:
            high = mid
    result = np.minimum(caps, high * weights)
    np.testing.assert_allclose(result.sum(), mass, rtol=0, atol=1e-12)
    return result


def fit_probabilities(owners, rul, settings):
    rul = np.asarray(rul)
    if len(owners) != len(rul) or not len(rul) or not np.isfinite(rul).all() or (rul < 0).any():
        raise ValueError("Expected finite nonnegative training RUL aligned to bearing owners")
    owner_codes, bearings = pd.factorize(owners, sort=True)
    if (owner_codes < 0).any():
        raise ValueError("Every training sequence needs a bearing")
    count = len(rul)
    per_bearing = np.bincount(owner_codes)
    bearing = 1 / (len(bearings) * per_bearing[owner_codes])
    uniform = np.full(count, 1 / count)

    cuts = np.quantile(rul, settings["rul_quantiles"])
    groups = np.searchsorted(cuts, rul, side="right")
    available = np.bincount(groups, minlength=len(cuts) + 1) / count
    present = available > 0
    group_mass = np.asarray(settings["rul_target_masses"], dtype=float)
    desired = group_mass[present] / group_mass[present].sum()
    ratios = np.ones_like(available)
    ratios[present] = np.clip(desired / available[present], *settings["rul_ratio_bounds"])
    balanced = capped_probabilities(ratios[groups], settings["rul_max_window_ratio"] / count)

    bearing_fraction = settings["hybrid_bearing_fraction"]
    mix = bearing_fraction * bearing + (1 - bearing_fraction) * balanced
    window_cap = settings["hybrid_max_window_ratio"] / count
    bearing_caps = np.minimum(settings["hybrid_max_bearing_mass"], per_bearing * window_cap)
    mass = capped_probabilities(np.bincount(owner_codes, weights=mix), bearing_caps)
    hybrid = np.empty(count)
    for owner, target_mass in enumerate(mass):
        within = owner_codes == owner
        hybrid[within] = capped_probabilities(mix[within], window_cap, target_mass)
    return {"A": bearing, "B": uniform, "C": balanced, "D": hybrid}, cuts, groups
