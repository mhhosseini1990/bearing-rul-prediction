import numpy as np
import pytest

from bearing_rul.training.sampling_strategies import capped_probabilities, fit_probabilities


SETTINGS = {
    "rul_quantiles": [0.50, 0.75, 0.90, 0.95],
    "rul_target_masses": [0.25, 0.25, 0.20, 0.15, 0.15],
    "rul_ratio_bounds": [0.5, 3.0],
    "rul_max_window_ratio": 3.0,
    "hybrid_bearing_fraction": 0.65,
    "hybrid_max_window_ratio": 4.0,
    "hybrid_max_bearing_mass": 0.16,
}


def test_capped_allocation_redistributes_excess_probability():
    actual = capped_probabilities([100, 2, 1], [0.2, 0.8, 0.8])
    np.testing.assert_allclose(actual, [0.2, 0.8 * 2 / 3, 0.8 / 3])


def test_capped_allocation_rejects_an_infeasible_total():
    with pytest.raises(ValueError, match="Infeasible"):
        capped_probabilities([1, 1], [0.2, 0.2])


def test_sampling_bounds_cover_rare_windows_and_concentrated_bearings():
    counts = [2, 3, 6, 9, 13, 20, 40, 100, 150, 180, 210, 270, 350, 400, 900, 2_500]
    owners = np.repeat(np.arange(len(counts)), counts)
    rul = np.concatenate([np.arange(count) for count in counts])
    weights, _, _ = fit_probabilities(owners, rul, SETTINGS)
    for probabilities in weights.values():
        np.testing.assert_allclose(probabilities.sum(), 1)
        assert (probabilities > 0).all()
    np.testing.assert_allclose(np.bincount(owners, weights=weights["A"]), 1 / len(counts))
    np.testing.assert_allclose(weights["B"], 1 / len(owners))
    assert weights["C"].max() <= 3 / len(owners)
    assert weights["D"].max() <= 4 / len(owners)
    assert np.bincount(owners, weights=weights["D"]).max() <= 0.16 + 1e-12


def test_repeated_rul_cut_points_yield_finite_probabilities():
    owners = np.repeat(np.arange(18), 30)
    weights, cuts, groups = fit_probabilities(owners, np.zeros(len(owners)), SETTINGS)
    np.testing.assert_array_equal(cuts, 0)
    np.testing.assert_array_equal(groups, len(cuts))
    for probabilities in weights.values():
        np.testing.assert_allclose(probabilities, 1 / len(owners))
