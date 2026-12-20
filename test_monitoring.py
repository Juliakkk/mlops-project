import numpy as np
import pandas as pd

from src.monitoring import (
    compare_stats,
    ks_pvalue,
    mannwhitney_pvalue,
    mean_by_category,
    psi,
    summary_stats,
)


def test_summary_stats():
    stats = summary_stats(pd.DataFrame({"p": [10.0, 20.0, 30.0, 40.0]}), "p")
    assert stats["n_objects"] == 4
    assert stats["mean"] == 25.0
    assert stats["median"] == 25.0
    assert stats["min"] == 10.0 and stats["max"] == 40.0


def test_compare_stats_change_in_percent():
    base = pd.DataFrame({"p": [100.0, 100.0]})
    new = pd.DataFrame({"p": [150.0, 150.0]})
    t = compare_stats(base, new, "p")
    assert np.isclose(t.loc["mean", "change_%"], 50.0)


def test_mean_by_category():
    base = pd.DataFrame({"p": [10.0, 30.0, 100.0], "room": ["a", "a", "b"]})
    new = pd.DataFrame({"p": [20.0, 120.0], "room": ["a", "b"]})
    t = mean_by_category(base, new, "p", "room")
    assert t.loc["a", "baseline"] == 20.0 and t.loc["b", "new"] == 120.0


def test_identical_samples_are_not_different():
    a = np.random.default_rng(0).lognormal(4.5, 0.5, 500)
    assert psi(a, a) < 1e-6
    assert ks_pvalue(a, a) > 0.99
    assert mannwhitney_pvalue(a, a) > 0.99


def test_shifted_samples_are_detected():
    rng = np.random.default_rng(0)
    a, b = rng.lognormal(4.5, 0.5, 1000), rng.lognormal(5.0, 0.5, 1000)
    assert psi(a, b) > 0.25
    assert ks_pvalue(a, b) < 0.01
    assert mannwhitney_pvalue(a, b) < 0.01
