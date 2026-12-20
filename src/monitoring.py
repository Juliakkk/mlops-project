import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, mannwhitneyu


def summary_stats(df: pd.DataFrame, col: str) -> dict:
    s = df[col].dropna()
    return {
        "n_objects": int(len(s)),
        "mean": float(s.mean()),
        "median": float(s.median()),
        "std": float(s.std()),
        "min": float(s.min()),
        "p05": float(s.quantile(0.05)),
        "p95": float(s.quantile(0.95)),
        "max": float(s.max()),
    }


def compare_stats(base: pd.DataFrame, new: pd.DataFrame, col: str) -> pd.DataFrame:
    t = pd.DataFrame({"baseline": summary_stats(base, col), "new": summary_stats(new, col)})
    t = t.drop(index="n_objects")
    t["change_%"] = (t["new"] / t["baseline"] - 1) * 100
    return t


def ks_pvalue(a, b) -> float:
    return float(ks_2samp(a, b).pvalue)


def mannwhitney_pvalue(a, b) -> float:
    return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)


def psi(base, new, bins: int = 10, eps: float = 1e-4) -> float:
    base, new = np.asarray(base, dtype=float), np.asarray(new, dtype=float)
    edges = np.unique(np.quantile(base, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    pa = np.clip(np.histogram(base, edges)[0] / len(base), eps, None)
    pb = np.clip(np.histogram(new, edges)[0] / len(new), eps, None)
    return float(np.sum((pb - pa) * np.log(pb / pa)))


def mean_by_category(base: pd.DataFrame, new: pd.DataFrame, col: str, cat: str) -> pd.DataFrame:
    t = pd.concat(
        [
            base.groupby(cat)[col].mean().rename("baseline"),
            new.groupby(cat)[col].mean().rename("new"),
        ],
        axis=1,
    )
    return t.sort_values("baseline", ascending=False)
