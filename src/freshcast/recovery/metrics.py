"""Scoring of recovery estimates against fake-stockout truth, with store-bootstrap CIs.

Per case (series-day), over the SCORED hours only:
  true hidden demand T = sum(true), estimate E = sum(recovered).
  WAPE = sum|E - T| / sum T;  bias = sum(E - T) / sum T (over all cases).
  hourly WAPE = sum over scored hours |e_h - t_h| / sum T.
Coverage: the 80% interval for total day demand contains
  (observed sales in available hours) + (true demand in unavailable hours).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from freshcast.analysis.bootstrap import cluster_bootstrap, cluster_ratio, difference_of_ratios
from freshcast.recovery.cube import Cube
from freshcast.recovery.fake import Cases
from freshcast.recovery.methods import Estimates

F64 = npt.NDArray[np.float64]


def case_scores(cases: Cases, est: Estimates) -> dict[str, F64]:
    t = (cases.true * cases.scored).sum(axis=1)
    e = (est.hourly * cases.scored).sum(axis=1)
    hourly_abs = (np.abs(est.hourly - cases.true) * cases.scored).sum(axis=1)
    truth_total = (cases.observed * ~cases.unavailable).sum(axis=1) + (
        cases.true * cases.unavailable
    ).sum(axis=1)
    covered = ((est.lo <= truth_total + 1e-12) & (truth_total <= est.hi + 1e-12)).astype(float)
    return {
        "t": t,
        "e": e,
        "abs": np.abs(e - t),
        "err": e - t,
        "hourly_abs": hourly_abs,
        "covered": covered,
        "one": np.ones(len(t)),
    }


def _by_store(values: dict[str, F64], store: npt.NDArray[np.int64]) -> dict[str, F64]:
    uniq, inv = np.unique(store, return_inverse=True)
    return {
        k: np.bincount(inv, weights=v, minlength=len(uniq)).astype(np.float64)
        for k, v in values.items()
    }


def summarise(cube: Cube, cases: Cases, scores: dict[str, F64], mask: Any = None) -> dict[str, Any]:
    sel = np.ones(len(cases.series), dtype=bool) if mask is None else np.asarray(mask)
    if sel.sum() == 0:
        return {"n_cases": 0}
    store = cube.store[cases.series[sel]]
    s = _by_store({k: v[sel] for k, v in scores.items()}, store)
    n_stores = len(s["t"])
    out: dict[str, Any] = {
        "n_cases": int(sel.sum()),
        "n_stores": n_stores,
        "true_hidden_total": float(s["t"].sum()),
    }
    if n_stores >= 2 and s["t"].sum() > 0:
        out["wape"] = cluster_ratio(s["abs"], s["t"], "store").as_dict()
        out["bias"] = cluster_ratio(s["err"], s["t"], "store").as_dict()
        out["hourly_wape"] = cluster_ratio(s["hourly_abs"], s["t"], "store").as_dict()
        out["coverage80"] = cluster_ratio(s["covered"], s["one"], "store").as_dict()
    else:
        t = s["t"].sum()
        out["wape"] = {"value": float(s["abs"].sum() / t) if t else float("nan")}
        out["bias"] = {"value": float(s["err"].sum() / t) if t else float("nan")}
        out["coverage80"] = {"value": float(s["covered"].sum() / s["one"].sum())}
    return out


def paired_wape_difference(
    cube: Cube, cases: Cases, a: dict[str, F64], b: dict[str, F64]
) -> dict[str, Any]:
    """WAPE(a) - WAPE(b), resampling the same stores for both (paired)."""
    store = cube.store[cases.series]
    sa, sb = _by_store({"abs": a["abs"], "t": a["t"]}, store), _by_store({"abs": b["abs"]}, store)
    arrays = {"abs_a": sa["abs"], "abs_b": sb["abs"], "t": sa["t"]}
    return cluster_bootstrap(
        arrays, difference_of_ratios("abs_a", "t", "abs_b", "t"), "store"
    ).as_dict()


def breakdown(
    cube: Cube, cases: Cases, scores: dict[str, F64], labels: list[Any] | npt.NDArray[Any]
) -> dict[str, Any]:
    labels = np.asarray(labels)
    return {
        str(g): summarise(cube, cases, scores, labels == g) for g in sorted(set(labels.tolist()))
    }


def bias_gap(
    cube: Cube,
    real: Cases,
    real_scores: dict[str, F64],
    sim: Cases,
    sim_scores: dict[str, F64],
) -> dict[str, Any]:
    """C gap = bias on real Check C - bias on simulated C, with a store bootstrap that resamples
    the same stores for both (stores missing from one set contribute zeros there)."""
    s_real, s_sim = cube.store[real.series], cube.store[sim.series]
    uniq = np.unique(np.concatenate([s_real, s_sim]))
    ir, is_ = np.searchsorted(uniq, s_real), np.searchsorted(uniq, s_sim)
    n = len(uniq)

    def sums(idx: npt.NDArray[np.int64], v: F64) -> F64:
        return np.bincount(idx, weights=v, minlength=n).astype(np.float64)

    arrays = {
        "e1": sums(ir, real_scores["err"]),
        "t1": sums(ir, real_scores["t"]),
        "e2": sums(is_, sim_scores["err"]),
        "t2": sums(is_, sim_scores["t"]),
    }
    return cluster_bootstrap(
        arrays, difference_of_ratios("e1", "t1", "e2", "t2"), "store"
    ).as_dict()
