"""Targets and the method-selection rules.

FIRST RULE (fixed before any Module 3 results were seen; selected method 4 at 2b18e05 and was
overridden on Tune results, ADR 0003). Kept unchanged as the record; `select_v2` below replaced it.

Targets (unchanged), each in BOTH Test A and Test B:
  - beats method 2 on WAPE, the 95% CI of the paired difference excluding zero (upper < 0);
  - bias within +/-5%;
  - 80% interval coverage between 75% and 85%.
Selection:
  1. If some methods meet every target: start from the simplest of them; a more complex one
     replaces it only if it is CLEARLY better on Test A.
  2. Otherwise (fallback): among methods with Test A bias within +/-5%, the lowest Test A WAPE;
     if none qualifies, the lowest Test A WAPE overall. Then the 5% rule on Test A: a more
     complex method is kept only if it is clearly better than every simpler eligible method;
     otherwise the best simpler one is taken.
  CLEARLY better on Test A = paired WAPE difference CI upper bound < 0 AND a relative WAPE
  reduction of at least 5%.
Complexity order: 1 < 2 < 3 < 4. Every missed target is recorded.
"""

from __future__ import annotations

from typing import Any

ORDER = ("1", "2", "3", "4")
BIAS_MAX = 0.05
COVERAGE = (0.75, 0.85)
MIN_RELATIVE_GAIN = 0.05


def targets(summary: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for m, s in summary.items():
        checks: dict[str, bool] = {}
        for test in ("A", "B"):
            diff = s.get("diff_vs_2", {}).get(test)
            checks[f"beats_method2_{test}"] = bool(diff and m != "2" and diff["ci95_hi"] < 0)
            checks[f"bias_ok_{test}"] = abs(s[test]["bias"]["value"]) <= BIAS_MAX
            cov = s[test]["coverage80"]["value"]
            checks[f"coverage_ok_{test}"] = COVERAGE[0] <= cov <= COVERAGE[1]
        out[m] = {
            "checks": checks,
            "all_met": all(checks.values()),
            "missed": [k for k, v in checks.items() if not v],
        }
    return out


def clearly_better(m: str, s: str, wape_a: dict[str, float], pairs_a: dict[str, Any]) -> bool:
    diff = pairs_a.get(f"{m}-{s}")
    if diff is None:
        return False
    gain = (wape_a[s] - wape_a[m]) / wape_a[s] if wape_a[s] else 0.0
    return bool(diff["ci95_hi"] < 0 and gain >= MIN_RELATIVE_GAIN)


def _apply_simpler_rule(
    chosen: str,
    eligible: list[str],
    wape_a: dict[str, float],
    pairs_a: dict[str, Any],
    log: list[str],
) -> str:
    while True:
        simpler = [s for s in eligible if ORDER.index(s) < ORDER.index(chosen)]
        not_beaten = [s for s in simpler if not clearly_better(chosen, s, wape_a, pairs_a)]
        if not not_beaten:
            return chosen
        best = min(not_beaten, key=lambda s: wape_a[s])
        log.append(
            f"method {chosen} is not clearly better than simpler method {best} on Test A "
            f"(needs CI < 0 and >= 5% relative gain): keep {best}"
        )
        chosen = best


def select(summary: dict[str, dict[str, Any]], pairs_a: dict[str, Any]) -> dict[str, Any]:
    t = targets(summary)
    methods = [m for m in ORDER if m in summary]
    wape_a = {m: summary[m]["A"]["wape"]["value"] for m in methods}
    log: list[str] = []
    met = [m for m in methods if t[m]["all_met"]]
    if met:
        path = "all_targets_met"
        chosen = met[0]
        for m in met[1:]:
            if clearly_better(m, chosen, wape_a, pairs_a):
                log.append(f"method {m} is clearly better than {chosen} on Test A: take {m}")
                chosen = m
    else:
        bias_ok = [m for m in methods if abs(summary[m]["A"]["bias"]["value"]) <= BIAS_MAX]
        if bias_ok:
            path, eligible = "fallback_bias_within_5pct", bias_ok
        else:
            path, eligible = "fallback_lowest_wape", methods
        chosen = min(eligible, key=lambda m: wape_a[m])
        log.append(f"no method meets every target; {path}: lowest Test A WAPE is method {chosen}")
        chosen = _apply_simpler_rule(chosen, eligible, wape_a, pairs_a, log)
    return {"selected": chosen, "path": path, "log": log, "targets": t}


# ---------- the rule that replaced it (ADR 0003, fixed before method 4b was run) ----------

CANDIDATES = ("3", "4b")
C_GAP_MAX = 0.05


def candidate_checks(s: dict[str, Any], gap: float | None) -> dict[str, bool]:
    beats = all(
        bool(s["diff_vs_2"].get(t) and s["diff_vs_2"][t]["ci95_hi"] < 0) for t in ("A", "B")
    )
    return {
        "a_beats_method2_A_and_B": beats,
        "b_bias_A_within_5pct": abs(s["A"]["bias"]["value"]) <= BIAS_MAX,
        "c_gap_within_5_points": gap is not None and abs(gap) <= C_GAP_MAX,
    }


def select_v2(
    summary: dict[str, dict[str, Any]], pairs_a: dict[str, Any], c_gap: dict[str, float]
) -> dict[str, Any]:
    """Candidates 3 and 4b. a) beat method 2 on WAPE in A and B (CI excludes 0); b) Test A bias
    within +/-5%; c) C gap within +/-5 points. Both pass: keep 3 unless 4b is clearly better on
    Test A. One passes: take it. Neither: smaller |C gap| among those passing a) and b).
    None passes a) and b): STOP (selected = None)."""
    cands = [m for m in CANDIDATES if m in summary]
    checks = {m: candidate_checks(summary[m], c_gap.get(m)) for m in cands}
    wape_a = {m: summary[m]["A"]["wape"]["value"] for m in summary}
    passing = [m for m in cands if all(checks[m].values())]
    log: list[str] = []
    chosen: str | None
    if len(passing) == 2:
        path = "both_pass"
        if clearly_better("4b", "3", wape_a, pairs_a):
            chosen = "4b"
            log.append("both pass; 4b cuts Test A WAPE by >= 5% with CI < 0: take 4b")
        else:
            chosen = "3"
            log.append("both pass; 4b is not clearly better than 3 on Test A: keep 3")
    elif len(passing) == 1:
        path, chosen = "one_passes", passing[0]
        log.append(f"only method {chosen} passes a), b) and c)")
    else:
        ab = [
            m
            for m in cands
            if checks[m]["a_beats_method2_A_and_B"] and checks[m]["b_bias_A_within_5pct"]
        ]
        if ab:
            path = "smaller_c_gap"
            chosen = min(ab, key=lambda m: abs(c_gap.get(m, float("inf"))))
            log.append(f"no candidate passes all three; smallest |C gap| among a)+b): {chosen}")
        else:
            path, chosen = "stop_none_pass_a_and_b", None
            log.append("no candidate passes a) and b): STOP, nothing selected")
    return {
        "selected": chosen,
        "path": path,
        "log": log,
        "checks": checks,
        "c_gap": {m: c_gap.get(m) for m in cands},
    }
