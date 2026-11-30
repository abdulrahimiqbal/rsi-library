"""Paired statistical evidence for comparing an original and a candidate on holdout cases.

Binary 0/1 scores use the exact one-sided sign test (McNemar's test). Graded or
repeated scores (rubric checklists, JSON partial credit, model judge, repeated
holdout tries) use a one-sided paired sign-flip permutation test so improvement
magnitude is preserved.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import ceil, comb
import random
from statistics import fmean

ALPHA = 0.05
SIGN_TEST_NAME = "one-sided exact sign test on paired holdout cases"
PERMUTATION_TEST_NAME = "one-sided paired permutation test on holdout scores"
TEST_NAME = SIGN_TEST_NAME
_EXACT_LIMIT = 16


def sign_test(improved: int, regressed: int) -> float:
    """Probability of at least ``improved`` wins among the changed cases if neither version is better."""
    if type(improved) is not int or type(regressed) is not int or improved < 0 or regressed < 0:
        raise ValueError("Changed-case counts must be nonnegative integers.")
    changed = improved + regressed
    if changed == 0:
        return 1.0
    return sum(comb(changed, wins) for wins in range(improved, changed + 1)) / 2**changed


def permutation_test(diffs: Sequence[float], *, samples: int = 10_000, seed: int = 0) -> float:
    """One-sided paired sign-flip permutation p-value for positive mean improvement."""
    nonzero = [float(delta) for delta in diffs if abs(float(delta)) > 1e-12]
    count = len(nonzero)
    if count == 0:
        return 1.0
    observed = sum(nonzero)
    if observed <= 0:
        return 1.0
    threshold = observed - 1e-12
    if count <= _EXACT_LIMIT:
        total = 1 << count
        ge = 0
        for mask in range(total):
            signed = 0.0
            for index, value in enumerate(nonzero):
                signed += value if (mask & (1 << index)) else -value
            if signed >= threshold:
                ge += 1
        return ge / total
    rng = random.Random(seed)
    ge = 0
    for _ in range(samples):
        signed = sum(value if rng.getrandbits(1) else -value for value in nonzero)
        if signed >= threshold:
            ge += 1
    return (ge + 1) / (samples + 1)


def minimum_wins(cases: int, alpha: float = ALPHA) -> int | None:
    """Fewest improved cases (with none regressed) that can reach significance, if any."""
    for wins in range(1, cases + 1):
        if sign_test(wins, 0) <= alpha:
            return wins
    return None


def _is_binary(values: Sequence[float]) -> bool:
    return all(abs(value) <= 1e-12 or abs(value - 1.0) <= 1e-12 for value in values)


def _recommended_extra_cases(cases: int, improved: int, regressed: int, alpha: float) -> int:
    net_rate = (improved - regressed) / max(1, cases)
    if net_rate <= 0:
        return 0
    needed_wins = minimum_wins(max(cases, 64), alpha) or 5
    target_total = ceil(needed_wins / max(0.15, net_rate))
    return max(4, min(24, target_total - cases))


def paired_comparison(baseline: Sequence[float], candidate: Sequence[float], *, alpha: float = ALPHA) -> dict:
    """Compare per-case holdout scores and decide whether the candidate is a verified improvement."""
    if len(baseline) != len(candidate) or not baseline:
        raise ValueError("Paired comparison needs the same nonempty set of cases for both versions.")
    if not 0 < alpha < 1:
        raise ValueError("The significance level must be between 0 and 1.")
    diffs = [float(after) - float(before) for before, after in zip(baseline, candidate)]
    improved = sum(delta > 1e-12 for delta in diffs)
    regressed = sum(delta < -1e-12 for delta in diffs)
    before, after = fmean(baseline), fmean(candidate)
    gain = after - before
    if _is_binary(baseline) and _is_binary(candidate):
        test_name = SIGN_TEST_NAME
        p_value = sign_test(improved, regressed)
    else:
        test_name = PERMUTATION_TEST_NAME
        p_value = permutation_test(diffs)
    if gain > 1e-12 and p_value <= alpha:
        verdict = "improved"
    elif gain > 1e-12 and regressed == 0 and improved >= 3:
        verdict = "promising"
    elif gain > 1e-12:
        verdict = "inconclusive"
    else:
        verdict = "not_improved"
    extra_cases = _recommended_extra_cases(len(baseline), improved, regressed, alpha) if verdict in ("promising", "inconclusive") else 0
    return {
        "test": test_name,
        "alpha": alpha,
        "cases": len(baseline),
        "improved_cases": improved,
        "regressed_cases": regressed,
        "tied_cases": len(baseline) - improved - regressed,
        "baseline_score": before,
        "candidate_score": after,
        "gain": gain,
        "p_value": p_value,
        "minimum_wins": minimum_wins(len(baseline), alpha),
        "recommended_extra_cases": extra_cases,
        "verdict": verdict,
    }
