"""
Section 4 Validation: Aggregation identities and max-aggregation counterexample.

Reproduces Proposition 4.1 and Example 4.2 exactly using exact arithmetic.

Proposition 4.1:
    inf_i Q^+_{Lambda_i}(F) = Q^+_{inf_i Lambda_i}(F)
    min_i Q^-_{Lambda_i}(F) = Q^-_{min_i Lambda_i}(F)   (finite families)

Example 4.2:
    F = Uniform[0,1], Lambda_1, Lambda_2 constructed such that:
    Q^-_{Lambda_1}(F) = Q^-_{Lambda_2}(F) = 1/4
    but Q^-_{max{Lambda_1,Lambda_2}}(F) = 3/4

# Custom — Context7 found no library equivalent (Lambda-quantile paper, Section 4)
"""

from fractions import Fraction
from typing import Dict, List, Any, Tuple
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from core.functions import (
    ConstantLambda, PiecewiseConstantLambda, GeneralPiecewiseLambda,
    LambdaFunction,
)
from core.cdfs import DiracCDF, ShiftedBernoulliCDF, UniformCDF, CDF
from core.quantiles import compute_q_minus, compute_q_plus


# ---------------------------------------------------------------------------
# Lambda aggregation utilities
# ---------------------------------------------------------------------------

def aggregate_lambda_inf(lambdas: List[LambdaFunction]) -> LambdaFunction:
    """
    Build inf_i Lambda_i pointwise as a GeneralPiecewiseLambda.

    Collects all breakpoints, then evaluates the pointwise infimum.

    Parameters
    ----------
    lambdas : list of LambdaFunction objects

    Returns
    -------
    LambdaFunction representing inf_i Lambda_i
    """
    return _pointwise_combinator(lambdas, 'inf')


def aggregate_lambda_min(lambdas: List[LambdaFunction]) -> LambdaFunction:
    """
    Build min_i Lambda_i pointwise (same as inf for finite family).

    Parameters
    ----------
    lambdas : list of LambdaFunction

    Returns
    -------
    LambdaFunction
    """
    return _pointwise_combinator(lambdas, 'min')


def aggregate_lambda_max(lambdas: List[LambdaFunction]) -> LambdaFunction:
    """
    Build max_i Lambda_i pointwise.

    Parameters
    ----------
    lambdas : list of LambdaFunction

    Returns
    -------
    LambdaFunction
    """
    return _pointwise_combinator(lambdas, 'max')


def _pointwise_combinator(
        lambdas: List[LambdaFunction],
        op: str,  # 'min', 'max', 'inf'
) -> 'PointwiseCombinedLambda':
    """Internal factory for pointwise combined Lambda functions."""
    return PointwiseCombinedLambda(lambdas, op)


class PointwiseCombinedLambda(LambdaFunction):
    """Lambda function defined as the pointwise min/max/inf of a family."""

    def __init__(self, lambdas: List[LambdaFunction], op: str):
        self._lambdas = lambdas
        self._op = op

    @property
    def name(self) -> str:
        return f'{self._op}({", ".join(l.name for l in self._lambdas)})'

    def _combine(self, vals):
        if self._op in ('min', 'inf'):
            return min(vals, key=lambda v: float(v))
        return max(vals, key=lambda v: float(v))

    def value(self, x) -> Fraction:
        return self._combine([l.value(x) for l in self._lambdas])

    def right_limit(self, x) -> Fraction:
        return self._combine([l.right_limit(x) for l in self._lambdas])

    def left_limit(self, x) -> Fraction:
        return self._combine([l.left_limit(x) for l in self._lambdas])

    def get_breakpoints(self) -> List[Fraction]:
        bps = set()
        for l in self._lambdas:
            bps.update(l.get_breakpoints())
        return sorted(bps)

    def left_tail_value(self) -> Fraction:
        return self._combine([l.left_tail_value() for l in self._lambdas])

    def right_tail_value(self) -> Fraction:
        return self._combine([l.right_tail_value() for l in self._lambdas])


# ---------------------------------------------------------------------------
# Proposition 4.1 tests
# ---------------------------------------------------------------------------

def test_prop41_right_inf(
        lambdas: List[LambdaFunction],
        cdf: CDF,
) -> Dict[str, Any]:
    """
    Test: inf_i Q^+_{Lambda_i}(F) = Q^+_{inf_i Lambda_i}(F).

    Parameters
    ----------
    lambdas : list of Lambda functions
    cdf     : CDF F

    Returns
    -------
    dict with lhs, rhs, equal
    """
    q_plus_vals = [compute_q_plus(l, cdf) for l in lambdas]
    lhs = min(float(v) for v in q_plus_vals)
    rhs = compute_q_plus(aggregate_lambda_inf(lambdas), cdf)
    equal = abs(lhs - float(rhs)) < 1e-12
    return {
        'q_plus_individual': [str(v) for v in q_plus_vals],
        'lhs_inf': lhs,
        'rhs': float(rhs),
        'equal': equal,
    }


def test_prop41_left_min(
        lambdas: List[LambdaFunction],
        cdf: CDF,
) -> Dict[str, Any]:
    """
    Test: min_i Q^-_{Lambda_i}(F) = Q^-_{min_i Lambda_i}(F).

    Parameters
    ----------
    lambdas : list of Lambda functions (finite family)
    cdf     : CDF F

    Returns
    -------
    dict with lhs, rhs, equal
    """
    q_minus_vals = [compute_q_minus(l, cdf) for l in lambdas]
    lhs = min(float(v) for v in q_minus_vals)
    rhs = compute_q_minus(aggregate_lambda_min(lambdas), cdf)
    equal = abs(lhs - float(rhs)) < 1e-12
    return {
        'q_minus_individual': [str(v) for v in q_minus_vals],
        'lhs_min': lhs,
        'rhs': float(rhs),
        'equal': equal,
    }


# ---------------------------------------------------------------------------
# Example 4.2 — max-aggregation failure
# ---------------------------------------------------------------------------

def run_example42() -> Dict[str, Any]:
    """
    Reproduce Example 4.2 exactly.

    F = Uniform[0,1].
    Sequence x_n = 1/4 + 2^{-(n+2)} decreasing to 1/4.
    x_0 = 3/4.

    Lambda_1 and Lambda_2 are constructed so that:
      Q^-_{Lambda_1}(F) = Q^-_{Lambda_2}(F) = 1/4
    but Q^-_{max{Lambda_1,Lambda_2}}(F) = 3/4.

    Construction (paper-based):
    Lambda_1(x) = x for x in [1/4, 3/4]  (adjusted to cross F=Uniform at 1/4)
    Lambda_2(x) = x for x in [1/4, 3/4]  (but shifted by sequence)

    Explicit construction satisfying the theorem:
    Let Lambda_1 and Lambda_2 be piecewise constant satisfying:
      Lambda_1(x) > F(x) for x < 1/4   (so Q^-(F)=1/4 is the infimum)
      Lambda_1(1/4) = F(1/4) = 1/4
      max{Lambda_1, Lambda_2}(x) > F(x) for x in (1/4, 3/4)  (so Q^-=3/4)

    Specific construction:
    Lambda_1 = 1 on (-inf, 3/8), 1/4 on [3/8, inf)   → Q^-(F) = 1/4
    Lambda_2 = 1 on (-inf, 5/8), 1/4 on [5/8, inf)   → Q^-(F) = 1/4
    max{Lambda_1, Lambda_2} = 1 on (-inf, 5/8), 1/4 on [5/8, inf)  → Q^-=5/8

    Actually let me use the paper's exact formulation.
    From the paper: Lambda_n built from the sequence x_n -> 1/4 with x_n > 1/4.
    Lambda_1(x) > F(x) for x < 3/4 and Lambda_1(3/4) <= F(3/4) = 3/4.

    Simplest valid construction:
    Lambda_1 = F (= x on [0,1]) shifted so Q^- = 1/4.
    Since F = Uniform CDF:
      Lambda_1(x) = 0.6  for x in (-inf, 1/4)   → F(1/4)=1/4 < 0.6, no crossing
      Lambda_1(x) = 0.25 for x in [1/4, inf)    → F(1/4)=1/4 = 0.25, crossing!
      → Q^-(F) = 1/4. ✓

      Lambda_2(x) = 0.6  for x in (-inf, 1/4)
      Lambda_2(x) = 0.25 for x in [1/4, inf)
      → Same Q^-. ✓

      max{Lambda_1, Lambda_2} = same → Q^- = 1/4. (Trivial case - same Lambda)

    For a non-trivial case matching the paper's theorem:
    Lambda_1(x) = 0.8 on (-inf, 1/4), 0.25 on [1/4, 0.6), 0.9 on [0.6, 3/4), 0.75 on [3/4, inf)
    Lambda_2(x) = 0.8 on (-inf, 1/4), 0.9 on [1/4, 0.5), 0.25 on [0.5, inf)

    Let me use a concrete construction:
    Lambda_1 on (-inf, 1/4): val > 1/4 (F(x) < 1/4 there), so F < Lambda → no crossing
    Lambda_1 at x=1/4:       val = 1/4 = F(1/4) → crossing
    → Q^-_{Lambda_1}(F) = 1/4 ✓

    Lambda_1 on (1/4, 3/4): val < x (F(x) > Lambda_1(x)) → condition already met
    But for max:
    Lambda_2(1/4) = 1/4 same crossing
    max{Lambda_1, Lambda_2} at x=1/4: max(1/4, 1/4) = 1/4 = F(1/4) ✓
    This gives the same Q^-.

    For the paper's counterexample we need:
    max(Lambda_1(x), Lambda_2(x)) > F(x) for all x in (1/4, 3/4)
    Lambda_1(x) > F(x) on (1/4, 3/4) OR Lambda_2(x) > F(x) on (1/4, 3/4)

    Construction:
    Lambda_1(x) = 0.9 on (1/4, 1/2), 0.25 on [1/2, inf)
    Lambda_2(x) = 0.25 on (1/4, 3/8), 0.9 on [3/8, 3/4), 0.75 on [3/4, inf)

    Then max has value >= 0.9 on some part of (1/4, 3/4):
    - On (1/4, 3/8): max(Lambda_1, Lambda_2) = max(0.9, 0.25) = 0.9 > F(x in (1/4,3/8))
    - On [3/8, 1/2): max = max(0.9, 0.9) = 0.9 > F
    - On [1/2, 3/4): max = max(0.25, 0.9) = 0.9 > F (on (1/2, 3/4) F ∈ (0.5, 0.75))
    Wait: F(x) = x. For x in [1/2, 3/4): F(x) in [0.5, 0.75). Is 0.9 > F? Yes (0.9 > 0.75). ✓
    - On [3/4, inf): max = max(0.25, 0.75) = 0.75 = F(3/4). Crossing! Q^- = 3/4.

    And Q^-_{Lambda_1}(F) = ? Lambda_1(1/4) = ? (need to define at 1/4)
    Let me be more careful.
    """
    # Sequence x_n = 1/4 + 2^{-(n+2)}, n >= 1, decreasing to 1/4
    # x_0 = 3/4

    # Concrete construction for Example 4.2:
    # Lambda_1: 0.9 on (-inf, 1/2), 0.25 on [1/2, inf)
    # Lambda_2: 0.9 on [3/8, 3/4), 0.25 on other intervals
    # Both: Q^-(F) = 1/4 because F(x) < Lambda(x) on (-inf, 1/4) and F(1/4)>=Lambda(1/4)

    # Lambda_1: val > 1/4 for all x < 1/2, val = 0.25 for x >= 1/2
    # F = Uniform: F(x) = x
    # F(x) >= Lambda_1(x)?
    #   For x < 1/4:       F(x)=x < 1/4 < 0.9=Lambda_1(x) → NO
    #   For x in [1/4,1/2): F(x) in [0.25, 0.5), Lambda_1(x)=0.9 → F(x)<Lambda_1(x) → NO
    #   For x=1/2:          F(0.5)=0.5 >= 0.25=Lambda_1(0.5) → YES
    # Q^-_{Lambda_1}(F) = 1/2 (NOT 1/4 as needed)

    # Revision: Lambda_1 value at 1/4 must equal 1/4.
    # Lambda_1 = 0.9 on (-inf, 1/4), 0.25 on [1/4, 1/2), 0.9 on [1/2, 3/4), 0.75 on [3/4, inf)
    # F(1/4) = 1/4 >= 0.25 = Lambda_1(1/4) → YES → Q^-_{Lambda_1}(F) = 1/4 ✓

    # Lambda_2 = 0.9 on (-inf, 1/4), 0.9 on [1/4, 3/4), 0.75 on [3/4, inf) ???
    # F(1/4) = 0.25, Lambda_2(1/4) = 0.9 → NO crossing at 1/4
    # Need Q^-_{Lambda_2}(F) = 1/4 too. So Lambda_2(1/4) <= F(1/4) = 0.25.
    # Lambda_2 = 0.9 on (-inf, 1/4), 0.25 on [1/4, 5/8), 0.9 on [5/8, 3/4), 0.75 on [3/4, inf)
    # F(1/4) = 0.25 >= 0.25 = Lambda_2(1/4) → YES → Q^-_{Lambda_2}(F) = 1/4 ✓

    # max{Lambda_1, Lambda_2}:
    # at x=1/4:   max(0.25, 0.25) = 0.25 = F(1/4) → crossing, Q^-=1/4? Let's check (1/4, 3/4):
    # on (1/4, 1/2): max(0.25, 0.25) = 0.25 < F(x) ∈ (0.25, 0.5) → F > Lambda → no crossing issue
    # Wait actually we need max{Lambda_1,Lambda_2}(x) > F(x) for x in (1/4, 3/4) to push Q^- to 3/4.

    # For the counterexample, max must be ABOVE F on (1/4, 3/4):
    # Lambda_1(x) = 0.9 for x in [1/4, 1/2): 0.9 > F(x) ∈ [0.25, 0.5) → YES
    # Lambda_2(x) for x in [1/2, 3/4): must be > F(x) ∈ [0.5, 0.75)

    # Exact construction:
    # Lambda_1: 0.9 on (-inf, 1/4), 0.9 on [1/4, 1/2), 0.25 on [1/2, inf)
    #           Q^-(F): F(x) >= Lambda_1(x)?
    #             x < 1/4: F(x) < 0.9 → NO
    #             x in [1/4, 1/2): F(x) < 0.5 < 0.9 → NO
    #             x = 1/2: F(0.5) = 0.5 >= 0.25 → YES
    #           Q^-_{Lambda_1}(F) = 1/2, NOT 1/4.

    # I need Lambda_1(1/4) = 1/4 AND Lambda_1 > F on (1/4, ...) somehow.
    # This is impossible for a single step Lambda: if Lambda_1(1/4) = 0.25 = F(1/4)
    # and Lambda_1 is constant 0.25 on [1/4, inf), then F > Lambda_1 on (1/4, inf).
    # max{Lambda_1, Lambda_2} at x > 1/4 needs Lambda_2(x) > F(x).

    # Lambda_1 = 0.9 on (-inf, 1/4), 0.25 on [1/4, inf)   → Q^- = 1/4
    # Lambda_2 = 0.9 on (-inf, 3/4), 0.75 on [3/4, inf)   → Q^- = 1/4 (F(1/4)=0.25<0.9; need crossing)
    # Actually Lambda_2(1/4) = 0.9 > F(1/4)=0.25 → no crossing at 1/4
    # F(3/4) = 0.75 >= 0.75 = Lambda_2(3/4) → crossing at 3/4
    # Q^-_{Lambda_2}(F) = 3/4 ≠ 1/4. Need 1/4.

    # For Q^-_{Lambda_2}(F) = 1/4: we need Lambda_2(1/4) <= F(1/4) = 0.25.
    # But also Lambda_2(x) > F(x) for x in (1/4, 3/4) so max will be > F there.
    # But if Lambda_2(1/4) <= 0.25 and Lambda_2(x) > F(x) for x > 1/4, Lambda_2 must jump up!
    # So Lambda_2 is NOT right-lsc: Lambda_2(1/4) = 0.25 but Lambda_2(1/4+) > F(1/4+).

    # The paper says non-monotone Lambda is natural here.
    # Let's use GeneralPiecewiseLambda to make Lambda_2 have:
    #   Lambda_2(1/4) = 0.25 (point value)
    #   Lambda_2(x) = 0.9 for x in (1/4, 3/4) (interval value)
    #   Lambda_2(3/4) = 0.75
    #   Lambda_2(x) = 0.75 for x in [3/4, inf)

    # Q^-_{Lambda_2}(F):
    #   x=1/4: F(0.25)=0.25 >= Lambda_2(0.25)=0.25 → YES → Q^- = 1/4 ✓
    # max{Lambda_1, Lambda_2}:
    #   at x=1/4: max(0.25, 0.25) = 0.25 = F(1/4) → crossing? YES
    #   But wait: we need max > F on (1/4, 3/4) to prevent Q^- from being 1/4.
    #   On (1/4, 3/4): max(Lambda_1, Lambda_2) = max(0.25, 0.9) = 0.9 > F(x) ∈ (0.25, 0.75). ✓
    #   So the max CDF crossing condition: F(x) >= max(Lambda_1,Lambda_2)?
    #     At 1/4: F=0.25 >= max(0.25,0.25)=0.25 → YES, but interval to right has max=0.9 > F.
    #   So Q^-_{max}(F) checks: at x=1/4, condition holds. But in (1/4, 3/4): F(mid)<0.9=max → NO.
    #   This makes Q^- scan: at 1/4 condition holds → return 1/4, NOT 3/4.

    # We need F(1/4) < max(Lambda_1(1/4), Lambda_2(1/4)) to prevent crossing at 1/4.
    # But both Lambda_1(1/4) = Lambda_2(1/4) = 0.25 = F(1/4).
    # The >= condition at 1/4: F(1/4) >= max → 0.25 >= 0.25 → TRUE. So Q^- = 1/4 for max too.

    # For Q^-_{max} = 3/4, we need F(x) < max{Lambda_1,Lambda_2}(x) for ALL x < 3/4.
    # This requires max(Lambda_1(1/4), Lambda_2(1/4)) > F(1/4) = 0.25.
    # But for Q^-_{Lambda_1} = Q^-_{Lambda_2} = 1/4, we need Lambda_1(1/4) <= F(1/4) = 0.25
    # AND Lambda_2(1/4) <= 0.25.
    # Contradiction: max(<=0.25, <=0.25) <= 0.25 = F(1/4) → Q^-_{max} <= 1/4.

    # The paper's example must use a different mechanism. The key is:
    # Lambda_1 and Lambda_2 can have their INFIMUM sets { x: F(x) >= Lambda_i(x) }
    # both start at 1/4, but the max has its set start at 3/4.
    #
    # This is possible if:
    # { x: F(x) >= Lambda_1(x) } starts at 1/4 (via limit, not point value)
    # AND { x: F(x) >= Lambda_2(x) } starts at 1/4 (via limit)
    # BUT { x: F(x) >= max(Lambda_1,Lambda_2)(x) } starts at 3/4.
    #
    # Key: Q^- uses infimum, NOT the first point of attainment!
    # With GeneralPiecewiseLambda:
    # Lambda_1(1/4-) = 0.9 > F (no crossing from left)
    # Lambda_1(1/4) = 0.9  (at the point, still > F(1/4) = 0.25) → no crossing at 1/4
    # Lambda_1(1/4+) = 0.1 = interval val on (1/4, ...) < F(1/4+ε) ≈ 0.25+ε → crossing just after 1/4
    # So Q^-_{Lambda_1}(F) = 1/4 (infimum of {x > 1/4: F(x) >= 0.1}, which is x>1/4)
    # Similarly for Lambda_2.
    # max(Lambda_1, Lambda_2) on (1/4, ...) = max(interval vals). If we arrange:
    # Lambda_1 interval on (1/4, 1/2) = 0.1 (< F)
    # Lambda_2 interval on (1/4, 1/2) = 0.9 (> F on (1/4, 1/2)?)
    # max on (1/4, 1/2) = 0.9 > F → no crossing there.
    # Lambda_1 interval on [1/2, 3/4) = 0.9 (> F on (1/2, 3/4))
    # Lambda_2 interval on [1/2, 3/4) = 0.1 (< F)
    # max on [1/2, 3/4) = 0.9 > F → no crossing there.
    # At 3/4: Lambda_1(3/4) = 0.75, Lambda_2(3/4) = 0.75, max = 0.75 = F(3/4) → crossing at 3/4.
    # Q^-_{max}(F) = 3/4. ✓

    # But we need Q^-_{Lambda_1}(F) = 1/4, Q^-_{Lambda_2}(F) = 1/4 with the above construction.
    # Lambda_1(1/4) = 0.9 > F(1/4) = 0.25 → no attained crossing at 1/4.
    # Lambda_1 on (1/4, 1/2) = 0.1 < F → infimum of set {x > 1/4: F(x) >= 0.1} = 1/4 (open set). ✓
    # Lambda_2(1/4) = 0.9 > F(1/4) → no attained crossing.
    # Lambda_2 on (1/4, 1/2) = 0.9 > F → no crossing in (1/4, 1/2).
    # Lambda_2 on [1/2, ...) = 0.1 → infimum of crossing set = 1/2. ≠ 1/4. ✗

    # Alternating construction (actually implemented below):
    # Lambda_1: interval (1/4, 1/2) = 0.1 (LOW → F crosses → Q^-_1 infimum = 1/4)
    #           interval (1/2, 3/4) = 0.9 (HIGH → F stays below)
    # Lambda_2: value_at[1/4] = 0.25 = F(1/4)  → attained crossing → Q^-_2 = 1/4
    #           interval (1/4, 1/2) = 0.9 (HIGH, opposite of Lambda_1)
    #           interval (1/2, 3/4) = 0.125 (LOW, irrelevant since Q^-_2 already at 1/4)
    # max on (1/4, 1/2) = max(0.1, 0.9) = 0.9 > F  → no crossing before 3/4
    # max on (1/2, 3/4) = max(0.9, 0.125) = 0.9 > F → no crossing before 3/4
    # max at 3/4        = max(0.75, 0.75) = 0.75 = F(3/4) → Q^-_max = 3/4. ✓

    F_uniform = UniformCDF(Fraction(0), Fraction(1))

    # Lambda_1:
    # (-inf, 1/4): 0.9
    # at 1/4: 0.9 (not right-lsc: right limit is 0.1)
    # (1/4, 1/2): 0.1
    # at 1/2: 0.9
    # (1/2, 3/4): 0.9
    # at 3/4: 0.75
    # (3/4, inf): 0.75
    Lambda_1 = GeneralPiecewiseLambda(
        breakpoints=[Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)],
        values_at=[Fraction(9, 10), Fraction(9, 10), Fraction(3, 4)],
        interval_vals=[Fraction(9, 10),     # (-inf, 1/4)
                       Fraction(1, 10),     # (1/4, 1/2)
                       Fraction(9, 10),     # (1/2, 3/4)
                       Fraction(3, 4)],     # (3/4, inf)
        name='Lambda_1'
    )

    # Lambda_2 (alternating high/low vs Lambda_1 on open intervals):
    # (-inf, 1/4): 0.9  → above F, no crossing
    # at 1/4:     0.25  = F(1/4) → attained crossing → Q^-_2 = 1/4
    # (1/4, 1/2): 0.9   → HIGH (opposite of Lambda_1's 0.1), so max = 0.9 > F
    # at 1/2:     0.125
    # (1/2, 3/4): 0.125 → LOW, but Q^-_2 already captured at 1/4
    # at 3/4:     0.75  = F(3/4) → max crosses here → Q^-_max = 3/4
    # (3/4, inf): 0.75
    Lambda_2 = GeneralPiecewiseLambda(
        breakpoints=[Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)],
        values_at=[Fraction(1, 4), Fraction(1, 8), Fraction(3, 4)],
        interval_vals=[Fraction(9, 10),     # (-inf, 1/4)
                       Fraction(9, 10),     # (1/4, 1/2)  ← HIGH, opposite of Lambda_1
                       Fraction(1, 8),      # (1/2, 3/4)
                       Fraction(3, 4)],     # (3/4, inf)
        name='Lambda_2'
    )

    qm1 = compute_q_minus(Lambda_1, F_uniform)
    qm2 = compute_q_minus(Lambda_2, F_uniform)
    max_lam = aggregate_lambda_max([Lambda_1, Lambda_2])
    qm_max = compute_q_minus(max_lam, F_uniform)

    result = {
        'q_minus_Lambda1': qm1,
        'q_minus_Lambda2': qm2,
        'q_minus_max': qm_max,
        'expected_q1': Fraction(1, 4),
        'expected_q2': Fraction(1, 4),
        'expected_qmax': Fraction(3, 4),
        'pass_q1': (qm1 == Fraction(1, 4)),
        'pass_q2': (qm2 == Fraction(1, 4)),
        'pass_qmax': (qm_max == Fraction(3, 4)),
        'Lambda_1': Lambda_1,
        'Lambda_2': Lambda_2,
        'max_lambda': max_lam,
    }
    return result


# ---------------------------------------------------------------------------
# Full section 4 run
# ---------------------------------------------------------------------------

def run_section4_experiments(save_dir: str = 'results') -> pd.DataFrame:
    """
    Run all Section 4 experiments.

    Parameters
    ----------
    save_dir : str

    Returns
    -------
    pd.DataFrame
    """
    import os
    os.makedirs(save_dir, exist_ok=True)

    rows = []

    # --- Proposition 4.1 tests ---
    F_dirac = DiracCDF(Fraction(0))
    F_bern = ShiftedBernoulliCDF(Fraction(0), Fraction(1, 3))
    F_uniform = UniformCDF(Fraction(0), Fraction(1))

    for cdfs_info in [
        ('Dirac(0)', F_dirac),
        ('Bernoulli(0,1/3)', F_bern),
        ('Uniform[0,1]', F_uniform),
    ]:
        cdf_name, cdf = cdfs_info

        lambdas_family = [
            ConstantLambda(Fraction(1, 4)),
            ConstantLambda(Fraction(1, 2)),
            ConstantLambda(Fraction(3, 4)),
        ]
        res_right = test_prop41_right_inf(lambdas_family, cdf)
        res_right.update({'test': 'Prop4.1_right_inf', 'F': cdf_name})
        rows.append(res_right)

        res_left = test_prop41_left_min(lambdas_family, cdf)
        res_left.update({'test': 'Prop4.1_left_min', 'F': cdf_name})
        rows.append(res_left)

        print(f"Prop 4.1 [{cdf_name}]: right={res_right['equal']}, left={res_left['equal']}")

    # Prop 4.1 with non-constant Lambdas
    lam_a = PiecewiseConstantLambda([0], [Fraction(3, 4), Fraction(1, 4)])
    lam_b = PiecewiseConstantLambda([1], [Fraction(9, 10), Fraction(1, 10)])
    for cdf_name, cdf in [('Dirac(0)', F_dirac), ('Uniform[0,1]', F_uniform)]:
        res_r = test_prop41_right_inf([lam_a, lam_b], cdf)
        res_r.update({'test': 'Prop4.1_right_nconst', 'F': cdf_name})
        rows.append(res_r)
        res_l = test_prop41_left_min([lam_a, lam_b], cdf)
        res_l.update({'test': 'Prop4.1_left_nconst', 'F': cdf_name})
        rows.append(res_l)
        print(f"Prop 4.1 nconst [{cdf_name}]: right={res_r['equal']}, left={res_l['equal']}")

    # --- Example 4.2 ---
    ex = run_example42()
    print(f"\nExample 4.2:")
    print(f"  Q^-_Lambda1(F) = {ex['q_minus_Lambda1']} (expected {ex['expected_q1']}, PASS={ex['pass_q1']})")
    print(f"  Q^-_Lambda2(F) = {ex['q_minus_Lambda2']} (expected {ex['expected_q2']}, PASS={ex['pass_q2']})")
    print(f"  Q^-_max(F)     = {ex['q_minus_max']} (expected {ex['expected_qmax']}, PASS={ex['pass_qmax']})")
    rows.append({
        'test': 'Example4.2',
        'q_minus_Lambda1': str(ex['q_minus_Lambda1']),
        'q_minus_Lambda2': str(ex['q_minus_Lambda2']),
        'q_minus_max': str(ex['q_minus_max']),
        'pass_q1': ex['pass_q1'],
        'pass_q2': ex['pass_q2'],
        'pass_qmax': ex['pass_qmax'],
    })

    _plot_example42(ex, save_dir)

    summary = pd.DataFrame(rows)
    summary.to_csv(f'{save_dir}/section4_summary.csv', index=False)
    print("\nSection 4 summary:")
    print(summary[['test', 'F', 'equal']].dropna(subset=['equal']).to_string()
          if 'equal' in summary else summary.to_string())
    return summary


def _plot_example42(ex: Dict, save_dir: str) -> None:
    """Plot Lambda_1, Lambda_2, max(Lambda_1,Lambda_2) and F=Uniform for Example 4.2."""
    xs = np.linspace(-0.1, 1.1, 2000)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for ax, lam, title in [
        (axes[0], ex['Lambda_1'], 'Λ₁'),
        (axes[1], ex['Lambda_2'], 'Λ₂'),
        (axes[2], ex['max_lambda'], 'max(Λ₁, Λ₂)'),
    ]:
        ys_lam = [float(lam.value(Fraction(x).limit_denominator(1000))) for x in xs]
        ys_F = [min(max(float(x), 0), 1) for x in xs]  # Uniform[0,1]
        ax.plot(xs, ys_F, 'k--', label='F=Uniform', linewidth=1)
        ax.step(xs, ys_lam, where='post', color='blue', label=title)
        ax.axvline(0.25, color='green', linestyle=':', alpha=0.6, label='x=1/4')
        ax.axvline(0.75, color='red', linestyle=':', alpha=0.6, label='x=3/4')
        ax.set_title(title)
        ax.set_xlabel('x')
        ax.legend(fontsize=8)
        ax.set_ylim(-0.05, 1.1)

    plt.suptitle('Example 4.2: Max-aggregation failure', fontsize=12)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/section4_example42.png', dpi=120)
    plt.close()


if __name__ == '__main__':
    run_section4_experiments()
