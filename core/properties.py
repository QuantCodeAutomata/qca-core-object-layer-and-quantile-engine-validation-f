"""
Property checkers for Lambda functions.

Functions for verifying mathematical properties:
  - right lower semicontinuity (right-lsc)
  - lower semicontinuity (lsc)
  - right continuity
  - monotonicity
  - standard representation
  - bounded variation
  - local right monotonicity
  - set D computation
  - tail limits (liminf at ±∞)

# Custom — Context7 found no library equivalent (Lambda-quantile paper)
"""

from fractions import Fraction
from typing import List, Union, Tuple
import math

from core.functions import (
    LambdaFunction, ConstantLambda, PiecewiseConstantLambda,
    GeneralPiecewiseLambda,
)

ExtReal = Union[Fraction, float]


def _to_frac_or_inf(v) -> ExtReal:
    if isinstance(v, float) and math.isinf(v):
        return v
    return Fraction(v)


# ---------------------------------------------------------------------------
# Semicontinuity
# ---------------------------------------------------------------------------

def is_right_lsc(lambda_fn: LambdaFunction) -> bool:
    """
    Check if Lambda is right lower semicontinuous (right-lsc):
        Lambda(x) <= lim_{y -> x+} Lambda(y)  for all x.

    For piecewise constant Lambda, this is equivalent to:
        Lambda(bp) <= interval value on [bp, next_bp)  for each breakpoint bp.
    For ConstantLambda, always True.

    Parameters
    ----------
    lambda_fn : LambdaFunction

    Returns
    -------
    bool
    """
    for bp in lambda_fn.get_breakpoints():
        val_at = lambda_fn.value(bp)
        val_right = lambda_fn.right_limit(bp)
        if isinstance(val_at, float) or isinstance(val_right, float):
            # Convert to float comparison
            if float(val_at) > float(val_right) + 1e-15:
                return False
        else:
            if val_at > val_right:
                return False
    return True


def is_lsc(lambda_fn: LambdaFunction) -> bool:
    """
    Check if Lambda is lower semicontinuous (lsc):
        Lambda(x) <= lim_{y -> x} Lambda(y)  for all x,
    which for piecewise functions means:
        right-lsc AND left-lsc at every breakpoint.

    Left-lsc at bp:  Lambda(bp) <= lim_{y -> bp-} Lambda(y) = lambda_fn.left_limit(bp).

    Parameters
    ----------
    lambda_fn : LambdaFunction

    Returns
    -------
    bool
    """
    for bp in lambda_fn.get_breakpoints():
        val_at = lambda_fn.value(bp)
        val_right = lambda_fn.right_limit(bp)
        val_left = lambda_fn.left_limit(bp)
        # right-lsc check
        if float(val_at) > float(val_right) + 1e-15:
            return False
        # left-lsc check
        if float(val_at) > float(val_left) + 1e-15:
            return False
    return True


def is_right_continuous(lambda_fn: LambdaFunction) -> bool:
    """
    Check if Lambda is right-continuous:
        Lambda(x) = lim_{y -> x+} Lambda(y)  for all x.

    Parameters
    ----------
    lambda_fn : LambdaFunction

    Returns
    -------
    bool
    """
    for bp in lambda_fn.get_breakpoints():
        val_at = lambda_fn.value(bp)
        val_right = lambda_fn.right_limit(bp)
        if float(val_at) != float(val_right):
            return False
    return True


# ---------------------------------------------------------------------------
# Monotonicity
# ---------------------------------------------------------------------------

def is_monotone_decreasing(lambda_fn: LambdaFunction) -> bool:
    """
    Check if Lambda is non-increasing (decreasing in the wide sense):
        x <= y  =>  Lambda(x) >= Lambda(y).

    For piecewise functions, check consecutive intervals and breakpoints.

    Parameters
    ----------
    lambda_fn : LambdaFunction

    Returns
    -------
    bool
    """
    bps = lambda_fn.get_breakpoints()
    if not bps:
        return True  # constant is trivially decreasing

    # Check left tail vs first breakpoint
    left_tail = lambda_fn.left_tail_value()
    val_first = lambda_fn.value(bps[0])
    if float(left_tail) < float(val_first) - 1e-15:
        return False

    for i in range(len(bps) - 1):
        v_i = lambda_fn.value(bps[i])
        v_next = lambda_fn.value(bps[i + 1])
        if float(v_i) < float(v_next) - 1e-15:
            return False

    # Check last breakpoint vs right tail
    val_last = lambda_fn.value(bps[-1])
    right_tail = lambda_fn.right_tail_value()
    if float(val_last) < float(right_tail) - 1e-15:
        return False

    return True


def is_monotone_increasing(lambda_fn: LambdaFunction) -> bool:
    """
    Check if Lambda is non-decreasing (increasing in the wide sense).

    Parameters
    ----------
    lambda_fn : LambdaFunction

    Returns
    -------
    bool
    """
    bps = lambda_fn.get_breakpoints()
    if not bps:
        return True

    left_tail = lambda_fn.left_tail_value()
    val_first = lambda_fn.value(bps[0])
    if float(left_tail) > float(val_first) + 1e-15:
        return False

    for i in range(len(bps) - 1):
        v_i = lambda_fn.value(bps[i])
        v_next = lambda_fn.value(bps[i + 1])
        if float(v_i) > float(v_next) + 1e-15:
            return False

    val_last = lambda_fn.value(bps[-1])
    right_tail = lambda_fn.right_tail_value()
    if float(val_last) > float(right_tail) + 1e-15:
        return False

    return True


# ---------------------------------------------------------------------------
# Standard representation
# ---------------------------------------------------------------------------

def compute_N0(lambda_fn: LambdaFunction) -> ExtReal:
    """
    Compute N_0 = inf { x in R : Lambda(x) = 0 }.

    Returns +inf if Lambda is never zero, -inf if Lambda(x)=0 for all x (edge).

    Parameters
    ----------
    lambda_fn : LambdaFunction

    Returns
    -------
    ExtReal
    """
    # Check left tail
    if float(lambda_fn.left_tail_value()) == 0.0:
        return float('-inf')

    bps = lambda_fn.get_breakpoints()
    all_pts = bps[:]  # check at all breakpoints

    for x in all_pts:
        if float(lambda_fn.value(x)) == 0.0:
            return x

    # Check right tail (interval beyond last breakpoint)
    if float(lambda_fn.right_tail_value()) == 0.0:
        # Lambda becomes 0 at or after the last breakpoint.
        # For right-continuous piecewise constant, the first point where
        # Lambda = 0 is the last breakpoint itself if value there is 0,
        # otherwise look between breakpoints.
        # We check all breakpoints above; if the value AFTER the last bp is 0,
        # then N_0 is the last breakpoint (for right-continuous) or some interior pt.
        if bps:
            # Right tail is 0, check if the transition happens at the last bp
            if float(lambda_fn.value(bps[-1])) != 0.0:
                # Must be in the right tail interval (just beyond last bp)
                return bps[-1]
        else:
            return float('-inf')

    return float('inf')


def has_standard_representation(lambda_fn: LambdaFunction) -> bool:
    """
    Check if Lambda is in standard representation:
        Lambda(x) = 0 for all x > N_0,
    where N_0 = inf{x : Lambda(x) = 0}.

    Equivalently, once Lambda reaches 0, it stays 0 to the right.

    Parameters
    ----------
    lambda_fn : LambdaFunction

    Returns
    -------
    bool
    """
    N0 = compute_N0(lambda_fn)
    if N0 == float('inf'):
        return True  # Lambda never zero; vacuously in standard rep
    if N0 == float('-inf'):
        return True  # Lambda always zero

    bps = lambda_fn.get_breakpoints()
    # Check all breakpoints > N0
    for bp in bps:
        if bp > N0 and float(lambda_fn.value(bp)) != 0.0:
            return False
    # Check right tail
    if float(lambda_fn.right_tail_value()) != 0.0:
        return False
    return True


# ---------------------------------------------------------------------------
# Bounded variation
# ---------------------------------------------------------------------------

def compute_total_variation(lambda_fn: LambdaFunction) -> ExtReal:
    """
    Compute the total variation of Lambda:
        TV(Lambda) = sum |Lambda(x_i+) - Lambda(x_i-)| over all breakpoints x_i,
    which for piecewise functions equals the sum of absolute jumps.

    Also includes variation from left tail to first breakpoint left-limit
    and from last breakpoint right-limit to right tail (always 0 for const tails).

    Parameters
    ----------
    lambda_fn : LambdaFunction

    Returns
    -------
    Fraction or float (TV >= 0)
    """
    bps = lambda_fn.get_breakpoints()
    if not bps:
        return Fraction(0)

    tv = Fraction(0)
    # Left tail -> first breakpoint left limit
    prev = lambda_fn.left_tail_value()
    for bp in bps:
        # Jump at bp: from left_limit to value
        ll = lambda_fn.left_limit(bp)
        at = lambda_fn.value(bp)
        rl = lambda_fn.right_limit(bp)
        # Variation coming up to bp from the left (if prev != ll)
        jump = abs(float(ll) - float(prev))
        tv += Fraction(jump).limit_denominator(10 ** 12)
        # Jump at bp (left to right across the point)
        jump2 = abs(float(rl) - float(ll))
        tv += Fraction(jump2).limit_denominator(10 ** 12)
        prev = rl

    # After last breakpoint to right tail
    rt = lambda_fn.right_tail_value()
    jump = abs(float(rt) - float(prev))
    tv += Fraction(jump).limit_denominator(10 ** 12)

    return tv


def is_bounded_variation(lambda_fn: LambdaFunction) -> bool:
    """
    Check if Lambda has bounded variation.
    All piecewise functions with finitely many breakpoints have finite TV.

    Parameters
    ----------
    lambda_fn : LambdaFunction

    Returns
    -------
    bool
    """
    tv = compute_total_variation(lambda_fn)
    return float(tv) < float('inf')


# ---------------------------------------------------------------------------
# Local right monotonicity and set D
# ---------------------------------------------------------------------------

def compute_D_set(lambda_fn: LambdaFunction) -> List[Fraction]:
    """
    Compute D = { x : exists y > x such that Lambda is decreasing on (x, y) }.

    For piecewise constant Lambda, x in D if and only if the interval
    immediately to the right of x has a strictly smaller Lambda value than
    the interval value at x (or at a nearby breakpoint).

    Specifically, for each breakpoint bp:
      - If lambda_fn.right_limit(bp) < lambda_fn.value(bp): bp is in D.
      - If the value just to the right of bp is less than bp's value, bp in D.

    For intervals: a point x in the interior of an interval where Lambda is
    constant cannot be in D (constant is non-decreasing/non-decreasing trivially).

    Parameters
    ----------
    lambda_fn : LambdaFunction

    Returns
    -------
    Sorted list of Fraction breakpoints that are in D.
    """
    D = []
    bps = lambda_fn.get_breakpoints()

    for i, bp in enumerate(bps):
        val_at = lambda_fn.value(bp)
        val_right = lambda_fn.right_limit(bp)
        # If value drops going right, bp is in D
        if float(val_right) < float(val_at) - 1e-15:
            D.append(bp)

    return sorted(D)


def is_locally_right_monotone(lambda_fn: LambdaFunction) -> bool:
    """
    Check if Lambda is locally right-monotone:
    For every x, there exists epsilon > 0 such that Lambda is non-decreasing
    on [x, x + epsilon].

    For piecewise constant Lambda, this means:
    For each breakpoint bp, Lambda(bp) <= right_limit(bp) = value just to right.

    This is equivalent to: D = empty set.

    Parameters
    ----------
    lambda_fn : LambdaFunction

    Returns
    -------
    bool
    """
    return len(compute_D_set(lambda_fn)) == 0


# ---------------------------------------------------------------------------
# Tail liminf
# ---------------------------------------------------------------------------

def liminf_at_minus_infinity(lambda_fn: LambdaFunction) -> ExtReal:
    """
    Return liminf_{x -> -inf} Lambda(x).

    For piecewise constant Lambda, this equals left_tail_value().

    Parameters
    ----------
    lambda_fn : LambdaFunction

    Returns
    -------
    ExtReal
    """
    return lambda_fn.left_tail_value()


def liminf_at_plus_infinity(lambda_fn: LambdaFunction) -> ExtReal:
    """
    Return liminf_{x -> +inf} Lambda(x).

    For piecewise constant Lambda, this equals right_tail_value().

    Parameters
    ----------
    lambda_fn : LambdaFunction

    Returns
    -------
    ExtReal
    """
    return lambda_fn.right_tail_value()
