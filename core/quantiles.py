"""
Exact computation of left and right Lambda-quantiles.

    Q^-_Lambda(F) = inf { x in R : F(x) >= Lambda(x) }
    Q^+_Lambda(F) = inf { x in R : F(x) >  Lambda(x) }

Convention: inf(empty set) = +inf.

The search procedure covers all analytically relevant candidate locations:
  - Breakpoints (jump points) of F and Lambda
  - Analytical crossing points within continuous segments (e.g. Uniform CDF)

# Custom — Context7 found no library equivalent (Lambda-quantile paper)
"""

from fractions import Fraction
from typing import Union, List, Optional, Tuple
import math

from core.functions import LambdaFunction
from core.cdfs import CDF, UniformCDF

ExtReal = Union[Fraction, float]


def _frac_or_inf(x) -> ExtReal:
    """Return Fraction if finite, else the float inf value."""
    if isinstance(x, float):
        return x
    return Fraction(x)


def _leq(a: ExtReal, b: ExtReal) -> bool:
    """a <= b, handling extended reals."""
    if a == float('-inf'):
        return True
    if b == float('inf'):
        return True
    if a == float('inf'):
        return b == float('inf')
    if b == float('-inf'):
        return a == float('-inf')
    return Fraction(a) <= Fraction(b)


def _less(a: ExtReal, b: ExtReal) -> bool:
    """a < b, handling extended reals."""
    if a == b:
        return False
    return _leq(a, b)


def _get_crossing_points(lambda_fn: LambdaFunction, cdf: CDF,
                         z_left: Fraction, z_right: Fraction
                         ) -> List[Fraction]:
    """
    Find exact x* in the open interval (z_left, z_right) where F(x*) = Lambda(x*).

    Handles:
    - UniformCDF: exact closed-form solution via the linear CDF formula.
    - Any CDF with a ``left_limit`` method: treats F as linear between z_left
      and z_right (valid for step-plus-Uniform mixtures and any piecewise-linear
      CDF) and solves by linear interpolation.

    Returns list of crossing points (may be empty).
    """
    crossings: List[Fraction] = []

    # Lambda value on the open interval (constant between breakpoints)
    mid = (z_left + z_right) / 2
    lam_val = lambda_fn.value(mid)
    lam_frac = (Fraction(lam_val).limit_denominator(10 ** 12)
                if isinstance(lam_val, float) else Fraction(lam_val))

    if isinstance(cdf, UniformCDF):
        # Exact path: F(x) = (x-a)/(b-a) on [a,b]
        a, b = cdf.a, cdf.b
        lo = max(a, z_left)
        hi = min(b, z_right)
        if lo >= hi:
            return crossings
        # Solve (x - a) / (b - a) = lam_val  =>  x = a + lam_val * (b - a)
        x_star = a + lam_frac * (b - a)
        if z_left < x_star < z_right:
            crossings.append(x_star)
        return crossings

    # General path: assume F is (piecewise) linear between z_left and z_right.
    # This is exact for any mixture of step CDFs and UniformCDF.
    # Use F(z_left) and F(z_right-) = left_limit(z_right) as the segment endpoints.
    if not hasattr(cdf, 'left_limit'):
        return crossings

    f_left = Fraction(cdf.value(z_left))
    f_right_m = Fraction(cdf.left_limit(z_right))

    if f_right_m == f_left:
        # F is constant on the segment — no interior crossing with a different lam_val
        return crossings

    # Linear interpolation: x* = z_left + (lam - F(z_left)) / (F(z_right-) - F(z_left)) * width
    t = (lam_frac - f_left) / (f_right_m - f_left)
    if Fraction(0) < t < Fraction(1):
        x_star = z_left + t * (z_right - z_left)
        crossings.append(x_star)

    return crossings


def get_all_critical_points(lambda_fn: LambdaFunction, cdf: CDF) -> List[Fraction]:
    """
    Collect all x-values where F or Lambda changes value, plus any crossing points
    within continuous (non-constant) segments.

    Parameters
    ----------
    lambda_fn : LambdaFunction
    cdf : CDF

    Returns
    -------
    Sorted list of Fraction critical x-values.
    """
    pts: set = set()

    # Breakpoints of Lambda and F
    for bp in lambda_fn.get_breakpoints():
        pts.add(Fraction(bp))
    for bp in cdf.get_breakpoints():
        pts.add(Fraction(bp))

    # Atom locations of F
    for loc, _ in cdf.get_atoms():
        pts.add(Fraction(loc))

    sorted_pts = sorted(pts)

    # For each consecutive pair, check for interior crossing if F is affine
    extended = [float('-inf')] + sorted_pts + [float('inf')]
    for i in range(len(extended) - 1):
        if extended[i] == float('-inf') or extended[i + 1] == float('inf'):
            continue
        z_left = Fraction(extended[i])
        z_right = Fraction(extended[i + 1])
        crossings = _get_crossing_points(lambda_fn, cdf, z_left, z_right)
        for x in crossings:
            pts.add(x)

    return sorted(pts)


def _cond_holds_weakly_in_interval(
        lambda_fn: LambdaFunction, cdf: CDF,
        x_left: Fraction, x_right: ExtReal) -> bool:
    """
    Check if F(t) >= Lambda(t) for t just inside (x_left, x_right).

    Evaluates at the midpoint (or x_left + 1 if x_right is inf).
    """
    if isinstance(x_right, float) and x_right == float('inf'):
        mid = x_left + Fraction(1)
    else:
        mid = x_left + (Fraction(x_right) - x_left) / 2
    return _leq(lambda_fn.value(mid), cdf.value(mid))


def compute_q_minus(lambda_fn: LambdaFunction, cdf: CDF) -> ExtReal:
    """
    Compute Q^-_Lambda(F) = inf { x in R : F(x) >= Lambda(x) }.

    Returns -inf if the set equals R (condition holds everywhere),
    +inf if the set is empty.

    Correctly handles the case where the infimum is not attained (e.g.
    non-right-lsc Lambda), by also checking the open interval to the right
    of each critical point.

    Parameters
    ----------
    lambda_fn : LambdaFunction
    cdf : CDF

    Returns
    -------
    ExtReal  (Fraction or float +/-inf)
    """
    # Check left tail: does condition hold on (-inf, first_breakpoint)?
    lf = cdf.left_tail_value()
    ll = lambda_fn.left_tail_value()
    if _leq(ll, lf):  # F >= Lambda on left tail
        return float('-inf')

    critical = get_all_critical_points(lambda_fn, cdf)

    for i, x in enumerate(critical):
        fx = cdf.value(x)
        lx = lambda_fn.value(x)
        if _leq(lx, fx):  # F(x) >= Lambda(x) — condition holds at x
            return x

        # The infimum might be x even if condition fails AT x,
        # if the condition holds in the open interval (x, next_critical).
        # This covers non-attainment cases (non-right-lsc Lambda, Lemma 2.5).
        next_x = critical[i + 1] if i + 1 < len(critical) else float('inf')
        if _cond_holds_weakly_in_interval(lambda_fn, cdf, x, next_x):
            return x  # infimum of set, possibly not attained

    # Right tail: does condition hold beyond all critical points?
    rf = cdf.right_tail_value()
    rl = lambda_fn.right_tail_value()
    if _leq(rl, rf):
        if critical:
            return critical[-1]
        return float('-inf')

    return float('inf')


def _cond_holds_strictly_in_interval(
        lambda_fn: LambdaFunction, cdf: CDF,
        x_left: Fraction, x_right: ExtReal) -> bool:
    """
    Check if F(t) > Lambda(t) for t just inside (x_left, x_right).

    Evaluates at the midpoint of the interval (or x_left + 1 if x_right is inf).
    """
    if isinstance(x_right, float) and x_right == float('inf'):
        mid = x_left + Fraction(1)
    else:
        mid = x_left + (Fraction(x_right) - x_left) / 2
    return _less(lambda_fn.value(mid), cdf.value(mid))


def compute_q_plus(lambda_fn: LambdaFunction, cdf: CDF) -> ExtReal:
    """
    Compute Q^+_Lambda(F) = inf { x in R : F(x) > Lambda(x) }.

    Returns -inf if the set equals R, +inf if empty.

    The infimum of {x: F(x)>Lambda(x)} may not be attained (open set).
    We detect this by checking whether the condition holds in the open
    interval immediately to the right of each critical point.

    Parameters
    ----------
    lambda_fn : LambdaFunction
    cdf : CDF

    Returns
    -------
    ExtReal
    """
    # Check left tail: does strict condition hold on (-inf, first_critical)?
    lf = cdf.left_tail_value()
    ll = lambda_fn.left_tail_value()
    if _less(ll, lf):  # F > Lambda strictly on left tail
        return float('-inf')

    critical = get_all_critical_points(lambda_fn, cdf)

    for i, x in enumerate(critical):
        fx = cdf.value(x)
        lx = lambda_fn.value(x)
        if _less(lx, fx):  # F(x) > Lambda(x) — strict, x is in the set
            return x

        # Even if F(x) is not strictly > Lambda(x), the infimum of
        # {t > x : F(t) > Lambda(t)} might be x.
        # Check in the open interval (x, next_critical).
        next_x = critical[i + 1] if i + 1 < len(critical) else float('inf')
        if _cond_holds_strictly_in_interval(lambda_fn, cdf, x, next_x):
            return x  # x is the infimum (not attained, but correct inf)

    # Right tail strict check (beyond all critical points)
    rf = cdf.right_tail_value()
    rl = lambda_fn.right_tail_value()
    if _less(rl, rf):
        if critical:
            return critical[-1]
        return float('-inf')

    return float('inf')


def verify_consistency(lambda_fn: LambdaFunction, cdf: CDF) -> bool:
    """
    Assert Q^-_Lambda(F) <= Q^+_Lambda(F).

    Parameters
    ----------
    lambda_fn : LambdaFunction
    cdf : CDF

    Returns
    -------
    bool : True if consistent
    """
    q_minus = compute_q_minus(lambda_fn, cdf)
    q_plus = compute_q_plus(lambda_fn, cdf)
    consistent = _leq(q_minus, q_plus)
    if not consistent:
        raise AssertionError(
            f"Consistency violated: Q^-={q_minus} > Q^+={q_plus} "
            f"for Lambda={lambda_fn.name}, F={cdf.name}"
        )
    return consistent


def quantile_classical_left(cdf: CDF, alpha) -> ExtReal:
    """
    Standard left alpha-quantile: Q^-_alpha(F) = inf{x: F(x) >= alpha}.

    This is a special case of Q^-_Lambda with Lambda ≡ alpha.

    Parameters
    ----------
    cdf : CDF
    alpha : numeric in [0,1]

    Returns
    -------
    ExtReal
    """
    from core.functions import ConstantLambda
    lam = ConstantLambda(alpha)
    return compute_q_minus(lam, cdf)


def quantile_classical_right(cdf: CDF, alpha) -> ExtReal:
    """
    Standard right alpha-quantile: Q^+_alpha(F) = inf{x: F(x) > alpha}.

    Parameters
    ----------
    cdf : CDF
    alpha : numeric in [0,1]

    Returns
    -------
    ExtReal
    """
    from core.functions import ConstantLambda
    lam = ConstantLambda(alpha)
    return compute_q_plus(lam, cdf)


def compute_q_minus_on_grid(lambda_fn: LambdaFunction, cdf: CDF,
                             x_grid: List) -> List[Tuple]:
    """
    Evaluate Q^-_Lambda(F) and annotate crossing conditions on a list of x values.

    Returns list of (x, F(x), Lambda(x), F(x)>=Lambda(x)).

    Parameters
    ----------
    lambda_fn : LambdaFunction
    cdf : CDF
    x_grid : list of numeric

    Returns
    -------
    list of (x, F_val, Lambda_val, condition)
    """
    rows = []
    for x in x_grid:
        fx = cdf.value(x)
        lx = lambda_fn.value(x)
        rows.append((x, fx, lx, _leq(lx, fx)))
    return rows
