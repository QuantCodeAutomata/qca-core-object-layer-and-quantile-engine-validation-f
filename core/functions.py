"""
Lambda function representations for Lambda-quantile computations.

All functions Lambda: R -> [0,1] are represented exactly using
fractions.Fraction for rational arithmetic. Extended reals +/-inf
are represented as float('inf') / float('-inf').

# Custom — Context7 found no library equivalent (Lambda-quantile paper)
"""

from fractions import Fraction
from typing import List, Tuple, Optional, Union
import math

# Extended real type: Fraction or float (for +/-inf)
ExtReal = Union[Fraction, float]


def _to_frac(x) -> Union[Fraction, float]:
    """Convert to Fraction if finite, keep float for infinities."""
    if isinstance(x, float) and math.isinf(x):
        return x
    return Fraction(x)


class LambdaFunction:
    """
    Abstract base class for Lambda: R -> [0,1].

    Subclasses must implement: value, right_limit, left_limit,
    get_breakpoints, left_tail_value, right_tail_value.
    """

    def __init__(self, name: str = ""):
        self.name = name

    def value(self, x: ExtReal) -> Union[Fraction, float]:
        """Return Lambda(x)."""
        raise NotImplementedError

    def right_limit(self, x: ExtReal) -> Union[Fraction, float]:
        """Return lim_{y -> x+} Lambda(y)."""
        raise NotImplementedError

    def left_limit(self, x: ExtReal) -> Union[Fraction, float]:
        """Return lim_{y -> x-} Lambda(y)."""
        raise NotImplementedError

    def get_breakpoints(self) -> List[Fraction]:
        """Return sorted list of all discontinuity / change-of-definition points."""
        raise NotImplementedError

    def left_tail_value(self) -> Union[Fraction, float]:
        """Return lim_{x -> -inf} Lambda(x)."""
        raise NotImplementedError

    def right_tail_value(self) -> Union[Fraction, float]:
        """Return lim_{x -> +inf} Lambda(x)."""
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"


class ConstantLambda(LambdaFunction):
    """
    Lambda(x) = alpha for all x in R.

    Parameters
    ----------
    alpha : numeric
        Constant value in [0,1], stored as Fraction.
    name : str
    """

    def __init__(self, alpha, name: str = ""):
        super().__init__(name or f"Lambda_{alpha}")
        self.alpha = Fraction(alpha)
        assert Fraction(0) <= self.alpha <= Fraction(1), "alpha must be in [0,1]"

    def value(self, x: ExtReal) -> Fraction:
        return self.alpha

    def right_limit(self, x: ExtReal) -> Fraction:
        return self.alpha

    def left_limit(self, x: ExtReal) -> Fraction:
        return self.alpha

    def get_breakpoints(self) -> List[Fraction]:
        return []

    def left_tail_value(self) -> Fraction:
        return self.alpha

    def right_tail_value(self) -> Fraction:
        return self.alpha


class PiecewiseConstantLambda(LambdaFunction):
    """
    Right-continuous piecewise constant Lambda: R -> [0,1].

    Storage convention (n breakpoints, n+1 values):
      - values[0]   : value on (-inf, breakpoints[0])
      - values[i+1] : value on [breakpoints[i], breakpoints[i+1])  for i=0..n-2
      - values[n]   : value on [breakpoints[n-1], +inf)

    So Lambda(breakpoints[i]) = values[i+1].
    Right limit at any x equals the function value (right-continuous).
    Left limit at breakpoints[i] equals values[i].

    Parameters
    ----------
    breakpoints : list of numeric
        Sorted finite breakpoints, stored as Fraction.
    values : list of numeric
        n+1 values in [0,1], stored as Fraction.
    name : str
    """

    def __init__(self, breakpoints: List, values: List, name: str = ""):
        super().__init__(name)
        assert len(values) == len(breakpoints) + 1, (
            f"Need len(values)==len(breakpoints)+1, got {len(values)} vs {len(breakpoints)+1}"
        )
        self.breakpoints = [Fraction(b) for b in sorted(breakpoints)]
        self.values = [Fraction(v) for v in values]
        for v in self.values:
            assert Fraction(0) <= v <= Fraction(1), f"Lambda value {v} not in [0,1]"

    def value(self, x: ExtReal) -> Fraction:
        if isinstance(x, float) and x == float('-inf'):
            return self.values[0]
        if isinstance(x, float) and x == float('inf'):
            return self.values[-1]
        x = Fraction(x)
        for i, bp in enumerate(self.breakpoints):
            if x < bp:
                return self.values[i]
        return self.values[-1]

    def right_limit(self, x: ExtReal) -> Fraction:
        # Right-continuous: right limit == value
        return self.value(x)

    def left_limit(self, x: ExtReal) -> Fraction:
        # Left limit at x: value on the open interval (-inf, x)
        if isinstance(x, float) and x == float('-inf'):
            return self.values[0]
        if isinstance(x, float) and x == float('inf'):
            return self.values[-1]
        x = Fraction(x)
        for i, bp in enumerate(self.breakpoints):
            if x <= bp:
                return self.values[i]
        return self.values[-1]

    def get_breakpoints(self) -> List[Fraction]:
        return list(self.breakpoints)

    def left_tail_value(self) -> Fraction:
        return self.values[0]

    def right_tail_value(self) -> Fraction:
        return self.values[-1]


class GeneralPiecewiseLambda(LambdaFunction):
    """
    General (possibly not right-continuous) piecewise constant Lambda.

    For n breakpoints, stores:
      - values_at[i]   : Lambda(breakpoints[i])        (n values)
      - interval_vals[0]: value on (-inf, breakpoints[0])
      - interval_vals[i]: value on (breakpoints[i-1], breakpoints[i]) for i=1..n-1
      - interval_vals[n]: value on (breakpoints[n-1], +inf)

    Parameters
    ----------
    breakpoints : list of numeric
        Sorted finite breakpoints.
    values_at : list of numeric
        Function values exactly at each breakpoint.
    interval_vals : list of numeric
        Function values on each open interval between breakpoints (n+1 values).
    name : str
    """

    def __init__(self, breakpoints: List, values_at: List,
                 interval_vals: List, name: str = ""):
        super().__init__(name)
        n = len(breakpoints)
        assert len(values_at) == n, "Need len(values_at)==len(breakpoints)"
        assert len(interval_vals) == n + 1, "Need len(interval_vals)==len(breakpoints)+1"
        self.breakpoints = [Fraction(b) for b in sorted(breakpoints)]
        self.values_at = [Fraction(v) for v in values_at]
        self.interval_vals = [Fraction(v) for v in interval_vals]

    def value(self, x: ExtReal) -> Fraction:
        if isinstance(x, float) and x == float('-inf'):
            return self.interval_vals[0]
        if isinstance(x, float) and x == float('inf'):
            return self.interval_vals[-1]
        x = Fraction(x)
        for i, bp in enumerate(self.breakpoints):
            if x == bp:
                return self.values_at[i]
            if x < bp:
                return self.interval_vals[i]
        return self.interval_vals[-1]

    def right_limit(self, x: ExtReal) -> Fraction:
        """lim_{y->x+} Lambda(y): value on the open interval to the right of x."""
        if isinstance(x, float) and x == float('inf'):
            return self.interval_vals[-1]
        x = Fraction(x)
        for i, bp in enumerate(self.breakpoints):
            if x == bp:
                # Right of breakpoints[i] is interval_vals[i+1]
                return self.interval_vals[i + 1]
            if x < bp:
                # x is in open interval i; right limit = same interval value
                return self.interval_vals[i]
        return self.interval_vals[-1]

    def left_limit(self, x: ExtReal) -> Fraction:
        """lim_{y->x-} Lambda(y): value on the open interval to the left of x."""
        if isinstance(x, float) and x == float('-inf'):
            return self.interval_vals[0]
        x = Fraction(x)
        for i, bp in enumerate(self.breakpoints):
            if x == bp:
                # Left of breakpoints[i] is interval_vals[i]
                return self.interval_vals[i]
            if x < bp:
                return self.interval_vals[i]
        return self.interval_vals[-1]

    def get_breakpoints(self) -> List[Fraction]:
        return list(self.breakpoints)

    def left_tail_value(self) -> Fraction:
        return self.interval_vals[0]

    def right_tail_value(self) -> Fraction:
        return self.interval_vals[-1]


class PiecewiseLinearLambda(LambdaFunction):
    """
    Piecewise linear Lambda with explicit values at breakpoints.

    For n breakpoints x_0 < x_1 < ... < x_{n-1}:
      - On (-inf, x_0): constant = interval_vals[0]
      - On (x_i, x_{i+1}): linear interpolation between values_at[i] and values_at[i+1]
      - On (x_{n-1}, +inf): constant = interval_vals[n]
      - At x_i: values_at[i]

    The open intervals use linear interpolation between adjacent breakpoint values
    so that right-continuity at breakpoints holds naturally if values_at[i] matches
    the left endpoint of the linear piece. Can represent arbitrary piecewise linear
    functions.

    Parameters
    ----------
    breakpoints : list of numeric
    values_at : list of numeric
        Values at each breakpoint.
    interval_vals : list of numeric
        Values on (-inf, x_0) and (x_{n-1}, +inf) (first and last only; interior
        segments are determined by linear interpolation between adjacent values_at).
    name : str
    """

    def __init__(self, breakpoints: List, values_at: List,
                 interval_vals: List, name: str = ""):
        super().__init__(name)
        n = len(breakpoints)
        assert len(values_at) == n
        assert len(interval_vals) == 2, "Only need left tail and right tail constants"
        self.breakpoints = [Fraction(b) for b in sorted(breakpoints)]
        self.values_at = [Fraction(v) for v in values_at]
        self.left_tail = Fraction(interval_vals[0])
        self.right_tail = Fraction(interval_vals[1])

    def _interp(self, x: Fraction, i: int) -> Fraction:
        """Linear interpolation on (breakpoints[i], breakpoints[i+1])."""
        x0, x1 = self.breakpoints[i], self.breakpoints[i + 1]
        v0, v1 = self.values_at[i], self.values_at[i + 1]
        # f(x) = v0 + (v1 - v0) * (x - x0) / (x1 - x0)
        return v0 + (v1 - v0) * (x - x0) / (x1 - x0)

    def value(self, x: ExtReal) -> Union[Fraction, float]:
        if isinstance(x, float) and x == float('-inf'):
            return self.left_tail
        if isinstance(x, float) and x == float('inf'):
            return self.right_tail
        x = Fraction(x)
        for i, bp in enumerate(self.breakpoints):
            if x == bp:
                return self.values_at[i]
            if x < bp:
                if i == 0:
                    return self.left_tail
                return self._interp(x, i - 1)
        return self.right_tail

    def right_limit(self, x: ExtReal) -> Union[Fraction, float]:
        if isinstance(x, float) and x == float('inf'):
            return self.right_tail
        x = Fraction(x)
        # For continuous segments, right limit = value; at breakpoints, also = value
        # since the linear piece starts at the breakpoint value
        return self.value(x)

    def left_limit(self, x: ExtReal) -> Union[Fraction, float]:
        if isinstance(x, float) and x == float('-inf'):
            return self.left_tail
        x = Fraction(x)
        return self.value(x)

    def get_breakpoints(self) -> List[Fraction]:
        return list(self.breakpoints)

    def left_tail_value(self) -> Fraction:
        return self.left_tail

    def right_tail_value(self) -> Fraction:
        return self.right_tail


class PeriodicSineLambda(LambdaFunction):
    """
    Lambda(x) = 1/2 + (1/3) * sin(2*pi*x), for Example 8.8.

    This uses float arithmetic (sine is transcendental).
    Range: [1/6, 5/6] ⊂ (0, 1).
    Invariant under integer translations: Lambda(x + k) = Lambda(x) for k in Z.

    Parameters
    ----------
    name : str
    """

    def __init__(self, name: str = "Lambda_sine"):
        super().__init__(name)
        self._base = 0.5
        self._amp = 1.0 / 3.0

    def value(self, x: ExtReal) -> float:
        if isinstance(x, float) and math.isinf(x):
            return 0.5  # oscillates; no limit, but 0.5 is the mean
        return self._base + self._amp * math.sin(2 * math.pi * float(x))

    def right_limit(self, x: ExtReal) -> float:
        return self.value(x)  # continuous

    def left_limit(self, x: ExtReal) -> float:
        return self.value(x)  # continuous

    def get_breakpoints(self) -> List[Fraction]:
        return []  # no discrete breakpoints

    def left_tail_value(self) -> float:
        return 0.5

    def right_tail_value(self) -> float:
        return 0.5


# ---------------------------------------------------------------------------
# Aggregated Lambda (pointwise min / max / inf)
# ---------------------------------------------------------------------------

class AggregatedLambda(LambdaFunction):
    """
    Pointwise aggregate of a finite family of Lambda functions.

    Parameters
    ----------
    lambdas : list of LambdaFunction
    op : str
        'min', 'max', or 'inf' (same as min for finite families).
    name : str
    """

    def __init__(self, lambdas: List[LambdaFunction], op: str = 'min',
                 name: str = ""):
        super().__init__(name or f"Agg_{op}")
        assert op in ('min', 'max', 'inf')
        self.lambdas = lambdas
        self.op = op
        self._fn = min if op in ('min', 'inf') else max

    def value(self, x: ExtReal) -> Union[Fraction, float]:
        vals = [lam.value(x) for lam in self.lambdas]
        return self._fn(vals)

    def right_limit(self, x: ExtReal) -> Union[Fraction, float]:
        vals = [lam.right_limit(x) for lam in self.lambdas]
        return self._fn(vals)

    def left_limit(self, x: ExtReal) -> Union[Fraction, float]:
        vals = [lam.left_limit(x) for lam in self.lambdas]
        return self._fn(vals)

    def get_breakpoints(self) -> List[Fraction]:
        pts = set()
        for lam in self.lambdas:
            pts.update(lam.get_breakpoints())
        return sorted(pts)

    def left_tail_value(self) -> Union[Fraction, float]:
        vals = [lam.left_tail_value() for lam in self.lambdas]
        return self._fn(vals)

    def right_tail_value(self) -> Union[Fraction, float]:
        vals = [lam.right_tail_value() for lam in self.lambdas]
        return self._fn(vals)


# ---------------------------------------------------------------------------
# Paper-native registry
# ---------------------------------------------------------------------------

PAPER_LAMBDAS: dict = {}


def _build_paper_lambdas() -> dict:
    reg = {}
    reg['Lambda_0'] = ConstantLambda(0, name='Lambda_0')
    reg['Lambda_1'] = ConstantLambda(1, name='Lambda_1')
    reg['Lambda_half'] = ConstantLambda(Fraction(1, 2), name='Lambda_half')
    reg['Lambda_quarter'] = ConstantLambda(Fraction(1, 4), name='Lambda_quarter')
    reg['Lambda_3q'] = ConstantLambda(Fraction(3, 4), name='Lambda_3q')

    # Step Lambda: 0.3 on (-inf,0), 0.7 on [0,1), 0.2 on [1,inf)
    reg['Lambda_step'] = PiecewiseConstantLambda(
        [0, 1], [Fraction(3, 10), Fraction(7, 10), Fraction(2, 10)],
        name='Lambda_step'
    )

    # Standard representation: 0.6 on (-inf,0), 0.4 on [0,0.5), 0 on [0.5,inf)
    reg['Lambda_stdrepr'] = PiecewiseConstantLambda(
        [0, Fraction(1, 2)],
        [Fraction(6, 10), Fraction(4, 10), Fraction(0)],
        name='Lambda_stdrepr'
    )

    # Decreasing Lambda: 0.9 on (-inf,0), 0.6 on [0,1), 0.3 on [1,inf)
    reg['Lambda_decreasing'] = PiecewiseConstantLambda(
        [0, 1], [Fraction(9, 10), Fraction(6, 10), Fraction(3, 10)],
        name='Lambda_decreasing'
    )

    # Non-monotone Lambda (for aggregation examples)
    reg['Lambda_nonmono'] = PiecewiseConstantLambda(
        [0, 1, 2],
        [Fraction(1, 2), Fraction(3, 4), Fraction(1, 4), Fraction(1, 2)],
        name='Lambda_nonmono'
    )

    # Example 3.4: Lambda_epsilon with epsilon = 1/2 (right-lsc)
    # Lambda(x) = 1 for x < 0
    # Lambda(0) = 1/2
    # Lambda(x) = x + 1/2 for 0 < x <= 2/5  (linear on (0, 0.4])
    # Lambda(x) = 9/10 for x > 2/5
    reg['Lambda_eps_half'] = GeneralPiecewiseLambda(
        breakpoints=[Fraction(0), Fraction(2, 5)],
        values_at=[Fraction(1, 2), Fraction(9, 10)],
        interval_vals=[Fraction(1), Fraction(1, 2), Fraction(9, 10)],
        name='Lambda_eps_half'
    )
    # Lambda_epsilon for epsilon in (1/2, 1] is NOT right-lsc
    reg['Lambda_eps_1'] = GeneralPiecewiseLambda(
        breakpoints=[Fraction(0), Fraction(2, 5)],
        values_at=[Fraction(1), Fraction(9, 10)],
        interval_vals=[Fraction(1), Fraction(1, 2), Fraction(9, 10)],
        name='Lambda_eps_1'
    )

    # Periodic sine (Example 8.8)
    reg['Lambda_sine'] = PeriodicSineLambda()

    return reg


PAPER_LAMBDAS = _build_paper_lambdas()
