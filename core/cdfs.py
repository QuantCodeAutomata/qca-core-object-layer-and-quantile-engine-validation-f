"""
CDF (cumulative distribution function) representations.

All CDFs F: R -> [0,1] are right-continuous and non-decreasing.
Exact fractions.Fraction arithmetic is used for discrete / step CDFs.
UniformCDF returns Fraction on rational inputs.

# Custom — Context7 found no library equivalent (Lambda-quantile paper)
"""

from fractions import Fraction
from typing import List, Tuple, Union
import math

ExtReal = Union[Fraction, float]


class CDF:
    """Abstract base class for cumulative distribution functions."""

    def __init__(self, name: str = ""):
        self.name = name

    def value(self, x: ExtReal) -> Union[Fraction, float]:
        """Return F(x) = P(X <= x)."""
        raise NotImplementedError

    def get_atoms(self) -> List[Tuple[Fraction, Fraction]]:
        """Return list of (location, mass) pairs for discrete atoms."""
        return []

    def get_breakpoints(self) -> List[Fraction]:
        """Return sorted list of jump / change points of F."""
        raise NotImplementedError

    def left_tail_value(self) -> Union[Fraction, float]:
        """Return lim_{x -> -inf} F(x) = 0 for any proper CDF."""
        return Fraction(0)

    def right_tail_value(self) -> Union[Fraction, float]:
        """Return lim_{x -> +inf} F(x) = 1 for any proper CDF."""
        return Fraction(1)

    def left_limit(self, x: ExtReal) -> Union[Fraction, float]:
        """Return F(x-) = lim_{y -> x-} F(y)."""
        # For step CDFs, left limit is F(x) minus any atom at x.
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"


class DiracCDF(CDF):
    """
    Dirac distribution at c: F_c(x) = 0 for x < c, 1 for x >= c.

    Parameters
    ----------
    c : numeric
        Point mass location, stored as Fraction.
    name : str
    """

    def __init__(self, c, name: str = ""):
        super().__init__(name or f"Dirac_{c}")
        self.c = Fraction(c)

    def value(self, x: ExtReal) -> Fraction:
        if isinstance(x, float) and x == float('-inf'):
            return Fraction(0)
        if isinstance(x, float) and x == float('inf'):
            return Fraction(1)
        return Fraction(1) if Fraction(x) >= self.c else Fraction(0)

    def get_atoms(self) -> List[Tuple[Fraction, Fraction]]:
        return [(self.c, Fraction(1))]

    def get_breakpoints(self) -> List[Fraction]:
        return [self.c]

    def left_limit(self, x: ExtReal) -> Fraction:
        if isinstance(x, float) and x == float('-inf'):
            return Fraction(0)
        return Fraction(0) if Fraction(x) <= self.c else Fraction(1)


class ShiftedBernoulliCDF(CDF):
    """
    Shifted Bernoulli distribution B_{x0, p}.

    F(t) = 0           for t < x0
    F(t) = 1 - p       for x0 <= t < x0 + 1
    F(t) = 1           for t >= x0 + 1

    Models a random variable taking value x0 with probability 1-p
    and x0+1 with probability p.

    Parameters
    ----------
    x0 : numeric
        Left support point, stored as Fraction.
    p : numeric
        Probability of x0+1, in [0,1], stored as Fraction.
    name : str
    """

    def __init__(self, x0, p, name: str = ""):
        super().__init__(name or f"Bernoulli_{x0}_{p}")
        self.x0 = Fraction(x0)
        self.p = Fraction(p)
        assert Fraction(0) <= self.p <= Fraction(1)
        self.x1 = self.x0 + Fraction(1)

    def value(self, t: ExtReal) -> Fraction:
        if isinstance(t, float) and t == float('-inf'):
            return Fraction(0)
        if isinstance(t, float) and t == float('inf'):
            return Fraction(1)
        t = Fraction(t)
        if t < self.x0:
            return Fraction(0)
        if t < self.x1:
            return Fraction(1) - self.p
        return Fraction(1)

    def get_atoms(self) -> List[Tuple[Fraction, Fraction]]:
        atoms = []
        if self.p < Fraction(1):
            atoms.append((self.x0, Fraction(1) - self.p))
        if self.p > Fraction(0):
            atoms.append((self.x1, self.p))
        return atoms

    def get_breakpoints(self) -> List[Fraction]:
        return [self.x0, self.x1]

    def left_limit(self, t: ExtReal) -> Fraction:
        if isinstance(t, float) and t == float('-inf'):
            return Fraction(0)
        t = Fraction(t)
        if t <= self.x0:
            return Fraction(0)
        if t <= self.x1:
            return Fraction(1) - self.p
        return Fraction(1)


class PiecewiseConstantCDF(CDF):
    """
    General right-continuous step CDF.

    Storage convention identical to PiecewiseConstantLambda:
      - values[0]   : F on (-inf, breakpoints[0])    [must be 0]
      - values[i+1] : F on [breakpoints[i], ...)
      - values[-1]  : F on [breakpoints[-1], +inf)   [must be 1]

    Parameters
    ----------
    breakpoints : list of numeric
    values : list of numeric
        n+1 values in [0,1], non-decreasing.
    name : str
    """

    def __init__(self, breakpoints: List, values: List, name: str = ""):
        super().__init__(name)
        assert len(values) == len(breakpoints) + 1
        self.breakpoints = [Fraction(b) for b in sorted(breakpoints)]
        self.values = [Fraction(v) for v in values]
        # Validate non-decreasing
        for i in range(len(self.values) - 1):
            assert self.values[i] <= self.values[i + 1], (
                f"CDF values must be non-decreasing: {self.values}"
            )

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

    def get_atoms(self) -> List[Tuple[Fraction, Fraction]]:
        atoms = []
        for i, bp in enumerate(self.breakpoints):
            jump = self.values[i + 1] - self.values[i]
            if jump > 0:
                atoms.append((bp, jump))
        return atoms

    def get_breakpoints(self) -> List[Fraction]:
        return list(self.breakpoints)

    def left_limit(self, x: ExtReal) -> Fraction:
        if isinstance(x, float) and x == float('-inf'):
            return self.values[0]
        x = Fraction(x)
        for i, bp in enumerate(self.breakpoints):
            if x <= bp:
                return self.values[i]
        return self.values[-1]


class UniformCDF(CDF):
    """
    Uniform distribution on [a, b].

    F(x) = 0           for x < a
    F(x) = (x-a)/(b-a) for a <= x <= b
    F(x) = 1           for x > b

    Uses Fraction arithmetic when x is rational.

    Parameters
    ----------
    a, b : numeric
        Support endpoints; stored as Fraction.
    name : str
    """

    def __init__(self, a=0, b=1, name: str = ""):
        super().__init__(name or f"Uniform_{a}_{b}")
        self.a = Fraction(a)
        self.b = Fraction(b)
        assert self.a < self.b

    def value(self, x: ExtReal) -> Union[Fraction, float]:
        if isinstance(x, float) and x == float('-inf'):
            return Fraction(0)
        if isinstance(x, float) and x == float('inf'):
            return Fraction(1)
        if isinstance(x, float):
            # float arithmetic for non-rational input
            if x < float(self.a):
                return 0.0
            if x > float(self.b):
                return 1.0
            return (x - float(self.a)) / float(self.b - self.a)
        x = Fraction(x)
        if x < self.a:
            return Fraction(0)
        if x > self.b:
            return Fraction(1)
        return (x - self.a) / (self.b - self.a)

    def get_atoms(self) -> List[Tuple[Fraction, Fraction]]:
        return []  # continuous distribution, no atoms

    def get_breakpoints(self) -> List[Fraction]:
        return [self.a, self.b]

    def left_limit(self, x: ExtReal) -> Union[Fraction, float]:
        return self.value(x)  # continuous distribution


class MixtureCDF(CDF):
    """
    Mixture CDF: lambda * cdf1 + (1 - lambda) * cdf2.

    Parameters
    ----------
    cdf1, cdf2 : CDF
    lam : numeric
        Mixture weight in [0,1] for cdf1; stored as Fraction.
    name : str
    """

    def __init__(self, cdf1: CDF, cdf2: CDF, lam, name: str = ""):
        super().__init__(name or f"Mix_{lam}")
        self.cdf1 = cdf1
        self.cdf2 = cdf2
        self.lam = Fraction(lam)
        assert Fraction(0) <= self.lam <= Fraction(1)

    def value(self, x: ExtReal) -> Union[Fraction, float]:
        v1 = self.cdf1.value(x)
        v2 = self.cdf2.value(x)
        return self.lam * v1 + (1 - self.lam) * v2

    def get_atoms(self) -> List[Tuple[Fraction, Fraction]]:
        # Combine atoms from both components
        atom_dict: dict = {}
        for loc, mass in self.cdf1.get_atoms():
            atom_dict[loc] = atom_dict.get(loc, Fraction(0)) + self.lam * mass
        for loc, mass in self.cdf2.get_atoms():
            atom_dict[loc] = atom_dict.get(loc, Fraction(0)) + (1 - self.lam) * mass
        return [(loc, mass) for loc, mass in sorted(atom_dict.items()) if mass > 0]

    def get_breakpoints(self) -> List[Fraction]:
        pts = set(self.cdf1.get_breakpoints()) | set(self.cdf2.get_breakpoints())
        return sorted(pts)

    def left_limit(self, x: ExtReal) -> Union[Fraction, float]:
        v1 = self.cdf1.left_limit(x)
        v2 = self.cdf2.left_limit(x)
        return self.lam * v1 + (1 - self.lam) * v2


# ---------------------------------------------------------------------------
# Paper-native CDF registry
# ---------------------------------------------------------------------------

PAPER_CDFS: dict = {}


def _build_paper_cdfs() -> dict:
    reg = {}
    reg['dirac_0'] = DiracCDF(0, name='dirac_0')
    reg['dirac_1'] = DiracCDF(1, name='dirac_1')
    reg['dirac_neg1'] = DiracCDF(-1, name='dirac_neg1')
    reg['dirac_quarter'] = DiracCDF(Fraction(1, 4), name='dirac_quarter')
    reg['dirac_half'] = DiracCDF(Fraction(1, 2), name='dirac_half')
    reg['dirac_3q'] = DiracCDF(Fraction(3, 4), name='dirac_3q')

    reg['bernoulli_0_half'] = ShiftedBernoulliCDF(0, Fraction(1, 2), name='bernoulli_0_half')
    reg['bernoulli_0_0'] = ShiftedBernoulliCDF(0, Fraction(0), name='bernoulli_0_0')
    reg['bernoulli_0_1'] = ShiftedBernoulliCDF(0, Fraction(1), name='bernoulli_0_1')

    reg['uniform_01'] = UniformCDF(0, 1, name='uniform_01')

    # Simple 2-point CDF: 1/2 at 0, 1 at 1
    reg['two_point'] = PiecewiseConstantCDF(
        [0, 1], [Fraction(0), Fraction(1, 2), Fraction(1)],
        name='two_point'
    )

    # G from Example 3.4: G = 1/2 * 1_{[0,1)} + 1_{[1,inf)}
    # This is B_{0, 1/2} = ShiftedBernoulliCDF(0, 1/2)
    reg['G_ex34'] = ShiftedBernoulliCDF(0, Fraction(1, 2), name='G_ex34')

    return reg


PAPER_CDFS = _build_paper_cdfs()
