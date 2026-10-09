"""
Section 8 Validation: Ordinal covariance groups, invariance groups, and
signed-measure characterization.

Reproduces Theorem 8.7, Theorem 8.10, Example 8.6, and Example 8.8.

# Custom — Context7 found no library equivalent (Lambda-quantile paper, Section 8)
"""

from fractions import Fraction
from typing import Dict, List, Any, Callable, Tuple, Optional
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from core.functions import (
    ConstantLambda, PiecewiseConstantLambda, GeneralPiecewiseLambda,
    LambdaFunction, PeriodicSineLambda,
)
from core.cdfs import DiracCDF, ShiftedBernoulliCDF, UniformCDF, CDF
from core.quantiles import compute_q_minus, compute_q_plus
from core.properties import is_right_lsc

# SineLambda: module-level alias for PeriodicSineLambda (Example 8.8)
# Lambda(x) = 1/2 + (1/3)*sin(2*pi*x)
SineLambda = PeriodicSineLambda


# ---------------------------------------------------------------------------
# Transformation class
# ---------------------------------------------------------------------------

class Transformation:
    """
    Strictly increasing continuous bijection g: R -> R.
    Represented by a Python callable with inverse.
    """

    def __init__(self,
                 g_fn: Callable[[float], float],
                 g_inv_fn: Callable[[float], float],
                 name: str):
        self._g = g_fn
        self._g_inv = g_inv_fn
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def g(self, x: float) -> float:
        return self._g(x)

    def g_inv(self, x: float) -> float:
        return self._g_inv(x)

    def g_frac(self, x: Fraction) -> float:
        return self._g(float(x))

    def g_inv_frac(self, x: Fraction) -> float:
        return self._g_inv(float(x))


def identity_transform() -> Transformation:
    return Transformation(lambda x: x, lambda x: x, 'id')


def affine_transform(a: float, b: float) -> Transformation:
    """x -> a*x + b with a > 0."""
    return Transformation(
        lambda x: a * x + b,
        lambda y: (y - b) / a,
        f'x->{a}*x+{b}'
    )


def translation(k: float) -> Transformation:
    return Transformation(lambda x: x + k, lambda y: y - k, f'x->x+{k}')


def nonlinear_monotone(s: float = 0.1) -> Transformation:
    """x -> x + s*x^3."""
    import numpy as np
    from scipy.optimize import brentq

    def g(x):
        return x + s * x ** 3

    def g_inv(y):
        if abs(y) < 1e-10:
            return 0.0
        try:
            return brentq(lambda x: g(x) - y, -1e6, 1e6)
        except Exception:
            return y  # fallback

    return Transformation(g, g_inv, f'x->x+{s}*x^3')


# ---------------------------------------------------------------------------
# Transformed CDF
# ---------------------------------------------------------------------------

class TransformedCDF(CDF):
    """F ∘ g^{-1}: the CDF of g(X) if X ~ F."""

    def __init__(self, F: CDF, g: Transformation):
        super().__init__(f'Transformed_{g.name}')
        self._F = F
        self._g = g

    def value(self, x) -> Fraction:
        # (F ∘ g^{-1})(x) = F(g^{-1}(x))
        x_inv = Fraction(self._g.g_inv_frac(Fraction(x))).limit_denominator(10 ** 9)
        return self._F.value(x_inv)

    def left_tail_value(self) -> Fraction:
        return self._F.left_tail_value()

    def right_tail_value(self) -> Fraction:
        return self._F.right_tail_value()

    def get_breakpoints(self) -> List[Fraction]:
        # Map breakpoints of F through g
        bps_F = self._F.get_breakpoints()
        bps_mapped = [
            Fraction(self._g.g_frac(bp)).limit_denominator(10 ** 9)
            for bp in bps_F
        ]
        return sorted(bps_mapped)

    def get_atoms(self) -> List[Tuple[Fraction, Fraction]]:
        """Atoms of F ∘ g^{-1} sit at g(loc) for each atom (loc, mass) of F."""
        return [
            (Fraction(self._g.g_frac(loc)).limit_denominator(10 ** 9), mass)
            for loc, mass in sorted(self._F.get_atoms())
        ]

    def left_limit(self, x) -> Fraction:
        """
        Left limit (F ∘ g^{-1})(x-).

        Since g is strictly increasing and continuous, g^{-1} is also continuous,
        so (F ∘ g^{-1})(x-) = F.left_limit(g^{-1}(x)).
        """
        x_inv = Fraction(self._g.g_inv_frac(Fraction(x))).limit_denominator(10 ** 9)
        return Fraction(self._F.left_limit(x_inv))


# ---------------------------------------------------------------------------
# Invariance and covariance checks
# ---------------------------------------------------------------------------

def lambda_invariant(lambda_fn: LambdaFunction,
                     g: Transformation,
                     test_points: List[Fraction],
                     tol: float = 1e-10) -> bool:
    """
    Check if Lambda ∘ g = Lambda pointwise:
        Lambda(g(x)) == Lambda(x) for all x in test_points.

    Parameters
    ----------
    lambda_fn    : LambdaFunction
    g            : Transformation
    test_points  : points to check
    tol          : numerical tolerance

    Returns
    -------
    bool
    """
    for x in test_points:
        gx = Fraction(g.g_frac(x)).limit_denominator(10 ** 9)
        lam_gx = float(lambda_fn.value(gx))
        lam_x = float(lambda_fn.value(x))
        if abs(lam_gx - lam_x) > tol:
            return False
    return True


def covariance_test(
        lambda_fn: LambdaFunction,
        F: CDF,
        g: Transformation,
        expected_covariant: bool,
) -> Dict[str, Any]:
    """
    Test ordinal covariance:
        Q^-_Lambda(F ∘ g^{-1}) = g(Q^-_Lambda(F)).

    Parameters
    ----------
    lambda_fn          : LambdaFunction
    F                  : CDF
    g                  : Transformation
    expected_covariant : True if paper predicts covariance

    Returns
    -------
    dict
    """
    qm_F = compute_q_minus(lambda_fn, F)
    F_transformed = TransformedCDF(F, g)
    qm_Fg = compute_q_minus(lambda_fn, F_transformed)
    g_qm_F = float('nan')
    if qm_F not in (float('inf'), float('-inf')):
        g_qm_F = g.g_frac(qm_F)

    covariant = abs(float(qm_Fg) - g_qm_F) < 1e-9 if not math.isnan(g_qm_F) else False
    return {
        'g': g.name,
        'q_minus_F': qm_F,
        'q_minus_Fg': qm_Fg,
        'g_q_minus_F': g_qm_F,
        'covariant': covariant,
        'expected_covariant': expected_covariant,
        'theorem_consistent': (covariant == expected_covariant),
    }


# ---------------------------------------------------------------------------
# Signed measure
# ---------------------------------------------------------------------------

def signed_measure_from_lambda(lambda_fn: LambdaFunction) -> Dict[Fraction, Fraction]:
    """
    Build the signed measure mu_Lambda via:
        mu_Lambda((-inf, x]) = Lambda(x) - Lambda(-inf)

    For right-continuous BV piecewise constant Lambda, this is a finite
    signed atomic measure on the breakpoints (jump points).

    Returns dict { x -> mu_Lambda({x}) } for atomic measure.

    Parameters
    ----------
    lambda_fn : LambdaFunction (right-continuous BV)

    Returns
    -------
    dict of atoms and their masses
    """
    a = lambda_fn.left_tail_value()
    bps = lambda_fn.get_breakpoints()
    prev = a
    atoms = {}
    for bp in bps:
        curr = lambda_fn.value(bp)
        jump = Fraction(curr) - Fraction(prev)
        if jump != 0:
            atoms[bp] = jump
        prev = curr
    return atoms


def support_of_signed_measure(atoms: Dict[Fraction, Fraction]) -> List[Fraction]:
    """Return support (non-zero atoms) of the signed measure."""
    return [x for x, mass in atoms.items() if abs(float(mass)) > 1e-14]


# ---------------------------------------------------------------------------
# Full section 8 run
# ---------------------------------------------------------------------------

def run_section8_experiments(save_dir: str = 'results') -> pd.DataFrame:
    """
    Run all Section 8 experiments.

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
    test_pts = [Fraction(k, 4) for k in range(-8, 9)]

    F_test = DiracCDF(Fraction(0))
    F_bern = ShiftedBernoulliCDF(Fraction(0), Fraction(1, 3))

    # =========================================================
    # Archetype 1: Constant Lambda → full group S (all g covariant)
    # =========================================================
    lam_const = ConstantLambda(Fraction(1, 2))
    transforms_test = [
        identity_transform(),
        affine_transform(2.0, 1.0),
        affine_transform(0.5, -1.0),
        translation(3.0),
        translation(-2.0),
    ]
    print("\n=== Archetype 1: Constant Lambda (full group) ===")
    for g in transforms_test:
        inv = lambda_invariant(lam_const, g, test_pts)
        cov = covariance_test(lam_const, F_test, g, expected_covariant=True)
        cov2 = covariance_test(lam_const, F_bern, g, expected_covariant=True)
        print(f"  g={g.name}: invariant={inv}, cov(Dirac)={cov['theorem_consistent']}, "
              f"cov(Bern)={cov2['theorem_consistent']}")
        rows.append({**cov, 'archetype': 'constant', 'lambda': 'Lambda=1/2'})
        rows.append({**cov2, 'archetype': 'constant', 'lambda': 'Lambda=1/2', 'F': 'Bernoulli'})

    # =========================================================
    # Archetype 2: Strictly monotone Lambda → trivial group {id}
    # =========================================================
    lam_strict = PiecewiseConstantLambda(
        [Fraction(0), Fraction(1, 2), Fraction(1)],
        [Fraction(9, 10), Fraction(6, 10), Fraction(3, 10), Fraction(1, 10)],
    )
    print("\n=== Archetype 2: Strictly decreasing Lambda (trivial group) ===")
    for g in transforms_test:
        inv = lambda_invariant(lam_strict, g, test_pts)
        expected_cov = (g.name == 'id')  # only identity covariant
        cov = covariance_test(lam_strict, F_test, g, expected_covariant=expected_cov)
        print(f"  g={g.name}: invariant={inv}, covariant={cov['covariant']}, expected={expected_cov}")
        rows.append({**cov, 'archetype': 'strictly_monotone'})

    # =========================================================
    # Archetype 3: Multilevel step Lambda → stabilizer of jump set
    # =========================================================
    # Lambda: 0.8 on (-inf,0), 0.4 on [0,2), 0.1 on [2, inf)
    # Jump set (supp of mu) = {0, 2}
    # g in G(Lambda) iff g fixes {0, 2} pointwise.
    lam_step = PiecewiseConstantLambda(
        [Fraction(0), Fraction(2)],
        [Fraction(8, 10), Fraction(4, 10), Fraction(1, 10)],
    )
    mu = signed_measure_from_lambda(lam_step)
    supp = support_of_signed_measure(mu)
    print(f"\n=== Archetype 3: Multilevel step Lambda — support={supp} ===")

    # Translation by 0 (identity): should work
    g_id = identity_transform()
    g_t1 = translation(1.0)   # shifts {0,2} to {1,3} → fails
    g_t2 = translation(2.0)   # shifts {0,2} to {2,4} → fails

    for g, exp_cov in [(g_id, True), (g_t1, False), (g_t2, False)]:
        inv = lambda_invariant(lam_step, g, test_pts)
        cov = covariance_test(lam_step, F_test, g, expected_covariant=exp_cov)
        print(f"  g={g.name}: invariant={inv}, covariant={cov['covariant']}, expected={exp_cov}")
        rows.append({**cov, 'archetype': 'multilevel_step'})

    # =========================================================
    # Example 8.8: Lambda(x) = 1/2 + (1/3)*sin(2*pi*x)
    # Integer translations preserve Lambda; non-integer shifts do not.
    # =========================================================
    lam_sine = SineLambda()  # Lambda(x) = 1/2 + (1/3)*sin(2*pi*x)

    # Dense test points for the sine Lambda
    sine_test_pts = [Fraction(k, 10) for k in range(-20, 21)]

    print("\n=== Example 8.8: Sine Lambda ===")
    for k_int in [0, 1, 2, -1]:
        g = translation(float(k_int))
        inv = lambda_invariant(lam_sine, g, sine_test_pts)
        expected = True  # integer translations preserve sin(2*pi*(x+k)) = sin(2*pi*x)
        print(f"  Integer translation k={k_int}: invariant={inv} (expected True)")
        rows.append({
            'archetype': 'sine_ex88',
            'g': g.name,
            'invariant': inv,
            'expected_invariant': expected,
            'theorem_consistent': (inv == expected),
        })

    for k_nonint in [0.5, 0.3, 1 / 3]:
        g = translation(k_nonint)
        inv = lambda_invariant(lam_sine, g, sine_test_pts)
        expected = False
        print(f"  Non-integer translation k={k_nonint}: invariant={inv} (expected False)")
        rows.append({
            'archetype': 'sine_ex88',
            'g': g.name,
            'invariant': inv,
            'expected_invariant': expected,
            'theorem_consistent': (inv == expected),
        })

    # --- Plots ---
    _plot_sine_lambda(save_dir)
    _plot_step_lambda_support(lam_step, supp, save_dir)

    summary = pd.DataFrame(rows)
    summary.to_csv(f'{save_dir}/section8_summary.csv', index=False)
    print("\nSection 8 summary (selected rows):")
    cols_show = [c for c in ['archetype', 'g', 'covariant', 'expected_covariant',
                              'theorem_consistent', 'invariant'] if c in summary.columns]
    print(summary[cols_show].to_string())
    return summary


def _plot_sine_lambda(save_dir: str) -> None:
    """Plot Example 8.8 Lambda(x) = 1/2 + 1/3 * sin(2*pi*x)."""
    xs = np.linspace(-3, 3, 1000)
    ys = 0.5 + (1 / 3) * np.sin(2 * np.pi * xs)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(xs, ys, 'b-', linewidth=1.5)
    ax.axhline(0.5, color='k', linestyle='--', alpha=0.4, label='mean=0.5')
    for k in range(-3, 4):
        ax.axvline(k, color='r', linestyle=':', alpha=0.3)
    ax.set_title('Example 8.8: Λ(x) = 1/2 + (1/3)sin(2πx)  [integer translations preserve Λ]')
    ax.set_xlabel('x')
    ax.set_ylabel('Λ(x)')
    ax.legend()
    plt.tight_layout()
    plt.savefig(f'{save_dir}/section8_sine_lambda.png', dpi=120)
    plt.close()


def _plot_step_lambda_support(lambda_fn: LambdaFunction,
                               supp: List[Fraction],
                               save_dir: str) -> None:
    """Plot step Lambda with marked support of signed measure."""
    xs = np.linspace(-1.5, 3.5, 1000)
    ys = [float(lambda_fn.value(Fraction(x).limit_denominator(1000))) for x in xs]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.step(xs, ys, where='post', color='blue', linewidth=1.5, label='Λ')
    for s in supp:
        ax.axvline(float(s), color='red', linestyle='--', alpha=0.6, label=f'supp: x={s}')
    ax.set_title('Section 8: Multilevel Step Λ — support of signed measure μ_Λ')
    ax.set_xlabel('x')
    ax.legend()
    ax.set_ylim(-0.05, 1.05)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/section8_step_lambda_support.png', dpi=120)
    plt.close()


if __name__ == '__main__':
    run_section8_experiments()
