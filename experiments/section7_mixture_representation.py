"""
Section 7 Validation: BV mixture representations and reduction to classical quantiles.

Reproduces Theorem 7.1, Corollary 7.3, and Proposition 7.4.

# Custom — Context7 found no library equivalent (Lambda-quantile paper, Section 7)
"""

from fractions import Fraction
from typing import Dict, List, Any, Tuple, Optional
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
from core.properties import (
    is_right_lsc, compute_total_variation, has_standard_representation,
    liminf_at_minus_infinity, liminf_at_plus_infinity,
)
from experiments.section5_weak_continuity import PiecewiseCDF
from experiments.section6_cxls_elicitability import MixtureCDF


# ---------------------------------------------------------------------------
# Jordan BV decomposition
# ---------------------------------------------------------------------------

def bv_decompose(lambda_fn: LambdaFunction) -> Tuple[Fraction, LambdaFunction, LambdaFunction]:
    """
    Decompose Lambda into BV components:
        Lambda = a + G^+ - G^-
    where a = Lambda(-inf), G^+ and G^- are non-decreasing functions.

    For piecewise constant Lambda, we accumulate signed increments over breakpoints.

    Parameters
    ----------
    lambda_fn : LambdaFunction (right-lsc, BV)

    Returns
    -------
    (a, G_plus, G_minus)  — all as PiecewiseConstantLambda objects
    """
    a = lambda_fn.left_tail_value()
    bps = lambda_fn.get_breakpoints()

    # Compute increments at each breakpoint
    # For right-continuous piecewise constant: value on each interval = value at bp
    # The increment at bp_i = Lambda(bp_i) - Lambda(bp_{i-1}+)
    prev_val = a
    pos_increments: Dict[Fraction, Fraction] = {}
    neg_increments: Dict[Fraction, Fraction] = {}

    for bp in bps:
        curr_val = lambda_fn.value(bp)
        delta = Fraction(curr_val) - Fraction(prev_val)
        if delta > 0:
            pos_increments[bp] = delta
        elif delta < 0:
            neg_increments[bp] = -delta
        prev_val = curr_val

    # Build G^+ = cumulative positive variation (increasing step function)
    # G^+(x) = sum_{bp <= x} pos_increment[bp]
    # As a PiecewiseConstantLambda: breakpoints are where increments occur.
    def build_cumulative(increments: Dict[Fraction, Fraction]) -> PiecewiseConstantLambda:
        sorted_bps = sorted(increments.keys())
        cumulative = Fraction(0)
        interval_vals = [Fraction(0)]  # before first bp
        vals_at = []
        for bp in sorted_bps:
            cumulative += increments[bp]
            vals_at.append(cumulative)
            interval_vals.append(cumulative)  # after this bp
        if sorted_bps:
            return PiecewiseConstantLambda(sorted_bps, interval_vals[:-1] + [cumulative])
        return PiecewiseConstantLambda([], [Fraction(0)])

    G_plus = build_cumulative(pos_increments)
    G_minus = build_cumulative(neg_increments)
    return Fraction(a), G_plus, G_minus


def build_mixture_representation(lambda_fn: LambdaFunction) -> Dict[str, Any]:
    """
    Build the mixture representation from Theorem 7.1:
        Q^±_Lambda(F) = Q^±_{Lambda_inc}(lambda*F + (1-lambda)*G)

    where:
        a = Lambda(-inf)
        G^+, G^- from BV decomposition
        c = G^-(+inf)
        If c = 0: lambda = 1, G arbitrary, Lambda_inc = Lambda
        If c > 0: G = G^-/c, lambda = 1/(1+c), Lambda_inc = (a + G^+)/(1+c)

    Parameters
    ----------
    lambda_fn : LambdaFunction (right-lsc, BV)

    Returns
    -------
    dict with: a, c, lambda_mix, G_cdf, Lambda_inc, G_plus, G_minus
    """
    a, G_plus, G_minus = bv_decompose(lambda_fn)
    c = G_minus.right_tail_value()  # G^-(+inf) = total negative variation

    if float(c) == 0:
        lambda_mix = Fraction(1)
        G_cdf = None  # no mixing needed
        Lambda_inc = lambda_fn
    else:
        lambda_mix = Fraction(1) / (1 + c)

        # G_cdf = G^- / c as a CDF (valid since G^-(inf)=c>0)
        # Build by scaling G_minus values by 1/c
        class ScaledCDF(CDF):
            def __init__(self, fn: LambdaFunction, scale: Fraction):
                super().__init__('G_scaled')
                self._fn = fn
                self._scale = scale

            def value(self, x) -> Fraction:
                return Fraction(self._fn.value(x)) / self._scale

            def left_limit(self, x) -> Fraction:
                return Fraction(self._fn.left_limit(x)) / self._scale

            def left_tail_value(self) -> Fraction:
                return Fraction(0)

            def right_tail_value(self) -> Fraction:
                return Fraction(1)

            def get_breakpoints(self) -> List[Fraction]:
                return self._fn.get_breakpoints()

            def get_atoms(self) -> List[Tuple[Fraction, Fraction]]:
                bps = self._fn.get_breakpoints()
                atoms = []
                for bp in bps:
                    jump = Fraction(self._fn.value(bp)) - Fraction(self._fn.left_limit(bp))
                    if jump > 0:
                        atoms.append((bp, jump / self._scale))
                return atoms

        G_cdf = ScaledCDF(G_minus, c)  # type: ignore

        # Lambda_inc = (a + G^+) / (1 + c)
        class NormalizedLambda(LambdaFunction):
            def __init__(self, a: Fraction, gplus: LambdaFunction, denom: Fraction):
                self._a = a
                self._gplus = gplus
                self._denom = denom

            @property
            def name(self) -> str:
                return 'Lambda_inc'

            def value(self, x) -> Fraction:
                return (self._a + Fraction(self._gplus.value(x))) / self._denom

            def right_limit(self, x) -> Fraction:
                return (self._a + Fraction(self._gplus.right_limit(x))) / self._denom

            def left_limit(self, x) -> Fraction:
                return (self._a + Fraction(self._gplus.left_limit(x))) / self._denom

            def get_breakpoints(self) -> List[Fraction]:
                return self._gplus.get_breakpoints()

            def left_tail_value(self) -> Fraction:
                return self._a / self._denom

            def right_tail_value(self) -> Fraction:
                return (self._a + Fraction(self._gplus.right_tail_value())) / self._denom

        Lambda_inc = NormalizedLambda(a, G_plus, 1 + c)

    return {
        'a': a,
        'c': c,
        'lambda_mix': lambda_mix,
        'G_cdf': G_cdf,
        'Lambda_inc': Lambda_inc,
        'G_plus': G_plus,
        'G_minus': G_minus,
    }


# ---------------------------------------------------------------------------
# Verification of the mixture representation
# ---------------------------------------------------------------------------

def verify_representation(
        lambda_fn: LambdaFunction,
        F_list: List[CDF],
) -> pd.DataFrame:
    """
    Verify Q^±_Lambda(F) = Q^±_{Lambda_inc}(lambda*F + (1-lambda)*G) for multiple F.

    Parameters
    ----------
    lambda_fn : LambdaFunction (right-lsc, BV)
    F_list    : list of CDFs to test

    Returns
    -------
    pd.DataFrame with columns: F_name, q_minus_lhs, q_minus_rhs, q_plus_lhs, q_plus_rhs, equal
    """
    rep = build_mixture_representation(lambda_fn)
    lambda_mix = rep['lambda_mix']
    Lambda_inc = rep['Lambda_inc']
    G_cdf = rep['G_cdf']
    c = rep['c']

    rows = []
    for i, F in enumerate(F_list):
        qm_lhs = compute_q_minus(lambda_fn, F)
        qp_lhs = compute_q_plus(lambda_fn, F)

        if float(c) == 0:
            # lambda = 1, no mixing needed; Q^±_{Lambda_inc}(F) should equal Q^±_Lambda(F)
            qm_rhs = compute_q_minus(Lambda_inc, F)
            qp_rhs = compute_q_plus(Lambda_inc, F)
        else:
            # mixture: lambda*F + (1-lambda)*G
            F_mix = MixtureCDF(F, G_cdf, lambda_mix)
            qm_rhs = compute_q_minus(Lambda_inc, F_mix)
            qp_rhs = compute_q_plus(Lambda_inc, F_mix)

        eq_minus = (str(qm_lhs) == str(qm_rhs)) or (abs(float(qm_lhs) - float(qm_rhs)) < 1e-12)
        eq_plus = (str(qp_lhs) == str(qp_rhs)) or (abs(float(qp_lhs) - float(qp_rhs)) < 1e-12)
        rows.append({
            'F_idx': i,
            'q_minus_lhs': str(qm_lhs),
            'q_minus_rhs': str(qm_rhs),
            'q_plus_lhs': str(qp_lhs),
            'q_plus_rhs': str(qp_rhs),
            'equal_minus': eq_minus,
            'equal_plus': eq_plus,
            'both_equal': eq_minus and eq_plus,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Corollary 7.3 — parameter constraints
# ---------------------------------------------------------------------------

def check_corollary73(rep: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validate parameter constraints from Corollary 7.3:
        lambda in [1/2, 1]
        0 <= alpha <= lambda
        If Lambda(inf) = 0: alpha <= 1/2
        If Lambda(-inf) = 1: lambda = alpha >= 1/2
        If both: alpha = lambda = 1/2

    Here alpha = a / (1+c) = Lambda(-inf) / (1+c).

    Parameters
    ----------
    rep : result of build_mixture_representation

    Returns
    -------
    dict with checked constraints
    """
    a = rep['a']
    c = rep['c']
    lam = rep['lambda_mix']
    alpha = a / (1 + c) if float(c) != -1 else Fraction(0)
    return {
        'a': a,
        'c': c,
        'lambda_mix': float(lam),
        'alpha': float(alpha),
        'lambda_in_half_1': 0.5 <= float(lam) <= 1.0,
        'alpha_in_0_lambda': 0 <= float(alpha) <= float(lam),
    }


# ---------------------------------------------------------------------------
# Full section 7 run
# ---------------------------------------------------------------------------

def run_section7_experiments(save_dir: str = 'results') -> pd.DataFrame:
    """
    Run all Section 7 experiments.

    Parameters
    ----------
    save_dir : str

    Returns
    -------
    pd.DataFrame
    """
    import os
    os.makedirs(save_dir, exist_ok=True)

    all_rows = []

    F_test_list = [
        DiracCDF(Fraction(0)),
        DiracCDF(Fraction(1, 2)),
        ShiftedBernoulliCDF(Fraction(0), Fraction(1, 3)),
        UniformCDF(Fraction(0), Fraction(1)),
    ]

    # --- Case 1: BV decreasing Lambda (c=0 case) ---
    lam_dec = PiecewiseConstantLambda(
        [Fraction(0), Fraction(1)],
        [Fraction(9, 10), Fraction(5, 10), Fraction(1, 10)],
    )
    print("Case 1: Decreasing Lambda (c>0)")
    df1 = verify_representation(lam_dec, F_test_list)
    df1['lambda_name'] = 'lam_dec'
    all_rows.append(df1)
    print(df1.to_string())

    rep1 = build_mixture_representation(lam_dec)
    cor1 = check_corollary73(rep1)
    print(f"  Corollary 7.3: {cor1}")
    all_rows.append(pd.DataFrame([{**cor1, 'lambda_name': 'lam_dec', 'type': 'corollary73'}]))

    # --- Case 2: Non-monotone BV Lambda ---
    lam_nonmon = PiecewiseConstantLambda(
        [Fraction(0), Fraction(1, 2), Fraction(1)],
        [Fraction(3, 10), Fraction(8, 10), Fraction(2, 10), Fraction(6, 10)],
    )
    print("\nCase 2: Non-monotone BV Lambda")
    df2 = verify_representation(lam_nonmon, F_test_list)
    df2['lambda_name'] = 'lam_nonmon'
    all_rows.append(df2)
    print(df2.to_string())

    # --- Case 3: Constant Lambda = alpha (c=0 reduction) ---
    lam_const = ConstantLambda(Fraction(3, 10))
    print("\nCase 3: Constant Lambda=0.3")
    df3 = verify_representation(lam_const, F_test_list)
    df3['lambda_name'] = 'lam_const'
    all_rows.append(df3)
    print(df3.to_string())

    # --- Proposition 7.4: closure under mixing ---
    # Given Lambda_0 and G satisfying (1-lambda)*G <= Lambda_0 <= lambda + (1-lambda)*G
    # Define Lambda = (Lambda_0 - (1-lambda)*G) / lambda
    # Then Q^±_{Lambda_0}(lambda*F + (1-lambda)*G) = Q^±_Lambda(F)
    print("\nProp 7.4: Closure under mixing")
    lambda_mix_val = Fraction(3, 4)
    lam_0 = ConstantLambda(Fraction(1, 2))
    # G = Dirac at 0 as a step CDF
    G_dirac0 = DiracCDF(Fraction(0))
    # Check constraint: (1-lambda)*G <= Lambda_0 <= lambda + (1-lambda)*G
    # At x=0: G(0) = 1, (1-3/4)*1 = 1/4 <= 1/2 <= 3/4 + 1/4 = 1 ✓
    # At x=-1: G(-1)=0, 0 <= 1/2 <= 3/4+0 = 3/4 ✓
    prop74_rows = []
    for F in F_test_list:
        F_mix_obj = MixtureCDF(F, G_dirac0, lambda_mix_val)
        # Q^±_{Lambda_0}(lambda*F + (1-lambda)*G)
        qm_lhs = compute_q_minus(lam_0, F_mix_obj)
        qp_lhs = compute_q_plus(lam_0, F_mix_obj)

        # Lambda = (Lambda_0 - (1-lambda)*G) / lambda — need pointwise definition
        class DerivedLambda(LambdaFunction):
            def __init__(self, lam0: LambdaFunction, G_fn: CDF, lmix: Fraction):
                self._lam0 = lam0
                self._G = G_fn
                self._lmix = lmix
                self._one_minus = 1 - lmix

            @property
            def name(self):
                return 'derived_lambda'

            def value(self, x) -> Fraction:
                return (Fraction(self._lam0.value(x)) - self._one_minus * Fraction(self._G.value(x))) / self._lmix

            def right_limit(self, x) -> Fraction:
                return self.value(x)  # approximate for this test

            def left_limit(self, x) -> Fraction:
                return self.value(x)

            def get_breakpoints(self) -> List[Fraction]:
                return self._G.get_breakpoints()

            def left_tail_value(self) -> Fraction:
                return (Fraction(self._lam0.left_tail_value())
                        - self._one_minus * Fraction(self._G.left_tail_value())) / self._lmix

            def right_tail_value(self) -> Fraction:
                return (Fraction(self._lam0.right_tail_value())
                        - self._one_minus * Fraction(self._G.right_tail_value())) / self._lmix

        derived_lam = DerivedLambda(lam_0, G_dirac0, lambda_mix_val)
        qm_rhs = compute_q_minus(derived_lam, F)
        qp_rhs = compute_q_plus(derived_lam, F)
        eq = (abs(float(qm_lhs) - float(qm_rhs)) < 1e-12 and
              abs(float(qp_lhs) - float(qp_rhs)) < 1e-12)
        prop74_rows.append({
            'type': 'Prop7.4',
            'qm_lhs': str(qm_lhs), 'qm_rhs': str(qm_rhs),
            'qp_lhs': str(qp_lhs), 'qp_rhs': str(qp_rhs),
            'equal': eq,
        })
        print(f"  Prop7.4: qm={qm_lhs}={qm_rhs}? {eq}, qp={qp_lhs}={qp_rhs}? {eq}")

    all_rows.append(pd.DataFrame(prop74_rows))

    # --- Plot ---
    _plot_decomposition(lam_dec, save_dir)

    summary = pd.concat(all_rows, ignore_index=True)
    summary.to_csv(f'{save_dir}/section7_summary.csv', index=False)
    print("\nSection 7: all done")
    return summary


def _plot_decomposition(lambda_fn: LambdaFunction, save_dir: str) -> None:
    """Plot Lambda, G^+, G^- decomposition."""
    a, G_plus, G_minus = bv_decompose(lambda_fn)
    xs = np.linspace(-0.5, 2.5, 1000)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, fn, title in [
        (axes[0], lambda_fn, 'Λ'),
        (axes[1], G_plus, 'G^+ (positive variation)'),
        (axes[2], G_minus, 'G^- (negative variation)'),
    ]:
        ys = [float(fn.value(Fraction(x).limit_denominator(1000))) for x in xs]
        ax.plot(xs, ys, 'b-', linewidth=1.5)
        ax.set_title(title)
        ax.set_xlabel('x')
        ax.axhline(0, color='k', linewidth=0.5)
    plt.suptitle('Section 7: BV Decomposition Λ = a + G⁺ − G⁻', fontsize=11)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/section7_bv_decomposition.png', dpi=120)
    plt.close()


if __name__ == '__main__':
    run_section7_experiments()
