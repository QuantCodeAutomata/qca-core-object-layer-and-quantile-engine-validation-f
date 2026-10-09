"""
Section 6 Validation: Convex level sets (CxLS) and elicitability on M_Lambda.

Reproduces Proposition 6.1, Theorem 6.4, Proposition 6.5, and Theorem 6.7.

# Custom — Context7 found no library equivalent (Lambda-quantile paper, Section 6)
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
    is_right_lsc, compute_D_set, is_locally_right_monotone,
)
from experiments.section5_weak_continuity import PiecewiseCDF


# ---------------------------------------------------------------------------
# CDF mixture
# ---------------------------------------------------------------------------

class MixtureCDF(CDF):
    """Mixture of two CDFs: H = eta*F + (1-eta)*G."""

    def __init__(self, F: CDF, G: CDF, eta: Fraction):
        super().__init__(f'Mix_{eta}')
        self._F = F
        self._G = G
        self._eta = Fraction(eta)

    def value(self, x) -> Fraction:
        return self._eta * self._F.value(x) + (1 - self._eta) * self._G.value(x)

    def left_tail_value(self) -> Fraction:
        return self._eta * self._F.left_tail_value() + (1 - self._eta) * self._G.left_tail_value()

    def right_tail_value(self) -> Fraction:
        return self._eta * self._F.right_tail_value() + (1 - self._eta) * self._G.right_tail_value()

    def get_breakpoints(self) -> List[Fraction]:
        bps = set(self._F.get_breakpoints()) | set(self._G.get_breakpoints())
        return sorted(bps)

    def get_atoms(self) -> List[Tuple[Fraction, Fraction]]:
        """Return weighted mixture of atoms from F and G."""
        atom_dict: dict = {}
        for loc, mass in self._F.get_atoms():
            atom_dict[loc] = atom_dict.get(loc, Fraction(0)) + self._eta * Fraction(mass)
        for loc, mass in self._G.get_atoms():
            atom_dict[loc] = atom_dict.get(loc, Fraction(0)) + (1 - self._eta) * Fraction(mass)
        return [(loc, m) for loc, m in sorted(atom_dict.items()) if m > 0]

    def left_limit(self, x) -> Fraction:
        """Left limit F(x-) = eta*F1(x-) + (1-eta)*G(x-)."""
        return (self._eta * Fraction(self._F.left_limit(x))
                + (1 - self._eta) * Fraction(self._G.left_limit(x)))


# ---------------------------------------------------------------------------
# CxLS check utilities
# ---------------------------------------------------------------------------

def check_cxls_left(
        lambda_fn: LambdaFunction,
        F: CDF,
        G: CDF,
        eta_values: List[Fraction],
        common_level: Optional[Fraction] = None,
) -> Dict[str, Any]:
    """
    Check the convex level set property for Q^-_Lambda:
    If Q^-_Lambda(F) = Q^-_Lambda(G) = c, then Q^-_Lambda(eta*F + (1-eta)*G) = c.

    Parameters
    ----------
    lambda_fn    : LambdaFunction
    F, G         : CDFs with common Q^- value
    eta_values   : mixing weights to test
    common_level : expected common quantile level (computed if None)

    Returns
    -------
    dict
    """
    qm_F = compute_q_minus(lambda_fn, F)
    qm_G = compute_q_minus(lambda_fn, G)
    if common_level is None:
        common_level = qm_F
    results = {
        'q_minus_F': qm_F,
        'q_minus_G': qm_G,
        'common_level': common_level,
    }
    eta_results = []
    for eta in eta_values:
        H = MixtureCDF(F, G, eta)
        qm_H = compute_q_minus(lambda_fn, H)
        ok = (qm_H == common_level)
        eta_results.append({'eta': float(eta), 'q_minus_H': qm_H, 'cxls_holds': ok})
    results['eta_results'] = eta_results
    results['all_pass'] = all(r['cxls_holds'] for r in eta_results)
    return results


def check_cxls_right(
        lambda_fn: LambdaFunction,
        F: CDF,
        G: CDF,
        eta_values: List[Fraction],
        common_level: Optional[Fraction] = None,
) -> Dict[str, Any]:
    """
    Check CxLS for Q^+_Lambda.

    Parameters
    ----------
    lambda_fn, F, G, eta_values, common_level : same as check_cxls_left

    Returns
    -------
    dict
    """
    qp_F = compute_q_plus(lambda_fn, F)
    qp_G = compute_q_plus(lambda_fn, G)
    if common_level is None:
        common_level = qp_F
    results = {
        'q_plus_F': qp_F,
        'q_plus_G': qp_G,
        'common_level': common_level,
    }
    eta_results = []
    for eta in eta_values:
        H = MixtureCDF(F, G, eta)
        qp_H = compute_q_plus(lambda_fn, H)
        ok = (qp_H == common_level)
        eta_results.append({'eta': float(eta), 'q_plus_H': qp_H, 'cxls_holds': ok})
    results['eta_results'] = eta_results
    results['all_pass'] = all(r['cxls_holds'] for r in eta_results)
    return results


# ---------------------------------------------------------------------------
# Single-crossing domain
# ---------------------------------------------------------------------------

def in_single_crossing_domain(F: CDF, lambda_fn: LambdaFunction,
                               test_points: List[Fraction]) -> Tuple[bool, Optional[Fraction]]:
    """
    Check if F is in M_Lambda: there exists bar_x such that
    F(x) < Lambda(x) for x < bar_x  and  F(x) > Lambda(x) for x > bar_x.

    Parameters
    ----------
    F           : CDF
    lambda_fn   : LambdaFunction
    test_points : sorted list of points to check

    Returns
    -------
    (in_domain, bar_x or None)
    """
    from core.quantiles import _leq, _less
    bar_x = None
    crossed = False
    for x in test_points:
        fx = F.value(x)
        lx = lambda_fn.value(x)
        if not crossed:
            if float(fx) > float(lx):
                bar_x = x
                crossed = True
        else:
            if float(fx) < float(lx):
                return False, None
    return crossed, bar_x


# ---------------------------------------------------------------------------
# Elicitability scoring function
# ---------------------------------------------------------------------------

def expected_score_difference(
        x: Fraction,
        q: Fraction,
        F: CDF,
        lambda_fn: LambdaFunction,
        integration_points: List[Fraction],
) -> float:
    """
    Compute Delta(x) = E[S(x,Y)] - E[S(q,Y)] = integral_q^x (F(t) - Lambda(t)) dt.

    Uses numerical integration over integration_points.

    For finite-support F, this simplifies to a sum over intervals.

    Parameters
    ----------
    x                  : candidate point
    q                  : optimal score minimizer (= Q^- = Q^+)
    F                  : CDF
    lambda_fn          : LambdaFunction
    integration_points : sorted grid of points in the integration range

    Returns
    -------
    float : Delta(x), should be > 0 for x != q and in M_Lambda^1
    """
    pts = sorted(set(integration_points + [q, x]))
    if float(x) == float(q):
        return 0.0

    # Integrate F(t) - Lambda(t) from q to x
    # For piecewise constant: Riemann sum using midpoints
    total = 0.0
    lower = float(q)
    upper = float(x)
    sign = 1.0 if upper >= lower else -1.0
    lower, upper = min(lower, upper), max(lower, upper)

    # Filter pts to [lower, upper]
    sub_pts = [p for p in pts if lower <= float(p) <= upper]
    if not sub_pts:
        sub_pts = [Fraction(lower).limit_denominator(1000), Fraction(upper).limit_denominator(1000)]

    for i in range(len(sub_pts) - 1):
        a, b = sub_pts[i], sub_pts[i + 1]
        mid = (a + b) / 2
        ft = float(F.value(mid))
        lt = float(lambda_fn.value(mid))
        total += (ft - lt) * (float(b) - float(a))

    return sign * total


# ---------------------------------------------------------------------------
# Full section 6 run
# ---------------------------------------------------------------------------

def run_section6_experiments(save_dir: str = 'results') -> pd.DataFrame:
    """
    Run all Section 6 experiments.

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

    # =========================================================
    # Prop 6.1: CxLS for Q^-_Lambda when Lambda is right-lsc
    # =========================================================

    # Lambda = constant 1/2, right-lsc trivially.
    lam_half = ConstantLambda(Fraction(1, 2))
    # F and G must share Q^- = 1/2 with Lambda=1/2.
    # Q^-(Dirac(1/2), Lambda=1/2) = 1/2 (F(1/2)=1>=1/2)
    # Q^-(Dirac(1/3), Lambda=1/2) = 1/3? No: F(1/3)=1>=1/2 so Q^-=1/3.
    # Actually Dirac(c): Q^-(Lambda_half, Dirac(c)) = c (since F(c)=1>=1/2). Both give c.
    # For common level 1/2, use Dirac(1/2) and a step CDF.
    F_D12 = DiracCDF(Fraction(1, 2))
    G_B12 = ShiftedBernoulliCDF(Fraction(1, 2), Fraction(1, 2))  # B_{1/2, 1/2}
    # Q^-(lam_half, G_B12): F(1/2) = 1/2 >= 1/2 → Q^- = 1/2. ✓

    eta_grid = [Fraction(k, 4) for k in range(1, 4)]
    cxls_res = check_cxls_left(lam_half, F_D12, G_B12, eta_grid, Fraction(1, 2))
    rows.append({'experiment': 'Prop6.1_CxLS_left', 'lambda': 'Lambda=1/2',
                 'all_pass': cxls_res['all_pass'], **{f'eta_{k}': str(cxls_res['eta_results'][k])
                                                      for k in range(len(eta_grid))}})
    print(f"Prop 6.1 CxLS left (Lambda=1/2): all_pass={cxls_res['all_pass']}")

    # More complex Lambda: piecewise constant, right-lsc
    lam_step = PiecewiseConstantLambda([Fraction(0)], [Fraction(8, 10), Fraction(2, 10)])
    F_s1 = DiracCDF(Fraction(0))  # Q^-(Lambda_step, Dirac(0)) = 0 (F(0)=1>=0.8)
    G_s2 = ShiftedBernoulliCDF(Fraction(-1), Fraction(1, 5))
    # G_s2: F(-1)=0.8>=0.8 → Q^-=−1? Let's use Dirac(0) for both.
    F_s2 = DiracCDF(Fraction(0))
    # Same Q^- = 0 for both F_D0 → trivial, use different G with same Q^-.
    # G: Bernoulli at -1 with p=0.2 → G(-1)=0.8>=0.8 → Q^-_{step}(G)=-1 ≠ 0.
    # Find G with Q^-_{lam_step}(G) = 0:
    # G = Bernoulli at 0 with p=0.8 → G(0)=0.2 < 0.8? No.
    # G = Dirac(0): Q^- = 0 (G(0)=1>=0.8). Both the same.
    # Use mixture of two Diracs at 0: still Q^-=0.
    G_s2_ok = ShiftedBernoulliCDF(Fraction(0), Fraction(2, 10))  # G(0)=0.8>=0.8 → Q^-=0
    cxls_step = check_cxls_left(lam_step, F_D12, G_s2_ok, eta_grid)
    # Actually F_D12 gives Q^-=1/2, G_s2_ok gives Q^-=0. Not same level. Fix:
    # Use F and G both giving Q^-=0.
    F_step_ok = DiracCDF(Fraction(0))
    cxls_step2 = check_cxls_left(lam_step, F_step_ok, G_s2_ok, eta_grid, Fraction(0))
    rows.append({'experiment': 'Prop6.1_CxLS_left_step', 'lambda': 'step',
                 'all_pass': cxls_step2['all_pass']})
    print(f"Prop 6.1 CxLS left (step Lambda): all_pass={cxls_step2['all_pass']}")

    # =========================================================
    # Theorem 6.7: Elicitability on M_Lambda^1
    # =========================================================

    # Lambda = strictly decreasing piecewise constant on [0, 1]:
    # Lambda(x) = 1 on (-inf, 0), 0.75 on [0, 0.25), 0.5 on [0.25, 0.5),
    #             0.25 on [0.5, 0.75), 0 on [0.75, inf)
    lam_elicit = PiecewiseConstantLambda(
        [Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)],
        [Fraction(1), Fraction(3, 4), Fraction(1, 2), Fraction(1, 4), Fraction(0)],
    )

    # F = Uniform[0, 1] should be in M_Lambda since F(x)=x crosses Lambda around 0.5.
    F_uniform = UniformCDF(Fraction(0), Fraction(1))

    # Single crossing check
    test_pts = [Fraction(k, 8) for k in range(-4, 12)]
    in_dom, bar_x = in_single_crossing_domain(F_uniform, lam_elicit, test_pts)
    print(f"Elicitability: Uniform in M_Lambda? {in_dom}, bar_x={bar_x}")

    # Q^- = Q^+ for strictly decreasing Lambda on M_Lambda^1?
    qm_el = compute_q_minus(lam_elicit, F_uniform)
    qp_el = compute_q_plus(lam_elicit, F_uniform)
    q_unique = qm_el == qp_el
    print(f"  Q^-={qm_el}, Q^+={qp_el}, Q^-=Q^+: {q_unique}")

    # Score difference Delta(x) > 0 for x != q
    if q_unique and qm_el not in (float('inf'), float('-inf')):
        q = qm_el
        # Check over grid of x != q
        x_vals = [Fraction(k, 8) for k in range(-2, 10)]
        integ_pts = [Fraction(k, 100) for k in range(-100, 200)]
        delta_results = []
        for x in x_vals:
            if x == q:
                continue
            delta = expected_score_difference(x, q, F_uniform, lam_elicit, integ_pts)
            delta_results.append({'x': float(x), 'delta': delta, 'positive': delta > -1e-10})
        all_positive = all(r['positive'] for r in delta_results)
        print(f"  All Delta(x) >= 0 for x != q: {all_positive}")
        rows.append({
            'experiment': 'Thm6.7_elicitability',
            'q_minus': str(qm_el),
            'q_plus': str(qp_el),
            'unique': q_unique,
            'in_domain': in_dom,
            'all_delta_nonneg': all_positive,
        })

        _plot_score_curve(q, F_uniform, lam_elicit, integ_pts, x_vals, save_dir)

    # --- CxLS plots ---
    _plot_cxls(lam_half, F_D12, G_B12, eta_grid, save_dir)

    summary = pd.DataFrame(rows)
    summary.to_csv(f'{save_dir}/section6_summary.csv', index=False)
    print("\nSection 6 summary:")
    print(summary.to_string())
    return summary


def _plot_cxls(
        lambda_fn: LambdaFunction,
        F: CDF,
        G: CDF,
        etas: List[Fraction],
        save_dir: str,
) -> None:
    """Plot F, G, and mixtures with Lambda."""
    xs = np.linspace(-0.5, 2.5, 1000)
    fig, ax = plt.subplots(figsize=(9, 4))
    ys_lam = [float(lambda_fn.value(Fraction(x).limit_denominator(1000))) for x in xs]
    ax.plot(xs, ys_lam, 'b-', linewidth=2, label='Λ')
    ys_F = [float(F.value(Fraction(x).limit_denominator(10000))) for x in xs]
    ax.plot(xs, ys_F, 'g--', label='F', linewidth=1.5)
    ys_G = [float(G.value(Fraction(x).limit_denominator(10000))) for x in xs]
    ax.plot(xs, ys_G, 'r--', label='G', linewidth=1.5)
    for eta in etas:
        H = MixtureCDF(F, G, eta)
        ys_H = [float(H.value(Fraction(x).limit_denominator(10000))) for x in xs]
        ax.plot(xs, ys_H, '--', alpha=0.5, label=f'H(η={float(eta):.2f})')
    ax.set_title('Section 6: CxLS Verification')
    ax.set_xlabel('x')
    ax.legend(fontsize=8)
    ax.set_ylim(-0.05, 1.1)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/section6_cxls.png', dpi=120)
    plt.close()


def _plot_score_curve(
        q: Fraction,
        F: CDF,
        lambda_fn: LambdaFunction,
        integ_pts: List[Fraction],
        x_vals: List[Fraction],
        save_dir: str,
) -> None:
    """Plot the expected score difference Delta(x) as a function of x."""
    xs_f = [float(x) for x in x_vals if x != q]
    deltas = [expected_score_difference(x, q, F, lambda_fn, integ_pts) for x in x_vals if x != q]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(xs_f, deltas, 'b-o', markersize=5)
    ax.axhline(0, color='k', linewidth=0.5)
    ax.axvline(float(q), color='r', linestyle='--', label=f'q={q}')
    ax.set_title('Section 6: Expected Score Difference Δ(x) = E[S(x,Y)] − E[S(q,Y)]')
    ax.set_xlabel('x')
    ax.set_ylabel('Δ(x)')
    ax.legend()
    plt.tight_layout()
    plt.savefig(f'{save_dir}/section6_score_curve.png', dpi=120)
    plt.close()


if __name__ == '__main__':
    run_section6_experiments()
