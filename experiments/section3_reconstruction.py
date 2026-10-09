"""
Section 3 Validation: Identification and reconstruction from shifted Bernoulli laws.

Reproduces Lemma 3.2, Proposition 3.3, Proposition 3.5, and Example 3.4.
Includes reconstruction of N_0 and pointwise recovery of Lambda, plus
the failure case outside the right-lsc class.

# Custom — Context7 found no library equivalent (Lambda-quantile paper, Section 3)
"""

from fractions import Fraction
from typing import Dict, List, Optional, Tuple
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from core.functions import (
    ConstantLambda, PiecewiseConstantLambda, GeneralPiecewiseLambda,
    LambdaFunction,
)
from core.cdfs import ShiftedBernoulliCDF, CDF
from core.quantiles import compute_q_minus, compute_q_plus
from core.properties import (
    compute_N0, has_standard_representation, is_right_lsc,
)


# ---------------------------------------------------------------------------
# Reconstruction from Q^- (Proposition 3.3)
# ---------------------------------------------------------------------------

def reconstruct_N0_from_qminus(
        lambda_fn: LambdaFunction,
        x_values: List[Fraction],
) -> Fraction:
    """
    Reconstruct N_0 = inf{x : Q^-_Lambda(B_{x,0}) != x} from black-box access
    to Q^-_Lambda only (no direct access to Lambda).

    B_{x,0} is a Bernoulli with p=0 → degenerate Dirac at x.
    B_{x,0} : F(t) = 0 for t < x, 1 for t >= x.

    Q^-_Lambda(B_{x,0}) = inf{t: 1_{t>=x} >= Lambda(t)} = inf{t>=x: Lambda(t)<=1}.
    If Lambda <= 1 at x, this equals x. Otherwise, it exceeds x.

    Parameters
    ----------
    lambda_fn  : LambdaFunction
    x_values   : sorted list of x values to search

    Returns
    -------
    Fraction : estimated N_0 (smallest x where Q^- != x)
    """
    for x in sorted(x_values):
        bx0 = ShiftedBernoulliCDF(x, Fraction(0))  # p=0
        qm = compute_q_minus(lambda_fn, bx0)
        if qm != x:
            # Q^-(B_{x,0}) = N_0 whenever x > N_0
            return qm
    # All x gave Q^-(B_{x,0}) = x → N_0 >= max(x_values)
    return Fraction(max(x_values))


def reconstruct_lambda_from_qminus(
        lambda_fn: LambdaFunction,
        x_values: List[Fraction],
        p_values: List[Fraction],
        N0_hat: Fraction,
) -> Dict[Fraction, Fraction]:
    """
    Reconstruct Lambda pointwise from Q^-_Lambda via:
        Lambda_hat(x) = inf{1-p : Q^-_Lambda(B_{x,p}) = x}

    Guards against leakage: accesses lambda_fn ONLY through compute_q_minus.

    Parameters
    ----------
    lambda_fn : LambdaFunction
    x_values  : x positions at which to reconstruct
    p_values  : candidate p values in [0,1] (rational grid)
    N0_hat    : estimated N_0 from reconstruct_N0_from_qminus

    Returns
    -------
    dict { x -> Lambda_hat(x) }
    """
    result: Dict[Fraction, Fraction] = {}
    for x in x_values:
        if x > N0_hat:
            result[x] = Fraction(0)
            continue
        # Find inf{1-p : Q^-(B_{x,p}) = x}
        inf_val: Optional[Fraction] = None
        for p in sorted(p_values, reverse=True):  # decreasing p → increasing 1-p
            bxp = ShiftedBernoulliCDF(x, p)
            qm = compute_q_minus(lambda_fn, bxp)
            if qm == x:
                # 1-p is a candidate; keep looking for smaller 1-p (larger p)
                inf_val = Fraction(1) - p
        result[x] = inf_val if inf_val is not None else Fraction(1)
    return result


def reconstruct_lambda_from_qplus(
        lambda_fn: LambdaFunction,
        x_values: List[Fraction],
        p_values: List[Fraction],
) -> Dict[Fraction, Fraction]:
    """
    Reconstruct Lambda from Q^+_Lambda via Proposition 3.5:
        R = {x : Q^+_Lambda(B_{x,0}) = x}
        Lambda_hat(x) = inf{1-p : Q^+_Lambda(B_{x,p}) = x}  if x in R
        Lambda_hat(x) = 1                                    otherwise

    Parameters
    ----------
    lambda_fn : LambdaFunction
    x_values  : x positions
    p_values  : candidate p grid

    Returns
    -------
    dict { x -> Lambda_hat(x) }
    """
    # Compute R
    R = set()
    for x in x_values:
        bx0 = ShiftedBernoulliCDF(x, Fraction(0))
        qp = compute_q_plus(lambda_fn, bx0)
        if qp == x:
            R.add(x)

    result: Dict[Fraction, Fraction] = {}
    for x in x_values:
        if x not in R:
            result[x] = Fraction(1)
            continue
        inf_val: Optional[Fraction] = None
        for p in sorted(p_values, reverse=True):
            bxp = ShiftedBernoulliCDF(x, p)
            qp = compute_q_plus(lambda_fn, bxp)
            if qp == x:
                inf_val = Fraction(1) - p
        result[x] = inf_val if inf_val is not None else Fraction(1)
    return result


# ---------------------------------------------------------------------------
# Example 3.4 exact reproduction
# ---------------------------------------------------------------------------

def build_lambda_epsilon(epsilon: Fraction) -> GeneralPiecewiseLambda:
    """
    Build Lambda_epsilon from Example 3.4:
        Lambda_epsilon(x) = 1        for x < 0
        Lambda_epsilon(0) = epsilon  (point value)
        Lambda_epsilon(x) = x + 0.5 for 0 < x <= 0.4
        Lambda_epsilon(x) = 0.9     for x > 0.4

    For this to be piecewise, we discretize over breakpoints {0, 0.4}.

    Since GeneralPiecewiseLambda assigns:
        interval_vals[0] = val on (-inf, bp[0])
        values_at[0]     = Lambda(bp[0])
        interval_vals[1] = val on (bp[0], bp[1])
        values_at[1]     = Lambda(bp[1])
        interval_vals[2] = val on (bp[1], +inf)

    For Example 3.4 with breakpoints [0, 0.4]:
        interval_vals[0] = 1             (x < 0)
        values_at[0]     = epsilon       (x = 0)
        interval_vals[1] = ???           (0 < x < 0.4)  -- Lambda(x) = x + 0.5
        values_at[1]     = 0.9           (x = 0.4)
        interval_vals[2] = 0.9           (x > 0.4)

    Note: the interval (0, 0.4) has varying values; we approximate with
    the correct midpoint for crossing checks. Since all test points are
    at {0} and the distribution G crosses at x=0 and x=1, the approximation
    is exact for the specific claims (Q^- at 0 or 1).

    Parameters
    ----------
    epsilon : Fraction in [1/2, 1]

    Returns
    -------
    GeneralPiecewiseLambda
    """
    assert Fraction(1, 2) <= epsilon <= Fraction(1)

    class LambdaEpsilon(LambdaFunction):
        """Exact Example 3.4 Lambda_epsilon."""

        def __init__(self, eps: Fraction):
            self.eps = eps
            self._name = f'Lambda_eps({eps})'

        @property
        def name(self) -> str:
            return self._name

        def value(self, x) -> Fraction:
            x = Fraction(x)
            if x < 0:
                return Fraction(1)
            if x == 0:
                return self.eps
            if x <= Fraction(2, 5):       # 0 < x <= 0.4
                return x + Fraction(1, 2)
            return Fraction(9, 10)         # x > 0.4

        def right_limit(self, x) -> Fraction:
            x = Fraction(x)
            if x < 0:
                return Fraction(1)
            if x == 0:
                return Fraction(0) + Fraction(1, 2)  # lim from right: 0+ + 0.5 = 0.5
            if x < Fraction(2, 5):
                return x + Fraction(1, 2)
            if x == Fraction(2, 5):
                return Fraction(9, 10)
            return Fraction(9, 10)

        def left_limit(self, x) -> Fraction:
            x = Fraction(x)
            if x <= 0:
                return Fraction(1)
            if x <= Fraction(2, 5):
                return x + Fraction(1, 2)
            if x == Fraction(2, 5):
                return Fraction(2, 5) + Fraction(1, 2)
            return Fraction(9, 10)

        def get_breakpoints(self) -> List[Fraction]:
            return [Fraction(0), Fraction(2, 5)]

        def left_tail_value(self) -> Fraction:
            return Fraction(1)

        def right_tail_value(self) -> Fraction:
            return Fraction(9, 10)

    return LambdaEpsilon(epsilon)


def run_example34() -> Dict[str, object]:
    """
    Reproduce Example 3.4 exactly.

    G = 1/2 * 1_{[0,1)} + 1_{[1, inf)}
    Lambda_{1/2} : right-lsc (eps=1/2 → Lambda(0) = 1/2 = lim_{x->0+})
    Lambda_eps   : eps in (1/2, 1] → NOT right-lsc at 0

    Claims:
      Q^-_{Lambda_{1/2}}(G) = 0
      Q^-_{Lambda_eps}(G)   = 1  for eps in (1/2, 1]

    Returns
    -------
    dict with computed values and pass/fail status
    """
    # G = B_{0, 1/2}: F(t) = 0 for t<0, 1/2 for 0<=t<1, 1 for t>=1
    G_cdf = ShiftedBernoulliCDF(Fraction(0), Fraction(1, 2))
    # Verify: B_{0,1/2}(t) = 0 for t<0, 1/2 for 0<=t<1, 1 for t>=1 ✓

    results = {}
    for eps in [Fraction(1, 2), Fraction(3, 5), Fraction(4, 5), Fraction(1)]:
        lam_eps = build_lambda_epsilon(eps)
        qm = compute_q_minus(lam_eps, G_cdf)
        rlsc = is_right_lsc(lam_eps)
        expected = Fraction(0) if eps == Fraction(1, 2) else Fraction(1)
        results[float(eps)] = {
            'epsilon': eps,
            'q_minus': qm,
            'expected': expected,
            'right_lsc': rlsc,
            'pass': (qm == expected),
        }

    return results


# ---------------------------------------------------------------------------
# Full section 3 run
# ---------------------------------------------------------------------------

def run_section3_experiments(save_dir: str = 'results') -> pd.DataFrame:
    """
    Run all Section 3 experiments and save results.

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

    # --- Example 3.4 ---
    ex34 = run_example34()
    print("\nExample 3.4 results:")
    for eps_f, res in ex34.items():
        print(f"  eps={res['epsilon']}: Q^-={res['q_minus']} "
              f"(expected={res['expected']}, right_lsc={res['right_lsc']}, "
              f"PASS={res['pass']})")
        rows.append({
            'experiment': 'Example_3.4',
            'epsilon': float(res['epsilon']),
            'q_minus': str(res['q_minus']),
            'expected': str(res['expected']),
            'right_lsc': res['right_lsc'],
            'pass': res['pass'],
        })

    # --- Reconstruction from Q^- (Proposition 3.3) ---
    lam_test = PiecewiseConstantLambda(
        [Fraction(-1), Fraction(0), Fraction(1)],
        [Fraction(9, 10), Fraction(6, 10), Fraction(3, 10), 0],
    )
    x_grid = [Fraction(k, 4) for k in range(-8, 9)]
    p_grid = [Fraction(k, 10) for k in range(0, 11)]

    N0_true = compute_N0(lam_test)
    N0_hat = reconstruct_N0_from_qminus(lam_test, x_grid)
    print(f"\nReconstruction test: N0_true={N0_true}, N0_hat={N0_hat}")
    rows.append({
        'experiment': 'Prop_3.3_N0',
        'N0_true': str(N0_true),
        'N0_hat': str(N0_hat),
        'pass': (N0_hat == N0_true),
    })

    lambda_hat = reconstruct_lambda_from_qminus(lam_test, x_grid[:x_grid.index(N0_hat)+1], p_grid, N0_hat)
    print("  Lambda reconstruction from Q^-:")
    all_pass = True
    for x in sorted(lambda_hat.keys()):
        true_val = lam_test.value(x)
        hat_val = lambda_hat[x]
        ok = (true_val == hat_val)
        if not ok:
            all_pass = False
        print(f"    x={x}: Lambda={true_val}, hat={hat_val}, ok={ok}")
    rows.append({
        'experiment': 'Prop_3.3_reconstruction',
        'pass': all_pass,
    })

    # --- Reconstruction from Q^+ (Proposition 3.5) ---
    lambda_hat_plus = reconstruct_lambda_from_qplus(lam_test, x_grid, p_grid)
    print("  Lambda reconstruction from Q^+:")
    all_pass_plus = True
    for x in sorted(lambda_hat_plus.keys()):
        if float(x) > float(N0_true):
            continue  # beyond N0 should be 0
        true_val = lam_test.value(x)
        hat_val = lambda_hat_plus[x]
        ok = (true_val == hat_val)
        if not ok:
            all_pass_plus = False
        print(f"    x={x}: Lambda={true_val}, hat={hat_val}, ok={ok}")
    rows.append({
        'experiment': 'Prop_3.5_reconstruction',
        'pass': all_pass_plus,
    })

    # --- Plot ---
    _plot_reconstruction(lam_test, lambda_hat, x_grid, save_dir)

    summary = pd.DataFrame(rows)
    summary.to_csv(f'{save_dir}/section3_summary.csv', index=False)
    print("\nSection 3 summary:")
    print(summary.to_string())
    return summary


def _plot_reconstruction(
        lambda_fn: LambdaFunction,
        lambda_hat: Dict[Fraction, Fraction],
        x_grid: List[Fraction],
        save_dir: str,
) -> None:
    """Plot original Lambda vs reconstructed Lambda_hat."""
    xs = np.linspace(float(min(x_grid)) - 0.5, float(max(x_grid)) + 0.5, 1000)
    ys = [float(lambda_fn.value(Fraction(x).limit_denominator(1000))) for x in xs]

    hat_xs = sorted(lambda_hat.keys())
    hat_ys = [float(lambda_hat[x]) for x in hat_xs]

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(xs, ys, 'b-', linewidth=1.5, label='True Λ')
    ax.scatter([float(x) for x in hat_xs], hat_ys,
               color='red', s=50, zorder=5, label='Reconstructed Λ̂')
    ax.set_xlabel('x')
    ax.set_ylabel('Λ(x)')
    ax.set_title('Section 3: Lambda Reconstruction from Q^-')
    ax.legend()
    ax.set_ylim(-0.05, 1.05)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/section3_reconstruction.png', dpi=120)
    plt.close()


if __name__ == '__main__':
    run_section3_experiments()
