"""
Section 5 Validation: Weak upper/lower semicontinuity and continuity of Q^+/Q^-.

Reproduces Theorem 5.1 and Theorem 5.2 using explicitly constructed weakly
convergent sequences of CDFs.

# Custom — Context7 found no library equivalent (Lambda-quantile paper, Section 5)
"""

from fractions import Fraction
from typing import Callable, Dict, List, Any, Tuple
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
    is_right_lsc, is_lsc, has_standard_representation,
    compute_N0, liminf_at_minus_infinity,
)


# ---------------------------------------------------------------------------
# Weak convergence helpers
# ---------------------------------------------------------------------------

class PiecewiseCDF(CDF):
    """
    A general piecewise-constant CDF defined by:
        F(t) = tail_left for t < breakpoints[0]
        F(t) = values[i] for breakpoints[i] <= t < breakpoints[i+1]
        F(t) = tail_right for t >= breakpoints[-1]
    """

    def __init__(self, breakpoints: List[Fraction], values: List[Fraction],
                 tail_left: Fraction = Fraction(0),
                 tail_right: Fraction = Fraction(1)):
        self._bps = [Fraction(b) for b in breakpoints]
        self._vals = [Fraction(v) for v in values]
        self._tl = tail_left
        self._tr = tail_right

    def value(self, x: Fraction) -> Fraction:
        x = Fraction(x)
        if not self._bps:
            return self._tr if x >= 0 else self._tl
        if x < self._bps[0]:
            return self._tl
        for i in range(len(self._bps) - 1):
            if self._bps[i] <= x < self._bps[i + 1]:
                return self._vals[i]
        if x >= self._bps[-1]:
            return self._vals[-1] if x < 1e18 else self._tr
        return self._tl

    def left_tail_value(self) -> Fraction:
        return self._tl

    def right_tail_value(self) -> Fraction:
        return self._tr

    def get_breakpoints(self) -> List[Fraction]:
        return list(self._bps)

    def get_atoms(self) -> List[Tuple[Fraction, Fraction]]:
        """Return atomic masses at each breakpoint."""
        atoms = []
        for i, bp in enumerate(self._bps):
            # Jump at bp: F(bp) - F(bp-)
            prev = self._tl if i == 0 else self._vals[i - 1]
            mass = self._vals[i] - prev
            if mass > 0:
                atoms.append((bp, mass))
        return atoms

    def left_limit(self, x) -> Fraction:
        x = Fraction(x)
        if not self._bps or x <= self._bps[0]:
            return self._tl
        for i in range(len(self._bps) - 1):
            if self._bps[i] < x <= self._bps[i + 1]:
                return self._vals[i]
        return self._vals[-2] if len(self._vals) >= 2 else self._tl


def sequence_fn_qplus_failure(
        x0: Fraction, d: Fraction, z: Fraction
) -> Callable[[int], PiecewiseCDF]:
    """
    Construct the proof-based sequence for Q^+_Lambda weak-usc failure:
        F_n(t) = Lambda(x0) * 1_{[x0, x0+z/2^n)} + (Lambda(x0)+d/2) * 1_{[x0+z/2^n, x0+z)} + 1_{[x0+z,inf)}.

    Parameters
    ----------
    x0 : the problematic point
    d  : the size of the gap (d > 0)
    z  : scale parameter (z > 0)

    Returns
    -------
    callable n -> PiecewiseCDF
    """
    def F_n(n: int) -> PiecewiseCDF:
        shift = z / Fraction(2 ** n)
        a = x0
        b = x0 + shift
        c = x0 + z
        # Values: on (-inf, a): 0
        #         on [a, b): Lambda(x0)   [placeholder; caller fills exact val]
        #         on [b, c): Lambda(x0) + d/2
        #         on [c, inf): 1
        # We parametrize without knowing Lambda — caller sets the actual values.
        # Here we return the breakpoints and relative values.
        # Caller must pass Lambda(x0) separately.
        return a, b, c  # return breakpoints so caller can fill values

    return F_n


def make_Fn_qplus_failure(
        x0: Fraction, lam_x0: Fraction, d: Fraction, z: Fraction, n: int
) -> PiecewiseCDF:
    """
    Build F_n for Q^+_Lambda usc failure test.

    F_n(t) = 0           for t < x0
           = lam_x0      for x0 <= t < x0 + z/2^n
           = lam_x0+d/2  for x0 + z/2^n <= t < x0 + z
           = 1           for t >= x0 + z
    """
    shift = z / Fraction(2 ** n)
    b1 = x0
    b2 = x0 + shift
    b3 = x0 + z
    return PiecewiseCDF(
        breakpoints=[b1, b2, b3],
        values=[lam_x0, lam_x0 + d / 2, Fraction(1)],
        tail_left=Fraction(0),
        tail_right=Fraction(1),
    )


def make_Fn_qminus_failure(
        x: Fraction, lam_xn: Callable[[int], Fraction], n: int
) -> PiecewiseCDF:
    """
    Build F_n for Q^-_Lambda lsc failure test.
    x_n increasing to x; F_n = Lambda(x_n) * 1_{[x_n, x+1)} + 1_{[x+1, inf)}.
    """
    # x_n = x - 1/(n+1)
    x_n = x - Fraction(1, n + 1)
    lam_val = lam_xn(n)
    return PiecewiseCDF(
        breakpoints=[x_n, x + 1],
        values=[lam_val, Fraction(1)],
        tail_left=Fraction(0),
        tail_right=Fraction(1),
    )


# ---------------------------------------------------------------------------
# Theorem 5.1 — weak usc/continuity of Q^+
# ---------------------------------------------------------------------------

def test_q_plus_weak_usc(
        lambda_fn: LambdaFunction,
        F_limit: CDF,
        Fn_list: List[CDF],
        expected_usc: bool,
) -> Dict[str, Any]:
    """
    Test whether Q^+_Lambda is weakly upper semicontinuous:
        limsup_n Q^+_Lambda(F_n) <= Q^+_Lambda(F).

    Parameters
    ----------
    lambda_fn   : LambdaFunction
    F_limit     : limiting CDF F
    Fn_list     : sequence (F_n) weakly converging to F
    expected_usc : True if the theorem predicts usc holds

    Returns
    -------
    dict
    """
    qp_F = compute_q_plus(lambda_fn, F_limit)
    qp_Fn = [compute_q_plus(lambda_fn, Fn) for Fn in Fn_list]
    limsup_qp = max(float(v) for v in qp_Fn)
    usc_holds = limsup_qp <= float(qp_F) + 1e-12
    return {
        'q_plus_F': qp_F,
        'q_plus_Fn': [str(v) for v in qp_Fn],
        'limsup_qp': limsup_qp,
        'usc_holds': usc_holds,
        'expected_usc': expected_usc,
        'theorem_consistent': (usc_holds == expected_usc),
    }


def test_q_minus_weak_lsc(
        lambda_fn: LambdaFunction,
        F_limit: CDF,
        Fn_list: List[CDF],
        expected_lsc: bool,
) -> Dict[str, Any]:
    """
    Test whether Q^-_Lambda is weakly lower semicontinuous:
        Q^-_Lambda(F) <= liminf_n Q^-_Lambda(F_n).

    Parameters
    ----------
    lambda_fn   : LambdaFunction
    F_limit     : limiting CDF F
    Fn_list     : sequence (F_n)
    expected_lsc : True if theorem predicts lsc holds

    Returns
    -------
    dict
    """
    qm_F = compute_q_minus(lambda_fn, F_limit)
    qm_Fn = [compute_q_minus(lambda_fn, Fn) for Fn in Fn_list]
    liminf_qm = min(float(v) for v in qm_Fn)
    lsc_holds = float(qm_F) <= liminf_qm + 1e-12
    return {
        'q_minus_F': qm_F,
        'q_minus_Fn': [str(v) for v in qm_Fn],
        'liminf_qm': liminf_qm,
        'lsc_holds': lsc_holds,
        'expected_lsc': expected_lsc,
        'theorem_consistent': (lsc_holds == expected_lsc),
    }


# ---------------------------------------------------------------------------
# Full section 5 run
# ---------------------------------------------------------------------------

def run_section5_experiments(save_dir: str = 'results') -> pd.DataFrame:
    """
    Run all Section 5 experiments.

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
    N_seq = 6  # number of sequence terms to evaluate

    # =========================================================
    # Theorem 5.1: Q^+_Lambda weak usc
    # =========================================================

    # === Positive case: Lambda satisfies Lambda(x) >= liminf_{y->x+} Lambda(y) ===
    # All piecewise constant Lambda satisfy this (right-lsc → right-continuous).
    # Use Lambda = constant 1/2.
    lam_half = ConstantLambda(Fraction(1, 2))
    # F_limit = Dirac at 0; F_n = Dirac at 1/n → weakly to Dirac at 0
    F_lim = DiracCDF(Fraction(0))
    Fn_list_pos = [DiracCDF(Fraction(1, n + 1)) for n in range(N_seq)]
    res_usc_pos = test_q_plus_weak_usc(lam_half, F_lim, Fn_list_pos, expected_usc=True)
    res_usc_pos.update({'test': 'Thm5.1_usc_positive', 'lambda': 'Lambda=1/2'})
    rows.append(res_usc_pos)
    print(f"Thm5.1 usc+ : holds={res_usc_pos['usc_holds']}, consistent={res_usc_pos['theorem_consistent']}")

    # === Negative case: Lambda has right-lsc failure ===
    # Lambda(x0) < liminf_{y->x0+} Lambda(y): the value DROPS at x0 but jumps back up.
    # Lambda: interval on (-inf,0) = 0.6, at 0 = 0.2 (drop), interval (0,1) = 0.6, tail = 0.6
    x0 = Fraction(0)
    d = Fraction(3, 10)   # gap size
    z = Fraction(1)       # scale
    # Lambda: value at 0 = 0.2, but right limit = 0.6 (so Lambda < right_limit → NOT right-lsc condition fails)
    # Actually theorem condition is Lambda(x) >= liminf_{y->x+} Lambda(y).
    # If Lambda(0) = 0.2 and liminf_{y->0+} Lambda(y) = 0.6 > 0.2 → condition FAILS.
    lam_nrsc = GeneralPiecewiseLambda(
        breakpoints=[Fraction(0), Fraction(1)],
        values_at=[Fraction(2, 10), Fraction(6, 10)],
        interval_vals=[Fraction(6, 10), Fraction(6, 10), Fraction(6, 10)],
        name='non_usc_lambda'
    )
    # F_limit = 0 on (-inf, 0), 0.2 on [0, 1), 1 on [1, inf)
    # (so F_limit(0) = 0.2 = Lambda_nrsc(0), making Q^+(F_limit) something at 0)
    # Build the proof-based F_n sequence
    lam_x0_val = lam_nrsc.value(x0)  # = 0.2
    Fn_neg = [make_Fn_qplus_failure(x0, lam_x0_val, d, z, n) for n in range(1, N_seq + 1)]
    # F_limit: the "limit" is F_n as n->inf = lam_x0 * 1_{[x0, x0+z)} + 1_{[x0+z, inf)}
    F_lim_neg = PiecewiseCDF(
        breakpoints=[x0, x0 + z],
        values=[lam_x0_val, Fraction(1)],
        tail_left=Fraction(0), tail_right=Fraction(1),
    )
    res_usc_neg = test_q_plus_weak_usc(lam_nrsc, F_lim_neg, Fn_neg, expected_usc=False)
    res_usc_neg.update({'test': 'Thm5.1_usc_negative', 'lambda': 'non_usc_lambda'})
    rows.append(res_usc_neg)
    print(f"Thm5.1 usc- : holds={res_usc_neg['usc_holds']}, consistent={res_usc_neg['theorem_consistent']}")

    # =========================================================
    # Theorem 5.2: Q^-_Lambda weak lsc
    # =========================================================

    # === Positive case: Lambda is lsc ===
    # Piecewise constant Lambda is right-lsc. For full lsc, values at breakpoints
    # must also equal the left limit. A simple piecewise constant decreasing Lambda:
    lam_lsc = PiecewiseConstantLambda([Fraction(0)], [Fraction(8, 10), Fraction(2, 10)])
    # F_limit = Dirac at 0.5
    F_lim_lsc = DiracCDF(Fraction(1, 2))
    # F_n = Dirac at 0.5 - 1/n → converges to Dirac at 0.5 from below
    Fn_lsc = [DiracCDF(Fraction(1, 2) - Fraction(1, (n + 1) * 10)) for n in range(N_seq)]
    res_lsc_pos = test_q_minus_weak_lsc(lam_lsc, F_lim_lsc, Fn_lsc, expected_lsc=True)
    res_lsc_pos.update({'test': 'Thm5.2_lsc_positive', 'lambda': 'lam_lsc'})
    rows.append(res_lsc_pos)
    print(f"Thm5.2 lsc+ : holds={res_lsc_pos['lsc_holds']}, consistent={res_lsc_pos['theorem_consistent']}")

    # === Negative case: Lambda is NOT lsc (left lsc fails at x) ===
    # Lambda(x) > left_limit(x) at some point x.
    # Use GeneralPiecewiseLambda with left_limit < value at breakpoint.
    x_break = Fraction(1)
    # On (-inf, 1): 0.3, at 1: 0.8, on (1, inf): 0.8
    # Left-limit at 1 = 0.3 < 0.8 = Lambda(1) → NOT lsc at 1.
    lam_nlsc = GeneralPiecewiseLambda(
        breakpoints=[x_break],
        values_at=[Fraction(8, 10)],
        interval_vals=[Fraction(3, 10), Fraction(8, 10)],
        name='non_lsc_lambda'
    )
    # F_n = Lambda(x_n) * 1_{[x_n, x+1)} + 1_{[x+1, inf)}
    # x_n = x_break - 1/(n+1) increasing to x_break
    Fn_nlsc = [make_Fn_qminus_failure(
        x_break,
        lambda n: lam_nlsc.value(x_break - Fraction(1, n + 1)),
        n
    ) for n in range(1, N_seq + 1)]
    # F_limit: x_n -> x → F_limit = Lambda(x) * 1_{[x, x+1)} + 1_{[x+1, inf)}
    lam_at_x = lam_nlsc.value(x_break)
    F_lim_nlsc = PiecewiseCDF(
        breakpoints=[x_break, x_break + 1],
        values=[lam_at_x, Fraction(1)],
        tail_left=Fraction(0), tail_right=Fraction(1),
    )
    res_lsc_neg = test_q_minus_weak_lsc(lam_nlsc, F_lim_nlsc, Fn_nlsc, expected_lsc=False)
    res_lsc_neg.update({'test': 'Thm5.2_lsc_negative', 'lambda': 'non_lsc_lambda'})
    rows.append(res_lsc_neg)
    print(f"Thm5.2 lsc- : holds={res_lsc_neg['lsc_holds']}, consistent={res_lsc_neg['theorem_consistent']}")

    # =========================================================
    # Continuity tests (more restrictive)
    # =========================================================

    # Q^+_Lambda is weakly continuous iff Lambda ≡ 1 on (-inf, a) and strictly
    # decreasing on [a, inf). Test with Lambda = 1 on (-inf, 0), 1-x on [0,1], 0 on [1, inf).
    lam_cont = PiecewiseConstantLambda(
        [Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(1)],
        [Fraction(1), Fraction(1), Fraction(3, 4), Fraction(1, 2), Fraction(1, 4), Fraction(0)],
    )
    F_lim_c = DiracCDF(Fraction(1, 2))
    Fn_cont_up = [DiracCDF(Fraction(1, 2) + Fraction(1, (n + 1) * 10)) for n in range(N_seq)]
    Fn_cont_dn = [DiracCDF(Fraction(1, 2) - Fraction(1, (n + 1) * 10)) for n in range(N_seq)]

    res_cont_usc = test_q_plus_weak_usc(lam_cont, F_lim_c, Fn_cont_up + Fn_cont_dn, expected_usc=True)
    res_cont_usc.update({'test': 'Thm5.1_cont_usc', 'lambda': 'cont_decreasing'})
    rows.append(res_cont_usc)
    res_cont_lsc = test_q_minus_weak_lsc(lam_cont, F_lim_c, Fn_cont_up + Fn_cont_dn, expected_lsc=True)
    res_cont_lsc.update({'test': 'Thm5.2_cont_lsc', 'lambda': 'cont_decreasing'})
    rows.append(res_cont_lsc)
    print(f"Continuity test: usc={res_cont_usc['usc_holds']}, lsc={res_cont_lsc['lsc_holds']}")

    # --- Plots ---
    _plot_sequence(lam_half, Fn_list_pos, F_lim, 'Q^+ usc positive', save_dir, 'sec5_usc_pos.png')
    _plot_sequence(lam_nrsc, Fn_neg, F_lim_neg, 'Q^+ usc negative', save_dir, 'sec5_usc_neg.png')

    summary = pd.DataFrame(rows)
    summary.to_csv(f'{save_dir}/section5_summary.csv', index=False)
    print("\nSection 5 summary:")
    print(summary[['test', 'usc_holds', 'lsc_holds', 'theorem_consistent']
                  if 'usc_holds' in summary else summary.columns].head(20).to_string())
    return summary


def _plot_sequence(
        lambda_fn: LambdaFunction,
        Fn_list: List[CDF],
        F_limit: CDF,
        title: str,
        save_dir: str,
        fname: str,
) -> None:
    """Plot a sequence of CDFs and the limiting CDF together with Lambda."""
    xs = np.linspace(-0.5, 2.5, 1000)
    fig, ax = plt.subplots(figsize=(9, 4))

    ys_lam = [float(lambda_fn.value(Fraction(x).limit_denominator(1000))) for x in xs]
    ax.plot(xs, ys_lam, 'b-', linewidth=2, label='Λ')

    for i, Fn in enumerate(Fn_list[:4]):
        ys_Fn = [float(Fn.value(Fraction(x).limit_denominator(10000))) for x in xs]
        ax.plot(xs, ys_Fn, alpha=0.4, color=f'C{i+1}', label=f'F_{i+1}')

    ys_Flim = [float(F_limit.value(Fraction(x).limit_denominator(10000))) for x in xs]
    ax.plot(xs, ys_Flim, 'r-', linewidth=2, label='F (limit)')

    ax.set_title(title)
    ax.set_xlabel('x')
    ax.legend(fontsize=8)
    ax.set_ylim(-0.05, 1.05)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/{fname}', dpi=120)
    plt.close()


if __name__ == '__main__':
    run_section5_experiments()
