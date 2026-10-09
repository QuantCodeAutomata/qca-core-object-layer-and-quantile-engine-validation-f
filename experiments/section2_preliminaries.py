"""
Section 2 Validation: Finiteness, constancy on Dirac laws, and attainment.

Reproduces Lemma 2.3, Lemma 2.4, and Lemma 2.5 constructively using exact
synthetic Lambda functions and CDFs.

# Custom — Context7 found no library equivalent (Lambda-quantile paper, Section 2)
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
from core.properties import (
    liminf_at_minus_infinity, liminf_at_plus_infinity,
    is_right_lsc, has_standard_representation, compute_N0,
)


# ---------------------------------------------------------------------------
# Lemma 2.3 — Finiteness equivalences
# ---------------------------------------------------------------------------

def test_finiteness_below(lambda_fn: LambdaFunction, cdf: CDF) -> Dict[str, Any]:
    """
    Test Lemma 2.3 (finiteness below):
        liminf_{x->-inf} Lambda(x) > 0  <=>  Q^-_Lambda(F) > -inf.

    Parameters
    ----------
    lambda_fn : LambdaFunction
    cdf : CDF

    Returns
    -------
    dict with 'liminf_minus_inf', 'q_minus', 'q_plus', 'lemma_holds'
    """
    liminf = liminf_at_minus_infinity(lambda_fn)
    qm = compute_q_minus(lambda_fn, cdf)
    qp = compute_q_plus(lambda_fn, cdf)
    cond_liminf = float(liminf) > 0
    cond_qm = qm != float('-inf')
    cond_qp = qp != float('-inf')
    lemma_holds = (cond_liminf == cond_qm) and (cond_liminf == cond_qp)
    return {
        'liminf_minus_inf': liminf,
        'q_minus': qm,
        'q_plus': qp,
        'liminf_positive': cond_liminf,
        'qm_finite_below': cond_qm,
        'qp_finite_below': cond_qp,
        'lemma_holds': lemma_holds,
    }


def test_finiteness_above(lambda_fn: LambdaFunction, cdf: CDF) -> Dict[str, Any]:
    """
    Test Lemma 2.3 (finiteness above) under standard representation:
        liminf_{x->+inf} Lambda(x) < 1  <=>  Q^-_Lambda(F) < +inf.

    Parameters
    ----------
    lambda_fn : LambdaFunction
    cdf : CDF

    Returns
    -------
    dict
    """
    std_rep = has_standard_representation(lambda_fn)
    liminf = liminf_at_plus_infinity(lambda_fn)
    qm = compute_q_minus(lambda_fn, cdf)
    qp = compute_q_plus(lambda_fn, cdf)
    cond_liminf = float(liminf) < 1
    cond_qm = qm != float('inf')
    cond_qp = qp != float('inf')
    # Lemma applies only in standard representation
    lemma_holds = (not std_rep) or (cond_liminf == cond_qm and cond_liminf == cond_qp)
    return {
        'std_rep': std_rep,
        'liminf_plus_inf': liminf,
        'q_minus': qm,
        'q_plus': qp,
        'liminf_less_than_1': cond_liminf,
        'qm_finite_above': cond_qm,
        'qp_finite_above': cond_qp,
        'lemma_holds': lemma_holds,
    }


# ---------------------------------------------------------------------------
# Lemma 2.4 — Constancy on Dirac laws
# ---------------------------------------------------------------------------

def test_constancy_dirac(lambda_fn: LambdaFunction,
                         c_values: List[Fraction]) -> pd.DataFrame:
    """
    Test Lemma 2.4: evaluate Q^-_Lambda(F_c) and Q^+_Lambda(F_c) for Dirac
    laws F_c = 1_{[c, inf)}.

    The paper characterises when Q^-_Lambda(F_c) = c vs. other values.

    Parameters
    ----------
    lambda_fn : LambdaFunction
    c_values   : list of atom positions for Dirac laws

    Returns
    -------
    pandas DataFrame with columns: c, q_minus, q_plus, qm_equals_c, qp_equals_c
    """
    rows = []
    for c in c_values:
        fc = DiracCDF(c)
        qm = compute_q_minus(lambda_fn, fc)
        qp = compute_q_plus(lambda_fn, fc)
        rows.append({
            'c': c,
            'Lambda(c)': float(lambda_fn.value(c)),
            'q_minus': qm,
            'q_plus': qp,
            'qm_equals_c': (qm == c),
            'qp_equals_c': (qp == c),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Lemma 2.5 — Attainment of Q^-_Lambda
# ---------------------------------------------------------------------------

def check_attainment(lambda_fn: LambdaFunction, cdf: CDF) -> Dict[str, Any]:
    """
    Check whether the infimum Q^-_Lambda(F) is attained, i.e.
    whether F(q) >= Lambda(q) at q = Q^-_Lambda(F).

    Under standard representation, attainment <=> Lambda is right-lsc
    (Lemma 2.5).

    Parameters
    ----------
    lambda_fn : LambdaFunction
    cdf : CDF

    Returns
    -------
    dict with keys: q_minus, attained, right_lsc, std_rep, lemma_consistent
    """
    qm = compute_q_minus(lambda_fn, cdf)
    right_lsc = is_right_lsc(lambda_fn)
    std_rep = has_standard_representation(lambda_fn)

    if qm == float('-inf') or qm == float('inf'):
        attained = None  # Not applicable
        lemma_consistent = True
    else:
        fq = float(cdf.value(qm))
        lq = float(lambda_fn.value(qm))
        attained = fq >= lq - 1e-12
        # Lemma 2.5: under std rep, attainment <=> right-lsc
        if std_rep:
            lemma_consistent = (attained == right_lsc)
        else:
            lemma_consistent = True  # Lemma doesn't apply

    return {
        'q_minus': qm,
        'attained': attained,
        'right_lsc': right_lsc,
        'std_rep': std_rep,
        'lemma_consistent': lemma_consistent,
    }


# ---------------------------------------------------------------------------
# Full section 2 run
# ---------------------------------------------------------------------------

def run_section2_experiments(save_dir: str = 'results') -> pd.DataFrame:
    """
    Run all Section 2 experiments and return a summary DataFrame.

    Parameters
    ----------
    save_dir : str, path to save plots and tables

    Returns
    -------
    pd.DataFrame summary
    """
    import os
    os.makedirs(save_dir, exist_ok=True)

    results = []

    # --- Finiteness tests ---
    # Case A: liminf > 0 at -inf (should give finite Q)
    lam_pos = PiecewiseConstantLambda([0], [Fraction(3, 10), Fraction(7, 10)])
    f_dirac = DiracCDF(0)
    r = test_finiteness_below(lam_pos, f_dirac)
    r['name'] = 'lam_pos_dirac'
    r['test'] = 'finiteness_below'
    results.append(r)

    # Case B: liminf = 0 at -inf (Q may be -inf)
    lam_zero_tail = PiecewiseConstantLambda([0], [0, Fraction(1, 2)])
    r2 = test_finiteness_below(lam_zero_tail, f_dirac)
    r2['name'] = 'lam_zero_tail_dirac'
    r2['test'] = 'finiteness_below'
    results.append(r2)

    # Case C: liminf < 1 at +inf (std rep, should give finite Q)
    lam_std = PiecewiseConstantLambda([1], [Fraction(8, 10), 0])
    r3 = test_finiteness_above(lam_std, DiracCDF(Fraction(1, 2)))
    r3['name'] = 'lam_std_dirac_half'
    r3['test'] = 'finiteness_above'
    results.append(r3)

    # Case D: Lambda ≡ 1 (std rep with liminf=1; Q^+ = +inf)
    lam_one = ConstantLambda(1)
    r4 = test_finiteness_above(lam_one, f_dirac)
    r4['name'] = 'lam_one_dirac'
    r4['test'] = 'finiteness_above'
    results.append(r4)

    # --- Dirac constancy tests ---
    c_vals = [Fraction(-2), Fraction(-1), Fraction(0), Fraction(1, 2), Fraction(1), Fraction(2)]
    lam_half = ConstantLambda(Fraction(1, 2))
    dirac_df = test_constancy_dirac(lam_half, c_vals)
    dirac_df['lambda'] = 'Lambda=1/2'
    print("\nLemma 2.4 — Dirac constancy (Lambda=1/2):")
    print(dirac_df.to_string())
    dirac_df.to_csv(f'{save_dir}/section2_dirac_constancy.csv', index=False)

    lam_step = PiecewiseConstantLambda([0], [Fraction(3, 4), Fraction(1, 4)])
    dirac_df2 = test_constancy_dirac(lam_step, c_vals)
    dirac_df2['lambda'] = 'Lambda=step'
    print("\nLemma 2.4 — Dirac constancy (step Lambda):")
    print(dirac_df2.to_string())
    dirac_df2.to_csv(f'{save_dir}/section2_dirac_constancy_step.csv', index=False)

    # --- Attainment tests ---
    # Positive: right-lsc Lambda (piecewise constant = always right-lsc)
    lam_rlsc = PiecewiseConstantLambda([0, 1], [Fraction(9, 10), Fraction(5, 10), 0])
    att_pos = check_attainment(lam_rlsc, DiracCDF(0))
    att_pos['name'] = 'rlsc_dirac0'
    att_pos['test'] = 'attainment'
    results.append(att_pos)

    # Negative: non-right-lsc Lambda (GeneralPiecewiseLambda, jump UP at bp)
    # Lambda(0) = 0.9 (the actual value), right-limit = 0.5 → NOT right-lsc
    lam_nrlsc = GeneralPiecewiseLambda(
        breakpoints=[0],
        values_at=[Fraction(9, 10)],
        interval_vals=[Fraction(9, 10), 0],
        name='non_rlsc_pos_example'
    )
    # Make it NOT right-lsc: value at 0 must be > right_limit
    # interval_vals[0] = val on (-inf,0), interval_vals[1] = val on (0,inf)
    # But the right_limit at 0 = interval_vals[1] = 0
    # Lambda(0) = 9/10 > 0 → NOT right-lsc
    lam_nrlsc2 = GeneralPiecewiseLambda(
        breakpoints=[Fraction(1)],
        values_at=[Fraction(9, 10)],   # Lambda(1) = 9/10
        interval_vals=[Fraction(9, 10), 0],   # val on (-inf,1) = 9/10, (1,inf) = 0
        name='non_rlsc_jump_down'
    )
    att_neg = check_attainment(lam_nrlsc2, ShiftedBernoulliCDF(Fraction(-1), Fraction(9, 10)))
    att_neg['name'] = 'non_rlsc_bernoulli'
    att_neg['test'] = 'attainment'
    results.append(att_neg)

    # --- Diagnostic plots ---
    _plot_finiteness(lam_pos, lam_zero_tail, save_dir)
    _plot_attainment(lam_rlsc, lam_nrlsc2, save_dir)

    summary = pd.DataFrame([r for r in results if isinstance(r, dict)])
    summary.to_csv(f'{save_dir}/section2_summary.csv', index=False)
    print("\nSection 2 summary:")
    print(summary.to_string())
    return summary


def _plot_finiteness(lam_pos: LambdaFunction,
                     lam_zero: LambdaFunction,
                     save_dir: str) -> None:
    """Plot Lambda functions illustrating finiteness conditions."""
    xs = np.linspace(-3, 3, 500)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, lam, title in [
        (axes[0], lam_pos, 'liminf > 0 (finite Q)'),
        (axes[1], lam_zero, 'liminf = 0 (Q may be -inf)'),
    ]:
        ys = [float(lam.value(Fraction(x).limit_denominator(1000))) for x in xs]
        ax.plot(xs, ys, 'b-', label='Λ(x)')
        ax.axhline(0, color='k', linewidth=0.5)
        ax.set_title(title)
        ax.set_xlabel('x')
        ax.set_ylabel('Λ(x)')
        ax.legend()
        ax.set_ylim(-0.1, 1.1)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/section2_finiteness.png', dpi=120)
    plt.close()


def _plot_attainment(lam_rlsc: LambdaFunction,
                     lam_nrlsc: LambdaFunction,
                     save_dir: str) -> None:
    """Plot attainment vs non-attainment for Lambda quantiles."""
    xs = np.linspace(-0.5, 2.5, 1000)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, lam, title in [
        (axes[0], lam_rlsc, 'Right-lsc Λ (attainment holds)'),
        (axes[1], lam_nrlsc, 'Non-right-lsc Λ (non-attainment)'),
    ]:
        ys = [float(lam.value(Fraction(x).limit_denominator(1000))) for x in xs]
        ax.plot(xs, ys, 'b-', label='Λ(x)')
        ax.axhline(0, color='k', linewidth=0.5)
        ax.set_title(title)
        ax.set_xlabel('x')
        ax.set_ylabel('Λ(x)')
        ax.legend()
        ax.set_ylim(-0.1, 1.1)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/section2_attainment.png', dpi=120)
    plt.close()


if __name__ == '__main__':
    run_section2_experiments()
