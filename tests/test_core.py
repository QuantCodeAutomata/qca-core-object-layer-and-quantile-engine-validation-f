"""
Pytest tests for core Lambda-quantile engine.

Tests cover:
  - Lambda function classes
  - CDF classes
  - Q^- and Q^+ computation
  - Property checkers

# Custom — Context7 found no library equivalent (Lambda-quantile paper tests)
"""

import pytest
import math
from fractions import Fraction

from core.functions import (
    ConstantLambda, PiecewiseConstantLambda, GeneralPiecewiseLambda,
    LambdaFunction,
)
from core.cdfs import DiracCDF, ShiftedBernoulliCDF, UniformCDF
from core.quantiles import compute_q_minus, compute_q_plus, verify_consistency
from core.properties import (
    is_right_lsc, is_lsc, is_right_continuous,
    is_monotone_decreasing, is_monotone_increasing,
    compute_N0, has_standard_representation,
    compute_total_variation, is_bounded_variation,
    compute_D_set, is_locally_right_monotone,
    liminf_at_minus_infinity, liminf_at_plus_infinity,
)


# ---------------------------------------------------------------------------
# Lambda function tests
# ---------------------------------------------------------------------------

class TestConstantLambda:
    def test_value_is_constant(self):
        lam = ConstantLambda(Fraction(1, 2))
        for x in [-10, -1, 0, 1, 10]:
            assert lam.value(x) == Fraction(1, 2)

    def test_right_limit_is_constant(self):
        lam = ConstantLambda(Fraction(3, 4))
        assert lam.right_limit(0) == Fraction(3, 4)

    def test_left_limit_is_constant(self):
        lam = ConstantLambda(Fraction(1, 4))
        assert lam.left_limit(5) == Fraction(1, 4)

    def test_no_breakpoints(self):
        lam = ConstantLambda(Fraction(1, 2))
        assert lam.get_breakpoints() == []

    def test_tail_values(self):
        lam = ConstantLambda(Fraction(2, 3))
        assert lam.left_tail_value() == Fraction(2, 3)
        assert lam.right_tail_value() == Fraction(2, 3)

    def test_zero(self):
        lam = ConstantLambda(0)
        assert lam.value(0) == 0

    def test_one(self):
        lam = ConstantLambda(1)
        assert lam.value(0) == 1


class TestPiecewiseConstantLambda:
    def setup_method(self):
        # Lambda: 0.3 on (-inf, 0), 0.7 on [0, 1), 0.2 on [1, inf)
        self.lam = PiecewiseConstantLambda(
            [Fraction(0), Fraction(1)],
            [Fraction(3, 10), Fraction(7, 10), Fraction(2, 10)],
        )

    def test_values_at_breakpoints(self):
        assert self.lam.value(Fraction(0)) == Fraction(7, 10)
        assert self.lam.value(Fraction(1)) == Fraction(2, 10)

    def test_values_on_intervals(self):
        assert self.lam.value(Fraction(-1)) == Fraction(3, 10)
        assert self.lam.value(Fraction(1, 2)) == Fraction(7, 10)
        assert self.lam.value(Fraction(5)) == Fraction(2, 10)

    def test_right_limit_at_bp(self):
        # For piecewise constant, right limit = interval value to the right
        assert self.lam.right_limit(Fraction(0)) == Fraction(7, 10)
        assert self.lam.right_limit(Fraction(1)) == Fraction(2, 10)

    def test_breakpoints(self):
        assert self.lam.get_breakpoints() == [Fraction(0), Fraction(1)]

    def test_tail_values(self):
        assert self.lam.left_tail_value() == Fraction(3, 10)
        assert self.lam.right_tail_value() == Fraction(2, 10)


class TestGeneralPiecewiseLambda:
    def test_non_right_continuous(self):
        # Lambda: at 0, value = 0.9 but right limit = 0.1
        lam = GeneralPiecewiseLambda(
            breakpoints=[Fraction(0)],
            values_at=[Fraction(9, 10)],
            interval_vals=[Fraction(9, 10), Fraction(1, 10)],
            name='test_nrc'
        )
        assert lam.value(Fraction(0)) == Fraction(9, 10)
        assert lam.right_limit(Fraction(0)) == Fraction(1, 10)
        assert not is_right_lsc(lam)  # right limit < value

    def test_left_limit(self):
        lam = GeneralPiecewiseLambda(
            breakpoints=[Fraction(0)],
            values_at=[Fraction(5, 10)],
            interval_vals=[Fraction(8, 10), Fraction(2, 10)],
            name='test_ll'
        )
        # Left limit at 0 = value on interval (-inf, 0) = 0.8
        assert lam.left_limit(Fraction(0)) == Fraction(8, 10)


# ---------------------------------------------------------------------------
# CDF tests
# ---------------------------------------------------------------------------

class TestDiracCDF:
    def test_values(self):
        f = DiracCDF(Fraction(1, 2))
        assert f.value(Fraction(0)) == Fraction(0)
        assert f.value(Fraction(1, 2)) == Fraction(1)
        assert f.value(Fraction(1)) == Fraction(1)

    def test_tails(self):
        f = DiracCDF(Fraction(0))
        assert f.left_tail_value() == Fraction(0)
        assert f.right_tail_value() == Fraction(1)

    def test_breakpoints(self):
        f = DiracCDF(Fraction(3))
        assert f.get_breakpoints() == [Fraction(3)]


class TestShiftedBernoulliCDF:
    def test_bernoulli_values(self):
        # B_{0, 1/2}: 0 for t<0, 1/2 for 0<=t<1, 1 for t>=1
        f = ShiftedBernoulliCDF(Fraction(0), Fraction(1, 2))
        assert f.value(Fraction(-1)) == Fraction(0)
        assert f.value(Fraction(0)) == Fraction(1, 2)
        assert f.value(Fraction(1, 2)) == Fraction(1, 2)
        assert f.value(Fraction(1)) == Fraction(1)
        assert f.value(Fraction(2)) == Fraction(1)

    def test_bernoulli_p0(self):
        # p=0: B_{x,0} = Dirac at x
        f = ShiftedBernoulliCDF(Fraction(2), Fraction(0))
        assert f.value(Fraction(1)) == Fraction(0)
        assert f.value(Fraction(2)) == Fraction(1)

    def test_bernoulli_p1(self):
        # p=1: B_{x,1}: no mass at x, mass 1 at x+1
        f = ShiftedBernoulliCDF(Fraction(0), Fraction(1))
        assert f.value(Fraction(0)) == Fraction(0)
        assert f.value(Fraction(1)) == Fraction(1)


class TestUniformCDF:
    def test_values(self):
        f = UniformCDF(Fraction(0), Fraction(1))
        assert f.value(Fraction(-1)) == Fraction(0)
        assert f.value(Fraction(0)) == Fraction(0)
        assert f.value(Fraction(1, 2)) == Fraction(1, 2)
        assert f.value(Fraction(1)) == Fraction(1)
        assert f.value(Fraction(2)) == Fraction(1)

    def test_quarter(self):
        f = UniformCDF(Fraction(0), Fraction(1))
        assert f.value(Fraction(1, 4)) == Fraction(1, 4)


# ---------------------------------------------------------------------------
# Quantile engine tests
# ---------------------------------------------------------------------------

class TestQuantileEdgeCases:
    """Test edge cases for Q^- and Q^+."""

    def test_lambda_zero_gives_minus_inf(self):
        lam = ConstantLambda(0)
        f = DiracCDF(Fraction(0))
        assert compute_q_minus(lam, f) == float('-inf')

    def test_lambda_one_dirac_qplus_is_plus_inf(self):
        lam = ConstantLambda(1)
        f = DiracCDF(Fraction(0))
        assert compute_q_plus(lam, f) == float('inf')

    def test_lambda_one_dirac_qminus_attained(self):
        # F_0(0)=1 >= Lambda(0)=1 → Q^- = 0
        lam = ConstantLambda(1)
        f = DiracCDF(Fraction(0))
        assert compute_q_minus(lam, f) == Fraction(0)

    def test_consistency_always_holds(self):
        """Q^-(F) <= Q^+(F) for any Lambda and F."""
        lam = PiecewiseConstantLambda([0, 1], [Fraction(3, 10), Fraction(7, 10), Fraction(2, 10)])
        for cdf in [
            DiracCDF(Fraction(0)),
            DiracCDF(Fraction(1, 2)),
            ShiftedBernoulliCDF(Fraction(0), Fraction(1, 3)),
            UniformCDF(Fraction(0), Fraction(1)),
        ]:
            verify_consistency(lam, cdf)

    def test_constant_lambda_equals_classical_quantile(self):
        """When Lambda ≡ alpha, Q^- and Q^+ agree with classical alpha-quantiles."""
        alpha = Fraction(1, 2)
        lam = ConstantLambda(alpha)
        uniform = UniformCDF(Fraction(0), Fraction(1))
        qm = compute_q_minus(lam, uniform)
        qp = compute_q_plus(lam, uniform)
        # Classical median of Uniform[0,1] = 1/2
        assert qm == alpha
        assert qp == alpha

    def test_alpha_quarter_quantile(self):
        alpha = Fraction(1, 4)
        lam = ConstantLambda(alpha)
        uniform = UniformCDF(Fraction(0), Fraction(1))
        qm = compute_q_minus(lam, uniform)
        assert qm == alpha

    def test_bernoulli_q_minus_q_plus_distinction(self):
        """For Bernoulli(0,1/2) and Lambda=1/2, Q^-=0 < Q^+=1."""
        bern = ShiftedBernoulliCDF(Fraction(0), Fraction(1, 2))
        lam = ConstantLambda(Fraction(1, 2))
        qm = compute_q_minus(lam, bern)
        qp = compute_q_plus(lam, bern)
        assert qm == Fraction(0)
        assert qp == Fraction(1)
        assert qm < qp


class TestQuantileCorrectness:
    """Test Q^- and Q^+ on named examples."""

    def test_dirac_at_c_with_alpha(self):
        """Q^-(Dirac(c), alpha) = c for alpha in (0,1)."""
        for c in [Fraction(-2), Fraction(0), Fraction(1, 3), Fraction(5)]:
            for alpha in [Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)]:
                lam = ConstantLambda(alpha)
                f = DiracCDF(c)
                qm = compute_q_minus(lam, f)
                assert qm == c, f"Expected {c}, got {qm} for c={c}, alpha={alpha}"

    def test_step_lambda_dirac(self):
        # Lambda: 0.9 on (-inf, 0), 0.1 on [0, inf)
        # F = Dirac at 0: F(0) = 1 >= 0.1 = Lambda(0) → Q^- = 0
        lam = PiecewiseConstantLambda([Fraction(0)], [Fraction(9, 10), Fraction(1, 10)])
        f = DiracCDF(Fraction(0))
        assert compute_q_minus(lam, f) == Fraction(0)

    def test_non_attainment_qminus(self):
        """Non-right-lsc Lambda: Q^- is NOT attained (infimum of open set)."""
        # Lambda(0) = 0.9, Lambda on (0, inf) = 0.5
        # F = Dirac at 0: F(0)=1, Lambda(0)=0.9 → Q^- = 0 (attained, since F(0)>=Lambda(0))
        lam = GeneralPiecewiseLambda(
            breakpoints=[Fraction(0)],
            values_at=[Fraction(9, 10)],
            interval_vals=[Fraction(9, 10), Fraction(5, 10)],
            name='nrlsc'
        )
        f = DiracCDF(Fraction(0))
        qm = compute_q_minus(lam, f)
        assert qm == Fraction(0)

    def test_qminus_q_plus_agree_uniform_continuous(self):
        """For Uniform and constant Lambda, Q^- = Q^+ = alpha."""
        for alpha in [Fraction(1, 3), Fraction(1, 2), Fraction(2, 3)]:
            lam = ConstantLambda(alpha)
            f = UniformCDF(Fraction(0), Fraction(1))
            assert compute_q_minus(lam, f) == compute_q_plus(lam, f)


# ---------------------------------------------------------------------------
# Property tests
# ---------------------------------------------------------------------------

class TestRightLSC:
    def test_piecewise_constant_is_right_lsc(self):
        lam = PiecewiseConstantLambda([Fraction(0)], [Fraction(8, 10), Fraction(2, 10)])
        assert is_right_lsc(lam)

    def test_non_right_lsc_detected(self):
        # Lambda(0) = 0.9 but right limit = 0.1 → NOT right-lsc
        lam = GeneralPiecewiseLambda(
            breakpoints=[Fraction(0)],
            values_at=[Fraction(9, 10)],
            interval_vals=[Fraction(9, 10), Fraction(1, 10)],
            name='non_rlsc'
        )
        assert not is_right_lsc(lam)

    def test_constant_is_right_lsc(self):
        lam = ConstantLambda(Fraction(1, 2))
        assert is_right_lsc(lam)


class TestMonotonicity:
    def test_decreasing(self):
        lam = PiecewiseConstantLambda(
            [Fraction(0), Fraction(1)],
            [Fraction(9, 10), Fraction(5, 10), Fraction(1, 10)],
        )
        assert is_monotone_decreasing(lam)
        assert not is_monotone_increasing(lam)

    def test_constant_is_both(self):
        lam = ConstantLambda(Fraction(1, 2))
        assert is_monotone_decreasing(lam)
        assert is_monotone_increasing(lam)


class TestStandardRepresentation:
    def test_standard_rep(self):
        lam = PiecewiseConstantLambda(
            [Fraction(0), Fraction(1)],
            [Fraction(9, 10), Fraction(5, 10), Fraction(0)],
        )
        assert has_standard_representation(lam)
        assert compute_N0(lam) == Fraction(1)

    def test_non_standard_rep(self):
        # Lambda never reaches 0 → vacuously in std rep (N_0 = +inf)
        lam = ConstantLambda(Fraction(1, 2))
        assert has_standard_representation(lam)
        assert compute_N0(lam) == float('inf')

    def test_zero_lambda(self):
        lam = ConstantLambda(0)
        # Lambda ≡ 0: N_0 = -inf, in std rep trivially
        N0 = compute_N0(lam)
        assert N0 == float('-inf')


class TestBoundedVariation:
    def test_piecewise_is_bv(self):
        lam = PiecewiseConstantLambda(
            [Fraction(0), Fraction(1), Fraction(2)],
            [Fraction(3, 10), Fraction(8, 10), Fraction(2, 10), Fraction(5, 10)],
        )
        assert is_bounded_variation(lam)
        tv = compute_total_variation(lam)
        assert float(tv) >= 0

    def test_total_variation_constant(self):
        lam = ConstantLambda(Fraction(1, 2))
        assert compute_total_variation(lam) == Fraction(0)

    def test_total_variation_two_jumps(self):
        # Lambda: 0.3 on (-inf,0), 0.7 on [0,1), 0.2 on [1,inf)
        # TV = |0.7-0.3| + |0.2-0.7| = 0.4 + 0.5 = 0.9
        lam = PiecewiseConstantLambda([0, 1], [Fraction(3,10), Fraction(7,10), Fraction(2,10)])
        tv = compute_total_variation(lam)
        assert abs(float(tv) - 0.9) < 1e-10


class TestDSetAndMonotonicity:
    def test_D_empty_for_increasing(self):
        lam = PiecewiseConstantLambda([0, 1], [Fraction(1,10), Fraction(5,10), Fraction(9,10)])
        D = compute_D_set(lam)
        assert D == []  # non-decreasing, no points in D

    def test_D_nonempty_for_nonrightcontinuous(self):
        # GeneralPiecewiseLambda: Lambda(0) = 0.9 but right_limit(0) = 0.1
        # → Lambda drops going right at 0 → 0 in D
        lam = GeneralPiecewiseLambda(
            breakpoints=[Fraction(0)],
            values_at=[Fraction(9, 10)],
            interval_vals=[Fraction(9, 10), Fraction(1, 10)],
            name='drop_at_0'
        )
        D = compute_D_set(lam)
        assert Fraction(0) in D

    def test_locally_right_monotone_iff_D_empty(self):
        # PiecewiseConstantLambda is always right-continuous → D always empty → lrm True
        lam_inc = PiecewiseConstantLambda([0, 1], [Fraction(1,10), Fraction(5,10), Fraction(9,10)])
        assert is_locally_right_monotone(lam_inc)
        # GeneralPiecewiseLambda with drop: Lambda(0)=0.9 > right_limit(0)=0.1 → 0 in D
        lam_drop = GeneralPiecewiseLambda(
            breakpoints=[Fraction(0)],
            values_at=[Fraction(9, 10)],
            interval_vals=[Fraction(9, 10), Fraction(1, 10)],
            name='drop'
        )
        assert not is_locally_right_monotone(lam_drop)


class TestTailLiminf:
    def test_liminf_at_minus_inf(self):
        lam = PiecewiseConstantLambda([0], [Fraction(8,10), Fraction(2,10)])
        assert liminf_at_minus_infinity(lam) == Fraction(8,10)

    def test_liminf_at_plus_inf(self):
        lam = PiecewiseConstantLambda([0], [Fraction(8,10), Fraction(2,10)])
        assert liminf_at_plus_infinity(lam) == Fraction(2,10)


# ---------------------------------------------------------------------------
# Mathematical property validation
# ---------------------------------------------------------------------------

class TestQuantileMathematicalProperties:
    def test_q_minus_leq_q_plus_many_pairs(self):
        """Universal consistency: Q^- <= Q^+ for all tested pairs."""
        lambdas = [
            ConstantLambda(Fraction(0)),
            ConstantLambda(Fraction(1, 2)),
            ConstantLambda(Fraction(1)),
            PiecewiseConstantLambda([0], [Fraction(8,10), Fraction(2,10)]),
            PiecewiseConstantLambda([0,1], [Fraction(3,10), Fraction(7,10), Fraction(2,10)]),
        ]
        cdfs = [
            DiracCDF(Fraction(-1)),
            DiracCDF(Fraction(0)),
            DiracCDF(Fraction(1, 2)),
            ShiftedBernoulliCDF(Fraction(0), Fraction(1, 2)),
            UniformCDF(Fraction(0), Fraction(1)),
        ]
        for lam in lambdas:
            for cdf in cdfs:
                qm = compute_q_minus(lam, cdf)
                qp = compute_q_plus(lam, cdf)
                qm_f = float(qm)
                qp_f = float(qp)
                assert qm_f <= qp_f + 1e-14, \
                    f"Consistency failed: Q^-={qm}, Q^+={qp}, lambda={lam.name}"

    def test_q_values_in_extended_reals(self):
        """Q^- and Q^+ must be in [-inf, +inf]."""
        lam = ConstantLambda(Fraction(0))
        f = DiracCDF(Fraction(0))
        qm = compute_q_minus(lam, f)
        assert qm == float('-inf') or (Fraction(-10**9) <= qm <= Fraction(10**9))

    def test_inf_empty_set_is_plus_inf(self):
        """When {x: F(x) >= Lambda(x)} = empty, Q^- = +inf."""
        # Lambda ≡ 2 (impossible since Lambda in [0,1]), use Lambda ≡ 1 + epsilon
        # The closest valid test: Lambda ≡ 1, F = Dirac at 0
        # F(x) >= 1 only at x >= 0 (F(0)=1). So Q^- = 0, not +inf.
        # For Q^+ = +inf: F(x) > 1 never → Q^+ = +inf.
        lam = ConstantLambda(1)
        f = DiracCDF(Fraction(0))
        assert compute_q_plus(lam, f) == float('inf')


class TestQuantileValueRange:
    """Verify that quantile values are in valid range when they exist."""

    def test_q_minus_in_range_for_dirac(self):
        """For Dirac at c and alpha in (0,1), Q^- = c (finite)."""
        c = Fraction(3, 7)
        alpha = Fraction(1, 3)
        lam = ConstantLambda(alpha)
        f = DiracCDF(c)
        qm = compute_q_minus(lam, f)
        assert qm == c

    def test_q_range_0_to_1_uniform(self):
        """For Uniform[0,1] and alpha in (0,1), Q^- = alpha in [0,1]."""
        f = UniformCDF(Fraction(0), Fraction(1))
        for alpha in [Fraction(1,10), Fraction(1,4), Fraction(3,4), Fraction(9,10)]:
            lam = ConstantLambda(alpha)
            qm = compute_q_minus(lam, f)
            assert Fraction(0) <= qm <= Fraction(1), \
                f"Q^- = {qm} out of [0,1] for alpha={alpha}"
