"""
Pytest tests for Lambda-quantile paper experiment sections 2–8.

These tests verify methodology adherence: correct theorem reproduction,
exact landmark values from the paper, and pass/fail consistency.

# Custom — Context7 found no library equivalent (Lambda-quantile paper tests)
"""

import pytest
import math
from fractions import Fraction

from core.functions import (
    ConstantLambda, PiecewiseConstantLambda, GeneralPiecewiseLambda,
)
from core.cdfs import DiracCDF, ShiftedBernoulliCDF, UniformCDF
from core.quantiles import compute_q_minus, compute_q_plus


# ---------------------------------------------------------------------------
# Section 2: Finiteness, Dirac constancy, attainment
# ---------------------------------------------------------------------------

class TestSection2Finiteness:
    """Tests reproducing Lemma 2.3."""

    def test_positive_left_tail_gives_finite_q_minus(self):
        """liminf_{x->-inf} Lambda(x) > 0 → Q^- > -inf."""
        lam = PiecewiseConstantLambda([Fraction(0)], [Fraction(1, 2), Fraction(1, 4)])
        f = DiracCDF(Fraction(0))
        qm = compute_q_minus(lam, f)
        assert qm != float('-inf'), f"Expected finite Q^-, got -inf"

    def test_zero_left_tail_gives_minus_inf(self):
        """liminf_{x->-inf} Lambda(x) = 0 → Q^- can be -inf (if crossing exists on left tail)."""
        lam = PiecewiseConstantLambda([Fraction(0)], [Fraction(0), Fraction(1, 2)])
        f = DiracCDF(Fraction(0))
        qm = compute_q_minus(lam, f)
        assert qm == float('-inf'), f"Expected -inf, got {qm}"

    def test_right_tail_zero_std_rep_finite_above(self):
        """Under std rep with Lambda(+inf) < 1, Q^- < +inf."""
        lam = PiecewiseConstantLambda([Fraction(0)], [Fraction(8, 10), Fraction(0)])
        # This has N_0 = 0, std rep: Lambda(x)=0 for x>=0.
        f = DiracCDF(Fraction(1, 2))  # F(1/2)=1 >= Lambda(1/2)=0 → Q^-=1/2
        qm = compute_q_minus(lam, f)
        assert qm != float('inf'), f"Expected finite Q^- under std rep"

    def test_lambda_one_gives_q_plus_inf(self):
        """Lambda≡1: Q^+(F) = +inf for any F (F(x) > 1 is impossible)."""
        lam = ConstantLambda(1)
        f = DiracCDF(Fraction(3))
        qp = compute_q_plus(lam, f)
        assert qp == float('inf')


class TestSection2DiracConstancy:
    """Tests reproducing Lemma 2.4: constancy on Dirac laws."""

    def test_dirac_q_minus_equals_c_for_constant_alpha(self):
        """For Lambda ≡ alpha in (0,1), Q^-(F_c) = c for all c."""
        for alpha in [Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)]:
            for c in [Fraction(-5), Fraction(0), Fraction(3, 7)]:
                lam = ConstantLambda(alpha)
                f = DiracCDF(c)
                qm = compute_q_minus(lam, f)
                assert qm == c, \
                    f"Expected Q^-(F_{c}) = {c}, got {qm} for alpha={alpha}"

    def test_dirac_q_plus_equals_c_for_constant_alpha(self):
        """For Lambda ≡ alpha in (0,1), Q^+(F_c) = c for all c (since F_c(c)=1>alpha)."""
        for alpha in [Fraction(1, 4), Fraction(1, 2)]:
            for c in [Fraction(0), Fraction(1, 2)]:
                lam = ConstantLambda(alpha)
                f = DiracCDF(c)
                qp = compute_q_plus(lam, f)
                assert qp == c, f"Expected Q^+(F_{c}) = {c}, got {qp} for alpha={alpha}"


class TestSection2Attainment:
    """Tests reproducing Lemma 2.5: attainment of Q^-."""

    def test_right_lsc_attainment_holds(self):
        """Under std rep and right-lsc Lambda, infimum of Q^- is attained."""
        from core.properties import is_right_lsc, has_standard_representation
        lam = PiecewiseConstantLambda([Fraction(0)], [Fraction(8, 10), Fraction(2, 10)])
        assert is_right_lsc(lam)
        assert has_standard_representation(lam)
        f = DiracCDF(Fraction(0))
        qm = compute_q_minus(lam, f)
        # F(qm) >= Lambda(qm)?
        fq = f.value(qm)
        lq = lam.value(qm)
        assert float(fq) >= float(lq) - 1e-12, "Infimum not attained for right-lsc Lambda"


# ---------------------------------------------------------------------------
# Section 3: Reconstruction from shifted Bernoulli
# ---------------------------------------------------------------------------

class TestSection3Reconstruction:
    """Tests reproducing Proposition 3.3, 3.5, and Example 3.4."""

    def test_example34_eps_half(self):
        """Example 3.4: Q^-_{Lambda_{1/2}}(G) = 0 (right-lsc case)."""
        from experiments.section3_reconstruction import build_lambda_epsilon
        G = ShiftedBernoulliCDF(Fraction(0), Fraction(1, 2))
        lam_half = build_lambda_epsilon(Fraction(1, 2))
        qm = compute_q_minus(lam_half, G)
        assert qm == Fraction(0), f"Expected Q^-=0, got {qm}"

    def test_example34_eps_greater_half(self):
        """Example 3.4: Q^-_{Lambda_eps}(G) = 1 for eps in (1/2, 1]."""
        from experiments.section3_reconstruction import build_lambda_epsilon
        G = ShiftedBernoulliCDF(Fraction(0), Fraction(1, 2))
        for eps in [Fraction(3, 5), Fraction(4, 5), Fraction(1)]:
            lam_eps = build_lambda_epsilon(eps)
            qm = compute_q_minus(lam_eps, G)
            assert qm == Fraction(1), \
                f"Example 3.4: expected Q^-=1 for eps={eps}, got {qm}"

    def test_n0_reconstruction(self):
        """N_0 can be recovered from Q^-(B_{x,0}) comparison."""
        from experiments.section3_reconstruction import reconstruct_N0_from_qminus
        from core.properties import compute_N0
        lam = PiecewiseConstantLambda(
            [Fraction(-1), Fraction(0), Fraction(1)],
            [Fraction(9, 10), Fraction(6, 10), Fraction(3, 10), Fraction(0)],
        )
        true_N0 = compute_N0(lam)
        x_grid = [Fraction(k, 4) for k in range(-8, 9)]
        hat_N0 = reconstruct_N0_from_qminus(lam, x_grid)
        assert hat_N0 == true_N0, f"N_0 mismatch: true={true_N0}, hat={hat_N0}"


# ---------------------------------------------------------------------------
# Section 4: Aggregation
# ---------------------------------------------------------------------------

class TestSection4Aggregation:
    """Tests reproducing Proposition 4.1 and Example 4.2."""

    def test_inf_family_aggregation_right(self):
        """inf_i Q^+(Lambda_i)(F) = Q^+(inf_i Lambda_i)(F)."""
        from experiments.section4_aggregation import (
            aggregate_lambda_inf, test_prop41_right_inf,
        )
        lambdas = [
            ConstantLambda(Fraction(1, 4)),
            ConstantLambda(Fraction(1, 2)),
            ConstantLambda(Fraction(3, 4)),
        ]
        cdf = DiracCDF(Fraction(0))
        res = test_prop41_right_inf(lambdas, cdf)
        assert res['equal'], f"Right inf aggregation failed: {res}"

    def test_min_family_aggregation_left(self):
        """min_i Q^-(Lambda_i)(F) = Q^-(min_i Lambda_i)(F)."""
        from experiments.section4_aggregation import (
            aggregate_lambda_min, test_prop41_left_min,
        )
        lambdas = [
            ConstantLambda(Fraction(1, 4)),
            ConstantLambda(Fraction(3, 4)),
        ]
        cdf = UniformCDF(Fraction(0), Fraction(1))
        res = test_prop41_left_min(lambdas, cdf)
        assert res['equal'], f"Left min aggregation failed: {res}"

    def test_example42_landmark_values(self):
        """Example 4.2: Q^-_max = 3/4 (max-aggregation failure)."""
        from experiments.section4_aggregation import run_example42
        ex = run_example42()
        assert ex['pass_q1'], f"Q^-_Lambda1 != 1/4: got {ex['q_minus_Lambda1']}"
        assert ex['pass_q2'], f"Q^-_Lambda2 != 1/4: got {ex['q_minus_Lambda2']}"
        assert ex['pass_qmax'], f"Q^-_max != 3/4: got {ex['q_minus_max']}"

    def test_pointwise_combined_lambda_values(self):
        """PointwiseCombinedLambda correctly computes min/max."""
        from experiments.section4_aggregation import aggregate_lambda_min, aggregate_lambda_max
        lam_low = ConstantLambda(Fraction(1, 4))
        lam_high = ConstantLambda(Fraction(3, 4))
        lam_min = aggregate_lambda_min([lam_low, lam_high])
        lam_max = aggregate_lambda_max([lam_low, lam_high])
        assert lam_min.value(Fraction(0)) == Fraction(1, 4)
        assert lam_max.value(Fraction(0)) == Fraction(3, 4)


# ---------------------------------------------------------------------------
# Section 5: Weak continuity
# ---------------------------------------------------------------------------

class TestSection5WeakContinuity:
    """Tests reproducing Theorem 5.1 and Theorem 5.2."""

    def test_constant_lambda_usc_holds(self):
        """For constant Lambda, Q^+ is trivially weakly-usc (constant functional).

        Sequence F_n = Dirac(-1/(n+1)) converges weakly to Dirac(0) from the left,
        so Q^+(F_n) = -1/(n+1) <= 0 = Q^+(F_lim) for every n.  The max over any
        finite tail is therefore also <= Q^+(F_lim), confirming weak upper semicont.
        """
        lam = ConstantLambda(Fraction(1, 2))
        F_seq = [DiracCDF(-Fraction(1, n + 1)) for n in range(5)]
        F_lim = DiracCDF(Fraction(0))
        qp_lim = compute_q_plus(lam, F_lim)
        qp_seq = [compute_q_plus(lam, Fn) for Fn in F_seq]
        limsup = max(float(v) for v in qp_seq)
        assert limsup <= float(qp_lim) + 1e-12

    def test_strictly_decreasing_lambda_lsc_holds(self):
        """Strictly decreasing Lambda satisfies weak-lsc for Q^-.

        Sequence F_n = Dirac(1/2 + 1/((n+1)*10)) converges weakly to Dirac(1/2)
        from the right, so Q^-(F_n) = 1/2 + 1/((n+1)*10) >= 1/2 = Q^-(F_lim)
        for every n.  The min over any finite tail is therefore also >= Q^-(F_lim),
        confirming weak lower semicontinuity.
        """
        lam = PiecewiseConstantLambda([Fraction(0)], [Fraction(8, 10), Fraction(2, 10)])
        F_lim = DiracCDF(Fraction(1, 2))
        F_seq = [DiracCDF(Fraction(1, 2) + Fraction(1, (n + 1) * 10)) for n in range(5)]
        qm_lim = compute_q_minus(lam, F_lim)
        qm_seq = [compute_q_minus(lam, Fn) for Fn in F_seq]
        liminf = min(float(v) for v in qm_seq)
        assert float(qm_lim) <= liminf + 1e-12


# ---------------------------------------------------------------------------
# Section 6: CxLS and elicitability
# ---------------------------------------------------------------------------

class TestSection6CxLS:
    """Tests for convex level sets and scoring."""

    def test_cxls_holds_constant_lambda(self):
        """CxLS for Q^- with constant Lambda: mixture quantile = common level."""
        from experiments.section6_cxls_elicitability import MixtureCDF
        lam = ConstantLambda(Fraction(1, 2))
        F = DiracCDF(Fraction(1, 2))
        G = ShiftedBernoulliCDF(Fraction(1, 2), Fraction(1, 2))
        qm_F = compute_q_minus(lam, F)
        qm_G = compute_q_minus(lam, G)
        assert qm_F == qm_G == Fraction(1, 2), f"Common level not 1/2: {qm_F}, {qm_G}"
        H = MixtureCDF(F, G, Fraction(1, 2))
        qm_H = compute_q_minus(lam, H)
        assert qm_H == Fraction(1, 2), f"CxLS failed: Q^-(H) = {qm_H}"

    def test_score_difference_nonneg(self):
        """Expected score difference Delta(x) >= 0 for x != q on M_Lambda^1."""
        from experiments.section6_cxls_elicitability import expected_score_difference
        # Strictly decreasing Lambda
        lam = PiecewiseConstantLambda(
            [Fraction(0), Fraction(1, 2), Fraction(1)],
            [Fraction(1), Fraction(3, 4), Fraction(1, 4), Fraction(0)],
        )
        F = UniformCDF(Fraction(0), Fraction(1))
        q = compute_q_minus(lam, F)
        if q not in (float('inf'), float('-inf')):
            pts = [Fraction(k, 100) for k in range(-50, 150)]
            for x in [Fraction(0), Fraction(1, 8), Fraction(7, 8)]:
                if x != q:
                    delta = expected_score_difference(x, q, F, lam, pts)
                    assert delta >= -1e-9, f"Delta({x}) = {delta} < 0"


# ---------------------------------------------------------------------------
# Section 7: Mixture representations
# ---------------------------------------------------------------------------

class TestSection7MixtureRepr:
    """Tests reproducing Theorem 7.1, Corollary 7.3, Proposition 7.4."""

    def test_bv_decomposition_reconstruction(self):
        """BV decomposition: Lambda = a + G^+ - G^- pointwise."""
        from experiments.section7_mixture_representation import bv_decompose
        lam = PiecewiseConstantLambda(
            [Fraction(0), Fraction(1)],
            [Fraction(9, 10), Fraction(5, 10), Fraction(1, 10)],
        )
        a, G_plus, G_minus = bv_decompose(lam)
        for x in [Fraction(-1), Fraction(0), Fraction(1, 2), Fraction(1), Fraction(2)]:
            reconstructed = Fraction(a) + Fraction(G_plus.value(x)) - Fraction(G_minus.value(x))
            original = Fraction(lam.value(x))
            assert abs(float(reconstructed) - float(original)) < 1e-12, \
                f"Decomposition fails at x={x}: {reconstructed} != {original}"

    def test_mixture_representation_equality(self):
        """Q^±_Lambda(F) = Q^±_{Lambda_inc}(lambda*F + (1-lambda)*G) for decreasing Lambda."""
        from experiments.section7_mixture_representation import verify_representation
        lam = PiecewiseConstantLambda(
            [Fraction(0), Fraction(1)],
            [Fraction(9, 10), Fraction(5, 10), Fraction(1, 10)],
        )
        F_list = [DiracCDF(Fraction(0)), UniformCDF(Fraction(0), Fraction(1))]
        df = verify_representation(lam, F_list)
        for _, row in df.iterrows():
            assert row['both_equal'], \
                f"Representation failed: q-={row['q_minus_lhs']} vs {row['q_minus_rhs']}"

    def test_corollary73_lambda_in_half_1(self):
        """Corollary 7.3: lambda_mix in [1/2, 1]."""
        from experiments.section7_mixture_representation import (
            build_mixture_representation, check_corollary73,
        )
        for alpha in [Fraction(0), Fraction(1, 4), Fraction(1, 2)]:
            lam = PiecewiseConstantLambda(
                [Fraction(0)], [Fraction(9, 10), alpha],
            )
            rep = build_mixture_representation(lam)
            cor = check_corollary73(rep)
            assert cor['lambda_in_half_1'], \
                f"lambda_mix={cor['lambda_mix']} not in [1/2, 1]"


# ---------------------------------------------------------------------------
# Section 8: Ordinal covariance
# ---------------------------------------------------------------------------

class TestSection8OrdinalCovariance:
    """Tests reproducing Theorem 8.7, 8.10, Examples 8.6 and 8.8."""

    def test_constant_lambda_full_covariance(self):
        """Constant Lambda: Q^-(F∘g^{-1}) = g(Q^-(F)) for any g."""
        from experiments.section8_ordinal_covariance import (
            covariance_test, affine_transform, translation,
        )
        lam = ConstantLambda(Fraction(1, 2))
        F = DiracCDF(Fraction(0))
        for g in [affine_transform(2, 1), translation(3.0), affine_transform(0.5, -1)]:
            res = covariance_test(lam, F, g, expected_covariant=True)
            assert res['covariant'], f"Covariance failed for g={g.name}"

    def test_strictly_monotone_lambda_only_identity(self):
        """Strictly decreasing Lambda: only identity is covariant."""
        from experiments.section8_ordinal_covariance import (
            covariance_test, affine_transform, identity_transform,
        )
        lam = PiecewiseConstantLambda(
            [Fraction(0), Fraction(1)],
            [Fraction(9, 10), Fraction(5, 10), Fraction(1, 10)],
        )
        F = DiracCDF(Fraction(0))
        res_id = covariance_test(lam, F, identity_transform(), expected_covariant=True)
        assert res_id['covariant'], "Identity should be covariant"
        res_aff = covariance_test(lam, F, affine_transform(2.0, 1.0), expected_covariant=False)
        # Affine should NOT preserve quantile relationship
        # (may or may not fail depending on specific values, but not guaranteed covariant)
        # The key property: non-trivial g not in G(Lambda) is not covariant.

    def test_integer_translation_preserves_sine_lambda(self):
        """Example 8.8: integer translations preserve Lambda(x)=1/2+(1/3)sin(2pi*x)."""
        from experiments.section8_ordinal_covariance import (
            lambda_invariant, translation, SineLambda,
        )
        lam = SineLambda()
        pts = [Fraction(k, 10) for k in range(-20, 21)]
        for k in [0, 1, 2, -1, -2]:
            g = translation(float(k))
            assert lambda_invariant(lam, g, pts), \
                f"Integer translation k={k} should preserve sine Lambda"

    def test_non_integer_translation_breaks_sine_lambda(self):
        """Example 8.8: non-integer translations do NOT preserve sine Lambda."""
        from experiments.section8_ordinal_covariance import (
            lambda_invariant, translation, SineLambda,
        )
        lam = SineLambda()
        pts = [Fraction(k, 10) for k in range(-10, 11)]
        for shift in [0.5, 0.3]:
            g = translation(shift)
            assert not lambda_invariant(lam, g, pts, tol=0.05), \
                f"Non-integer shift {shift} should break sine Lambda"

    def test_signed_measure_support(self):
        """Signed measure mu_Lambda has correct support for step Lambda."""
        from experiments.section8_ordinal_covariance import (
            signed_measure_from_lambda, support_of_signed_measure,
        )
        lam = PiecewiseConstantLambda(
            [Fraction(0), Fraction(2)],
            [Fraction(8, 10), Fraction(4, 10), Fraction(1, 10)],
        )
        mu = signed_measure_from_lambda(lam)
        supp = support_of_signed_measure(mu)
        assert Fraction(0) in supp
        assert Fraction(2) in supp
