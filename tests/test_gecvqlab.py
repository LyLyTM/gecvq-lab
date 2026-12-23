import unittest
from fractions import Fraction as F

from gecvqlab.core import (
    CODEBOOK, K, ars, ars_saving, context_bits, deterministic_mse,
    distortion, dp_oracle, expected_mse, feature_error, lcg_patches,
    max_saving_no_mse_increase, metric_dist2, noise_var, objective,
    oracle, pareto_frontier, quant_center, rate, recon,
    shared_noise_dist2, norm2, sub,
)

GRID = [(F(a, 4), F(b, 4)) for a in range(-4, 5) for b in range(-4, 5)]


class TestModel(unittest.TestCase):
    def test_expected_mse_decomposition(self):
        for x in GRID[::7]:
            for j in range(K):
                self.assertEqual(expected_mse(x, j),
                                 deterministic_mse(x, j) + noise_var(j))

    def test_shared_noise_identity(self):
        # D_j - D_k = <R_j - R_k, R_j + R_k - 2x>_eps exactly.
        x = (F(1, 4), F(-1, 2))
        for j in range(K):
            for k in range(K):
                lhs = expected_mse(x, j) - expected_mse(x, k)
                rhs = sum(
                    sum((recon(CODEBOOK[j], e)[i] - recon(CODEBOOK[k], e)[i]) *
                        (recon(CODEBOOK[j], e)[i] + recon(CODEBOOK[k], e)[i]
                         - 2 * x[i]) for i in range(2))
                    for e in (1, -1)) / 2
                self.assertEqual(lhs, rhs)

    def test_mismatch_exists(self):
        mis = sum(min(range(K), key=lambda j: feature_error(x, j)) !=
                  min(range(K), key=lambda j: expected_mse(x, j))
                  for x in GRID)
        self.assertEqual(mis, 45)

    def test_feature_up_mse_down_edits(self):
        fu = sum(1 for x in GRID for j in range(K) for k in range(K)
                 if j != k and feature_error(x, k) > feature_error(x, j)
                 and expected_mse(x, k) < expected_mse(x, j))
        self.assertEqual(fu, 454)

    def test_noise_var_spread(self):
        vals = [noise_var(j) for j in range(K)]
        self.assertGreater(max(vals), 20 * min(vals))

    def test_center_metric_argmin(self):
        for x in GRID:
            c, q = quant_center(x)
            bm = min(range(K), key=lambda j: expected_mse(x, j))
            bc = min(range(K), key=lambda j: metric_dist2(CODEBOOK[j], c, q))
            self.assertEqual(expected_mse(x, bm), expected_mse(x, bc))

    def test_center_shifted(self):
        x = (F(0), F(0))
        c, _ = quant_center(x)
        self.assertNotEqual(c, x)

    def test_rate_context(self):
        self.assertEqual(context_bits(3, 3), 1)
        self.assertGreater(rate((0, 7, 0, 7)), rate((4, 4, 4, 4)))


class TestAssignment(unittest.TestCase):
    def setUp(self):
        self.inst = [lcg_patches(1000 + s, 4) for s in range(12)]

    def test_dp_matches_census(self):
        for p in self.inst:
            for lam in (F(0), F(1, 20), F(1, 4)):
                self.assertEqual(dp_oracle(p, lam)[1], oracle(p, lam)[1])

    def test_feature_gap_positive(self):
        for p in self.inst:
            oa, ov = oracle(p, F(1, 20))
            fa, _ = oracle(p, F(1, 20), "feature")
            self.assertGreaterEqual(objective(p, fa, F(1, 20)), ov)

    def test_ars_true_never_worsens(self):
        for p in self.inst:
            fa, _ = oracle(p, F(1, 20), "feature")
            aa, steps = ars(p, fa, F(1, 20), "true")
            self.assertTrue(all(td < 0 for _, td in steps))
            self.assertLessEqual(objective(p, aa, F(1, 20)),
                                 objective(p, fa, F(1, 20)))

    def test_ars_feature_predictor_stuck(self):
        # Base is feature-optimal: feature-predicted ARS cannot move.
        for p in self.inst:
            fa, _ = oracle(p, F(1, 20), "feature")
            aa, steps = ars(p, fa, F(1, 20), "feature")
            self.assertEqual(steps, [])
            self.assertEqual(aa, fa)

    def test_ars_det_can_worsen(self):
        worse = 0
        for s in range(40):
            p = lcg_patches(1000 + s, 4)
            fa, _ = oracle(p, F(1, 20), "feature")
            _, steps = ars(p, fa, F(1, 20), "det")
            worse += sum(1 for _, td in steps if td > 0)
        self.assertGreater(worse, 0)

    def test_saving_oracle_bounds(self):
        for p in self.inst:
            base, _ = oracle(p, F(1, 20), "feature")
            allowed = [sorted(range(K), key=lambda j: feature_error(x, j))[:3]
                       for x in p]
            self.assertGreaterEqual(
                max_saving_no_mse_increase(p, base),
                max_saving_no_mse_increase(p, base, allowed))
            a, ds = ars_saving(p, base, "true")
            self.assertTrue(all(t <= 0 for _, _, t in ds))
            self.assertLessEqual(rate(base) - rate(a),
                                 max_saving_no_mse_increase(p, base))

    def test_pareto_nondominated(self):
        for p in self.inst[:4]:
            front = pareto_frontier(p)
            rates = [r for r, _ in front]
            dists = [d for _, d in front]
            self.assertEqual(rates, sorted(rates))
            self.assertTrue(all(b < a for a, b in zip(dists, dists[1:])))

    def test_lambda_monotone_rate(self):
        rates = []
        for lam in (F(0), F(1, 20), F(1, 4), F(1)):
            rates.append(sum(rate(oracle(p, lam)[0]) for p in self.inst))
        self.assertTrue(all(b <= a for a, b in zip(rates, rates[1:])))


if __name__ == "__main__":
    unittest.main()
