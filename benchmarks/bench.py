"""8 exact tables for gecvq-lab.  Run: python3 -m benchmarks.bench"""
import math
from fractions import Fraction as F

from gecvqlab.core import (
    K, ars, ars_saving, context_bits, distortion, dp_oracle, expected_mse,
    feature_error, lcg_patches, max_saving_no_mse_increase, metric_dist2,
    noise_var, norm2, objective, oracle, pareto_frontier, quant_center,
    rate, recon, shared_noise_dist2, sub, CODEBOOK, all_assignments,
)

GRID = [(F(a, 4), F(b, 4)) for a in range(-4, 5) for b in range(-4, 5)]
INST = [lcg_patches(1000 + s, 4) for s in range(40)]


def t1_mismatch():
    print("== 1. Feature vs generative argmin (81 patch grid) ==")
    mis = sum(min(range(K), key=lambda j: feature_error(x, j)) !=
              min(range(K), key=lambda j: expected_mse(x, j)) for x in GRID)
    fu = sum(1 for x in GRID for j in range(K) for k in range(K)
             if j != k and feature_error(x, k) > feature_error(x, j)
             and expected_mse(x, k) < expected_mse(x, j))
    print(f"argmin mismatch {mis}/81 = {mis/81:.1%}; edits with feature "
          f"error up but expected MSE down {fu}/{81*56} = {fu/(81*56):.1%}")
    print(f"noise-variance term across codewords: "
          f"{float(min(noise_var(j) for j in range(K))):.4f} .. "
          f"{float(max(noise_var(j) for j in range(K))):.4f}")


def t2_center():
    print("== 2. Source-dependent quantization centre ==")
    sh = [math.sqrt(float(norm2(sub(quant_center(x)[0], x)))) for x in GRID]
    bad = 0
    for x in GRID:
        c, q = quant_center(x)
        bm = min(range(K), key=lambda j: expected_mse(x, j))
        bc = min(range(K), key=lambda j: metric_dist2(CODEBOOK[j], c, q))
        bad += expected_mse(x, bm) != expected_mse(x, bc)
    print(f"centre shift from source: mean {sum(sh)/len(sh):.3f}, "
          f"max {max(sh):.3f} (codebook spacing 0.75); nearest-to-centre "
          f"in metric Q disagrees with MSE argmin on {bad}/81")


def t3_bound():
    print("== 3. Shared-noise shift bound tightness ==")
    ratios = []
    for x in GRID:
        for j in range(K):
            for k in range(j + 1, K):
                d = abs(float(expected_mse(x, k) - expected_mse(x, j)))
                s = sum(norm2(tuple(recon(CODEBOOK[j], e)[i] +
                                    recon(CODEBOOK[k], e)[i] - 2 * x[i]
                                    for i in range(2))) for e in (1, -1)) / 2
                b = math.sqrt(float(shared_noise_dist2(j, k))) * \
                    math.sqrt(float(s))
                if b > 0:
                    ratios.append(d / b)
    print(f"|dD| / (rms shift * rms residual-sum): max {max(ratios):.4f}, "
          f"mean {sum(ratios)/len(ratios):.3f} over {len(ratios)} pairs")


def t4_lambda():
    print("== 4. Oracle rate-distortion vs lambda (40 instances, 4 patches) ==")
    for lam in [F(0), F(1, 100), F(1, 20), F(1, 10), F(1, 4), F(1, 2), F(1)]:
        R = D = fg = 0
        for p in INST:
            oa, ov = oracle(p, lam)
            fa, _ = oracle(p, lam, "feature")
            R += rate(oa); D += float(distortion(p, oa))
            fg += float(objective(p, fa, lam) - ov)
        print(f"lam={float(lam):.2f} rate {R/40:.2f} bits  D {D/40:.4f}  "
              f"feature-ECVQ objective gap {fg/40:.4f}")


def t5_ars():
    print("== 5. ARS local search from feature-ECVQ start ==")
    for lam in [F(1, 20), F(1, 4)]:
        for pred in ["true", "det", "feature"]:
            g = exc = dec = 0
            for p in INST:
                oa, ov = oracle(p, lam)
                fa, _ = oracle(p, lam, "feature")
                aa, steps = ars(p, fa, lam, pred)
                g += float(objective(p, aa, lam) - ov)
                dec += len(steps)
                exc += sum(1 for pd, td in steps if td > 0)
            print(f"lam={float(lam):.2f} predictor={pred:7s} gap {g/40:.5f} "
                  f"steps {dec} true-worse {exc}/{dec}")


def t6_saving():
    print("== 6. Rate saving at no MSE increase (base = feature-ECVQ) ==")
    sav_o = sav_f = 0
    for p in INST:
        base, _ = oracle(p, F(1, 20), "feature")
        sav_o += max_saving_no_mse_increase(p, base)
        allowed = [sorted(range(K), key=lambda j: feature_error(x, j))[:3]
                   for x in p]
        sav_f += max_saving_no_mse_increase(p, base, allowed)
    print(f"oracle saving {sav_o/40:.2f} bits/inst; fixed top-3 feature "
          f"list {sav_f/40:.2f}")
    for pred in ["true", "det", "feature"]:
        sav = exc = dec = feas = 0
        for p in INST:
            base, _ = oracle(p, F(1, 20), "feature")
            a, ds = ars_saving(p, base, pred)
            sav += rate(base) - rate(a); dec += len(ds)
            exc += sum(1 for _, _, t in ds if t > 0)
            feas += (rate(base) - rate(a)) if \
                distortion(p, a) <= distortion(p, base) else 0
        print(f"ARS predictor={pred:7s} saving {sav/40:.2f} feasible "
              f"{feas/40:.2f} decisions {dec} exceeding target {exc}/{dec}")


def t7_context():
    print("== 7. Ignoring contextual coding cost ==")
    for lam in [F(1, 20), F(1, 4)]:
        er = eo = 0
        for p in INST:
            oa, ov = oracle(p, lam)
            ua = min(all_assignments(len(p)),
                     key=lambda a: distortion(p, a))
            er += rate(ua) - rate(oa)
            eo += float(objective(p, ua, lam) - ov)
        print(f"lam={float(lam):.2f} distortion-only assignment pays "
              f"{er/40:.2f} extra bits, objective gap {eo/40:.4f}")
    print("context bits range:",
          min(context_bits(a, b) for a in range(K) for b in range(K)),
          "..", max(context_bits(a, b) for a in range(K) for b in range(K)))


def t8_pareto_dp():
    print("== 8. Pareto frontier + DP vs census ==")
    fronts = [pareto_frontier(p) for p in INST[:10]]
    print("frontier sizes (10 inst):", [len(f) for f in fronts])
    print("example frontier:", [(r, round(float(d), 4)) for r, d in fronts[0]])
    ok = all(dp_oracle(p, F(1, 20))[1] == oracle(p, F(1, 20))[1]
             for p in INST[:10])
    print("DP value == census value on 10 instances:", ok)


if __name__ == "__main__":
    for t in [t1_mismatch, t2_center, t3_bound, t4_lambda, t5_ars,
              t6_saving, t7_context, t8_pareto_dp]:
        t()
