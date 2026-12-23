"""Exact toy census of generative entropy-constrained vector quantization.

Self-defined toy model inspired by the abstract of G-ECVQ
(arXiv:2612.36247).  Only the abstract was read; nothing here reproduces
the authors' definitions, bounds, predictor, or experiments.

Model (all arithmetic exact, fractions.Fraction):
  - source patches x_i in Q^2, codebook centres c_j in Q^2;
  - generative decoder with shared noise eps in {-1, +1} (equiprobable):
        R(c, eps) = M c + eps * (d + S c)
    so E[R] = M c and expected MSE of assigning patch x to codeword j is
        D(x, j) = ||M c_j - x||^2 + ||d + S c_j||^2      (exact)
    while the feature error is F(x, j) = ||c_j - x||^2.
  - contextual coding cost: integer bits, first patch by a fixed length
    table, later patches by a cost depending on the previous index.
  - an assignment maps each patch to a codeword; objectives are
    sum D + lam * rate (generative) or sum F + lam * rate (feature).
"""
from fractions import Fraction
from functools import lru_cache
from itertools import product

F = Fraction

# Decoder: shear + anisotropic gain, noise gain depends on the centre.
M = ((F(1), F(1, 2)), (F(0), F(1, 4)))
S = ((F(0), F(1, 2)), (F(1, 4), F(0)))
D0 = (F(1, 4), F(0))

# Codebook: 3x3 grid minus the centre, spacing 3/4.
CODEBOOK = tuple(
    (F(3, 4) * a, F(3, 4) * b)
    for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)
)
K = len(CODEBOOK)  # 8

# Fixed first-patch lengths and contextual costs (integer bits).
FIRST_BITS = (3, 3, 4, 2, 2, 4, 3, 3)


def context_bits(prev, j):
    if j == prev:
        return 1
    if j // 2 == prev // 2:
        return 2
    if abs(j - prev) == 1:
        return 3
    return 4


def matvec(A, v):
    return (A[0][0] * v[0] + A[0][1] * v[1], A[1][0] * v[0] + A[1][1] * v[1])


def norm2(v):
    return v[0] * v[0] + v[1] * v[1]


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1])


def recon(c, eps):
    mc = matvec(M, c)
    sc = matvec(S, c)
    return (mc[0] + eps * (D0[0] + sc[0]), mc[1] + eps * (D0[1] + sc[1]))


@lru_cache(maxsize=None)
def feature_error(x, j):
    return norm2(sub(CODEBOOK[j], x))


@lru_cache(maxsize=None)
def expected_mse(x, j):
    """E_eps ||R(c_j, eps) - x||^2, exact."""
    return sum(norm2(sub(recon(CODEBOOK[j], e), x)) for e in (1, -1)) / 2


@lru_cache(maxsize=None)
def deterministic_mse(x, j):
    """||M c_j - x||^2: expected MSE ignoring the noise-variance term."""
    return norm2(sub(matvec(M, CODEBOOK[j]), x))


def noise_var(j):
    sc = matvec(S, CODEBOOK[j])
    return norm2((D0[0] + sc[0], D0[1] + sc[1]))


def shared_noise_dist2(j, k):
    """E_eps ||R(c_j, eps) - R(c_k, eps)||^2 under shared noise, exact."""
    return sum(
        norm2(sub(recon(CODEBOOK[j], e), recon(CODEBOOK[k], e)))
        for e in (1, -1)
    ) / 2


def rate(assign):
    total = FIRST_BITS[assign[0]]
    for prev, j in zip(assign, assign[1:]):
        total += context_bits(prev, j)
    return total


def distortion(patches, assign, kind="mse"):
    fn = {"mse": expected_mse, "feature": feature_error,
          "det": deterministic_mse}[kind]
    return sum(fn(x, j) for x, j in zip(patches, assign))


def objective(patches, assign, lam, kind="mse"):
    return distortion(patches, assign, kind) + lam * rate(assign)



SCALE = 4096


def _table(patches, kind):
    """Integer distortion table (exact: SCALE * distortion)."""
    fn = {"mse": expected_mse, "feature": feature_error,
          "det": deterministic_mse}[kind]
    tab = []
    for x in patches:
        row = []
        for j in range(K):
            v = fn(x, j) * SCALE
            assert v.denominator == 1, (x, j, v)
            row.append(int(v))
        tab.append(tuple(row))
    return tab


def _obj_int(tab, assign, lam):
    """SCALE * (distortion + lam * rate) as a Fraction with small
    denominator; comparisons are exact."""
    return sum(tab[i][j] for i, j in enumerate(assign)) + SCALE * lam * rate(assign)


def all_assignments(n, allowed=None):
    if allowed is None:
        allowed = [range(K)] * n
    return product(*allowed)


def oracle(patches, lam, kind="mse", allowed=None):
    """Brute-force census optimum of distortion + lam * rate."""
    tab = _table(patches, kind)
    best, best_a = None, None
    for a in all_assignments(len(patches), allowed):
        v = _obj_int(tab, a, lam)
        if best is None or v < best:
            best, best_a = v, a
    return best_a, best / SCALE


def dp_oracle(patches, lam, kind="mse"):
    """Exact chain DP (state = previous index); must match census."""
    fn = {"mse": expected_mse, "feature": feature_error,
          "det": deterministic_mse}[kind]
    # dp[j] = (value, assignment) for processed patches ending in j
    dp = {j: (fn(patches[0], j) + lam * FIRST_BITS[j], (j,))
          for j in range(K)}
    for x in patches[1:]:
        ndp = {}
        for j in range(K):
            cand = [(v + fn(x, j) + lam * context_bits(p, j), a + (j,))
                    for p, (v, a) in dp.items()]
            ndp[j] = min(cand)
        dp = ndp
    return min(dp.values(), key=lambda t: t[0])[::-1]  # (assign, value)


def pareto_frontier(patches):
    """Nondominated (rate, expected MSE) pairs over the full census."""
    pts = {(rate(a), distortion(patches, a)) for a in all_assignments(len(patches))}
    front = []
    for r, d in sorted(pts):
        if not front or d < front[-1][1]:
            front.append((r, d))
    return front


def ars(patches, start, lam, predictor="true", max_steps=50):
    """Greedy add-remove-swap style local search: single-patch reassign
    moves, accepting the best predicted improvement of the generative
    objective.  predictor in {true, det, feature}: 'true' trial-decodes
    (exact expected MSE), the others predict the distortion change from
    deterministic / feature geometry while the rate change is known
    exactly.  Returns (assignment, steps) recording (predicted_delta,
    true_delta) of accepted moves, as Fractions."""
    kind = {"true": "mse", "det": "det", "feature": "feature"}[predictor]
    ptab, ttab = _table(patches, kind), _table(patches, "mse")
    cur = list(start)
    steps = []
    for _ in range(max_steps):
        cur_pred = _obj_int(ptab, cur, lam)
        cur_true = _obj_int(ttab, cur, lam)
        best = None
        for i in range(len(patches)):
            for j in range(K):
                if j == cur[i]:
                    continue
                cand = cur[:i] + [j] + cur[i + 1:]
                dpred = _obj_int(ptab, cand, lam) - cur_pred
                if dpred < 0 and (best is None or dpred < best[0]):
                    best = (dpred, cand)
        if best is None:
            break
        cand = best[1]
        steps.append((best[0] / SCALE,
                      (_obj_int(ttab, cand, lam) - cur_true) / SCALE))
        cur = cand
    return tuple(cur), steps


def max_saving_no_mse_increase(patches, base, allowed=None):
    """Oracle: max rate saving vs base subject to D <= D(base)."""
    tab = _table(patches, "mse")
    d0 = sum(tab[i][j] for i, j in enumerate(base))
    r0 = rate(base)
    best = 0
    for a in all_assignments(len(patches), allowed):
        if sum(tab[i][j] for i, j in enumerate(a)) <= d0:
            best = max(best, r0 - rate(a))
    return best


def ars_saving(patches, base, predictor="det", max_steps=50):
    """Greedy rate-saving search targeting no MSE increase: repeatedly
    take the move with the largest rate saving whose predicted MSE
    change is <= 0.  Returns (assignment, decisions) with decisions a
    list of (rate_saving, predicted_dD, true_dD)."""
    kind = {"true": "mse", "det": "det", "feature": "feature"}[predictor]
    ptab, ttab = _table(patches, kind), _table(patches, "mse")
    cur = list(base)
    decisions = []
    for _ in range(max_steps):
        cur_r = rate(cur)
        cur_pred = sum(ptab[i][j] for i, j in enumerate(cur))
        cur_true = sum(ttab[i][j] for i, j in enumerate(cur))
        best = None
        for i in range(len(patches)):
            for j in range(K):
                if j == cur[i]:
                    continue
                cand = cur[:i] + [j] + cur[i + 1:]
                saving = cur_r - rate(cand)
                dpred = sum(ptab[i][j] for i, j in enumerate(cand)) - cur_pred
                if saving > 0 and dpred <= 0:
                    key = (saving, -dpred)
                    if best is None or key > best[0]:
                        best = (key, cand, saving, dpred)
        if best is None:
            break
        _, cand, saving, dpred = best
        dtrue = sum(ttab[i][j] for i, j in enumerate(cand)) - cur_true
        decisions.append((saving, F(dpred, SCALE), F(dtrue, SCALE)))
        cur = cand
    return tuple(cur), decisions


def quant_center(x):
    """Continuous centre minimising expected MSE for source x:
    (M^T M + S^T S) c = M^T x - S^T d0, solved exactly."""
    def gram(A):
        return ((A[0][0] ** 2 + A[1][0] ** 2, A[0][0] * A[0][1] + A[1][0] * A[1][1]),
                (A[0][0] * A[0][1] + A[1][0] * A[1][1], A[0][1] ** 2 + A[1][1] ** 2))
    gm, gs = gram(M), gram(S)
    q = ((gm[0][0] + gs[0][0], gm[0][1] + gs[0][1]),
         (gm[1][0] + gs[1][0], gm[1][1] + gs[1][1]))
    rhs = (M[0][0] * x[0] + M[1][0] * x[1] - (S[0][0] * D0[0] + S[1][0] * D0[1]),
           M[0][1] * x[0] + M[1][1] * x[1] - (S[0][1] * D0[0] + S[1][1] * D0[1]))
    det = q[0][0] * q[1][1] - q[0][1] * q[1][0]
    return ((rhs[0] * q[1][1] - rhs[1] * q[0][1]) / det,
            (q[0][0] * rhs[1] - q[1][0] * rhs[0]) / det), q


def metric_dist2(c, center, q):
    d = sub(c, center)
    return d[0] * (q[0][0] * d[0] + q[0][1] * d[1]) + \
        d[1] * (q[1][0] * d[0] + q[1][1] * d[1])


def lcg_patches(seed, n):
    """Deterministic patches on the quarter grid in [-1, 1]^2."""
    state = seed % (2 ** 31)
    out = []
    for _ in range(n):
        coords = []
        for _ in range(2):
            state = (1103515245 * state + 12345) % (2 ** 31)
            coords.append(F(state % 9 - 4, 4))
        out.append(tuple(coords))
    return out
