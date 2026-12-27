import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ford_fulkerson import primal_dual
from initialization import least_cost, northwest_corner
from modi import modi
from problem import C_NOM, D_NOM, S_NOM, residuals
from reference import solve_cvxpy
from revised_simplex import solve_transport

VARIANTS = [{}, {"rule": "bland"}, {"cached": True}, {"partial": True},
            {"cached": True, "partial": True}, {"cached": True, "partial": True, "stall": 1}]


def check(C, s, d, reference=False):
    m, n = C.shape
    objs = [primal_dual(C, s, d)["obj"]]
    for init in (northwest_corner, least_cost):
        X, B = init(C, s, d)
        assert len(B) == m + n - 1
        for kw in VARIANTS:
            r = modi(C, s, d, X, B, **kw)
            assert max(residuals(C, s, d, r["X"], r["u"], r["v"]).values()) < 1e-9
            objs.append(r["obj"])
        if m + n > 2:
            objs.append(solve_transport(C, s, d, B)["obj"])
    if reference:
        objs.append(solve_cvxpy(C, s, d)["obj"])
    assert np.ptp(objs) < 1e-6
    return objs[0]


def test_nominal():
    assert check(C_NOM, S_NOM, D_NOM, True) == 1060


def test_random_degenerate():
    rng = np.random.default_rng(464)
    for k in range(400):
        m, n = rng.integers(1, 9, 2)
        W = rng.integers(0, 4, (m, n))
        C = rng.integers(0, 12, (m, n)).astype(float)
        check(C, W.sum(1).astype(float), W.sum(0).astype(float), k % 20 == 0)


if __name__ == "__main__":
    test_nominal()
    test_random_degenerate()
    print("all tests passed")
