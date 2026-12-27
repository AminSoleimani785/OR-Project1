import time
import numpy as np
from scipy.linalg import lu_factor, lu_solve


def revised_simplex(A, b, c, basis, rule="dantzig", stall=20, tol=1e-9,
                    time_limit=60.0, trace=False):
    """min c'x, Ax=b, x>=0 from a feasible basis. A must have full row rank."""
    basis = list(basis)
    M, N = A.shape
    log, it, degenerate, zero_run = [], 0, 0, 0
    status, t0 = "optimal", time.perf_counter()
    while True:
        lu = lu_factor(A[:, basis])
        xB = lu_solve(lu, b)
        y = lu_solve(lu, c[basis], trans=1)
        r = c - A.T @ y
        r[basis] = 0.0
        # Dantzig pricing falls back to Bland after a run of degenerate pivots
        if rule == "bland" or zero_run >= stall:
            neg = np.flatnonzero(r < -tol)
            q = int(neg[0]) if neg.size else -1
        else:
            q = int(r.argmin())
            q = q if r[q] < -tol else -1
        rec = dict(it=it, basis=list(basis), xB=xB.copy(), y=y.copy(), r=r.copy(),
                   obj=float(c[basis] @ xB), enter=None, leave=None, theta=None)
        if trace:
            log.append(rec)
        if q < 0:
            break
        if time.perf_counter() - t0 > time_limit:
            status = "time_limit"
            break
        w = lu_solve(lu, A[:, q])
        pos = np.flatnonzero(w > tol)
        if pos.size == 0:
            status = "unbounded"
            break
        ratio = np.maximum(xB[pos], 0) / w[pos]
        theta = ratio.min()
        k = min(pos[ratio <= theta + tol], key=lambda i: basis[i])
        rec.update(enter=q, leave=basis[k], theta=float(theta), direction=-w)
        zero_run = zero_run + 1 if theta <= tol else 0
        degenerate += theta <= tol
        basis[k] = q
        it += 1
    x = np.zeros(N)
    x[basis] = xB
    return dict(x=x, y=y, basis=basis, obj=float(c @ x), iters=it, degenerate=int(degenerate),
                status=status, time=time.perf_counter() - t0, trace=log)


def solve_transport(C, s, d, basis, **kw):
    """Drops the redundant last demand row (so v_n = 0) and runs revised simplex."""
    from problem import build_lp
    m, n = C.shape
    A, b, c = build_lp(C, s, d)
    res = revised_simplex(A[:-1], b[:-1], c, [i * n + j for i, j in basis], **kw)
    y = np.append(res["y"], 0.0)
    res.update(X=res["x"].reshape(m, n), u=y[:m], v=y[m:])
    return res
