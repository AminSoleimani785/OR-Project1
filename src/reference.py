import time
import cvxpy as cp
import numpy as np
import scipy.sparse as sp

OPTIONS = dict(primal_feasibility_tolerance=1e-7, dual_feasibility_tolerance=1e-7)


def solve_cvxpy(C, s, d, time_limit=60.0):
    m, n = C.shape
    t0 = time.perf_counter()
    A = sp.vstack([sp.kron(sp.eye(m), np.ones((1, n))),
                   sp.kron(np.ones((1, m)), sp.eye(n))]).tocsr()
    x = cp.Variable(m * n, nonneg=True)
    con = A @ x == np.concatenate([s, d])
    prob = cp.Problem(cp.Minimize(C.ravel() @ x), [con])
    t1 = time.perf_counter()
    prob.solve(solver=cp.HIGHS, time_limit=time_limit, **OPTIONS)
    t2 = time.perf_counter()
    y = -con.dual_value  # CVXPY uses L = c'x + y'(Ax-b)
    st = prob.solver_stats
    return dict(X=x.value.reshape(m, n), u=y[:m], v=y[m:], obj=float(prob.value),
                iters=st.num_iters, status=prob.status, init=t1 - t0, time=t2 - t1,
                solver_time=st.solve_time)
