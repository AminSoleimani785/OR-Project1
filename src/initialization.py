import numpy as np


def _allocate(s, d, cells):
    s, d = np.array(s, float).tolist(), np.array(d, float).tolist()
    if abs(sum(s) - sum(d)) > 1e-9 * max(1, sum(s)):
        raise ValueError("unbalanced problem")
    m, n = len(s), len(d)
    row, col, nr, nc = [True] * m, [True] * n, m, n
    X, basis = np.zeros((m, n)), []
    for i, j in cells:
        if not (row[i] and col[j]):
            continue
        q = min(s[i], d[j])
        X[i, j] = q
        basis.append((i, j))
        s[i] -= q
        d[j] -= q
        # close exactly one line per step, so ties leave a zero-flow basic route
        if nc == 1 or (s[i] <= d[j] and nr > 1):
            row[i], nr = False, nr - 1
        else:
            col[j], nc = False, nc - 1
        if len(basis) == m + n - 1:
            break
    return X, basis


def northwest_corner(C, s, d):
    m, n = C.shape
    return _allocate(s, d, ((i, j) for i in range(m) for j in range(n)))


def least_cost(C, s, d):
    order = np.argsort(C, axis=None, kind="stable")
    return _allocate(s, d, zip(*(a.tolist() for a in np.unravel_index(order, C.shape))))
