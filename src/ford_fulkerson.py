from collections import deque
import numpy as np


def label(X, a, b, adm):
    """One labelling pass of Ford-Fulkerson. Returns path (or None) and the labelled sets."""
    m, n = X.shape
    mu, lam = {i: None for i in range(m) if X[i].sum() < a[i]}, {}
    Q = deque(("r", i) for i in mu)
    while Q:
        kind, k = Q.popleft()
        if kind == "r":
            for j in range(n):
                if adm[k, j] and j not in lam:
                    lam[j] = k
                    Q.append(("c", j))
                    if X[:, j].sum() < b[j]:
                        path = []
                        while j is not None:
                            i = lam[j]
                            path.append((i, j, +1))
                            j = mu[i]
                            if j is not None:
                                path.append((i, j, -1))
                        return path, set(mu), set(lam)
        else:
            for i in range(m):
                if X[i, k] > 0 and i not in mu:
                    mu[i] = k
                    Q.append(("r", i))
    return None, set(mu), set(lam)


def augment(X, a, b, path):
    i0, j0 = path[-1][0], path[0][1]
    q = min([a[i0] - X[i0].sum(), b[j0] - X[:, j0].sum()] + [X[i, j] for i, j, g in path if g < 0])
    for i, j, g in path:
        X[i, j] += g * q
    return q


def primal_dual(C, a, b):
    """Primal-dual method: max flow on admissible cells, then a dual update from the min cut."""
    al = C.min(1)
    be = (C - al[:, None]).min(0)
    X, log = np.zeros_like(C), []
    while True:
        adm = np.isclose(C - al[:, None] - be, 0)
        while True:
            path, I, J = label(X, a, b, adm)
            if path is None:
                break
            augment(X, a, b, path)
        log.append(dict(flow=X.sum(), dual=a @ al + b @ be))
        if np.isclose(X.sum(), a.sum()):
            return dict(X=X, u=al, v=be, obj=float((C * X).sum()), trace=log)
        R = C - al[:, None] - be
        k = min(R[i, j] for i in I for j in range(C.shape[1]) if j not in J)
        for i in I:
            al[i] += k
        for j in J:
            be[j] -= k
