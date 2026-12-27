import numpy as np

C_NOM = np.array([[8, 6, 10, 9], [9, 12, 13, 7], [14, 9, 16, 5]], float)
S_NOM = np.array([35, 50, 40], float)
D_NOM = np.array([30, 25, 40, 30], float)


def build_lp(C, s, d):
    """Standard form (row-major x): supply rows first, then demand rows."""
    m, n = C.shape
    A = np.vstack([np.kron(np.eye(m), np.ones((1, n))),
                   np.kron(np.ones((1, m)), np.eye(n))])
    return A, np.concatenate([s, d]).astype(float), C.ravel().astype(float)


def production_failure(p, s=(35, 35, 40)):
    """Balanced version of A(d): last row = external supplier, last column = unused capacity."""
    m, n = C_NOM.shape
    C = np.zeros((m + 1, n + 1))
    C[:m, :n] = C_NOM
    C[m, :n] = p
    s = np.asarray(s, float)
    return C, np.append(s, D_NOM.sum()), np.append(D_NOM, s.sum())


def random_instance(n, seed):
    # independent streams for W and for the costs
    rw, rc = [np.random.default_rng(q) for q in np.random.SeedSequence(seed).spawn(2)]
    W = rw.integers(0, 21, size=(n, n))
    C = rc.integers(1, 101, size=(n, n)).astype(float)
    return C, W.sum(1).astype(float), W.sum(0).astype(float)


def residuals(C, s, d, X, u, v):
    A, b, c = build_lp(C, s, d)
    x, y = X.ravel(), np.concatenate([u, v])
    px, dy = c @ x, b @ y
    return dict(eps_p=np.abs(A @ x - b).max(),
                eps_n=np.maximum(-x, 0).max(),
                eps_d=np.maximum(A.T @ y - c, 0).max(),
                eps_g=abs(px - dy) / max(1, abs(px), abs(dy)))
