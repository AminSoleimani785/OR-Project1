import time
import numpy as np


class Tree:
    """Basis spanning tree; rows are nodes 0..m-1, columns are nodes m..m+n-1."""

    def __init__(self, C, basis):
        self.m, self.n = C.shape
        self.K = self.m + self.n
        self.c = C.tolist()
        self.adj = [set() for _ in range(self.K)]
        for i, j in basis:
            self.adj[i].add(self.m + j)
            self.adj[self.m + j].add(i)
        self.rebuild()
        if len(basis) != self.K - 1 or len(self.order) != self.K:
            raise ValueError("basis is not a spanning tree")

    def rebuild(self):
        m, c, adj = self.m, self.c, self.adj
        self.parent, self.depth = [-1] * self.K, [0] * self.K
        pot = [0.0] * self.K
        parent, depth = self.parent, self.depth
        self.order = order = [0]
        for a in order:
            for b in adj[a]:
                if b != parent[a]:
                    parent[b], depth[b] = a, depth[a] + 1
                    pot[b] = (c[a][b - m] if a < m else c[b][a - m]) - pot[a]
                    order.append(b)
                    if len(order) > self.K:
                        raise ValueError("basis contains a cycle")
        self.u, self.v = np.array(pot[:m]), np.array(pot[m:])

    def cycle(self, i, j):
        """Tree path from column j to row i, as cells; signs alternate -,+,...,-."""
        m, parent, depth = self.m, self.parent, self.depth
        a, b, left, right = m + j, i, [], []
        while a != b:
            if depth[a] >= depth[b]:
                p = parent[a]
                left.append((a, p) if a < m else (p, a))
                a = p
            else:
                p = parent[b]
                right.append((b, p) if b < m else (p, b))
                b = p
        return [(x, y - m) for x, y in left + right[::-1]]

    def swap(self, enter, leave):
        m, adj = self.m, self.adj
        (i, j), (p, q) = enter, leave
        adj[p].discard(m + q)
        adj[m + q].discard(p)
        adj[i].add(m + j)
        adj[m + j].add(i)

    def swap_cached(self, enter, leave, r):
        """Only the subtree cut off from the root is re-hung and its potentials shifted."""
        m, adj, parent, depth = self.m, self.adj, self.parent, self.depth
        (i, j), (p, q) = enter, leave
        low = p if parent[p] == m + q else m + q
        a = m + j
        while depth[a] > depth[low]:
            a = parent[a]
        inside, outside = (m + j, i) if a == low else (i, m + j)
        self.swap(enter, leave)
        parent[inside], depth[inside] = outside, depth[outside] + 1
        sub = [inside]
        for a in sub:
            for b in adj[a]:
                if b != parent[a]:
                    parent[b], depth[b] = a, depth[a] + 1
                    sub.append(b)
        delta = r if inside < m else -r
        u, v = self.u, self.v
        for a in sub:
            if a < m:
                u[a] += delta
            else:
                v[a - m] -= delta
        return len(sub)


def _price_full(C, u, v, bland, tol):
    R = C - u[:, None] - v
    if bland:
        neg = np.flatnonzero(R.ravel() < -tol)
        if not neg.size:
            return None
        k = int(neg[0])
    else:
        k = int(R.argmin())
        if R.flat[k] >= -tol:
            return None
    return divmod(k, C.shape[1])


class CandidateList:
    def __init__(self, C, tol, block=None, minor=None):
        m = C.shape[0]
        self.C, self.tol, self.m = C, tol, m
        self.block = block or max(5, int(np.ceil(m / 4)))
        self.minor = minor or max(3, self.block // 2)
        self.start, self.used = 0, 0
        self.I = self.J = np.empty(0, int)

    def pick(self, u, v):
        if self.I.size and self.used < self.minor:
            r = self.C[self.I, self.J] - u[self.I] - v[self.J]
            keep = r < -self.tol
            if keep.any():
                self.I, self.J, r = self.I[keep], self.J[keep], r[keep]
                self.used += 1
                k = r.argmin()
                return int(self.I[k]), int(self.J[k])
        # major scan: None is returned only after all rows were priced with the same (u, v)
        scanned = 0
        while scanned < self.m:
            rows = np.arange(self.start, min(self.start + self.block, self.m))
            R = self.C[rows[0]:rows[-1] + 1] - u[rows, None] - v
            J = R.argmin(1)
            r = R[np.arange(rows.size), J]
            scanned += rows.size
            self.start = (int(rows[-1]) + 1) % self.m
            keep = r < -self.tol
            if keep.any():
                self.I, self.J, self.used = rows[keep], J[keep], 1
                k = r[keep].argmin()
                return int(self.I[k]), int(self.J[k])
        self.I = self.J = np.empty(0, int)
        return None


def modi(C, s, d, X0, basis, rule="dantzig", cached=False, partial=False,
         stall=20, tol=1e-9, time_limit=60.0, trace=False):
    """Transportation simplex. cached=True, partial=True gives the accelerated variant."""
    C = np.asarray(C, float)
    m, n = C.shape
    t0 = time.perf_counter()
    X, basis = np.array(X0, float), set(basis)
    T = Tree(C, basis)
    pricer = CandidateList(C, tol) if partial else None
    log, it, degenerate, zero_run, touched = [], 0, 0, 0, 0
    status, fresh = "optimal", True
    while True:
        bland = rule == "bland" or zero_run >= stall
        e = pricer.pick(T.u, T.v) if partial and not bland else _price_full(C, T.u, T.v, bland, tol)
        if trace:
            log.append(dict(it=it, basis=sorted(basis), X=X.copy(), u=T.u.copy(), v=T.v.copy(),
                            R=C - T.u[:, None] - T.v, obj=float((C * X).sum()),
                            enter=e, leave=None, theta=None))
        if e is None:
            if fresh:
                break
            T.rebuild()  # certify with recomputed potentials, not with incrementally updated ones
            fresh = True
            if trace:
                log.pop()
            continue
        if time.perf_counter() - t0 > time_limit:
            status = "time_limit"
            break
        path = T.cycle(*e)
        minus, plus = path[::2], path[1::2]
        theta = min(X[a] for a in minus)
        leave = min(a for a in minus if X[a] <= theta + tol)
        r = C[e] - T.u[e[0]] - T.v[e[1]]
        if theta > 0:
            X[e] += theta
            for a in plus:
                X[a] += theta
            for a in minus:
                X[a] -= theta
        X[leave] = 0.0
        if trace:
            log[-1].update(leave=leave, theta=float(theta), cycle=[e] + path)
        basis.remove(leave)
        basis.add(e)
        if cached:
            touched += T.swap_cached(e, leave, r)
            fresh = False
        else:
            T.swap(e, leave)
            T.rebuild()
        zero_run = zero_run + 1 if theta <= tol else 0
        degenerate += theta <= tol
        it += 1
    return dict(X=X, u=T.u, v=T.v, basis=sorted(basis), obj=float((C * X).sum()), iters=it,
                degenerate=int(degenerate), status=status, time=time.perf_counter() - t0,
                trace=log, touched=touched / max(it, 1))


def accelerated_modi(C, s, d, X0, basis, **kw):
    return modi(C, s, d, X0, basis, cached=True, partial=True, **kw)
