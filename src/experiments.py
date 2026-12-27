import platform
import sys
import time
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from ford_fulkerson import augment, label, primal_dual
from initialization import least_cost, northwest_corner
from modi import accelerated_modi, modi
from problem import (C_NOM, D_NOM, S_NOM, build_lp, production_failure, random_instance,
                     residuals)
from reference import OPTIONS, solve_cvxpy
from revised_simplex import solve_transport

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
SEEDS = [464 + k for k in range(5)]
SIZES = [5, 10, 25, 50, 100]
LIMIT = 60.0
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, MUTED = "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#bbbbbb", "axes.grid": True, "grid.color": "#e8e8e8",
                     "axes.axisbelow": True, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight", "lines.linewidth": 2})


def save(df, name):
    df.to_csv(RES / f"{name}.csv", index=False)
    return df


def savefig(fig, name):
    fig.savefig(FIG / f"{name}.png")
    fig.savefig(FIG / f"{name}.pdf")
    return fig


def cell(k, n):
    i, j = divmod(int(k), n)
    return f"({i + 1},{j + 1})"


def cells(basis):
    return " ".join(f"({i + 1},{j + 1})" for i, j in basis)


# ---------------------------------------------------------------- Part C
def revised_simplex_trace():
    X, B = northwest_corner(C_NOM, S_NOM, D_NOM)
    res = solve_transport(C_NOM, S_NOM, D_NOM, B, rule="bland", trace=True)
    rows = []
    for t in res["trace"]:
        nb = [k for k in range(12) if k not in t["basis"]]
        rows.append(dict(iteration=t["it"], basis=" ".join(cell(k, 4) for k in t["basis"]),
                         x_B=" ".join(f"{v:g}" for v in t["xB"]),
                         reduced_costs=" ".join(f"{cell(k, 4)}:{t['r'][k]:g}" for k in nb),
                         entering=cell(t["enter"], 4) if t["enter"] is not None else "",
                         leaving=cell(t["leave"], 4) if t["leave"] is not None else "",
                         theta=t["theta"], objective=t["obj"]))
    return res, save(pd.DataFrame(rows), "revised_simplex_trace")


def value(C, s, d):
    X, B = least_cost(C, s, d)
    return modi(C, s, d, X, B)["obj"]


def parametric_sensitivity():
    rows = []
    for a in np.arange(-6, 6.01, 0.5):
        C = C_NOM.copy()
        C[0, 1] += a
        rows.append(dict(parameter="alpha", value=a, optimum=value(C, S_NOM, D_NOM),
                         nominal_basis_formula=1060 + 15 * a, basis_optimal=-3 <= a <= 2))
    for t in np.arange(-30, 25.01, 2.5):
        d = D_NOM + np.array([t, -t, 0, 0])
        rows.append(dict(parameter="t", value=t, optimum=value(C_NOM, S_NOM, d),
                         nominal_basis_formula=1060.0, basis_optimal=-20 <= t <= 15))
    df = save(pd.DataFrame(rows), "parametric_sensitivity")
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.2))
    for ax, name, lo, hi, lab in zip(axs, ["alpha", "t"], [-3, -20], [2, 15],
                                     [r"$\alpha$  ($c_{12}=6+\alpha$)", r"$t$  ($d_1=30+t,\ d_2=25-t$)"]):
        g = df[df.parameter == name]
        ax.axvspan(lo, hi, color="#eef4fc", zorder=0)
        ax.plot(g.value, g.nominal_basis_formula, color=MUTED, lw=1.2, ls="--", label="nominal-basis formula")
        ax.plot(g.value, g.optimum, color=BLUE, label="optimal value")
        ax.set_xlabel(lab)
        ax.set_title(f"nominal basis optimal on [{lo}, {hi}]", fontsize=10)
    axs[0].set_ylabel("cost")
    axs[1].set_ylim(1040, 1130)
    axs[0].legend(fontsize=9)
    fig.tight_layout()
    return df, savefig(fig, "parametric_sensitivity")


# ---------------------------------------------------------------- Part D
def degenerate_trace():
    C = np.array([[3, 1, 5], [8, 6, 1], [6, 4, 3]], float)
    s, d = np.array([20, 30, 25.]), np.array([20, 25, 30.])
    X, B = northwest_corner(C, s, d)
    res = modi(C, s, d, X, B, rule="bland", trace=True)
    rows = []
    for t in res["trace"]:
        e = t["enter"]
        rows.append(dict(iteration=t["it"], basis=cells(t["basis"]),
                         x_B=" ".join(f"{t['X'][b]:g}" for b in t["basis"]),
                         u=" ".join(f"{z:g}" for z in t["u"]), v=" ".join(f"{z:g}" for z in t["v"]),
                         entering=cells([e]) if e else "", r_entering=t["R"][e] if e else np.nan,
                         leaving=cells([t["leave"]]) if t["leave"] else "", theta=t["theta"],
                         objective=t["obj"]))
    return res, save(pd.DataFrame(rows), "degenerate_trace")


def direction_equivalence():
    """Max difference between the MODI cycle direction and -B^{-1}a_ij over all iterations."""
    X, B = northwest_corner(C_NOM, S_NOM, D_NOM)
    A = build_lp(C_NOM, S_NOM, D_NOM)[0]
    worst = 0.0
    for t in modi(C_NOM, S_NOM, D_NOM, X, B, rule="bland", trace=True)["trace"][:-1]:
        D = np.zeros((3, 4))
        for k, a in enumerate(t["cycle"]):
            D[a] = 1 - 2 * (k % 2)
        idx = [i * 4 + j for i, j in t["basis"]]
        e = t["enter"][0] * 4 + t["enter"][1]
        w = np.linalg.solve(A[:-1][:, idx], A[:-1, e])
        worst = max(worst, np.abs(D.ravel()[idx] + w).max(), np.abs(A @ D.ravel()).max())
    return worst


def fractional_example():
    import cvxpy as cp
    x = cp.Variable((2, 2), nonneg=True)
    C = np.array([[0, 1], [1, 0]])
    con = [cp.sum(x, axis=1) == 1, cp.sum(x, axis=0) == 1, 2 * x[0, 0] + x[1, 1] <= 2]
    prob = cp.Problem(cp.Minimize(cp.sum(cp.multiply(C, x))), con)
    prob.solve(solver=cp.HIGHS)
    return prob.value, x.value


# ---------------------------------------------------------------- Part E(a)
METHODS = {
    "RS-NW": ("nw", lambda *a, **k: solve_transport(*a[:3], a[4], **k)),
    "MODI-NW": ("nw", modi),
    "MODI-LC": ("lc", modi),
    "AMODI-LC": ("lc", accelerated_modi),
}
BLAND = {
    "RS-NW-Bland": ("nw", lambda *a, **k: solve_transport(*a[:3], a[4], rule="bland", **k)),
    "MODI-NW-Bland": ("nw", lambda *a, **k: modi(*a, rule="bland", **k)),
}
INIT = dict(nw=northwest_corner, lc=least_cost)


def run_method(name, table, C, s, d, repeats=1):
    kind, f = table[name]
    ti, to = [], []
    for _ in range(repeats):
        t0 = time.perf_counter()
        X, B = INIT[kind](C, s, d)
        ti.append(time.perf_counter() - t0)
        res = f(C, s, d, X, B, time_limit=LIMIT)
        to.append(res["time"])
        if res["time"] > 1:
            break
    res.update(init=np.median(ti), time=np.median(to))
    return res


def validation(repeats=200):
    C, s, d = C_NOM, S_NOM, D_NOM
    rows, plans = [], {}
    for name in list(METHODS) + ["CVXPY-HiGHS"]:
        if name == "CVXPY-HiGHS":
            solve_cvxpy(C, s, d)
            runs = [solve_cvxpy(C, s, d) for _ in range(20)]
            res = runs[-1]
            res["init"] = np.median([r["init"] for r in runs])
            res["time"] = np.median([r["time"] for r in runs])
        else:
            res = run_method(name, METHODS, C, s, d, repeats)
        plans[name] = res["X"]
        rows.append(dict(method=name, objective=res["obj"], iterations=res["iters"],
                         init_ms=1e3 * res["init"], opt_ms=1e3 * res["time"],
                         **residuals(C, s, d, res["X"], res["u"], res["v"])))
    save(pd.concat([pd.DataFrame(p, columns=["R1", "R2", "R3", "R4"]).assign(method=k, factory=["F1", "F2", "F3"])
                    for k, p in plans.items()]), "validation_shipments")
    return save(pd.DataFrame(rows), "validation"), plans


# ---------------------------------------------------------------- Part E(b)
def scalability(sizes=SIZES, seeds=SEEDS, repeats=5):
    table = {**METHODS, **BLAND}
    warm = random_instance(5, 0)
    solve_cvxpy(*warm)
    for k in table:
        run_method(k, table, *warm)
    rows = []
    for n in sizes:
        for q in seeds:
            C, s, d = random_instance(n, q)
            ref = solve_cvxpy(C, s, d, LIMIT)
            rows.append(dict(n=n, seed=q, method="CVXPY-HiGHS", status=ref["status"], init=ref["init"],
                             time=ref["time"], solver_time=ref["solver_time"], iterations=ref["iters"],
                             objective=ref["obj"], rel_error=0.0))
            for name in table:
                res = run_method(name, table, C, s, d, repeats)
                rows.append(dict(n=n, seed=q, method=name, status=res["status"], init=res["init"],
                                 time=res["time"], iterations=res["iters"], degenerate=res["degenerate"],
                                 objective=res["obj"], rel_error=abs(res["obj"] - ref["obj"]) / abs(ref["obj"])))
    return save(pd.DataFrame(rows), "scalability_raw")


def summarize(df):
    iqr = lambda x: x.quantile(.75) - x.quantile(.25)
    g = df.groupby(["method", "n"], sort=False)
    out = g.agg(init_ms=("init", lambda x: 1e3 * x.median()), median_ms=("time", lambda x: 1e3 * x.median()),
                iqr_ms=("time", lambda x: 1e3 * iqr(x)), iterations=("iterations", "median"),
                max_rel_error=("rel_error", "max"),
                failures=("status", lambda x: int((x != "optimal").sum()))).reset_index()
    save(out, "scalability_summary")
    rows = []
    for name, h in out[out.n >= 25].groupby("method", sort=False):
        fit = lambda y: np.polyfit(np.log(h.n), np.log(y), 1)[0]
        rows.append(dict(method=name, time_exponent=fit(h.median_ms), iteration_exponent=fit(h.iterations)))
    return out, save(pd.DataFrame(rows), "scaling_exponents")


STYLE = {"RS-NW": (BLUE, "o"), "MODI-NW": (ORANGE, "s"), "MODI-LC": (AQUA, "^"),
         "AMODI-LC": (YELLOW, "D"), "CVXPY-HiGHS": (MAGENTA, "v")}


def plot_scalability(df):
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.9))
    for ax, col, k, lab in zip(axs, ["time", "iterations"], [1e3, 1], ["optimization time (ms)", "iterations"]):
        for name, (c, mk) in STYLE.items():
            g = df[df.method == name].groupby("n")[col]
            med = g.median() * k
            ax.plot(med.index, med, color=c, marker=mk, ms=6, mec="white", mew=.8, label=name)
            ax.fill_between(med.index, g.quantile(.25) * k, g.quantile(.75) * k, color=c, alpha=.15, lw=0)
        ax.set(xscale="log", yscale="log", xlabel="m = n", ylabel=lab)
        ax.set_xticks(SIZES, [str(z) for z in SIZES])
        ax.minorticks_off()
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=5, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, .93))
    return savefig(fig, "scalability")


def ablation(sizes=(50, 100, 200, 400), seeds=SEEDS, repeats=3):
    variants = {"MODI": {}, "cached tree": dict(cached=True), "candidate list": dict(partial=True),
                "both (AMODI)": dict(cached=True, partial=True)}
    rows = []
    for n in sizes:
        for q in seeds:
            C, s, d = random_instance(n, q)
            for kind, f in INIT.items():
                X, B = f(C, s, d)
                for name, kw in variants.items():
                    r = [modi(C, s, d, X, B, **kw) for _ in range(repeats)]
                    rows.append(dict(n=n, seed=q, init=kind.upper(), variant=name, iterations=r[0]["iters"],
                                     time_ms=1e3 * np.median([z["time"] for z in r]), objective=r[0]["obj"],
                                     status=r[0]["status"], mean_subtree=r[0]["touched"]))
    df = save(pd.DataFrame(rows), "ablation_raw")
    med = df.groupby(["init", "n", "variant"], sort=False)[["iterations", "time_ms", "mean_subtree"]].median().reset_index()
    base = med[med.variant == "MODI"].set_index(["init", "n"]).time_ms
    med["speedup"] = [base[(a, b)] / t for a, b, t in zip(med["init"], med.n, med.time_ms)]
    save(med, "ablation_summary")
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.5), sharey=True)
    for ax, kind in zip(axs, ["NW", "LC"]):
        for (name, c, mk) in zip(list(variants)[1:], [BLUE, ORANGE, AQUA], "osD"):
            g = med[(med["init"] == kind) & (med.variant == name)]
            ax.plot(g.n, g.speedup, color=c, marker=mk, ms=6, mec="white", mew=.8, label=name)
        ax.axhline(1, color=MUTED, lw=1, ls="--")
        ax.set(xscale="log", xlabel="m = n", title=f"start: {kind}")
        ax.set_xticks(sizes, [str(z) for z in sizes])
        ax.minorticks_off()
    axs[0].set_ylabel("speed-up over MODI")
    axs[0].legend(fontsize=9)
    fig.tight_layout()
    return med, savefig(fig, "ablation")


def init_counterexample():
    """Least Cost starts from a cheaper plan than Northwest Corner but needs more pivots."""
    C = np.array([[5, 4, 9], [2, 1, 5], [4, 2, 9]], float)
    s, d = np.array([20, 30, 25.]), np.array([15, 35, 25.])
    rows = []
    for name, f in INIT.items():
        X, B = f(C, s, d)
        r = modi(C, s, d, X, B)
        rows.append(dict(init=name.upper(), start_cost=(C * X).sum(), iterations=r["iters"], optimum=r["obj"]))
    return save(pd.DataFrame(rows), "init_counterexample")


# ---------------------------------------------------------------- Part E(c)
def failure_line(p):
    C, s, d = production_failure(p)
    X, B = least_cost(C, s, d)
    r = modi(C, s, d, X, B)
    q = r["X"][-1, :-1].sum()
    return r, q, (C_NOM * r["X"][:-1, :-1]).sum()


def breakpoints(lo=0.0, hi=60.0):
    """Exact breakpoints of V(p) by intersecting supporting lines K + q p."""
    out = {}

    def split(a, b):
        if abs(a[0] - b[0]) < 1e-9:
            return
        p = (b[1] - a[1]) / (a[0] - b[0])
        r, q, K = failure_line(p)
        if r["obj"] > a[1] + a[0] * p - 1e-7:
            out[round(p, 9)] = (a[0], b[0])
        else:
            split(a, (q, K))
            split((q, K), b)

    split(failure_line(lo)[1:], failure_line(hi)[1:])
    return dict(sorted(out.items()))


def failure_study(prices=(5, 10, 15, 20, 25, 30, 40)):
    bp, rows = breakpoints(), []
    for p in prices:
        r, q, K = failure_line(p)
        ref = solve_cvxpy(*production_failure(p))
        hi, lo = bp.get(float(p), (q, q))
        rows.append(dict(p=p, cost_modi=r["obj"], cost_cvxpy=ref["obj"], q_modi=q,
                         q_cvxpy=ref["X"][-1, :-1].sum(), q_min=lo, q_max=hi, iterations=r["iters"],
                         **{f"buy_R{j + 1}": r["X"][-1, j] for j in range(4)},
                         **{f"unused_F{i + 1}": r["X"][i, -1] for i in range(3)}))
    df = save(pd.DataFrame(rows), "production_failure")
    save(pd.DataFrame([dict(p=p, q_left=a, q_right=b, cost=failure_line(p)[0]["obj"]) for p, (a, b) in bp.items()]),
         "production_failure_breakpoints")
    P = np.linspace(0, 42, 169)
    fig, axs = plt.subplots(2, 1, figsize=(6.6, 5.2), sharex=True)
    axs[0].plot(P, [failure_line(p)[0]["obj"] for p in P], color=BLUE, label="V(p)")
    axs[0].plot(df.p, df.cost_modi, "o", color=BLUE, ms=8, mec="white", label="MODI")
    axs[0].plot(df.p, df.cost_cvxpy, "x", color=INK, ms=6, label="CVXPY")
    axs[0].set_ylabel("optimal cost V(p)")
    axs[0].legend(fontsize=9)
    xs, ys, last = [0], [next(iter(bp.values()))[0]], None
    for p, (a, b) in bp.items():
        xs += [p, p]
        ys += [a, b]
    axs[1].plot(xs + [42], ys + [ys[-1]], color=ORANGE, label="optimal q(p) (vertical: ties)")
    axs[1].plot(df.p, df.q_modi, "o", color=ORANGE, ms=8, mec="white", label="MODI")
    axs[1].plot(df.p, df.q_cvxpy, "x", color=INK, ms=6, label="CVXPY")
    axs[1].set(xlabel="purchase price p", ylabel="external quantity q")
    axs[1].legend(fontsize=9)
    fig.tight_layout()
    return df, bp, savefig(fig, "production_failure")


# ---------------------------------------------------------------- Part E(d)
def ford_fulkerson_example():
    """Fig. 3 of Ford & Fulkerson (1957), the companion paper of reference [1]."""
    a = np.array([2, 3, 1, 4, 3, 3, 1, 1, 5, 8], float)
    b = np.array([1, 1, 1, 8, 9, 2, 2, 2, 2, 3], float)
    adm = {1: [3, 4], 2: [7, 9], 3: [2, 10], 4: [1, 5], 5: [2, 5, 7, 8, 10], 6: [2, 3, 8],
           7: [1, 2, 9], 8: [2, 4, 6], 9: [8, 9, 10], 10: [4, 6]}
    flow = {(1, 3): 1, (1, 4): 1, (2, 7): 2, (2, 9): 1, (3, 2): 1, (4, 1): 1, (4, 5): 3, (5, 5): 3,
            (6, 8): 2, (7, 9): 1, (8, 4): 1, (9, 10): 3, (10, 4): 6, (10, 6): 2}
    M, X = np.zeros((10, 10), bool), np.zeros((10, 10))
    for i, js in adm.items():
        M[i - 1, [j - 1 for j in js]] = True
    for (i, j), x in flow.items():
        X[i - 1, j - 1] = x
    steps, start = [], X.sum()
    while True:
        path, I, J = label(X, a, b, M)
        if path is None:
            break
        q = augment(X, a, b, path)
        steps.append((" ".join(f"{'+' if g > 0 else '-'}({i + 1},{j + 1})" for i, j, g in path), q, X.sum()))
    df = save(pd.DataFrame(steps, columns=["path", "increase", "flow"]), "ford_fulkerson_example")
    cut = a[[i for i in range(10) if i not in I]].sum() + b[list(J)].sum()
    C = np.where(M, 0.0, 1.0)
    X0, B = least_cost(C, a, b)
    return dict(start=start, steps=df, maxflow=X.sum(), mincut=cut,
                inadmissible_units_modi=modi(C, a, b, X0, B)["obj"], total=a.sum(),
                primal_dual=primal_dual(C_NOM, S_NOM, D_NOM))


# ---------------------------------------------------------------- network figure
def plot_network():
    X, B = least_cost(C_NOM, S_NOM, D_NOM)
    r = modi(C_NOM, S_NOM, D_NOM, X, B)
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    yr, yc = [2.6, 1.5, .4], [3, 2, 1, 0]
    for i in range(3):
        for j in range(4):
            on = (i, j) in r["basis"]
            ax.plot([0, 3], [yr[i], yc[j]], color=BLUE if on else "#dcdcdc", lw=2.4 if on else 1, zorder=1 + on)
            if on:
                w = .22
                ax.text(3 * w, yr[i] + w * (yc[j] - yr[i]), f"{r['X'][i, j]:g}", ha="center", va="center",
                        fontsize=9, bbox=dict(fc="white", ec="none", pad=1.2), zorder=4)
    for i in range(3):
        ax.text(-.12, yr[i], f"F{i + 1}   s={S_NOM[i]:g}, u={r['u'][i]:g}", ha="right", va="center")
    for j in range(4):
        ax.text(3.12, yc[j], f"R{j + 1}   d={D_NOM[j]:g}, v={r['v'][j]:g}", ha="left", va="center")
    ax.scatter([0] * 3 + [3] * 4, yr + yc, s=70, color=INK, zorder=5)
    ax.set(xlim=(-1.6, 4.6), ylim=(-.3, 3.3))
    ax.axis("off")
    return savefig(fig, "network")


def environment():
    import cvxpy, highspy, scipy
    info = dict(python=platform.python_version(), os=platform.platform(), cpu=platform.processor(),
                numpy=np.__version__, scipy=scipy.__version__, cvxpy=cvxpy.__version__,
                solver="HiGHS " + highspy.Highs().version(), **OPTIONS, own_tolerance=1e-9,
                seeds=" ".join(map(str, SEEDS)), time_limit_s=LIMIT)
    return save(pd.DataFrame(info.items(), columns=["item", "value"]), "environment")


if __name__ == "__main__":
    environment()
    revised_simplex_trace()
    parametric_sensitivity()
    degenerate_trace()
    validation()
    raw = scalability()
    summarize(raw)
    plot_scalability(raw)
    ablation()
    init_counterexample()
    failure_study()
    ford_fulkerson_example()
    plot_network()
