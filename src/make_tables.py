"""Turns the CSV results into the LaTeX tables used by the report."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "report" / "tables"


def sig(x):
    return f"{x:.3g}" if x < 1000 else f"{x:.0f}"


def write(name, spec, head, rows, size="footnotesize"):
    body = " \\\\\n".join(" & ".join(map(str, r)) for r in rows)
    (OUT / f"{name}.tex").write_text(
        f"\\begin{{ltab}}\\{size}\n\\begin{{tabular}}{{{spec}}}\\toprule\n{head}\\\\\\midrule\n{body}\\\\\\bottomrule\n"
        "\\end{tabular}\n\\end{ltab}\n", encoding="utf8")


d = pd.read_csv(RES / "degenerate_trace.csv")
num = lambda v: "--" if pd.isna(v) else f"{v:g}"
txt = lambda v: "--" if pd.isna(v) else v
write("degenerate", "clllllccccc", r"It. & Basis & $x_B$ & $u$ & $v$ & Enter & $r$ & Leave & $\theta$ & $J$",
      [[r.iteration, r.basis, r.x_B, r.u, r.v, txt(r.entering), num(r.r_entering), txt(r.leaving),
        num(r.theta), num(r.objective)] for r in d.itertuples()], "scriptsize")

d = pd.read_csv(RES / "validation.csv")
write("validation", "lccccrrrr", r"Method & Objective & Iter. & Init (ms) & Opt. (ms) & $\epsilon_p$ & $\epsilon_n$ & $\epsilon_d$ & $\epsilon_g$",
      [[r.method, f"{r.objective:g}", r.iterations, f"{r.init_ms:.3f}", f"{r.opt_ms:.3f}",
        *(f"{e:.1e}" if e else "0" for e in (r.eps_p, r.eps_n, r.eps_d, r.eps_g))] for r in d.itertuples()])

d = pd.read_csv(RES / "scalability_summary.csv")
order = ["RS-NW", "MODI-NW", "MODI-LC", "AMODI-LC", "RS-NW-Bland", "MODI-NW-Bland", "CVXPY-HiGHS"]
rows = []
for m in order:
    g = d[d.method == m].set_index("n")
    rows.append([m] + [f"{sig(g.median_ms[n])} ({sig(g.iqr_ms[n])})" for n in g.index])
write("time", "lrrrrr", r"Method & $n=5$ & 10 & 25 & 50 & 100", rows)
write("iterations", "lrrrrrrr", r"Method & $n=5$ & 10 & 25 & 50 & 100 & Max rel.\ error & Failures",
      [[m] + [f"{g.iterations[n]:.0f}" for n in g.index] + [f"{g.max_rel_error.max():.1e}" if g.max_rel_error.max() else "0", g.failures.sum()]
       for m in order for g in [d[d.method == m].set_index("n")]])
write("init", "lrrrrr", r"Initialization (ms) & $n=5$ & 10 & 25 & 50 & 100",
      [[lab] + [f"{x:.3f}" for x in d[d.method == m].init_ms] for lab, m in
       [("Northwest Corner", "MODI-NW"), ("Least Cost", "MODI-LC"), ("CVXPY model building", "CVXPY-HiGHS")]])
e = pd.read_csv(RES / "scaling_exponents.csv").set_index("method")
write("exponents", "l" + "r" * len(order), "Exponent & " + " & ".join(order),
      [["time"] + [f"{e.time_exponent[m]:.2f}" for m in order],
       ["iterations"] + [f"{e.iteration_exponent[m]:.2f}" for m in order]], "scriptsize")

d = pd.read_csv(RES / "ablation_summary.csv")
rows = []
for (k, n), g in d.groupby(["init", "n"], sort=False):
    g = g.set_index("variant")
    rows.append([k, n, f"{g.iterations['MODI']:.0f}", f"{g.iterations['both (AMODI)']:.0f}", sig(g.time_ms["MODI"])]
                + [f"{g.speedup[v]:.2f}" for v in ("cached tree", "candidate list", "both (AMODI)")])
write("ablation", "lrrrrrrr", r"Start & $n$ & It.\ MODI & It.\ AMODI & MODI (ms) & Cached tree & Cand.\ list & Both", rows)

d = pd.read_csv(RES / "production_failure.csv")
write("failure", "rrrrrrrrr", r"$p$ & $V$ (MODI) & $V$ (CVXPY) & $q$ & R1 & R2 & R3 & R4 & Unused F1/F2/F3",
      [[r.p, f"{r.cost_modi:g}", f"{r.cost_cvxpy:.6g}", f"{r.q_min:g}--{r.q_max:g}" if r.q_min != r.q_max else f"{r.q_modi:g}",
        *(f"{getattr(r, f'buy_R{j}'):g}" for j in range(1, 5)), f"{r.unused_F1:g}/{r.unused_F2:g}/{r.unused_F3:g}"]
       for r in d.itertuples()])
