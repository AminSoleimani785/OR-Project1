# Operations Research – Project 1: Optimal Transportation

Mohammad Amin Soleimani – 810102464 – University of Tehran

| Path | Content |
|---|---|
| `report/report.pdf` | Report (Persian, LaTeX source beside it) |
| `notebooks/OR_Project1.ipynb` | Executed notebook, all parts |
| `src/` | Revised simplex, MODI, accelerated MODI, Ford–Fulkerson primal–dual, experiments |
| `tests/` | Cross-checks on the nominal problem and 400 random instances |
| `results/` | CSV results and environment information |
| `figures/` | Figures (PNG, PDF) |

## Run

```
pip install -r requirements.txt
python tests/test_solvers.py
jupyter nbconvert --to notebook --execute --inplace notebooks/OR_Project1.ipynb
```

`python src/experiments.py` regenerates the CSV files and figures without the notebook (about 10 minutes,
mostly the Bland-rule runs). `python src/make_tables.py` then rebuilds the report tables.
Compile the report from `report/` with XeLaTeX (twice) or `tectonic report.tex`.

## Random seeds

464, 465, 466, 467, 468 (last three digits of the student number, q … q+4).
The random tests use seed 464.

The Vazirmatn font in `report/fonts` is under the SIL Open Font License (`OFL.txt`).
