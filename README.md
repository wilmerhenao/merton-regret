# How Long Does It Take to Learn a Portfolio?

**Sharp Regret Bounds for Mean-Variance and Merton Investors**

Wilmer Emisser Henao · Preprint version 1 · December 2026

[Paper and interactive example](https://wilmerhenao.github.io/papers/merton-regret/) · [Read the PDF](https://wilmerhenao.github.io/papers/merton-regret/merton-regret.pdf) · [BibTeX](https://wilmerhenao.github.io/papers/merton-regret/citation.bib) · [DOI 10.5281/zenodo.25551960](https://doi.org/10.5281/zenodo.25551960)

This repository reproduces the paper’s numerical results for investors who observe asset prices or only their own wealth. All markets are synthetic. The calculations use closed forms, numerical quadrature and Monte Carlo simulations with fixed seeds.

## Reproduce the results

Use Python 3.14. The commands below are for macOS and Linux. On Windows, activate the environment in PowerShell with `.venv\Scripts\Activate.ps1`.

```sh
git clone https://github.com/wilmerhenao/merton-regret.git
cd merton-regret/code
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python verify_paper.py
```

A successful run ends with **104 checks, 0 mismatches**. The verifier compares estimates, standard errors and bounds with the values in the [preprint source](paper/merton-regret-preprint.tex). It checks the three tables against newly computed values. To skip Monte Carlo checks, run `python verify_paper.py --no-sim`.

## Draw the figures

Run both commands from `code/` with the virtual environment active.

```sh
python figures.py
python simulation_figures.py
```

The scripts write six vector PDFs to `output/figs/`. The original [figures](paper/figs/) and [tables](paper/tables/) stay in `paper/` for comparison. Font rendering can vary across systems.

| Figure | Calculation |
|---|---|
| [1](paper/figs/fig-learning.pdf) | Expected share of the oracle Sharpe ratio over time |
| [2](paper/figs/fig-regret.pdf) | Regret with price observations and wealth observations |
| [3](paper/figs/fig-loss-components.pdf) | Separate contributions of portfolio direction and leverage |
| [4](paper/figs/fig-calendar.pdf) | Years to reach 90% of the benchmark and expected share after 20 years |
| [5](paper/figs/fig-observation.pdf) | Mean regret and empirical distributions from 2,000 paths per rule |
| [6](paper/figs/fig-bounds.pdf) | Upper bounds relative to expected regret for explore-then-plug-in policies |

## Tables and simulations

| Run from `code/` | Output |
|---|---|
| `python check_constants.py` | Table 1, Euler check and the power utility simulation |
| `python quadrature_tables.py` | Tables 2–3, including the nine markets in the interactive example |
| `python wealth_only.py` | Means, standard errors and medians for the three observation rules |
| `python etp_wealth_only.py` | Regret and bound comparisons for both criteria in 24 cases |
| `python bessel_prior.py` | Constants for the minimax bound under power utility |

The table generators write LaTeX to `output/tables/`. The scripts also update their respective `*_results.txt` files in `code/`. Use `git diff` to compare these with the archived results. The shared formulas are in [mr_common.py](code/mr_common.py).

To typeset the preprint, run `latexmk -pdf merton-regret-preprint.tex` from `paper/` with TeX Live, including newtx, TeX Gyre, caption and cleveref.

## Citation and licence

Please cite the [preprint](https://wilmerhenao.github.io/papers/merton-regret/) when using the results. The [MIT licence](LICENSE) applies to the replication code. The paper and its figures are separate scholarly material.
