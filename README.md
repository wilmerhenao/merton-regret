# merton-regret

Python code for regret bounds on learning mean-variance and Merton portfolios: exact quadrature and seeded
simulations on synthetic markets. It computes the numbers, tables and figures of the paper *How Long Does It Take
to Learn a Portfolio? Sharp Regret Bounds for Mean-Variance and Merton Investors* (W. Emisser Henao, 2026).
Section and theorem numbers in the comments refer to that paper.

## The setting in brief

An investor trades d assets in a Black-Scholes market with known covariance and unknown drift. The market price
of risk is θ, so |θ| is the Sharpe ratio of the tangency portfolio, and an episode lasts T years (T = 1 here), with
s = |θ|²T. The investor re-estimates the drift at the start of each episode and holds one policy during it.
Regret is the shortfall against an investor who knows θ, summed over N episodes, either in Sharpe ratio or in
CRRA certainty-equivalent growth. The *plug-in* rule treats the current drift estimate as the truth. A *wealth-only*
investor sees only her own wealth, not prices, and the *explore-then-plug-in* (ETP) rule alternates exploration
along coordinate directions with plug-in play.

## What each script computes

| script | computes | result file |
|---|---|---|
| `mr_common.py` | library: closed forms (oracle Sharpe ratio, the constants κ, κ⊥, Q, χ, CRRA regrets) and the 2-D quadrature for the expected Sharpe ratio of the plug-in portfolio | none |
| `check_constants.py` | closed-form Sharpe ratio against an Euler scheme; plug-in Sharpe-ratio loss times (n − 1) against κ (exact, with a Monte Carlo check in random markets); CRRA regret of the plug-in rule, simulated against the exact formula | `check_constants_results.txt`, `output/tables/tab-kappa.tex` |
| `quadrature_tables.py` | cumulative plug-in Sharpe-ratio regret; share of the oracle Sharpe ratio after t years and the first year it reaches 90%; cash breakeven d/|θ|² | `quadrature_tables_results.txt`, `output/tables/tab-burnin.tex`, `tab-years.tex` |
| `figures.py` | Figure 1 (learning in calendar time) and Figure 2 (burn-in; price versus wealth observation) | `figures_results.txt`, `output/figs/fig-learning.pdf`, `fig-regret.pdf` |
| `wealth_only.py` | d = 2, s = 1: regret with observed prices (exact) against a greedy and an exploring wealth-only learner (2000 seeded replications, with standard errors) | `wealth_only_results.txt` |
| `etp_wealth_only.py` | exact expected regret of ETP on a grid of (d, s, N) against its upper bounds, for both criteria, with a seeded Monte Carlo check | `etp_wealth_only_results.txt` |
| `bessel_prior.py` | Bessel-zero constants of the CRRA minimax bound and its numerical example | `bessel_prior_results.txt` |
| `paper_location.py` | the output folder used by the scripts above | none |

Two kinds of numbers appear. *Exact* numbers are closed forms or expectations computed by deterministic quadrature.
*Simulated* numbers are Monte Carlo averages with fixed seeds, one `numpy.random.default_rng` generator per check, so
a result does not depend on which other scripts run; they are reported with standard errors. No rule in the
simulations uses the true θ.

## Install and run

Python 3 with the packages in `code/requirements.txt` (the versions used are pinned there).

```
git clone https://github.com/wilmerhenao/merton-regret.git
cd merton-regret/code
python3 -m pip install -r requirements.txt
python3 check_constants.py
python3 quadrature_tables.py
python3 figures.py
python3 wealth_only.py
python3 etp_wealth_only.py
python3 bessel_prior.py
```

Each script takes ten to forty seconds on a recent laptop (about two minutes for all six). Each writes its result file next to
it, overwriting the committed copy, so `git diff` after a run shows whether the results reproduce. Tables and
figures go to `output/` at the top of the repository, which is not tracked.

## Licence

MIT (see `LICENSE`).
