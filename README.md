# DASOR — Distributionally Robust Smart Order Routing

**Beyond correlation: routing under partially identified liquidity dependencies.**

DASOR starts with a dependency-aware routing benchmark (v1) and extends it with a moment-ambiguity optimization model (v2). Both experiments use synthetic liquidity and do not establish a live-market trading advantage.

## V2: Common shocks and distributional robustness

Two Marshall–Olkin-style shock laws match all four marginal and six pairwise withdrawal moments, yet assign different probabilities to simultaneous withdrawal. The model enumerates 16 joint states and 1,291 feasible allocations, computes exact fractional-tail CVaR, and solves a linear program for the worst CVaR over the full moment ambiguity set. A separate minimax-regret policy is evaluated over a 21-member common-shock family.

| Result | Reproduced value |
|---|---:|
| All-four withdrawal: pair-shock endpoint | 0.592% |
| All-four withdrawal: global-shock endpoint | 3.938% |
| Worst-case mean + CVaR90 objective reduction (vs. maximum entropy) | 6.03% |
| Maximum regret reduction (within tested family, vs. maximum entropy) | 24.83% |

These reductions belong to **different policies**; the fully robust policy actually has higher maximum regret than the maximum-entropy baseline within the chosen shock family. Results depend on illustrative, exploratory hazards and are not empirical estimates. See [robust/README.md](robust/README.md) and [routing results](robust/routing_results.csv).

```bash
python -m pip install -r requirements.txt
python robust/experiment.py
python -m unittest discover -s tests
```

![Original benchmark risk frontier](figures/risk_frontier.png)

## V1: Dependency-aware synthetic routing benchmark

**Research prototype | synthetic experiment, not a live trading strategy**

Can modelling the joint distribution of executable liquidity improve tail-risk-aware routing? Under identical marginal depth samples and an identical objective, the joint optimizer reduces test CVaR95 by 1.37% in our reference simulation, but increases mean shortfall by 4.48% and reduces complete-fill probability by 15.79 percentage points. Assuming perfect dependence when the test correlation is 0.8 instead makes tail risk worse than the independence baseline. These are conditional synthetic results, not empirical market claims.

## Reproduce
Python 3.10+ (tested in the supplied Python environment). On a laptop, memory/runtime varies with hardware; the optimizer enumerates allocations and uses vectorized NumPy arrays.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python experiment.py
python validate.py
python build_assets.py
python build_dashboard.py
python build_report.py
```
Open `dashboard.html` in any modern browser; no server or external JavaScript required. It uses the precomputed 100-share grid (not the primary 50-share grid). `results/` contains all reported tables, graph matrices, and dashboard data; `figures/` contains reproducible plots. `report.pdf` is the technical note; The dashboard is generated from results by `build_dashboard.py` (run after the experiment if parameters change).

## Method
- Four stylized venues, common price cap, 1,000-share one-shot target, 600-share per-venue cap. 50-share discretization for the main experiment (1,291 candidates); 100-share dashboard grid.
- Gaussian factor dependence between A/B; C/D have weaker exposure. Two observable regimes change withdrawal probabilities and live depth. A stylized dimensionless latency haircut reduces available depth; not measured latency.
- Conditional permutation removes within-regime dependence while preserving empirical marginal depth and regime counts exactly. Joint empirical scenarios preserve co-movement without requiring the latent factor or maker IDs at optimization time. The low-depth correlation graph is diagnostic, not an input to the optimizer; not a dynamic graph estimator.
- Identical objective for both policies: mean unfilled shares + lambda * CVaR95. CVaR95 is mean loss among the largest 5% of simulated outcomes. All policies are frozen before held-out evaluation.
- Reference: 12,000 training and 50,000 test scenarios, seeds 123/456, lambda=1, latent A/B correlation=0.8, stress prevalence=15%. Paired 300-resample bootstrap estimates uncertainty of the tail difference conditional on the fixed trained policies and simulated distribution.
- Sensitivities: correlation sweep, correlation misspecification, stress prevalence shift, risk aversion, allocation-grid resolution, five training seeds; dashboard also varies quantity and latency haircut.

## Repository structure
```
experiment.py            simulator, optimizer, experiment and plots
validate.py              numerical assertions and extra sensitivity tests
empirical_adapter.py     optional chronological benchmark of prepared depth CSV
build_dashboard.py       builds offline dashboard from JSON results
build_assets.py          builds publication chart from CSVs
build_report.py          regenerates report PDF
requirements.txt         Python dependencies
results/                 benchmark, sweeps and JSON
figures/                 research figures
report.pdf               five-page research note
robust/                  exact moment-ambiguity experiment and CSV outputs
tests/                   numerical invariants and CVaR tests
```

## Empirical extension (not performed)
`python empirical_adapter.py path/to/depth.csv --quantity 1000` accepts *prepared*, synchronized observations. Columns: `timestamp` (UTC datetime), `A,B,C,D` (nonnegative integer shares executable at a common price cap and intended arrival horizon), `stress` (0 or 1, determined using information available at the decision time). Use a single instrument and side, consistent currency and units. The adapter uses a chronological 70/30 split with an optional boundary embargo (`--embargo-seconds`), not a raw exchange replay. Its results remain a depth-proxy benchmark, not realized fills. No real files are supplied. A real study must reconstruct books from event streams, account for local-clock synchronization and staleness, align price limits, include fees/impact and assess live execution or a defensible counterfactual. Tardis documents free first-of-month crypto samples; these are not equity evidence. US equity multi-venue feeds would be needed for an equity claim.

## Prior work and limitations
Ghost liquidity and stochastic routing are established topics, not inventions of DASOR. Our contribution is a small, transparent controlled experiment isolating within-regime dependence, including failure modes. It is not a claim of academic priority. No market data, live fills, queue position, maker identity inference, adaptive routing, order-level cancellation event replay, transaction costs or causal identification are implemented. This prototype was generated with AI assistance; review and reproduce it before making personal research claims.

- Degryse et al., *Cross-Venue Liquidity Provision: High Frequency Trading and Ghost Liquidity*, ESMA WP 2020-04: https://www.esma.europa.eu/document/esma-working-paper-hft-and-ghost-liquidity
- *Duplicated Orders, Swift Cancellations, and Fast Market Making in Fragmented Markets*: https://doi.org/10.1287/mnsc.2023.01789
- Cont & Kukanov, *Optimal Order Placement in Limit Order Markets*: https://doi.org/10.1080/14697688.2016.1190030
- Rockafellar & Uryasev, *Optimization of Conditional Value-at-Risk*: https://doi.org/10.21314/jor.2000.038
- Data acquisition documentation: https://docs.tardis.dev/downloadable-csv-files/api
