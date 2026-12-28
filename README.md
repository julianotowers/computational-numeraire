# Computational Numéraire: Analytical & Evolutionary Theory of Monetary Emergence, Hysteresis, and Collapse

An executable research repository containing two cleanly isolated editions built on exact, strictly Kraft-valid Minimum Description Length (MDL) coding:

1. **Mainstream Economics & Information-Theory Edition (`paper/manuscript.pdf`, v6):**
   *An Information-Theoretic and Evolutionary Theory of Monetary Emergence, Hysteresis, and Collapse: Shannon–KT Phase Boundaries, Mengerian Complementarity, and Spontaneous Dollarization* (`src/mdl_exact.py`, `src/monetary_theory_v6.py`, `scripts/generate_figures_v6.py`, `tests/test_v6_theory.py`, `results/summary_metrics_v6.json`).
   *(Camera-ready v5 snapshot archived intact at `releases/v5-economics-camera-ready/` and `results/summary_metrics_v5.json`.)*
2. **Wolfram / Multicomputational Observer-Theory Edition (`paper-wolfram/`):**
   Multi-token hypergraph rewriting in `hgevolve` bridged to macroscopic observer-induced reducibility (`src/hypergraph_tokens.py`, `scripts/generate_figures_wolfram.py`, `tests/test_wolfram_edition.py`, `results/summary_metrics_wolfram.json`).

---

## Core Results of the v6 Analytical & Evolutionary Edition (`paper/manuscript.pdf`)

1. **Exact NIG–KT Phase Proposition & Subcritical Dynamic Reconciliation (`Proposition 1`, `Appendix A`, `src/monetary_theory_v6.py`):**
   - Uses the exact telescopic Normal–Inverse-Gamma marginal likelihood and geometric-lag EWMA–Ornstein–Uhlenbeck filter variances with all $11$ protocol constants explicitly declared ($\Delta b_{\mathrm{KT}}(1; 80, 5) = 0.1516\text{ bits/trade}$).
   - With **zero fitted free parameters and zero structural offset**, predicts the empirical Monte Carlo $\Delta\mathcal{L}=0$ phase contour across $\theta \in [0.40, 0.95]$ with **$R^2 = 0.9901$**, proving $\sigma_{\mathrm{entry}}^* < \sigma_{\mathrm{exit}}^*$ and reconciling the static contour with the subcritical dynamic exit threshold ($\sigma_{\mathrm{dyn}}^* = 0.46$) via self-consistent mean-field bifurcation (`Corollary 1`).
2. **Symmetric Continuous-Softmax Protocol & $2\times 2$ Mengerian Ablation (Zero Hardcoded Buyer Pivot):**
   - Eliminates discrete buyer pivot shortcuts (`if pivot in held`); both buyer payment selection and seller acceptance follow smooth Boltzmann/logistic responses over the same continuous scalar potential $s_a(g)$ and $\beta$ from a strictly zero-oracle `1:1` cold start.
   - Proves significant **superadditive buyer–seller complementarity** (`+11.6 p.p.`, $t = +3.66, p_{\mathrm{perm}} = 0.0024$): buyer-only softmax fails to form a star (`54.3%` coverage, `KT = -5.13 bits`), whereas bilateral coupling reaches `90.4%` star coverage, positive pure KT compression, and a **`44.4%` reduction in fixed-grid price RMSE** (`2.030 -> 1.128`).
3. **Endogenous Incumbent Demonetization, Spontaneous Dollarization, and Uribe Hysteresis:**
   - Under continuous forward–backward adiabatic volatility sweeps ($\sigma: 0 \to 1.50 \to 0$, $n=24$ paired seeds) on a purely symmetric $K=5, N=20$ economy, `mdl_unified` exits destabilized incumbents far earlier than `popularity` (`43.9%` vs. `75.8%` at $\sigma=0.45$), re-coordinates onto a new stable star (`75.7%` replacement share), and exhibits a macroscopic hysteresis loop ($\mathcal{A}_{\mathrm{hyst}} = 0.383$) with **permanent post-stabilization remanence** (`82.5% -> 9.1%` at $\sigma=0$, $t = +13.42, p_{\mathrm{perm}} = 0.0001$; `22/24` permanent currency substitutions).
4. **Grossman–Stiglitz Public-Good Vaccination & Ellison–Schlag Spatial Evolutionary Invasion:**
   - In mixed single-market populations ($n=48$ paired seeds), MDL cuts volatile-trap lock-in from `58.3%` (`0%` MDL) to `27.1%` (`100%` MDL, exact paired McNemar $p = 0.0026$), with an **interior polymorphic optimum at `75%` MDL + `25%` popularity** (`12.5%` trap lock-in and **`+7.4%` peak real consumption**).
   - Across an $8$-city ring evolving via Schlag (1998) monotonic proportional imitation on zero-oracle physical consumption, a `25%` MDL minority invades `75%` popularity (`25.0% -> 51.6%`), completely repels reverse invasion (`75.0% -> 100.0%` MDL across `16/16` seeds), and stays selectively neutral (`50.0% -> 53.1%`) in calm symmetric markets.

---

## Quick Start

```bash
python3 -m venv .venv
.venv/bin/pip install --pre -r requirements.txt

# Run the entire test suite (v6 theory + v5 baseline + Wolfram edition)
.venv/bin/pytest -v tests/

# Regenerate v6 figures (PDF/SVG/PNG) and results/summary_metrics_v6.json
.venv/bin/python scripts/generate_figures_v6.py
```

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the exact figure/table-to-code mapping.
