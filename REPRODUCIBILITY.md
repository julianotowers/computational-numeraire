# Reproducibility Guide (v6 Mainstream Theory & Isolated Wolfram Edition)

Maps every theorem, table, statistical test, and figure in `paper/manuscript.tex` (`paper/manuscript.pdf`) to executable code and archived JSON metrics, while documenting full isolation of `paper-wolfram/` and `releases/v5-economics-camera-ready/`.

## 1. Environment

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install --pre -r requirements.txt
```

## 2. Verification Suites

```bash
# Dedicated v6 analytical, hysteresis, 2x2 ablation, and evolutionary suite
.venv/bin/pytest -v tests/test_v6_theory.py

# Wolfram multi-token hypergraph suite (isolated track)
.venv/bin/pytest -v tests/test_wolfram_edition.py

# Full repository test suite
.venv/bin/pytest -v tests/
```

## 3. Manuscript Artifact Mapping (`paper/manuscript.pdf`)

Run `.venv/bin/python scripts/generate_figures_v6.py` (or pass `1`, `2`, `3`, or `4` to regenerate an individual figure) to produce `paper/figures/fig{1..4}_v6_*.{pdf,svg,png}` and `results/summary_metrics_v6.json`:

| Manuscript Element | Figure File | JSON Key (`results/summary_metrics_v6.json`) |
| :--- | :--- | :--- |
| Proposition 1, Corollary 1, Appendix A & Figure 1 ($R^2=0.9901$, $\sigma_{\mathrm{dyn}}^*=0.46$, 2D Frontier) | `fig1_v6_shannon_kt_phase_diagram.{pdf,svg,png}` | `v6_shannon_kt_phase_diagram`, `v6_dynamic_2d_frontier` |
| Table 1 & Figure 2 ($2\times 2$ Mengerian Softmax Ablation + Walrasian RMSE) | `fig2_v6_menger_complementarity_ablation.{pdf,svg,png}` | `v6_menger_2x2_ablation`, `v6_menger_interaction_test`, `v6_walrasian_rmse_decomposition` |
| Table 2 & Figure 3 (Severe $\sigma_{\max}=1.50$ & Moderate $\sigma_{\max}=0.60$ Sweeps + Dollarization) | `fig3_v6_hysteresis_and_dollarization.{pdf,svg,png}` | `v6_adiabatic_hysteresis`, `v6_moderate_crisis_hysteresis` |
| Table 3 & Figure 4 (Polymorphic 75% MDL Holm Tests & Schlag–Ellison Evolution) | `fig4_v6_public_good_and_evolution.{pdf,svg,png}` | `v6_single_market_public_good_immunity`, `v6_polymorphic_optimum_tests`, `v6_ellison_schlag_evolution` |
| Table 4 (Native Softmax $R_0, W, \eta, m_s, \gamma_{\mathrm{inv}}, T_{\mathrm{steps}}$ & Sparse 3-Regular OCA) | Native v6 Softmax Suite (`scripts/generate_figures_v6.py 5`) | `v6_native_softmax_sensitivity`, `v6_native_softmax_sparse_oca` |

## 4. Compiling `paper/manuscript.pdf`

```bash
cd paper
tectonic manuscript.tex
```
