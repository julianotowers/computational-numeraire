# Reproducibility Guide (v5 — Zero-Oracle Unified Model)

Maps every mathematical check, table, statistical test, and figure in `paper/manuscript.tex` (`paper/manuscript.pdf`) directly to code and archived metrics in `results/summary_metrics_v5.json`.

## 1. Environment

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install --pre -r requirements.txt
```

Hardware reference: CPU-only (Intel Core i5-1135G7, 6 threads, 8 GiB RAM). Regenerating all v5 figures and JSON metrics (using 4 parallel workers) takes ~170 seconds.

## 2. Dedicated v5 Verification Suite

```bash
.venv/bin/pytest -v tests/test_v5_paper.py
```

Verifies:
1. Exact KT Kraft equality (`1.000000000000`), Kraft-valid 2-component initialization prior over $\mathbb{R}$, and zero false positives on diffuse barter ($K = 3 \dots 8$, including $K=8, T=28/84$).
2. Exact compact-domain translation invariance inside $[-R_0/2, R_0/2]$ and exact `struct + init + track == total` additive identity.
3. Strictly zero-oracle convergence from `1:1` (`struct_gain > +8 bits`, `total_gain > +8 bits`, arbitrage collapse far below both `fixed_random` and `star_price_random`, improved fixed-grid price RMSE, and lower `L_eff/C_real`).
4. Randomized-trap falsification at matched $(\beta=6, \tau=0.12)$ (`mdl_unified` lowers trap adoption and raises real consumption vs. `popularity`).
5. Sparse 3-regular two-cluster OCA (`|O_1| == 8 < 16` on every bridge edge, non-tautological null splits at $r=2$).

## 3. Manuscript Artifact Mapping

Run `.venv/bin/python scripts/generate_figures_v5.py` to regenerate all figures (`paper/figures/fig{1..4}_v5_*.{pdf,svg,png}`) and `results/summary_metrics_v5.json`:

| Manuscript Element | Figure File | JSON Key (`results/summary_metrics_v5.json`) |
| :--- | :--- | :--- |
| Figure 1 (Exact KT + 80-seed symmetry) | `fig1_v5_exact_mdl_and_symmetry.{pdf,svg,png}` | `v5_exact_kt_check`, `v5_audit_80_zero_oracle_symmetry` |
| Table 1 & Figure 2 (Zero-oracle $K=5, N=20$ + `StarPrice` control) | `fig2_v5_zero_oracle_emergence.{pdf,svg,png}` | `v5_symmetric_k5_n20`, `v5_symmetric_paired_tests` |
| Table 2 & Figure 3 ($n=80$ randomized-trap falsification + Holm) | `fig3_v5_randomized_falsification.{pdf,svg,png}` | `v5_randomized_falsification_n80` |
| Table 3 & Figure 4 (Sparse 3-regular OCA + $R_0 / T_{\mathrm{steps}}$ robustness) | `fig4_v5_oca_and_robustness.{pdf,svg,png}` | `v5_sparse_oca`, `v5_robustness_R0_and_T` |

## 4. Compiling `paper/manuscript.pdf`

```bash
cd paper
tectonic manuscript.tex
# or standard TeX Live:
pdflatex manuscript.tex && bibtex manuscript && pdflatex manuscript.tex && pdflatex manuscript.tex
```
