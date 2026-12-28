# Computational Numéraire

**Author:** Juliano Torres (`julianotorres2025@gmail.com`)  
**Repository:** https://github.com/julianotowers/computational-numeraire  
**License:** MIT

Executable, fully reproducible research codebase investigating the emergence of money, unit-of-account pricing, branchial null models, and space–time money–credit duality using **exact hypergraph rewriting (`hgevolve` / Wolfram Language)** and **strictly zero-oracle decentralized markets** evaluated by **exact Kraft-valid Minimum Description Length (MDL)** coding.

---

## Manuscripts Included

This repository contains **three self-contained working preprints**, all generated from deterministic scripts and backed by **`31/31` automated `pytest` tests**:

| Track | Compiled PDF | LaTeX / Code | Main Focus |
| :--- | :--- | :--- | :--- |
| **1. Multicomputational / Wolfram Track** | [`paper-wolfram/manuscript.pdf`](paper-wolfram/manuscript.pdf) | [`paper-wolfram/manuscript.tex`](paper-wolfram/manuscript.tex), [`paper-wolfram/barter_multicomputation.wl`](paper-wolfram/barter_multicomputation.wl), [`src/hypergraph_tokens.py`](src/hypergraph_tokens.py) | **Branchial null-model discipline** (showing 77–98% of raw branchial contraction is generic $1/K$ pruning, persisting at $K=6$ up to budget $600$), **multi-token rational-ratio hypergraph rewriting** in `hgevolve` & Wolfram Language ($221\text{k}$ rational trades, emergent scarcity ordering $v_3>v_2>v_1$, divisibility selection, exact Hub Absorption check $M(G_2)=0$), and macroscopic MDL observer reducibility. |
| **2. Economics Track (v5)** | [`paper/manuscript.pdf`](paper/manuscript.pdf) | [`paper/manuscript.tex`](paper/manuscript.tex), [`src/mdl_exact.py`](src/mdl_exact.py), [`src/unified_market.py`](src/unified_market.py) | **Strictly zero-oracle joint emergence of medium of exchange and unit of account** from a $1{:}1$ cold start using exact Krichevsky–Trofimov (KT) + prequential Student-$t$ MDL, pure KT structural compression ($+14.85\text{ bits}$, invariant to $R_0 \in \{2,10,50\}$ and $T_{\mathrm{steps}}$ up to $10{,}000$), $n=80$ randomized-trap falsification vs. popularity ($p_{\mathrm{Holm}} \le 0.0125$ in real consumption), and non-tautological sparse $3$-regular optimum currency areas. |
| **3. Causal Geometry & Memory Track** | [`paper-causal-geometry/manuscript.pdf`](paper-causal-geometry/manuscript.pdf) | [`paper-causal-geometry/manuscript.tex`](paper-causal-geometry/manuscript.tex), [`src/branchial_ews.py`](src/branchial_ews.py), [`src/kocherlakota_duality.py`](src/kocherlakota_duality.py) | **Branchial Early Warning Signals** of currency collapse (counterfactual $\mathcal{D}_B$ and non-confluence $\chi_{\mathrm{NC}}$ peak $240\text{--}300$ steps before collapse and $200\text{--}260$ steps before trailing $H_{\mathrm{med}}$, $p_{\mathrm{perm}} \le 0.0155$) + **2D Kocherlakota Space–Time Phase Diagram** of spatial commodity money vs. causal-graph credit over $(L_{\mathrm{causal}}, c_{\mathrm{verify}})$ and small-world coexistence. |

An immutable snapshot of the Economics v5 release is also archived in [`releases/v5-economics-camera-ready/`](releases/v5-economics-camera-ready/).

---

## Quick Start (Python + `hgevolve`)

```bash
git clone https://github.com/julianotowers/computational-numeraire.git
cd computational-numeraire

python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install --pre -r requirements.txt

# Run the entire automated verification suite (31 tests across all tracks)
.venv/bin/pytest -v
```

### Regenerate All Figures & JSON Datasets

```bash
# Track 1 (Multicomputational / Wolfram): paper-wolfram/figures/* & results/summary_metrics_wolfram.json
.venv/bin/python scripts/generate_figures_wolfram.py

# Track 2 (Economics v5): paper/figures/fig*_v5_* & results/summary_metrics_v5.json
.venv/bin/python scripts/generate_figures_v5.py

# Track 3 (Causal Geometry): paper-causal-geometry/figures/* & results/summary_metrics_causal_geometry.json
.venv/bin/python scripts/generate_figures_causal_geometry.py
```

### Running the Companion Wolfram Language Package

In Mathematica / Wolfram Engine (13.3+ with `ResourceFunction["WolframModel"]`):

```wolfram
Get["paper-wolfram/barter_multicomputation.wl"];
ReproduceTable1Setup[]
RunBarterMultiway[3]
```

---

## Repository Layout

```text
computational-numeraire/
├── src/
│   ├── mdl_exact.py              # Exact Kraft-valid KT sparse graph + prequential Student-t price MDL
│   ├── unified_market.py         # Strictly zero-oracle divisible-inventory market & sparse 3-regular OCA
│   ├── hypergraph_tokens.py      # Multi-token rational-ratio hgevolve rules & K=6 budget sensitivity
│   ├── branchial_ews.py          # Counterfactual 2-step multiway cone & branchial EWS of currency collapse
│   ├── kocherlakota_duality.py   # Space-time duality: spatial commodity money vs causal-graph credit
│   ├── wolfram_null.py           # Paired random-derangement branchial null test (no pseudoreplication)
│   ├── model.py                  # Exact 3x3 disjoint-arity Kiyotaki-Wright hgevolve encoding
│   └── topologies.py             # Complete, star-hub, ring, and modular cluster market generators
├── paper-wolfram/                # Track 1: Multicomputational manuscript + barter_multicomputation.wl
├── paper/                        # Track 2: Zero-oracle Economics v5 manuscript
├── paper-causal-geometry/        # Track 3: Branchial EWS + Kocherlakota Space-Time Duality manuscript
├── releases/                     # Immutable snapshot of Economics v5 camera-ready release
├── scripts/                      # Deterministic parallel figure & JSON metric generators
├── results/                      # Machine-readable JSON summaries synced 1:1 with all paper tables
├── tests/                        # 31 automated pytest verification tests
├── CITATION.cff
├── LICENSE
├── REPRODUCIBILITY.md
└── requirements.txt
```

See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for full hardware/software specifications and manuscript compilation commands (`tectonic` or `pdflatex` + `bibtex`).
