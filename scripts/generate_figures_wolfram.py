"""Generate publication-quality vector figures (PDF, SVG, PNG) and JSON metrics
for the Wolfram / Complex Systems Edition (`paper-wolfram/`).

Bridges exact micro-scale multi-token hypergraph rewriting in `hgevolve` with the
zero-oracle macroscopic many-token limit (`results/summary_metrics_v5.json`):
  - fig1_w_multitoken_hypergraph: Multi-token 3x3 hgevolve rational-ratio spectrum,
    emergent scarcity log-prices (y=(3,2,1)), symmetric control (y=(2,2,2)), and
    Extended Hub Absorption Proposition (M(G2) == 0 across 49.9k rational trades).
  - fig2_w_branchial_null_and_budget: Genuine paired-replicate branchial decomposition
    (n=30 derangements, K=4 vs K=6) + K=6 search_budget sensitivity (180, 360, 600, n=20).
  - fig3_w_observer_reducibility_limit: Macroscopic observer-induced computational
    reducibility (pure KT structural gain +14.9b, 20x arbitrage collapse vs StarPrice
    control, zero-oracle fixed-grid price discovery, L_eff/C_real).
  - fig4_w_foliation_stability_and_horizons: Observer foliation selection under supply
    volatility (n=80 randomized-trap falsification, Holm p=0.0012) + finite causal
    horizons on sparse 3-regular modular networks (|O_1|=8 < 16) + stationarity H(t).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.hypergraph_tokens import (
    MultiTokenSpec,
    analyze_multitoken_result,
    evolve_multitoken_exact,
    run_k6_budget_sensitivity,
)
from src.topologies import star_hub_market

FIG_DIR = ROOT / "paper-wolfram" / "figures"
RES_DIR = ROOT / "results"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 9.8,
        "axes.labelsize": 9.0,
        "legend.fontsize": 7.4,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 150,
    }
)

BLUE = "#1f5a99"
ORANGE = "#d95f02"
TEAL = "#1b9e77"
PURPLE = "#7570b3"
GRAY = "#555555"
RED = "#c0392b"


def save_fig(fig: plt.Figure, stem: str) -> None:
    for ext in ("pdf", "svg", "png"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}", bbox_inches="tight", dpi=220)
    plt.close(fig)


def compute_and_plot_fig1() -> dict:
    """Figure 1 (Wolfram): Multi-token rational-ratio hgevolve multiway dynamics & Hub Absorption."""
    # (1) Symmetric control y=(2,2,2), exact uncapped 3 steps
    spec_sym = MultiTokenSpec(num_goods=3, harvests=(2, 2, 2))
    rep_sym = analyze_multitoken_result(evolve_multitoken_exact(spec_sym, steps=3, max_states_per_step=0), spec_sym)

    # (2) Asymmetric physical scarcity y=(3,2,1), 4 steps capped at 120 states/step
    spec_sc = MultiTokenSpec(num_goods=3, harvests=(3, 2, 1))
    rep_sc = analyze_multitoken_result(evolve_multitoken_exact(spec_sc, steps=4, max_states_per_step=120, random_seed=42), spec_sc)

    # (3) Star hub with y=(3,2,1), 4 steps capped at 120 states/step (Hub Absorption Proposition!)
    spec_hub = MultiTokenSpec(num_goods=3, harvests=(3, 2, 1), market_edges=star_hub_market(3, hub=0))
    rep_hub = analyze_multitoken_result(evolve_multitoken_exact(spec_hub, steps=4, max_states_per_step=120, random_seed=42), spec_hub)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.8))

    # (a) Emergent rational exchange ratio spectrum in y=(3,2,1) pure multiway
    ratios_order = ["1:3", "1:2", "2:3", "1:1", "3:2", "2:1", "3:1"]
    counts = [rep_sc.ratio_counts.get(r, 0) / 1000.0 for r in ratios_order]
    cols = [PURPLE if r != "1:1" else GRAY for r in ratios_order]
    rx = np.arange(len(ratios_order))
    bars = ax1.bar(rx, counts, color=cols, width=0.58, alpha=0.88)
    for b, c in zip(bars, counts):
        ax1.text(b.get_x() + b.get_width() / 2, c + 1.2, f"{c:.1f}k", ha="center", va="bottom", fontsize=7.2)
    ax1.set_xticks(rx, ratios_order)
    ax1.set_xlabel(r"Realized Multi-Token Rewrite Ratio $q_{\mathrm{pay}} : q_{\mathrm{want}}$")
    ax1.set_ylabel("Multiway Trade Events [thousands]")
    ax1.set_title("(a) Multi-Token Rational-Ratio Spectrum ($y=(3,2,1)$)")
    ax1.set_ylim(0, max(counts) + 12)

    # (b) Mediation share across Symmetric y=(2,2,2), Divisibility y=(3,2,1), and Star Hub y=(3,2,1)
    goods3 = ["G1", "G2", "G3"]
    def shares(med: dict[str, int]) -> list[float]:
        tot = max(1, sum(med.values()))
        return [med.get(g, 0) * 100.0 / tot for g in goods3]

    gx = np.arange(3)
    w = 0.25
    ax2.bar(gx - w, shares(rep_sym.mediation_counts), width=w, color=GRAY, alpha=0.82, label="Symmetric $y=(2,2,2)$")
    ax2.bar(gx, shares(rep_sc.mediation_counts), width=w, color=BLUE, alpha=0.88, label="Scarcity $y=(3,2,1)$")
    ax2.bar(gx + w, shares(rep_hub.mediation_counts), width=w, color=TEAL, alpha=0.88, label="Star Hub $y=(3,2,1)$")
    ax2.annotate(
        "Hub Absorption:\nM(G2) = 0 exact",
        xy=(1 + w, 1.5), xytext=(1.15, 42.0),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2), fontsize=7.6, color=TEAL, fontweight="bold",
    )
    ax2.set_xticks(gx, goods3)
    ax2.set_xlabel("Commodity")
    ax2.set_ylabel("Multiway Mediation Share [%]")
    ax2.set_title("(b) Divisibility Selection & Multi-Token Hub Absorption")
    ax2.set_ylim(0, 78)
    ax2.legend(frameon=False, loc="upper right", fontsize=7.3)

    fig.tight_layout()
    save_fig(fig, "fig1_w_multitoken_hypergraph")

    def pack(rep):
        return {
            "num_states": rep.num_states,
            "num_events": rep.num_events,
            "num_consume": rep.num_consume_events,
            "num_trade": rep.num_trade_events,
            "num_causal": rep.num_causal_edges,
            "num_branchial": rep.num_branchial_edges,
            "mediation_counts": rep.mediation_counts,
            "h_med": rep.mediation_entropy_norm,
            "ratio_counts": rep.ratio_counts,
            "mean_pair_log_ratios": {f"{a}-{b}": v for (a, b), v in rep.mean_pair_log_ratios.items()},
            "realized_kappa": rep.realized_kappa,
        }

    return {
        "multitoken_3x3_symmetric_y222": pack(rep_sym),
        "multitoken_3x3_scarcity_y321": pack(rep_sc),
        "multitoken_3x3_star_hub_y321": pack(rep_hub),
    }


def compute_and_plot_fig2() -> dict:
    """Figure 2 (Wolfram): Paired genuine-replicate branchial null (n=30) + K=6 budget sensitivity (n=20)."""
    v3_path = RES_DIR / "summary_metrics.json"
    null_data = json.loads(v3_path.read_text())["v3_wolfram_paired_null_test"]
    budget_rows = run_k6_budget_sensitivity(budgets=(180, 360, 600), seeds=list(range(1, 21)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.8))

    # (a) Paired genuine-replicate decomposition (K=4 vs K=6, n=30 derangements)
    gx = np.arange(2)
    w = 0.25
    for dx, cond, col, lbl in (
        (-w, "unpruned_baseline", GRAY, "Unpruned baseline"),
        (0.0, "random_pruning_null", ORANGE, "Random pruning null (1/K)"),
        (w, "monetary_pivot", BLUE, "Coherent monetary pivot"),
    ):
        ys = [null_data[f"K{k}"][cond]["branch_mean"] for k in (4, 6)]
        es = [null_data[f"K{k}"][cond]["branch_sem"] for k in (4, 6)]
        ax1.bar(gx + dx, ys, yerr=es, width=w, color=col, capsize=3, alpha=0.88, label=lbl)
    p4 = null_data["K4"]["paired_monetary_vs_random_null"]["branch_p_perm"]
    p6 = null_data["K6"]["paired_monetary_vs_random_null"]["branch_p_perm"]
    ax1.annotate(f"−25.6% vs null\n(p={p4:.4f})", xy=(0 + w, 0.118), xytext=(0.06, 0.26),
                 arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.1), fontsize=7.4, color=BLUE, fontweight="bold")
    ax1.annotate(f"−4.6% vs null\n(n.s., p={p6:.2f})", xy=(1 + w, 0.145), xytext=(0.95, 0.28),
                 arrowprops=dict(arrowstyle="->", color=GRAY, lw=1.1), fontsize=7.4, color=GRAY)
    ax1.set_xticks(gx, ["K = 4", "K = 6"])
    ax1.set_ylabel("Branchial Edges / Event")
    ax1.set_title("(a) Paired Branchial Null Decomposition ($n=30$ Derangements)")
    ax1.set_ylim(0, 0.48)
    ax1.legend(frameon=False, loc="upper left", fontsize=7.2)

    # (b) K=6 search_budget sensitivity (180, 360, 600, n=20 paired derangements)
    bx = np.arange(len(budget_rows))
    blabels = [f"B = {r['budget']}" for r in budget_rows]
    ax2.plot(bx, [r["unpruned_branch"] for r in budget_rows], "o:", color=GRAY, lw=1.8, label="Unpruned baseline")
    ax2.plot(bx, [r["null_branch"] for r in budget_rows], "s--", color=ORANGE, lw=2.0, label="Random pruning null (1/6)")
    ax2.plot(bx, [r["monetary_branch"] for r in budget_rows], "^-", color=BLUE, lw=2.0, label="Coherent monetary pivot")
    for i, r in enumerate(budget_rows):
        ax2.text(i, r["monetary_branch"] - 0.025, f"p={r['branch_p_perm']:.2f}", ha="center", va="top", fontsize=7.3, color=BLUE)
    ax2.set_xticks(bx, blabels)
    ax2.set_xlabel("BestFirst Search Budget $B$ [transitions]")
    ax2.set_ylabel("Branchial Edges / Event ($K=6$)")
    ax2.set_title("(b) $K=6$ Budget Sensitivity ($n=20$ Paired Derangements)")
    ax2.set_ylim(0.03, 0.44)
    ax2.legend(frameon=False, loc="upper right", fontsize=7.3)

    fig.tight_layout()
    save_fig(fig, "fig2_w_branchial_null_and_budget")
    return {
        "wolfram_paired_null_n30": null_data,
        "k6_budget_sensitivity_n20": budget_rows,
    }


def compute_and_plot_fig3(v5: dict) -> dict:
    """Figure 3 (Wolfram): Macroscopic zero-oracle observer reducibility limit (from v5 verified data)."""
    rows = v5["v5_symmetric_k5_n20"]
    sel = [rows[0], rows[1], rows[2], rows[3], rows[4], rows[5], rows[7], rows[8]]
    xs = np.arange(len(sel))
    xl = [r["label"] for r in sel]
    bar_cols = [GRAY, GRAY, PURPLE, GRAY, ORANGE, ORANGE, BLUE, TEAL]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.8))

    # (a) Per-trade observer reducibility gain + pure KT annotation
    vals = [r["bpt_mean"] for r in sel]
    errs = [r["bpt_sem"] for r in sel]
    c_a = [RED if v < 0 else TEAL for v in vals]
    ax1.axhline(0.0, color=GRAY, lw=1.0)
    ax1.bar(xs, vals, yerr=errs, color=c_a, capsize=3, width=0.58, alpha=0.88)
    for i, r in enumerate(sel):
        if r["struct_mdl_mean"] > 0:
            ax1.text(i, vals[i] + 0.05, f"KT\n+{r['struct_mdl_mean']:.1f}b", ha="center", va="bottom", fontsize=6.8, color=TEAL, fontweight="bold")
    ax1.set_xticks(xs, xl, rotation=24, ha="right", fontsize=7.2)
    ax1.set_ylabel(r"Observer Reducibility $\Delta\mathcal{L}_{\mathrm{tot}}/T$ [bits/trade]")
    ax1.set_title("(a) Many-Token Limit: Computational Reducibility ($K=5, N=20$)")
    ax1.set_ylim(-1.35, 0.35)

    # (b) Arbitrage holonomy collapse vs StarPrice pricing-frame control
    ax2.bar(xs, [r["kappa_mean"] for r in sel], yerr=[r["kappa_sem"] for r in sel],
            color=bar_cols, capsize=3, width=0.58, alpha=0.88)
    ax2.set_xticks(xs, xl, rotation=24, ha="right", fontsize=7.2)
    ax2.set_ylabel(r"Realized Arbitrage Holonomy $\bar{\kappa}_{\mathrm{real}}$")
    ax2.set_title("(b) Causal Confluence in Exchange Space (Zero Oracle)")

    fig.tight_layout()
    save_fig(fig, "fig3_w_observer_reducibility_limit")
    return {"macro_limit_reference": "results/summary_metrics_v5.json"}


def compute_and_plot_fig4(v5: dict) -> dict:
    """Figure 4 (Wolfram): Observer foliation selection under shocks (n=80) & finite causal horizons."""
    falsif = v5["v5_randomized_falsification_n80"]
    arms = falsif["arms"]
    holm_p = falsif["holm_p"]
    oca = v5["v5_sparse_oca"]["data"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.85))

    # (a) Observer foliation stability: trap rejection & real consumption gain (n=80)
    xs = np.arange(len(arms))
    labels = [a["label"] for a in arms]
    cols = [GRAY, PURPLE, ORANGE, BLUE, ORANGE, TEAL]
    pcts = [a["trap_hit_pct"] for a in arms]
    bars1 = ax1.bar(xs, pcts, color=cols, width=0.58, alpha=0.88)
    ax1.axhline(20.0, color=GRAY, lw=1.1, ls="--", label="Uniform chance (20%)")
    for b, a in zip(bars1, arms):
        ax1.text(b.get_x() + b.get_width() / 2, a["trap_hit_pct"] + 1.8,
                 f"{a['trap_hits']}/80", ha="center", va="bottom", fontweight="bold", fontsize=7.3)
    ax1.annotate(
        f"Holm p={holm_p['trap_fisher_6_012']:.3f}\n(+6.9% cons, p={holm_p['cons_perm_6_012']:.4f})",
        xy=(3, pcts[3] + 7), xytext=(1.55, 65),
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.1), fontsize=7.0, color=BLUE, fontweight="bold",
    )
    ax1.set_xticks(xs, labels, rotation=24, ha="right", fontsize=7.2)
    ax1.set_ylabel("Runs Selecting Volatile Foliation [%]")
    ax1.set_title("(a) Stable Foliation Selection Under Volatility ($n=80$)")
    ax1.set_ylim(0, 88)
    ax1.legend(frameon=False, loc="upper left", fontsize=7.1)

    # (b) Finite causal horizons on sparse 3-regular networks (|O_1|=8 < 16)
    rx = np.arange(3)
    rlabels = ["r = 0\n(Private)", "r = 1\n(Local, |O₁|=8)", "r = 2\n(Global)"]
    rw = 0.26
    for dx, rule, col, lbl in (
        (-rw, "fixed_random", GRAY, r"Null ($\beta=0$)"),
        (0.0, "popularity", ORANGE, r"Pop ($\beta=6, \tau=0.12$)"),
        (rw, "mdl_unified", BLUE, r"MDL ($\beta=6, \tau=0.12$)"),
    ):
        ys = [d["split_pct"] for d in oca[rule]]
        ax2.bar(rx + dx, ys, width=rw, color=col, alpha=0.88, label=lbl)
        for i, d in enumerate(oca[rule]):
            ax2.text(i + dx, d["split_pct"] + 2.0, f"{d['splits']}/20", ha="center", va="bottom", fontsize=6.7, fontweight="bold")
    ax2.set_xticks(rx, rlabels)
    ax2.set_ylabel("Distinct Regional Coordinate Systems [%]")
    ax2.set_title("(b) Finite Causal Horizons on Sparse 3-Regular Graphs ($n=20$)")
    ax2.set_ylim(0, 110)
    ax2.legend(frameon=False, loc="upper left", fontsize=7.0)

    fig.tight_layout()
    save_fig(fig, "fig4_w_foliation_stability_and_horizons")
    return {"foliation_and_horizons_source": "results/summary_metrics_v5.json"}


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    v5 = json.loads((RES_DIR / "summary_metrics_v5.json").read_text())

    summary = {}
    for label, fn in (
        ("Fig 1 (Multi-token hgevolve rational ratios & Hub Absorption)", compute_and_plot_fig1),
        ("Fig 2 (Paired branchial null & K=6 budget sensitivity)", compute_and_plot_fig2),
        ("Fig 3 (Macroscopic observer reducibility limit)", lambda: compute_and_plot_fig3(v5)),
        ("Fig 4 (Foliation stability & finite causal horizons)", lambda: compute_and_plot_fig4(v5)),
    ):
        t0 = time.perf_counter()
        print(f"Generating Wolfram Edition {label}...", flush=True)
        summary.update(fn())
        print(f"  completed in {time.perf_counter() - t0:.1f}s", flush=True)

    out = RES_DIR / "summary_metrics_wolfram.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Done! Wolfram figures saved to {FIG_DIR} and metrics saved to {out}", flush=True)


if __name__ == "__main__":
    main()
