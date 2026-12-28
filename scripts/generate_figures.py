"""Generate v3 publication-quality vector figures (PDF, SVG, PNG) and reproducible JSON metrics.

v3 incorporates all second-round peer-review refinements:
  - fig1_mdl_scaling: O(K^2)->O(K) scaling with explicit log2(K) pivot cost, realized T,
    and net gain over same-T uniform diffuse null.
  - fig2_decentralized_ablations: Truly decentralized sequential barter (K=6, N=6, 20 seeds)
    reporting BOTH raw and net MDL, paired t/permutation tests between `mdl_marginal` and
    `popularity` at identical beta, a Pareto frontier (Consumption Rate vs Net MDL) with
    explicit cognitive break-even alpha*, and 48-seed chi2 uniformity audit.
  - fig3_wolfram_branchial_null: Paired genuine-replicate Wolfram null-model test (n=30
    random derangement initial states + random pivot, non-zero variance in ALL three arms,
    no pseudoreplication) with exact arithmetic decomposition of pruning vs coherence shares.
  - fig4_topologies_and_info_radius: Exact 3-tier mediation hierarchy in hgevolve +
    decentralized two-cluster regional splits at MATCHED beta=8.0 across info_radius r in {0,1,2}.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.exp04_market_topologies import analyze_cluster_flows
from experiments.exp05_decentralized_and_branchial import chi2_uniform_df3
from src.decentralized import run_decentralized_barter
from src.model import BarterSpec, evolve_bounded_observer
from src.observer import analyze_evolution, make_kiyotaki_wright_cost_fn
from src.topologies import two_cluster_bridge_market
from src.wolfram_null import (
    decompose_branchial_drop,
    paired_t_and_perm_test,
    run_branchial_null_comparison,
)

FIG_DIR = ROOT / "paper" / "figures"
RES_DIR = ROOT / "results"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.2,
        "legend.fontsize": 7.8,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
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


def mean_sem(vals: list[float]) -> tuple[float, float]:
    m = statistics.mean(vals)
    s = statistics.stdev(vals) / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
    return m, s


def compute_and_plot_fig1() -> dict:
    """Figure 1: O(K^2)->O(K) scaling with log2(K) pivot cost & same-T uniform null."""
    ks = [3, 4, 5, 6, 7, 8]
    rows = []
    for k in ks:
        spec = BarterSpec(num_goods=k)
        costs = {f"G{i + 1}": (0.05 if i == 0 else 1.20) for i in range(k)}
        cost_fn = make_kiyotaki_wright_cost_fn(
            costs, consume_cost=0.05, base_trade_cost=0.50, multi_mediator_penalty=0.5
        )
        res = evolve_bounded_observer(
            spec, steps=14, transition_cost=cost_fn, search_budget=220, random_seed=42
        )
        rep = analyze_evolution(res)
        p1 = rep.pivot_mdl["G1"]
        rows.append(
            {
                "K": k,
                "trades_T": rep.num_trade_events,
                "bilateral_params": k * (k - 1) // 2,
                "star_params": k - 1,
                "pivot_index_bits": p1.pivot_index_bits,
                "g1_coverage": p1.star_coverage,
                "g1_mediation_share": rep.mediation_shares["G1"],
                "h_med": rep.mediation_entropy_norm,
                "raw_mdl_gain_bits": p1.compression_gain_bits,
                "null_diffuse_gain_bits": p1.null_diffuse_gain_bits,
                "net_mdl_over_null_bits": p1.net_gain_over_null_bits,
                "gain_bits_per_trade": p1.gain_bits_per_trade,
            }
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.7))
    xs = np.arange(len(ks))
    w = 0.34
    raw_g = [r["raw_mdl_gain_bits"] for r in rows]
    net_g = [r["net_mdl_over_null_bits"] for r in rows]
    ax1.axhline(0.0, color=GRAY, lw=1.0)
    ax1.bar(xs - w / 2, raw_g, width=w, color=BLUE, alpha=0.88, label=r"Raw $\Delta\mathcal{L}$ (incl. $\log_2 K$)")
    ax1.bar(xs + w / 2, net_g, width=w, color=TEAL, alpha=0.88, label=r"Net $\Delta\mathcal{L}_{\mathrm{net}}$ (above same-$T$ null)")
    for i, r in enumerate(rows):
        ax1.text(
            i,
            max(r["raw_mdl_gain_bits"], r["net_mdl_over_null_bits"], 0) + 1.5,
            f"T={r['trades_T']}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color=GRAY,
        )
    ax1.set_xticks(xs, [str(k) for k in ks])
    ax1.set_xlabel("Number of Goods $K$")
    ax1.set_ylabel("MDL Compression Gain [bits]")
    ax1.set_title(r"(a) Raw vs. Same-$T$ Null-Adjusted MDL Gain")
    ax1.set_ylim(-14, 62)
    ax1.legend(frameon=False, loc="upper left")

    bpt = [r["gain_bits_per_trade"] for r in rows]
    cols = [RED if v < 0 else TEAL for v in bpt]
    ax2.axhline(0.0, color=GRAY, lw=1.0)
    bars = ax2.bar(xs, bpt, width=0.55, color=cols, alpha=0.88)
    for b, r in zip(bars, rows):
        y = b.get_height()
        va = "bottom" if y >= 0 else "top"
        dy = 0.025 if y >= 0 else -0.025
        ax2.text(
            b.get_x() + b.get_width() / 2,
            y + dy,
            f"{y:+.2f}\n({r['g1_coverage']*100:.0f}%)",
            ha="center",
            va=va,
            fontsize=7.3,
        )
    ax2.set_xticks(xs, [str(k) for k in ks])
    ax2.set_xlabel("Number of Goods $K$")
    ax2.set_ylabel(r"Compression Gain per Trade $\Delta\mathcal{L}/T$ [bits/trade]")
    ax2.set_title("(b) Per-Trade Compression Gain (with Pivot Coverage %)")
    ax2.set_ylim(-0.22, 0.88)

    fig.tight_layout()
    save_fig(fig, "fig1_mdl_scaling")
    return {"v3_scaling_k3_to_k8": rows}


def compute_and_plot_fig2() -> dict:
    """Figure 2 (v3): Decentralized ablations with Raw+Net MDL, Pareto frontier, paired tests, alpha*."""
    seeds = list(range(1, 21))
    betas = [0.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    late_steps = 1501  # steps 1500..3000 inclusive
    n_agents = 6

    raw_runs: dict[str, dict[float, list]] = {"mdl_marginal": {}, "popularity": {}, "shuffled": {}}
    sweep: dict[str, list[dict]] = {"mdl_marginal": [], "popularity": [], "shuffled": []}

    for rule in ("mdl_marginal", "popularity", "shuffled"):
        for beta in betas:
            runs = [
                run_decentralized_barter(
                    num_goods=6,
                    agents_per_type=1,
                    rule="fixed_random" if beta == 0.0 else rule,
                    beta=beta,
                    info_radius=1,
                    memory_window=100,
                    steps=3000,
                    fixed_accept_prob=0.5,
                    seed=s,
                )
                for s in seeds
            ]
            raw_runs[rule][beta] = runs
            hm, hs = mean_sem([r.late_mediation_entropy_norm for r in runs])
            rm, rs = mean_sem([r.late_best_pivot.compression_gain_bits for r in runs])
            nm, ns = mean_sem([r.late_best_pivot.net_gain_over_null_bits for r in runs])
            bm, bs = mean_sem([r.late_best_pivot.gain_bits_per_trade for r in runs])
            cm, cs = mean_sem([r.late_consumption_rate for r in runs])
            wm, ws = mean_sem([r.mean_wait_between_consumptions for r in runs])
            dm, ds = mean_sem([r.late_dominant_share * 100 for r in runs])
            covm, covs = mean_sem([r.late_best_pivot.star_coverage * 100 for r in runs])
            # Descriptive cost per agent-step: L_star* / (N * late_steps)
            bits_step_m, bits_step_s = mean_sem(
                [r.late_best_pivot.total_bits / (n_agents * late_steps) for r in runs]
            )
            tm = statistics.mean(r.late_trades for r in runs)
            sweep[rule].append(
                {
                    "beta": beta,
                    "mean_late_trades": tm,
                    "h_mean": hm,
                    "h_sem": hs,
                    "dom_mean": dm,
                    "dom_sem": ds,
                    "cov_mean": covm,
                    "cov_sem": covs,
                    "raw_mdl_mean": rm,
                    "raw_mdl_sem": rs,
                    "net_mdl_mean": nm,
                    "net_mdl_sem": ns,
                    "bpt_mean": bm,
                    "bpt_sem": bs,
                    "cons_mean": cm,
                    "cons_sem": cs,
                    "wait_mean": wm,
                    "wait_sem": ws,
                    "star_bits_per_agent_step_mean": bits_step_m,
                    "star_bits_per_agent_step_sem": bits_step_s,
                }
            )

    # Paired tests between mdl_marginal and popularity at IDENTICAL beta
    paired_mdl_vs_pop = {}
    for beta in (4.0, 8.0, 16.0, 32.0):
        m_runs = raw_runs["mdl_marginal"][beta]
        p_runs = raw_runs["popularity"][beta]
        t_net, _, p_net = paired_t_and_perm_test(
            [r.late_best_pivot.net_gain_over_null_bits for r in m_runs],
            [r.late_best_pivot.net_gain_over_null_bits for r in p_runs],
        )
        t_cons, _, p_cons = paired_t_and_perm_test(
            [r.late_consumption_rate for r in m_runs],
            [r.late_consumption_rate for r in p_runs],
        )
        t_h, _, p_h = paired_t_and_perm_test(
            [r.late_mediation_entropy_norm for r in m_runs],
            [r.late_mediation_entropy_norm for r in p_runs],
        )
        paired_mdl_vs_pop[f"beta_{int(beta)}"] = {
            "net_mdl_t": t_net,
            "net_mdl_p_perm": p_net,
            "cons_t": t_cons,
            "cons_p_perm": p_cons,
            "h_t": t_h,
            "h_p_perm": p_h,
        }

    # Frictionless indiscriminate barter baseline fixed_random(1.0)
    indisc_runs = [
        run_decentralized_barter(
            num_goods=6, agents_per_type=1, rule="fixed_random", beta=0.0,
            info_radius=1, memory_window=100, steps=3000, fixed_accept_prob=1.0, seed=s,
        )
        for s in seeds
    ]
    indisc_cons, indisc_cons_se = mean_sem([r.late_consumption_rate for r in indisc_runs])
    indisc_wait, indisc_wait_se = mean_sem([r.mean_wait_between_consumptions for r in indisc_runs])
    indisc_raw, indisc_raw_se = mean_sem([r.late_best_pivot.compression_gain_bits for r in indisc_runs])
    indisc_net, indisc_net_se = mean_sem([r.late_best_pivot.net_gain_over_null_bits for r in indisc_runs])
    indisc_bits_step, indisc_bits_step_se = mean_sem(
        [r.late_best_pivot.total_bits / (n_agents * late_steps) for r in indisc_runs]
    )

    # Exact cognitive friction break-even alpha* for linear utility U(alpha) = R_cons - alpha * b_step
    # Compare mdl_marginal (beta=16) against fixed_random(1.0) and fixed_random(0.5)
    mdl16 = [row for row in sweep["mdl_marginal"] if row["beta"] == 16.0][0]
    base05 = sweep["mdl_marginal"][0]
    alpha_vs_p1 = (indisc_cons - mdl16["cons_mean"]) / (
        indisc_bits_step - mdl16["star_bits_per_agent_step_mean"]
    )
    alpha_vs_p05 = (base05["cons_mean"] - mdl16["cons_mean"]) / (
        base05["star_bits_per_agent_step_mean"] - mdl16["star_bits_per_agent_step_mean"]
    )

    # 48-seed unbiased symmetry audit on decentralized mdl_marginal (K=4, N=8, beta=16)
    audit_runs = [
        run_decentralized_barter(
            num_goods=4, agents_per_type=2, rule="mdl_marginal", beta=16.0,
            info_radius=1, memory_window=80, steps=2500, seed=100 + s,
        )
        for s in range(48)
    ]
    goods4 = ["G1", "G2", "G3", "G4"]
    winners48 = {g: sum(1 for r in audit_runs if r.late_dominant_good == g) for g in goods4}
    chi2, pval = chi2_uniform_df3(winners48, goods4)

    fig, axes = plt.subplots(2, 2, figsize=(9.8, 7.0))
    x = np.arange(len(betas))
    xlabels = [f"{b:g}" for b in betas]

    # (a) Mediation Entropy
    ax = axes[0, 0]
    for rule, col, mk, lbl in (
        ("mdl_marginal", BLUE, "o-", "Local MDL-swap"),
        ("popularity", ORANGE, "s--", "Local popularity"),
        ("shuffled", GRAY, "^:", "Shuffled-label null"),
    ):
        ax.errorbar(
            x,
            [r["h_mean"] for r in sweep[rule]],
            yerr=[r["h_sem"] for r in sweep[rule]],
            fmt=mk, color=col, lw=2, capsize=3, label=lbl,
        )
    ax.set_xticks(x, xlabels)
    ax.set_xlabel(r"Choice Sensitivity $\beta$")
    ax.set_ylabel(r"Normalized Mediation Entropy $H_{\mathrm{med}}$")
    ax.set_title("(a) Partial Symmetry Breaking ($K=6$, Zero BestFirst)")
    ax.set_ylim(0.28, 1.06)
    ax.legend(frameon=False, loc="lower left")

    # (b) Both Net MDL and Raw MDL (honest full disclosure)
    ax = axes[0, 1]
    ax.axhline(0.0, color=GRAY, lw=1.0)
    ax.errorbar(
        x, [r["net_mdl_mean"] for r in sweep["mdl_marginal"]],
        yerr=[r["net_mdl_sem"] for r in sweep["mdl_marginal"]],
        fmt="o-", color=BLUE, lw=2, capsize=3, label=r"MDL-swap: Net $\Delta\mathcal{L}_{\mathrm{net}}$",
    )
    ax.errorbar(
        x, [r["net_mdl_mean"] for r in sweep["popularity"]],
        yerr=[r["net_mdl_sem"] for r in sweep["popularity"]],
        fmt="s--", color=ORANGE, lw=1.8, capsize=3, label=r"Popularity: Net $\Delta\mathcal{L}_{\mathrm{net}}$",
    )
    ax.errorbar(
        x, [r["raw_mdl_mean"] for r in sweep["mdl_marginal"]],
        yerr=[r["raw_mdl_sem"] for r in sweep["mdl_marginal"]],
        fmt="d-.", color=TEAL, lw=1.6, capsize=3, label=r"MDL-swap: Raw $\Delta\mathcal{L}$ (abs.)",
    )
    ax.errorbar(
        x, [r["net_mdl_mean"] for r in sweep["shuffled"]],
        yerr=[r["net_mdl_sem"] for r in sweep["shuffled"]],
        fmt="^:", color=GRAY, lw=1.5, capsize=3, label=r"Shuffled: Net $\Delta\mathcal{L}_{\mathrm{net}}$",
    )
    ax.set_xticks(x, xlabels)
    ax.set_xlabel(r"Choice Sensitivity $\beta$")
    ax.set_ylabel("MDL Gain [bits]")
    ax.set_title(r"(b) Net (vs. Same-$T$ Null) & Raw Absolute MDL")
    ax.legend(frameon=False, loc="lower right", fontsize=7.2)

    # (c) Pareto Frontier: Consumption Rate vs Net MDL Compression
    ax = axes[1, 0]
    for rule, col, mk, lbl in (
        ("mdl_marginal", BLUE, "o-", "Local MDL-swap (β=0..32)"),
        ("popularity", ORANGE, "s--", "Local popularity (β=0..32)"),
    ):
        xs_p = [r["net_mdl_mean"] for r in sweep[rule]]
        ys_p = [r["cons_mean"] for r in sweep[rule]]
        xe_p = [r["net_mdl_sem"] for r in sweep[rule]]
        ye_p = [r["cons_sem"] for r in sweep[rule]]
        ax.errorbar(xs_p, ys_p, xerr=xe_p, yerr=ye_p, fmt=mk, color=col, lw=2, capsize=2.5, label=lbl)
    # Annotate beta=8 and beta=32 on frontier
    m8 = [r for r in sweep["mdl_marginal"] if r["beta"] == 8.0][0]
    p32 = [r for r in sweep["popularity"] if r["beta"] == 32.0][0]
    ax.annotate(r"MDL $\beta=8$", xy=(m8["net_mdl_mean"], m8["cons_mean"]),
                xytext=(m8["net_mdl_mean"] - 32, m8["cons_mean"] + 0.0045),
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.0), fontsize=7.4, color=BLUE)
    ax.annotate(r"Pop $\beta=32$", xy=(p32["net_mdl_mean"], p32["cons_mean"]),
                xytext=(p32["net_mdl_mean"] - 35, p32["cons_mean"] - 0.005),
                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.0), fontsize=7.4, color=ORANGE)
    ax.errorbar([indisc_net], [indisc_cons], xerr=[indisc_net_se], yerr=[indisc_cons_se],
                fmt="*", color=TEAL, ms=10, label=r"Frictionless $p=1$")
    ax.set_xlabel(r"Net MDL Gain $\Delta\mathcal{L}_{\mathrm{net}}$ [bits]")
    ax.set_ylabel("Consumption Rate [per agent-step]")
    ax.set_title("(c) Compression–Consumption Pareto Frontier")
    ax.set_ylim(0.021, 0.072)
    ax.legend(frameon=False, loc="upper right", fontsize=7.3)

    # (d) 48-seed chi-square audit
    ax = axes[1, 1]
    counts = [winners48[g] for g in goods4]
    ax.axhline(12.0, color=GRAY, lw=1.2, ls="--", label="Uniform expected (12)")
    bars = ax.bar(goods4, counts, color=[BLUE, TEAL, PURPLE, ORANGE], width=0.55, alpha=0.88)
    for b, c in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, c + 0.55, str(c), ha="center", va="bottom", fontweight="bold")
    ax.set_title(f"(d) 48-Seed Decentralized MDL Audit ($K=4, N=8$)\n$\\chi^2 = {chi2:.2f},\\ p = {pval:.3f}$")
    ax.set_ylabel("Seeds Won (out of 48)")
    ax.set_ylim(0, 20)
    ax.legend(frameon=False, loc="upper right")

    fig.tight_layout()
    save_fig(fig, "fig2_decentralized_ablations")
    return {
        "v3_decentralized_k6_ablations": sweep,
        "v3_paired_mdl_vs_popularity": paired_mdl_vs_pop,
        "v3_frictionless_p1_baseline": {
            "cons_mean": indisc_cons,
            "cons_sem": indisc_cons_se,
            "wait_mean": indisc_wait,
            "wait_sem": indisc_wait_se,
            "raw_mdl_mean": indisc_raw,
            "raw_mdl_sem": indisc_raw_se,
            "net_mdl_mean": indisc_net,
            "net_mdl_sem": indisc_net_se,
            "star_bits_per_agent_step_mean": indisc_bits_step,
            "star_bits_per_agent_step_sem": indisc_bits_step_se,
        },
        "v3_cognitive_breakeven_alpha": {
            "utility_definition": "U(alpha) = R_cons - alpha * (L_star* / (N * T_late_steps))",
            "alpha_star_mdl16_vs_p1": alpha_vs_p1,
            "alpha_star_mdl16_vs_p05": alpha_vs_p05,
        },
        "v3_audit_48_decentralized_mdl": {
            "winners": winners48,
            "chi2": chi2,
            "p_value": pval,
        },
    }


def compute_and_plot_fig3() -> dict:
    """Figure 3 (v3): Paired genuine-replicate Wolfram null test (n=30 derangements, NO pseudoreplication)."""
    null_data = {}
    for k in (4, 6):
        res = run_branchial_null_comparison(
            num_goods=k, steps=12, search_budget=180, seeds=list(range(1, 31))
        )
        entry = {}
        for cond in ("unpruned_baseline", "random_pruning_null", "monetary_pivot"):
            rows = res[cond]
            bm, bs = mean_sem([r.branchial_density for r in rows])
            cm, cs = mean_sem([r.causal_density for r in rows])
            fm, fs = mean_sem([r.consume_fraction * 100 for r in rows])
            nm, ns = mean_sem([r.best_pivot_net_mdl for r in rows])
            entry[cond] = {
                "branch_mean": bm,
                "branch_sem": bs,
                "causal_mean": cm,
                "causal_sem": cs,
                "consume_pct_mean": fm,
                "consume_pct_sem": fs,
                "net_mdl_mean": nm,
                "net_mdl_sem": ns,
            }
        tb, pnb, ppb = paired_t_and_perm_test(
            [r.branchial_density for r in res["monetary_pivot"]],
            [r.branchial_density for r in res["random_pruning_null"]],
        )
        tc, pnc, ppc = paired_t_and_perm_test(
            [r.causal_density for r in res["monetary_pivot"]],
            [r.causal_density for r in res["random_pruning_null"]],
        )
        tf, pnf, ppf = paired_t_and_perm_test(
            [r.consume_fraction for r in res["monetary_pivot"]],
            [r.consume_fraction for r in res["random_pruning_null"]],
        )
        tn, pnn, ppn = paired_t_and_perm_test(
            [r.best_pivot_net_mdl for r in res["monetary_pivot"]],
            [r.best_pivot_net_mdl for r in res["random_pruning_null"]],
        )
        dec = decompose_branchial_drop(
            entry["unpruned_baseline"]["branch_mean"],
            entry["random_pruning_null"]["branch_mean"],
            entry["monetary_pivot"]["branch_mean"],
        )
        entry["paired_monetary_vs_random_null"] = {
            "branch_t": tb,
            "branch_p_perm": ppb,
            "causal_t": tc,
            "causal_p_perm": ppc,
            "consume_t": tf,
            "consume_p_perm": ppf,
            "net_mdl_t": tn,
            "net_mdl_p_perm": ppn,
        }
        entry["exact_decomposition"] = dec
        null_data[f"K{k}"] = entry

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8))
    groups = ["K = 4", "K = 6"]
    gx = np.arange(len(groups))
    w = 0.25

    for offset, cond, col, lbl in (
        (-w, "unpruned_baseline", GRAY, "Unpruned baseline"),
        (0.0, "random_pruning_null", ORANGE, "Random pruning null (1/K)"),
        (w, "monetary_pivot", BLUE, "Coherent monetary pivot"),
    ):
        ys = [null_data[f"K{k}"][cond]["branch_mean"] for k in (4, 6)]
        es = [null_data[f"K{k}"][cond]["branch_sem"] for k in (4, 6)]
        ax1.bar(gx + offset, ys, yerr=es, width=w, color=col, capsize=3, alpha=0.88, label=lbl)

    p4 = null_data["K4"]["paired_monetary_vs_random_null"]["branch_p_perm"]
    r4 = null_data["K4"]["exact_decomposition"]["monetary_rel_change_vs_null_pct"]
    p6 = null_data["K6"]["paired_monetary_vs_random_null"]["branch_p_perm"]
    r6 = null_data["K6"]["exact_decomposition"]["monetary_rel_change_vs_null_pct"]
    ax1.annotate(f"{r4:+.1f}% vs null\n(p={p4:.4f})", xy=(0 + w, 0.118), xytext=(0.08, 0.27),
                 arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.1), fontsize=7.5, color=BLUE, fontweight="bold")
    ax1.annotate(f"{r6:+.1f}% vs null\n(n.s., p={p6:.2f})", xy=(1 + w, 0.145), xytext=(0.95, 0.29),
                 arrowprops=dict(arrowstyle="->", color=GRAY, lw=1.1), fontsize=7.5, color=GRAY)
    ax1.set_xticks(gx, groups)
    ax1.set_ylabel("Branchial Edges / Event")
    ax1.set_title("(a) Paired Branchial Decomposition ($n=30$ Derangements)")
    ax1.set_ylim(0, 0.48)
    ax1.legend(frameon=False, loc="upper left", fontsize=7.4)

    for offset, cond, col, lbl in (
        (-w, "unpruned_baseline", GRAY, "Unpruned baseline"),
        (0.0, "random_pruning_null", ORANGE, "Random pruning null (1/K)"),
        (w, "monetary_pivot", TEAL, "Coherent monetary pivot"),
    ):
        ys = [null_data[f"K{k}"][cond]["consume_pct_mean"] for k in (4, 6)]
        es = [null_data[f"K{k}"][cond]["consume_pct_sem"] for k in (4, 6)]
        ax2.bar(gx + offset, ys, yerr=es, width=w, color=col, capsize=3, alpha=0.88, label=lbl)
    pc4 = null_data["K4"]["paired_monetary_vs_random_null"]["consume_p_perm"]
    pc6 = null_data["K6"]["paired_monetary_vs_random_null"]["consume_p_perm"]
    ax2.text(0 + w, 86.0, f"p={pc4:.4f}", ha="center", va="bottom", fontsize=7.4, color=TEAL, fontweight="bold")
    ax2.text(1 + w, 68.5, f"p={pc6:.4f}", ha="center", va="bottom", fontsize=7.4, color=GRAY)
    ax2.set_xticks(gx, groups)
    ax2.set_ylabel("Consumption Events / Total Events [%]")
    ax2.set_title("(b) Consumption Event Share ($n=30$ Paired States)")
    ax2.set_ylim(45, 96)
    ax2.legend(frameon=False, loc="upper right", fontsize=7.4)

    fig.tight_layout()
    save_fig(fig, "fig3_wolfram_branchial_null")
    return {"v3_wolfram_paired_null_test": null_data}


def compute_and_plot_fig4() -> dict:
    """Figure 4 (v3): Exact 3-tier topology & decentralized info-radius gradient at MATCHED beta=8."""
    aligned6 = tuple(
        sorted(set(two_cluster_bridge_market((0, 1, 2), (3, 4, 5), (2, 3))) | {(5, 0), (0, 5)})
    )
    spec_bridge = BarterSpec(num_goods=6, market_edges=aligned6)
    flows = analyze_cluster_flows(
        spec_bridge,
        steps=7,
        cluster_a={"A1", "A2", "A3"},
        cluster_b={"A4", "A5", "A6"},
        max_states_per_step=300,
    )
    goods6 = ["G1", "G2", "G3", "G4", "G5", "G6"]
    zone_shares = {}
    for z in ("cluster_a", "bridge", "cluster_b"):
        tot = max(1, sum(flows[z].values()))
        zone_shares[z] = {g: flows[z][g] * 100.0 / tot for g in goods6}

    ca = (0, 1, 2, 3, 4, 5)
    cb = (6, 7, 8, 9, 10, 11)
    edges12 = set(two_cluster_bridge_market(ca, cb, (4, 6)))
    edges12 |= {(5, 7), (7, 5), (10, 0), (0, 10), (11, 1), (1, 11)}
    edges12 = tuple(sorted(edges12))

    # Matched sensitivity beta = 8.0 for BOTH rules (eliminates unjustified beta asymmetry)
    matched_beta = 8.0
    radius_data: dict[str, list[dict]] = {"mdl_marginal": [], "popularity": []}
    for rule in ("mdl_marginal", "popularity"):
        for radius in (0, 1, 2):
            runs = [
                run_decentralized_barter(
                    num_goods=6, agents_per_type=2, market_edges=edges12,
                    rule=rule, beta=matched_beta, info_radius=radius, memory_window=100,
                    steps=3500, seed=s, cluster_split_indices=(ca, cb),
                )
                for s in range(1, 21)
            ]
            splits = sum(1 for r in runs if r.regional_split)
            cov_m, cov_se = mean_sem([r.late_best_pivot.star_coverage * 100 for r in runs])
            cons_m, cons_se = mean_sem([r.late_consumption_rate for r in runs])
            rej_m, rej_se = mean_sem([r.late_rejection_rate * 100 for r in runs])
            radius_data[rule].append(
                {
                    "info_radius": radius,
                    "beta": matched_beta,
                    "splits": splits,
                    "total_seeds": len(runs),
                    "split_pct": splits * 100.0 / len(runs),
                    "cov_mean": cov_m,
                    "cov_sem": cov_se,
                    "cons_mean": cons_m,
                    "cons_sem": cons_se,
                    "rej_mean": rej_m,
                    "rej_sem": rej_se,
                }
            )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.8))
    gx = np.arange(len(goods6))
    w = 0.26
    ax1.bar(gx - w, [zone_shares["cluster_a"][g] for g in goods6], width=w, color=BLUE, label="Cluster A (A1–A3)")
    ax1.bar(gx, [zone_shares["bridge"][g] for g in goods6], width=w, color=TEAL, label="Cross-Bridge (A3–A4, A6–A1)")
    ax1.bar(gx + w, [zone_shares["cluster_b"][g] for g in goods6], width=w, color=ORANGE, label="Cluster B (A4–A6)")
    ax1.set_xticks(gx, goods6)
    ax1.set_xlabel("Good")
    ax1.set_ylabel("Share of Mediation Events [%]")
    ax1.set_title("(a) Exact Multiway 3-Tier Regional & Bridge Layers ($K=6$)")
    ax1.legend(frameon=False, fontsize=7.6)

    rx = np.arange(3)
    rlabels = ["r = 0\n(Private)", "r = 1\n(Neighbors)", "r = 2\n(Public quotes)"]
    rw = 0.34
    ax2.bar(
        rx - rw / 2,
        [d["split_pct"] for d in radius_data["mdl_marginal"]],
        width=rw, color=BLUE, alpha=0.88, label=r"Local MDL-swap ($\beta=8$)",
    )
    ax2.bar(
        rx + rw / 2,
        [d["split_pct"] for d in radius_data["popularity"]],
        width=rw, color=ORANGE, alpha=0.88, label=r"Local popularity ($\beta=8$)",
    )
    for i in range(3):
        for dx, rule in ((-rw / 2, "mdl_marginal"), (rw / 2, "popularity")):
            d = radius_data[rule][i]
            ax2.text(
                i + dx, d["split_pct"] + 2.0, f"{d['splits']}/20",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold",
            )
    ax2.set_xticks(rx, rlabels)
    ax2.set_ylabel("Regional Currency Split Rate [%]")
    ax2.set_title(r"(b) Decentralized Optimum Currency Areas ($K=6, N=12$, Matched $\beta=8$)")
    ax2.set_ylim(0, 114)
    ax2.legend(frameon=False, loc="upper right", fontsize=7.8)

    fig.tight_layout()
    save_fig(fig, "fig4_topologies_and_info_radius")
    return {
        "v3_two_cluster_zone_shares": zone_shares,
        "v3_decentralized_info_radius_matched_beta8": radius_data,
    }


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    summary = {}
    print("Generating v3 Figure 1 (MDL scaling with log2(K) & same-T null)...")
    summary.update(compute_and_plot_fig1())
    print("Generating v3 Figure 2 (Decentralized ablations, Raw+Net MDL, Pareto frontier, paired tests, alpha*)...")
    summary.update(compute_and_plot_fig2())
    print("Generating v3 Figure 3 (Paired genuine-replicate Wolfram null test, n=30 derangements)...")
    summary.update(compute_and_plot_fig3())
    print("Generating v3 Figure 4 (Exact 3-tier topology & decentralized info-radius at matched beta=8)...")
    summary.update(compute_and_plot_fig4())

    out_json = RES_DIR / "summary_metrics.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Done! v3 figures saved to {FIG_DIR} and metrics saved to {out_json}")


if __name__ == "__main__":
    main()
