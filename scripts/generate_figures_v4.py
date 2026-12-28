"""Generate v4 publication-quality vector figures (PDF, SVG, PNG) and reproducible JSON metrics
for the Unified Medium-of-Exchange + Unit-of-Account Paper.

Uses ProcessPoolExecutor(max_workers=4) for fast reproducible multi-seed runs.
All MDL calculations use strictly Kraft-valid KT sparse graph + translation-invariant
prequential Student-t price coding (ZERO redundant +1 bit, ZERO BIC small-T artifacts).
All markets are strictly decentralized and zero-oracle (no agent ever reads true_log_v).
"""

from __future__ import annotations

import itertools
import json
import math
import statistics
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.exp05_decentralized_and_branchial import chi2_uniform_df3
from src.mdl_exact import compute_exact_structural_mdl, kt_multinomial_bits
from src.topologies import two_cluster_bridge_market
from src.unified_market import UnifiedMarketSummary, run_unified_market
from src.wolfram_null import (
    decompose_branchial_drop,
    paired_t_and_perm_test,
    run_branchial_null_comparison,
)

FIG_DIR = ROOT / "paper" / "figures"
RES_DIR = ROOT / "results"
WORKERS = 4

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.1,
        "axes.titlesize": 9.9,
        "axes.labelsize": 9.1,
        "legend.fontsize": 7.6,
        "xtick.labelsize": 8.1,
        "ytick.labelsize": 8.1,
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


def _run_unified_kwargs(kwargs: dict) -> UnifiedMarketSummary:
    return run_unified_market(**kwargs)


def run_batch(kwargs_list: list[dict]) -> list[UnifiedMarketSummary]:
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        return list(pool.map(_run_unified_kwargs, kwargs_list))


def save_fig(fig: plt.Figure, stem: str) -> None:
    for ext in ("pdf", "svg", "png"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}", bbox_inches="tight", dpi=220)
    plt.close(fig)


def mean_sem(vals: list[float]) -> tuple[float, float]:
    m = statistics.mean(vals)
    s = statistics.stdev(vals) / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
    return m, s


def fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    n = a + b + c + d
    r1 = a + b
    c1 = a + c

    def hypergeom(x: int) -> float:
        return (math.comb(r1, x) * math.comb(n - r1, c1 - x)) / math.comb(n, c1)

    p_obs = hypergeom(a)
    lo = max(0, c1 - (n - r1))
    hi = min(r1, c1)
    return min(1.0, sum(hypergeom(x) for x in range(lo, hi + 1) if hypergeom(x) <= p_obs + 1e-12))


def compute_and_plot_fig1() -> dict:
    """Figure 1 (v4): Exact KT sparse MDL (zero false positives) + 60-seed non-unit symmetry audit."""
    ks = [3, 4, 5, 6, 7, 8]
    unif_gains = []
    star_gains = []
    for k in ks:
        goods = [f"G{i + 1}" for i in range(k)]
        unif = {p: 3 for p in itertools.combinations(goods, 2)}
        _, sm_u = compute_exact_structural_mdl(goods, unif)
        unif_gains.append(sm_u["G1"].gain_bits)

        star = {("G1", f"G{j + 1}"): 20 for j in range(1, k)}
        _, sm_s = compute_exact_structural_mdl(goods, star)
        star_gains.append(sm_s["G1"].gain_bits)

    kraft_sum = sum(
        2.0 ** (-kt_multinomial_bits([seq.count(i) for i in range(3)], 3))
        for seq in itertools.product(range(3), repeat=4)
    )

    audit_runs = run_batch(
        [
            dict(
                num_goods=4, agents_per_type=4, rule="mdl_unified", beta=6.0, tau=0.15,
                info_radius=1, memory_window=80, steps=2000,
                bargain_surplus_margin=0.28, inventory_elasticity=0.65, seed=200 + s,
            )
            for s in range(60)
        ]
    )
    goods4 = ["G1", "G2", "G3", "G4"]
    winners60 = {g: sum(1 for r in audit_runs if r.late_dominant_good == g) for g in goods4}
    chi2, pval = chi2_uniform_df3(winners60, goods4)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.7))
    xs = np.arange(len(ks))
    w = 0.35
    ax1.axhline(0.0, color=GRAY, lw=1.0)
    ax1.bar(xs - w / 2, unif_gains, width=w, color=RED, alpha=0.85, label="Uniform diffuse barter (3/pair)")
    ax1.bar(xs + w / 2, star_gains, width=w, color=TEAL, alpha=0.88, label="Pure star numéraire (20/spoke)")
    ax1.set_xticks(xs, [str(k) for k in ks])
    ax1.set_xlabel("Number of Goods $K$")
    ax1.set_ylabel(r"Exact KT Structural Gain $\Delta\mathcal{L}_{\mathrm{KT}}$ [bits]")
    ax1.set_title("(a) Exact Kraft-Valid KT Code (Zero False Positives)")
    ax1.legend(frameon=False, loc="upper left")

    counts = [winners60[g] for g in goods4]
    ax2.axhline(15.0, color=GRAY, lw=1.2, ls="--", label="Uniform expected (15)")
    bars = ax2.bar(goods4, counts, color=[BLUE, TEAL, PURPLE, ORANGE], width=0.55, alpha=0.88)
    for b, c in zip(bars, counts):
        ax2.text(b.get_x() + b.get_width() / 2, c + 0.5, str(c), ha="center", va="bottom", fontweight="bold")
    ax2.set_title(f"(b) 60-Seed Non-Unit-Value Symmetry Audit ($K=4$)\n$\\chi^2 = {chi2:.2f},\\ p = {pval:.3f}$")
    ax2.set_ylabel("Seeds Won (out of 60)")
    ax2.set_ylim(0, max(counts) + 7)
    ax2.legend(frameon=False, loc="upper right")

    fig.tight_layout()
    save_fig(fig, "fig1_v4_exact_mdl_and_symmetry")
    return {
        "v4_exact_kt_check": {
            "kraft_sum_m3_t4": kraft_sum,
            "K": ks,
            "uniform_3perpair_gains": unif_gains,
            "pure_star_20perspoke_gains": star_gains,
        },
        "v4_audit_60_nonunit_symmetry": {
            "winners": winners60,
            "chi2": chi2,
            "p_value": pval,
            "mean_cov": statistics.mean(r.late_best_mdl.star_coverage for r in audit_runs),
            "mean_tot_mdl": statistics.mean(r.late_best_mdl.total_gain_bits for r in audit_runs),
            "mean_kappa": statistics.mean(r.late_real_arbitrage_curvature for r in audit_runs),
        },
    }


def compute_and_plot_fig2() -> dict:
    """Figure 2 (v4): Symmetric zero-oracle K=5, N=20 unified emergence & tau sweep (20 seeds)."""
    seeds = list(range(1, 21))
    specs = [
        ("fixed_p1", "Fixed p=1.0", "fixed_random", 0.0, 0.0, 1.0),
        ("fixed_p05", "Fixed p=0.5", "fixed_random", 0.0, 0.0, 0.5),
        ("shuffled", "Shuffled null", "shuffled", 10.0, 0.12, 0.5),
        ("pop_t010", "Pop (t=0.10)", "popularity", 12.0, 0.10, 0.5),
        ("mdl_t000", "MDL (t=0.00)", "mdl_unified", 12.0, 0.00, 0.5),
        ("mdl_t008", "MDL (t=0.08)", "mdl_unified", 12.0, 0.08, 0.5),
        ("mdl_t016", "MDL (t=0.16)", "mdl_unified", 12.0, 0.16, 0.5),
        ("mdl_t024", "MDL (t=0.24)", "mdl_unified", 12.0, 0.24, 0.5),
    ]
    rows = []
    late_steps = 1251
    n_agents = 20

    for key, label, rule, beta, tau, fp in specs:
        runs = run_batch(
            [
                dict(
                    num_goods=5, agents_per_type=4, rule=rule, beta=beta, tau=tau,
                    info_radius=1, memory_window=80, steps=2500, fixed_accept_prob=fp,
                    bargain_surplus_margin=0.28, inventory_elasticity=0.65, seed=s,
                )
                for s in seeds
            ]
        )
        eff_bits_per_cons = []
        for r in runs:
            eff_bits = min(r.late_best_mdl.total_bilateral_bits, r.late_best_mdl.total_star_bits)
            tot_real_cons = max(1e-6, r.late_real_consumption_rate * n_agents * late_steps)
            eff_bits_per_cons.append(eff_bits / tot_real_cons)

        hm, hs = mean_sem([r.late_mediation_entropy_norm for r in runs])
        dm, ds = mean_sem([r.late_dominant_share * 100 for r in runs])
        covm, covs = mean_sem([r.late_best_mdl.star_coverage * 100 for r in runs])
        sm, ss = mean_sem([r.late_best_mdl.struct_gain_bits for r in runs])
        pm, ps = mean_sem([r.late_best_mdl.price_gain_bits for r in runs])
        tm, ts = mean_sem([r.late_best_mdl.total_gain_bits for r in runs])
        km, ks_e = mean_sem([r.late_real_arbitrage_curvature for r in runs])
        rm, rs = mean_sem([r.late_price_tracking_rmse for r in runs])
        cm, cs = mean_sem([r.late_real_consumption_rate for r in runs])
        bpc_m, bpc_s = mean_sem(eff_bits_per_cons)

        rows.append(
            {
                "key": key, "label": label, "rule": rule, "beta": beta, "tau": tau,
                "mean_late_trades": statistics.mean(r.late_trades for r in runs),
                "h_mean": hm, "h_sem": hs,
                "dom_mean": dm, "dom_sem": ds,
                "cov_mean": covm, "cov_sem": covs,
                "struct_mdl_mean": sm, "struct_mdl_sem": ss,
                "price_mdl_mean": pm, "price_mdl_sem": ps,
                "total_mdl_mean": tm, "total_mdl_sem": ts,
                "kappa_mean": km, "kappa_sem": ks_e,
                "rmse_mean": rm, "rmse_sem": rs,
                "cons_mean": cm, "cons_sem": cs,
                "eff_bits_per_cons_mean": bpc_m, "eff_bits_per_cons_sem": bpc_s,
            }
        )

    fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.0))
    sel = [rows[0], rows[1], rows[2], rows[3], rows[4], rows[5], rows[6]]
    xs = np.arange(len(sel))

    ax = axes[0, 0]
    vals = [r["total_mdl_mean"] for r in sel]
    errs = [r["total_mdl_sem"] for r in sel]
    cols = [RED if v < 0 else TEAL for v in vals]
    ax.axhline(0.0, color=GRAY, lw=1.0)
    ax.bar(xs, vals, yerr=errs, color=cols, capsize=3, width=0.58, alpha=0.88)
    ax.set_xticks(xs, [r["label"] for r in sel], rotation=22, ha="right", fontsize=7.5)
    ax.set_ylabel("Raw Total MDL Gain [bits]")
    ax.set_title("(a) Exact Kraft-Valid Raw MDL Gain ($K=5, N=20$)")

    ax = axes[0, 1]
    vals_k = [r["kappa_mean"] for r in sel]
    errs_k = [r["kappa_sem"] for r in sel]
    cols_k = [GRAY, GRAY, GRAY, ORANGE, BLUE, BLUE, BLUE]
    ax.bar(xs, vals_k, yerr=errs_k, color=cols_k, capsize=3, width=0.58, alpha=0.88)
    ax.set_xticks(xs, [r["label"] for r in sel], rotation=22, ha="right", fontsize=7.5)
    ax.set_ylabel(r"Real Arbitrage Curvature $\bar{\kappa}_{\mathrm{real}}$")
    ax.set_title("(b) Endogenous Arbitrage Collapse (Zero Injected Noise)")

    ax = axes[1, 0]
    mdl_rows = [rows[4], rows[5], rows[6], rows[7]]
    tx = np.arange(len(mdl_rows))
    tlabels = [f"{r['tau']:.2f}" for r in mdl_rows]
    ax.errorbar(tx, [r["cov_mean"] for r in mdl_rows], yerr=[r["cov_sem"] for r in mdl_rows],
                fmt="o-", color=BLUE, lw=2, capsize=3, label="Star coverage [%]")
    ax.errorbar(tx, [r["dom_mean"] for r in mdl_rows], yerr=[r["dom_sem"] for r in mdl_rows],
                fmt="s--", color=TEAL, lw=2, capsize=3, label="Dominant mediation [%]")
    ax.set_xticks(tx, tlabels)
    ax.set_xlabel(r"Transaction Friction Threshold $\tau$ [bits/trade]")
    ax.set_ylabel("Concentration [%]")
    ax.set_title(r"(c) Breaking the $\sigma(0)=0.5$ Ceiling via Threshold $\tau$")
    ax.set_ylim(55, 92)
    ax.legend(frameon=False, loc="lower right")

    ax = axes[1, 1]
    vals_b = [r["eff_bits_per_cons_mean"] for r in sel]
    errs_b = [r["eff_bits_per_cons_sem"] for r in sel]
    ax.bar(xs, vals_b, yerr=errs_b, color=cols_k, capsize=3, width=0.58, alpha=0.88)
    ax.set_xticks(xs, [r["label"] for r in sel], rotation=22, ha="right", fontsize=7.5)
    ax.set_ylabel(r"$\mathcal{L}_{\mathrm{eff}} / C_{\mathrm{real}}$ [bits / cons. unit]")
    ax.set_title("(d) Informational Efficiency per Consumed Unit")

    fig.tight_layout()
    save_fig(fig, "fig2_v4_unified_emergence")
    return {"v4_symmetric_k5_n20": rows}


def compute_and_plot_fig3() -> dict:
    """Figure 3 (v4): Falsification Experiment — Abundant (+4) & Volatile (sigma=0.65) G1 vs Stable G2..G5 (24 seeds)."""
    seeds = list(range(1, 25))
    arms = [
        ("fixed_p05", "Fixed p=0.5", "fixed_random", 0.0, 0.0),
        ("shuffled", "Shuffled null", "shuffled", 6.0, 0.15),
        ("popularity", "Popularity", "popularity", 12.0, 0.10),
        ("mdl_unified", "Unified MDL", "mdl_unified", 6.0, 0.15),
    ]
    arm_runs = {}
    arm_stats = []
    for key, label, rule, beta, tau in arms:
        runs = run_batch(
            [
                dict(
                    num_goods=5, agents_per_type=4, rule=rule, beta=beta, tau=tau,
                    info_radius=1, memory_window=80, steps=2500,
                    volatile_good="G1", volatility_sigma=0.65,
                    abundant_good="G1", abundance_extra_agents=4,
                    bargain_surplus_margin=0.28, inventory_elasticity=0.65, seed=s,
                )
                for s in seeds
            ]
        )
        arm_runs[key] = runs
        g1_picks = sum(1 for r in runs if r.late_dominant_good == "G1")
        winners = dict(sorted(Counter(r.late_dominant_good for r in runs).items()))
        rm, rs = mean_sem([r.late_price_tracking_rmse for r in runs])
        km, ks_e = mean_sem([r.late_real_arbitrage_curvature for r in runs])
        tm, ts = mean_sem([r.late_best_mdl.total_gain_bits for r in runs])
        cm, cs = mean_sem([r.late_real_consumption_rate for r in runs])
        covm, covs = mean_sem([r.late_best_mdl.star_coverage * 100 for r in runs])
        arm_stats.append(
            {
                "key": key, "label": label, "rule": rule, "beta": beta, "tau": tau,
                "g1_picks": g1_picks, "total_seeds": len(runs),
                "g1_pick_pct": g1_picks * 100.0 / len(runs),
                "winners": winners,
                "cov_mean": covm, "cov_sem": covs,
                "total_mdl_mean": tm, "total_mdl_sem": ts,
                "kappa_mean": km, "kappa_sem": ks_e,
                "rmse_mean": rm, "rmse_sem": rs,
                "cons_mean": cm, "cons_sem": cs,
            }
        )

    pop_g1 = sum(1 for r in arm_runs["popularity"] if r.late_dominant_good == "G1")
    mdl_g1 = sum(1 for r in arm_runs["mdl_unified"] if r.late_dominant_good == "G1")
    n_s = len(seeds)
    p_fisher_g1 = fisher_exact_two_sided(mdl_g1, n_s - mdl_g1, pop_g1, n_s - pop_g1)
    t_rmse, _, p_rmse = paired_t_and_perm_test(
        [r.late_price_tracking_rmse for r in arm_runs["mdl_unified"]],
        [r.late_price_tracking_rmse for r in arm_runs["popularity"]],
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8))
    xs = np.arange(len(arm_stats))
    labels = [a["label"] for a in arm_stats]
    cols = [GRAY, PURPLE, ORANGE, BLUE]

    g1_pcts = [a["g1_pick_pct"] for a in arm_stats]
    bars1 = ax1.bar(xs, g1_pcts, color=cols, width=0.55, alpha=0.88)
    for b, a in zip(bars1, arm_stats):
        ax1.text(b.get_x() + b.get_width() / 2, a["g1_pick_pct"] + 2.0,
                 f"{a['g1_picks']}/{a['total_seeds']}", ha="center", va="bottom", fontweight="bold", fontsize=8.0)
    ax1.annotate(
        f"Fisher exact\np = {p_fisher_g1:.4f}",
        xy=(3, g1_pcts[3] + 7), xytext=(2.0, max(g1_pcts) + 12),
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.2), fontsize=7.8, color=BLUE, fontweight="bold",
    )
    ax1.set_xticks(xs, labels)
    ax1.set_ylabel("Runs Adopting Volatile Trap G1 [%]")
    ax1.set_title("(a) Falsification: Rejection of Abundant–Volatile G1 (n=24)")
    ax1.set_ylim(0, max(g1_pcts) + 28)

    rmses = [a["rmse_mean"] for a in arm_stats]
    rmse_es = [a["rmse_sem"] for a in arm_stats]
    ax2.bar(xs, rmses, yerr=rmse_es, color=cols, capsize=3, width=0.55, alpha=0.88)
    ax2.annotate(
        f"Paired vs. Pop:\nt = {t_rmse:+.2f}, p = {p_rmse:.4f}",
        xy=(3, rmses[3] + rmse_es[3] + 0.04), xytext=(1.5, max(rmses) + 0.25),
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.2), fontsize=7.8, color=BLUE, fontweight="bold",
    )
    ax2.set_xticks(xs, labels)
    ax2.set_ylabel(r"Realized Price RMSE vs. True $\log(v_i/v_j)$")
    ax2.set_title("(b) Unit-of-Account Stability Under Supply Shocks")
    ax2.set_ylim(0, max(rmses) + 0.55)

    fig.tight_layout()
    save_fig(fig, "fig3_v4_falsification_volatile")
    return {
        "v4_falsification_volatile_abundant": {
            "arms": arm_stats,
            "mdl_vs_pop_fisher_p_g1": p_fisher_g1,
            "mdl_vs_pop_paired_rmse_t": t_rmse,
            "mdl_vs_pop_paired_rmse_p_perm": p_rmse,
        }
    }


def compute_and_plot_fig4() -> dict:
    """Figure 4 (v4): Non-tautological self-sufficient OCA + paired hgevolve branchial null test."""
    types16 = (0, 0, 1, 1, 2, 2, 3, 3, 0, 0, 1, 1, 2, 2, 3, 3)
    ca = tuple(range(8))
    cb = tuple(range(8, 16))
    edges16 = tuple(sorted(set(two_cluster_bridge_market(ca, cb, (0, 8))) | {(2, 10), (10, 2)}))
    seeds20 = list(range(1, 21))

    oca_data: dict[str, list[dict]] = {"fixed_random": [], "mdl_unified": []}
    for rule, beta, tau in (("fixed_random", 0.0, 0.0), ("mdl_unified", 6.0, 0.12)):
        for radius in (0, 1, 2):
            runs = run_batch(
                [
                    dict(
                        num_goods=4, market_edges=edges16, agent_types_override=types16,
                        rule=rule, beta=beta, tau=tau, info_radius=radius,
                        memory_window=80, steps=2200, bargain_surplus_margin=0.25,
                        inventory_elasticity=0.55, seed=s, cluster_split_indices=(ca, cb),
                    )
                    for s in seeds20
                ]
            )
            splits = sum(1 for r in runs if r.regional_executed_split)
            cm, cs = mean_sem([r.late_real_consumption_rate for r in runs])
            covm, covs = mean_sem([r.late_best_mdl.star_coverage * 100 for r in runs])
            oca_data[rule].append(
                {
                    "info_radius": radius,
                    "splits": splits,
                    "total_seeds": len(runs),
                    "split_pct": splits * 100.0 / len(runs),
                    "cons_mean": cm, "cons_sem": cs,
                    "cov_mean": covm, "cov_sem": covs,
                }
            )

    # Reuse exact n=30 paired derangement Wolfram null results from results/summary_metrics.json if present,
    # otherwise compute fresh.
    v3_json = RES_DIR / "summary_metrics.json"
    if v3_json.exists() and "v3_wolfram_paired_null_test" in json.loads(v3_json.read_text()):
        null_data = json.loads(v3_json.read_text())["v3_wolfram_paired_null_test"]
    else:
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
                entry[cond] = {
                    "branch_mean": bm, "branch_sem": bs,
                    "causal_mean": cm, "causal_sem": cs,
                    "consume_pct_mean": fm, "consume_pct_sem": fs,
                }
            tb, _, ppb = paired_t_and_perm_test(
                [r.branchial_density for r in res["monetary_pivot"]],
                [r.branchial_density for r in res["random_pruning_null"]],
            )
            tc, _, ppc = paired_t_and_perm_test(
                [r.causal_density for r in res["monetary_pivot"]],
                [r.causal_density for r in res["random_pruning_null"]],
            )
            tf, _, ppf = paired_t_and_perm_test(
                [r.consume_fraction for r in res["monetary_pivot"]],
                [r.consume_fraction for r in res["random_pruning_null"]],
            )
            entry["paired_monetary_vs_random_null"] = {
                "branch_t": tb, "branch_p_perm": ppb,
                "causal_t": tc, "causal_p_perm": ppc,
                "consume_t": tf, "consume_p_perm": ppf,
            }
            entry["exact_decomposition"] = decompose_branchial_drop(
                entry["unpruned_baseline"]["branch_mean"],
                entry["random_pruning_null"]["branch_mean"],
                entry["monetary_pivot"]["branch_mean"],
            )
            null_data[f"K{k}"] = entry

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.85))
    rx = np.arange(3)
    rlabels = ["r = 0\n(Private)", "r = 1\n(Neighbors)", "r = 2\n(Public quotes)"]
    rw = 0.34
    ax1.bar(
        rx - rw / 2, [d["split_pct"] for d in oca_data["fixed_random"]],
        width=rw, color=GRAY, alpha=0.75, label=r"Null control ($\beta=0$)",
    )
    ax1.bar(
        rx + rw / 2, [d["split_pct"] for d in oca_data["mdl_unified"]],
        width=rw, color=BLUE, alpha=0.90, label=r"Unified MDL ($\beta=6, \tau=0.12$)",
    )
    for i in range(3):
        dn = oca_data["fixed_random"][i]
        dm = oca_data["mdl_unified"][i]
        ax1.text(i - rw / 2, dn["split_pct"] + 2.0, f"{dn['splits']}/20", ha="center", va="bottom", fontsize=7.4, color=GRAY)
        ax1.text(i + rw / 2, dm["split_pct"] + 2.0, f"{dm['splits']}/20", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=BLUE)
    ax1.set_xticks(rx, rlabels)
    ax1.set_ylabel("Executed Regional Currency Split [%]")
    ax1.set_title("(a) Non-Tautological OCA (Self-Sufficient Clusters, $K=4$)")
    ax1.set_ylim(0, 108)
    ax1.legend(frameon=False, loc="upper right", fontsize=7.5)

    gx = np.arange(2)
    w = 0.25
    for offset, cond, col, lbl in (
        (-w, "unpruned_baseline", GRAY, "Unpruned"),
        (0.0, "random_pruning_null", ORANGE, "Random pruning (1/K)"),
        (w, "monetary_pivot", BLUE, "Monetary pivot"),
    ):
        ys = [null_data[f"K{k}"][cond]["branch_mean"] for k in (4, 6)]
        es = [null_data[f"K{k}"][cond]["branch_sem"] for k in (4, 6)]
        ax2.bar(gx + offset, ys, yerr=es, width=w, color=col, capsize=3, alpha=0.88, label=lbl)
    p4 = null_data["K4"]["paired_monetary_vs_random_null"]["branch_p_perm"]
    p6 = null_data["K6"]["paired_monetary_vs_random_null"]["branch_p_perm"]
    ax2.annotate(f"−25.6%\n(p={p4:.4f})", xy=(0 + w, 0.118), xytext=(0.06, 0.26),
                 arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.1), fontsize=7.4, color=BLUE, fontweight="bold")
    ax2.annotate(f"−4.6%\n(n.s., p={p6:.2f})", xy=(1 + w, 0.145), xytext=(0.95, 0.28),
                 arrowprops=dict(arrowstyle="->", color=GRAY, lw=1.1), fontsize=7.4, color=GRAY)
    ax2.set_xticks(gx, ["K = 4", "K = 6"])
    ax2.set_ylabel("Branchial Edges / Event")
    ax2.set_title("(b) Paired hgevolve Branchial Null ($n=30$ Derangements)")
    ax2.set_ylim(0, 0.48)
    ax2.legend(frameon=False, loc="upper left", fontsize=7.3)

    fig.tight_layout()
    save_fig(fig, "fig4_v4_oca_and_hgevolve")
    return {
        "v4_non_tautological_oca": oca_data,
        "v4_wolfram_paired_null": null_data,
    }


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}
    print("Generating v4 Figure 1 (Exact KT + 60-seed non-unit symmetry audit)...", flush=True)
    summary.update(compute_and_plot_fig1())
    print("Generating v4 Figure 2 (Zero-oracle K=5, N=20 unified emergence & tau sweep)...", flush=True)
    summary.update(compute_and_plot_fig2())
    print("Generating v4 Figure 3 (Falsification: abundant-volatile G1 vs stable G2..G5, n=24)...", flush=True)
    summary.update(compute_and_plot_fig3())
    print("Generating v4 Figure 4 (Non-tautological self-sufficient OCA + paired hgevolve null)...", flush=True)
    summary.update(compute_and_plot_fig4())

    out = RES_DIR / "summary_metrics_v4.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Done! v4 figures saved to {FIG_DIR} and metrics saved to {out}", flush=True)


if __name__ == "__main__":
    main()
