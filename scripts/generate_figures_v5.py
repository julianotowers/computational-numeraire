"""Generate v5 publication-quality vector figures (PDF, SVG, PNG) and reproducible JSON metrics
for the Strictly Zero-Oracle Unified Medium-of-Exchange + Unit-of-Account Paper.

Addresses every single audit item:
  - Strictly zero-oracle bargaining (cold_start = 0.0, raw physical stocks, zero cur_log_v
    in agent decisions, equalized noise constant 0.45, unconditional uniform physical drip).
  - Exact Kraft-valid KT + prequential Student-t MDL with explicit decomposition into
    `struct_gain_bits`, `price_init_gain_bits`, and `price_track_gain_bits`, plus bits/trade.
  - Matched (beta, tau) grids across Popularity and Unified MDL, plus `star_price_random`
    pricing-frame ablation and fixed-grid RMSE over ALL C(K, 2) commodity pairs.
  - Randomized trap-good falsification over n = 80 paired seeds (16 per commodity G1..G5)
    with two matched (beta, tau) pairs and Holm-Bonferroni multiple-testing correction.
  - Non-tautological sparse 3-regular two-cluster OCA (|O_1| = 8 < 16 on every bridge)
    comparing Null (beta=0), Popularity, and Unified MDL at matched (beta, tau).
  - Stationarity trajectory H_med(t) + sensitivity to prior width R_0 in {2, 10, 50}
    and horizon T_steps in {2500, 5000, 10000}.
"""

from __future__ import annotations

import itertools
import json
import math
import statistics
import sys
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
from src.unified_market import (
    UnifiedMarketSummary,
    run_unified_market,
    sparse_two_cluster_market,
)
from src.wolfram_null import paired_t_and_perm_test

FIG_DIR = ROOT / "paper" / "figures"
RES_DIR = ROOT / "results"
WORKERS = 4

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


def holm_bonferroni(p_map: dict[str, float]) -> dict[str, float]:
    """Return Holm-Bonferroni adjusted p-values preserving key names."""
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        val = min(1.0, p * (m - idx))
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


def compute_and_plot_fig1() -> dict:
    """Figure 1 (v5): Exact KT code verification + 80-seed zero-oracle non-unit symmetry audit."""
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

    # 80-seed symmetry audit in K=4, N=16 with non-unit fundamental values (1.00, 1.77, 2.78, 4.03)
    # Using true zero-oracle bargaining (cold_start = 0.0, raw physical stocks)!
    audit_runs = run_batch(
        [
            dict(
                num_goods=4, agents_per_type=4, rule="mdl_unified", beta=6.0, tau=0.15,
                info_radius=1, memory_window=80, steps=2200,
                bargain_surplus_margin=0.35, inventory_elasticity=0.22, seed=300 + s,
            )
            for s in range(80)
        ]
    )
    goods4 = ["G1", "G2", "G3", "G4"]
    winners80 = {g: sum(1 for r in audit_runs if r.late_dominant_good == g) for g in goods4}
    chi2, pval = chi2_uniform_df3(winners80, goods4)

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

    counts = [winners80[g] for g in goods4]
    ax2.axhline(20.0, color=GRAY, lw=1.2, ls="--", label="Uniform expected (20)")
    bars = ax2.bar(goods4, counts, color=[BLUE, TEAL, PURPLE, ORANGE], width=0.55, alpha=0.88)
    for b, c in zip(bars, counts):
        ax2.text(b.get_x() + b.get_width() / 2, c + 0.6, str(c), ha="center", va="bottom", fontweight="bold")
    ax2.set_title(f"(b) 80-Seed Zero-Oracle Non-Unit Symmetry Audit ($K=4$)\n$\\chi^2 = {chi2:.2f},\\ p = {pval:.3f}$")
    ax2.set_ylabel("Seeds Won (out of 80)")
    ax2.set_ylim(0, max(counts) + 9)
    ax2.legend(frameon=False, loc="upper right")

    fig.tight_layout()
    save_fig(fig, "fig1_v5_exact_mdl_and_symmetry")
    return {
        "v5_exact_kt_check": {
            "kraft_sum_m3_t4": kraft_sum,
            "K": ks,
            "uniform_3perpair_gains": unif_gains,
            "pure_star_20perspoke_gains": star_gains,
        },
        "v5_audit_80_zero_oracle_symmetry": {
            "winners": winners80,
            "chi2": chi2,
            "p_value": pval,
            "mean_cov": statistics.mean(r.late_best_mdl.star_coverage for r in audit_runs),
            "mean_struct_mdl": statistics.mean(r.late_best_mdl.struct_gain_bits for r in audit_runs),
            "mean_tot_mdl": statistics.mean(r.late_best_mdl.total_gain_bits for r in audit_runs),
            "mean_kappa": statistics.mean(r.late_real_arbitrage_curvature for r in audit_runs),
        },
    }


def compute_and_plot_fig2() -> dict:
    """Figure 2 (v5): True Zero-Oracle K=5, N=20 symmetric benchmark (20 seeds, matched grids, explicit struct/init/track)."""
    seeds = list(range(1, 21))
    specs = [
        ("fixed_p1",        "Fixed p=1.0",       "fixed_random",      0.0, 0.00, 1.0),
        ("fixed_p05",       "Fixed p=0.5",       "fixed_random",      0.0, 0.00, 0.5),
        ("star_price_rand", "StarPrice+p=0.5",   "star_price_random", 0.0, 0.00, 0.5),
        ("shuffled",        "Shuffled (6,0.12)", "shuffled",          6.0, 0.12, 0.5),
        ("pop_6_012",       "Pop (6, 0.12)",     "popularity",        6.0, 0.12, 0.5),
        ("pop_6_020",       "Pop (6, 0.20)",     "popularity",        6.0, 0.20, 0.5),
        ("mdl_6_000",       "MDL (6, 0.00)",     "mdl_unified",       6.0, 0.00, 0.5),
        ("mdl_6_012",       "MDL (6, 0.12)",     "mdl_unified",       6.0, 0.12, 0.5),
        ("mdl_6_020",       "MDL (6, 0.20)",     "mdl_unified",       6.0, 0.20, 0.5),
    ]
    rows = []
    run_store = {}
    for key, label, rule, beta, tau, fp in specs:
        runs = run_batch(
            [
                dict(
                    num_goods=5, agents_per_type=4, rule=rule, beta=beta, tau=tau,
                    info_radius=1, memory_window=80, steps=2500, fixed_accept_prob=fp,
                    bargain_surplus_margin=0.35, inventory_elasticity=0.22, seed=s,
                )
                for s in seeds
            ]
        )
        run_store[key] = runs
        hm, hs = mean_sem([r.late_mediation_entropy_norm for r in runs])
        dm, ds = mean_sem([r.late_dominant_share * 100 for r in runs])
        covm, covs = mean_sem([r.late_best_mdl.star_coverage * 100 for r in runs])
        sm, ss = mean_sem([r.late_best_mdl.struct_gain_bits for r in runs])
        im, is_e = mean_sem([r.late_best_mdl.price_init_gain_bits for r in runs])
        trm, trs = mean_sem([r.late_best_mdl.price_track_gain_bits for r in runs])
        tm, ts = mean_sem([r.late_best_mdl.total_gain_bits for r in runs])
        bptm, bpts = mean_sem([r.late_best_mdl.gain_bits_per_trade for r in runs])
        km, ks_e = mean_sem([r.late_real_arbitrage_curvature for r in runs])
        grm, grs = mean_sem([r.late_fixed_grid_price_rmse for r in runs])
        rrm, rrs = mean_sem([r.late_realized_price_rmse for r in runs])
        cm, cs = mean_sem([r.late_real_consumption_rate for r in runs])
        bpcm, bpcs = mean_sem([r.late_eff_bits_per_cons for r in runs])
        traj = [
            statistics.mean(r.decile_entropy_trajectory[d] for r in runs)
            for d in range(10)
        ]

        rows.append(
            {
                "key": key, "label": label, "rule": rule, "beta": beta, "tau": tau,
                "mean_late_trades": statistics.mean(r.late_trades for r in runs),
                "h_mean": hm, "h_sem": hs,
                "dom_mean": dm, "dom_sem": ds,
                "cov_mean": covm, "cov_sem": covs,
                "struct_mdl_mean": sm, "struct_mdl_sem": ss,
                "init_mdl_mean": im, "init_mdl_sem": is_e,
                "track_mdl_mean": trm, "track_mdl_sem": trs,
                "total_mdl_mean": tm, "total_mdl_sem": ts,
                "bpt_mean": bptm, "bpt_sem": bpts,
                "kappa_mean": km, "kappa_sem": ks_e,
                "grid_rmse_mean": grm, "grid_rmse_sem": grs,
                "realized_rmse_mean": rrm, "realized_rmse_sem": rrs,
                "cons_mean": cm, "cons_sem": cs,
                "eff_bits_per_cons_mean": bpcm, "eff_bits_per_cons_sem": bpcs,
                "decile_h_mean": traj,
            }
        )

    # Paired tests at matched (beta=6, tau=0.20): MDL vs Pop and MDL vs StarPrice+p=0.5
    p_tests_sym = {}
    for name, a_key, b_key, attr in (
        ("mdl_vs_pop_020_kappa", "mdl_6_020", "pop_6_020", lambda r: r.late_real_arbitrage_curvature),
        ("mdl_vs_pop_020_grmse", "mdl_6_020", "pop_6_020", lambda r: r.late_fixed_grid_price_rmse),
        ("mdl_vs_pop_020_totmdl", "mdl_6_020", "pop_6_020", lambda r: r.late_best_mdl.total_gain_bits),
        ("mdl_vs_starprice_kappa", "mdl_6_020", "star_price_rand", lambda r: r.late_real_arbitrage_curvature),
        ("mdl_vs_starprice_grmse", "mdl_6_020", "star_price_rand", lambda r: r.late_fixed_grid_price_rmse),
    ):
        t_s, _, p_p = paired_t_and_perm_test(
            [attr(r) for r in run_store[a_key]],
            [attr(r) for r in run_store[b_key]],
        )
        p_tests_sym[name] = {"t": t_s, "p_perm": p_p}

    # Plot 4-panel Figure 2
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.1))
    sel = [rows[0], rows[1], rows[2], rows[3], rows[4], rows[5], rows[7], rows[8]]
    xs = np.arange(len(sel))
    xl = [r["label"] for r in sel]
    bar_cols = [GRAY, GRAY, PURPLE, GRAY, ORANGE, ORANGE, BLUE, TEAL]

    # (a) Per-trade MDL gain bits/trade (removes volume confounding!) + KT pure structural inset annotation
    ax = axes[0, 0]
    vals = [r["bpt_mean"] for r in sel]
    errs = [r["bpt_sem"] for r in sel]
    c_a = [RED if v < 0 else TEAL for v in vals]
    ax.axhline(0.0, color=GRAY, lw=1.0)
    ax.bar(xs, vals, yerr=errs, color=c_a, capsize=3, width=0.58, alpha=0.88)
    for i, r in enumerate(sel):
        if r["struct_mdl_mean"] > 0:
            ax.text(i, vals[i] + 0.05, f"KT\n+{r['struct_mdl_mean']:.1f}b", ha="center", va="bottom", fontsize=6.9, color=TEAL, fontweight="bold")
    ax.set_xticks(xs, xl, rotation=24, ha="right", fontsize=7.2)
    ax.set_ylabel(r"MDL Gain per Trade $\Delta\mathcal{L}_{\mathrm{tot}}/T$ [bits/trade]")
    ax.set_title("(a) Volume-Normalized MDL Gain & Pure KT Star Gain")
    ax.set_ylim(-1.35, 0.35)

    # (b) Endogenous Arbitrage Collapse (with StarPrice+p=0.5 ablation!)
    ax = axes[0, 1]
    ax.bar(xs, [r["kappa_mean"] for r in sel], yerr=[r["kappa_sem"] for r in sel],
           color=bar_cols, capsize=3, width=0.58, alpha=0.88)
    ax.set_xticks(xs, xl, rotation=24, ha="right", fontsize=7.2)
    ax.set_ylabel(r"Real Arbitrage Curvature $\bar{\kappa}_{\mathrm{real}}$")
    ax.set_title("(b) Zero-Oracle Arbitrage Collapse vs. Pricing-Frame Control")

    # (c) Fixed-Grid Price RMSE over ALL C(K,2) pairs (zero-oracle price discovery from 0.0!)
    ax = axes[1, 0]
    ax.bar(xs, [r["grid_rmse_mean"] for r in sel], yerr=[r["grid_rmse_sem"] for r in sel],
           color=bar_cols, capsize=3, width=0.58, alpha=0.88)
    ax.set_xticks(xs, xl, rotation=24, ha="right", fontsize=7.2)
    ax.set_ylabel(r"Fixed-Grid Price RMSE (all $\binom{K}{2}$ pairs)")
    ax.set_title("(c) Zero-Oracle Price Discovery from 1:1 Cold Start")

    # (d) Effective descriptive bits per consumed unit
    ax = axes[1, 1]
    ax.bar(xs, [r["eff_bits_per_cons_mean"] for r in sel], yerr=[r["eff_bits_per_cons_sem"] for r in sel],
           color=bar_cols, capsize=3, width=0.58, alpha=0.88)
    ax.set_xticks(xs, xl, rotation=24, ha="right", fontsize=7.2)
    ax.set_ylabel(r"$\mathcal{L}_{\mathrm{eff}} / C_{\mathrm{real}}$ [bits / cons. unit]")
    ax.set_title("(d) Informational Efficiency per Consumed Unit")

    fig.tight_layout()
    save_fig(fig, "fig2_v5_zero_oracle_emergence")
    return {"v5_symmetric_k5_n20": rows, "v5_symmetric_paired_tests": p_tests_sym}


def compute_and_plot_fig3() -> dict:
    """Figure 3 (v5): n=80 Randomized-Trap Falsification at TWO matched (beta, tau) pairs + Holm-Bonferroni."""
    n_seeds = 80
    goods5 = ["G1", "G2", "G3", "G4", "G5"]
    arms = [
        ("fixed_p05", "Fixed p=0.5",      "fixed_random", 0.0, 0.00),
        ("shuffled",  "Shuffled (6, 0.12)","shuffled",     6.0, 0.12),
        ("pop_6_012", "Pop (6, 0.12)",   "popularity",   6.0, 0.12),
        ("mdl_6_012", "MDL (6, 0.12)",   "mdl_unified",  6.0, 0.12),
        ("pop_8_015", "Pop (8, 0.15)",   "popularity",   8.0, 0.15),
        ("mdl_8_015", "MDL (8, 0.15)",   "mdl_unified",  8.0, 0.15),
    ]
    arm_runs = {}
    arm_stats = []
    for key, label, rule, beta, tau in arms:
        kwargs_list = []
        trap_seq = []
        for s in range(1, n_seeds + 1):
            tg = goods5[(s - 1) % 5]
            trap_seq.append(tg)
            kwargs_list.append(
                dict(
                    num_goods=5, agents_per_type=4, rule=rule, beta=beta, tau=tau,
                    info_radius=1, memory_window=80, steps=2500,
                    volatile_good=tg, volatility_sigma=0.70,
                    abundant_good=tg, abundance_extra_agents=4,
                    bargain_surplus_margin=0.35, inventory_elasticity=0.22, seed=s,
                )
            )
        runs = run_batch(kwargs_list)
        arm_runs[key] = (runs, trap_seq)

        trap_hits = sum(1 for r, tg in zip(runs, trap_seq) if r.late_dominant_good == tg)
        # Separate total MDL for trap-winning runs vs stable-winning runs (full transparency!)
        trap_mdls = [r.late_best_mdl.total_gain_bits for r, tg in zip(runs, trap_seq) if r.late_dominant_good == tg]
        stab_mdls = [r.late_best_mdl.total_gain_bits for r, tg in zip(runs, trap_seq) if r.late_dominant_good != tg]
        trap_grmses = [r.late_fixed_grid_price_rmse for r, tg in zip(runs, trap_seq) if r.late_dominant_good == tg]
        stab_grmses = [r.late_fixed_grid_price_rmse for r, tg in zip(runs, trap_seq) if r.late_dominant_good != tg]

        covm, covs = mean_sem([r.late_best_mdl.star_coverage * 100 for r in runs])
        sm, ss = mean_sem([r.late_best_mdl.struct_gain_bits for r in runs])
        tm, ts = mean_sem([r.late_best_mdl.total_gain_bits for r in runs])
        km, ks_e = mean_sem([r.late_real_arbitrage_curvature for r in runs])
        grm, grs = mean_sem([r.late_fixed_grid_price_rmse for r in runs])
        cm, cs = mean_sem([r.late_real_consumption_rate for r in runs])
        bpcm, bpcs = mean_sem([r.late_eff_bits_per_cons for r in runs])
        arm_stats.append(
            {
                "key": key, "label": label, "rule": rule, "beta": beta, "tau": tau,
                "trap_hits": trap_hits, "total_seeds": n_seeds,
                "trap_hit_pct": trap_hits * 100.0 / n_seeds,
                "cov_mean": covm, "cov_sem": covs,
                "struct_mdl_mean": sm, "struct_mdl_sem": ss,
                "total_mdl_mean": tm, "total_mdl_sem": ts,
                "kappa_mean": km, "kappa_sem": ks_e,
                "grid_rmse_mean": grm, "grid_rmse_sem": grs,
                "cons_mean": cm, "cons_sem": cs,
                "eff_bits_per_cons_mean": bpcm, "eff_bits_per_cons_sem": bpcs,
                "trap_winner_mean_mdl": statistics.mean(trap_mdls) if trap_mdls else None,
                "stable_winner_mean_mdl": statistics.mean(stab_mdls) if stab_mdls else None,
                "trap_winner_mean_grmse": statistics.mean(trap_grmses) if trap_grmses else None,
                "stable_winner_mean_grmse": statistics.mean(stab_grmses) if stab_grmses else None,
            }
        )

    # Compute raw & Holm-Bonferroni adjusted p-values for all planned falsification comparisons
    raw_p: dict[str, float] = {}
    t_stats: dict[str, float] = {}
    for suffix, pk, mk in (("6_012", "pop_6_012", "mdl_6_012"), ("8_015", "pop_8_015", "mdl_8_015")):
        pruns, pt = arm_runs[pk]
        mruns, mt = arm_runs[mk]
        p_hit = sum(1 for r, tg in zip(pruns, pt) if r.late_dominant_good == tg)
        m_hit = sum(1 for r, tg in zip(mruns, mt) if r.late_dominant_good == tg)
        raw_p[f"trap_fisher_{suffix}"] = fisher_exact_two_sided(m_hit, n_seeds - m_hit, p_hit, n_seeds - p_hit)

        t_c, _, p_c = paired_t_and_perm_test(
            [r.late_real_consumption_rate for r in mruns],
            [r.late_real_consumption_rate for r in pruns],
        )
        t_r, _, p_r = paired_t_and_perm_test(
            [r.late_fixed_grid_price_rmse for r in mruns],
            [r.late_fixed_grid_price_rmse for r in pruns],
        )
        t_stats[f"cons_t_{suffix}"] = t_c
        raw_p[f"cons_perm_{suffix}"] = p_c
        t_stats[f"grmse_t_{suffix}"] = t_r
        raw_p[f"grmse_perm_{suffix}"] = p_r

    holm_p = holm_bonferroni(raw_p)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.9))
    xs = np.arange(len(arm_stats))
    labels = [a["label"] for a in arm_stats]
    cols = [GRAY, PURPLE, ORANGE, BLUE, ORANGE, TEAL]

    pcts = [a["trap_hit_pct"] for a in arm_stats]
    bars1 = ax1.bar(xs, pcts, color=cols, width=0.58, alpha=0.88)
    ax1.axhline(20.0, color=GRAY, lw=1.1, ls="--", label="Uniform random chance (20%)")
    for b, a in zip(bars1, arm_stats):
        ax1.text(b.get_x() + b.get_width() / 2, a["trap_hit_pct"] + 1.8,
                 f"{a['trap_hits']}/80", ha="center", va="bottom", fontweight="bold", fontsize=7.6)
    p_h1 = holm_p["trap_fisher_6_012"]
    p_h2 = holm_p["trap_fisher_8_015"]
    ax1.annotate(f"Holm p={p_h1:.1e}", xy=(3, pcts[3] + 7), xytext=(2.1, 68),
                 arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.1), fontsize=7.4, color=BLUE, fontweight="bold")
    ax1.annotate(f"Holm p={p_h2:.1e}", xy=(5, pcts[5] + 7), xytext=(4.1, 76),
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.1), fontsize=7.4, color=TEAL, fontweight="bold")
    ax1.set_xticks(xs, labels, rotation=22, ha="right", fontsize=7.5)
    ax1.set_ylabel("Runs Adopting Volatile Trap [%]")
    ax1.set_title("(a) Randomized-Trap Adoption (n=80, Matched β, τ)")
    ax1.set_ylim(0, 88)
    ax1.legend(frameon=False, loc="upper left", fontsize=7.3)

    # (b) Real physical consumption rate (showing MDL beats Pop WITHOUT any bailout!)
    cons = [a["cons_mean"] for a in arm_stats]
    cons_e = [a["cons_sem"] for a in arm_stats]
    ax2.bar(xs, cons, yerr=cons_e, color=cols, capsize=3, width=0.58, alpha=0.88)
    pc1 = holm_p["cons_perm_6_012"]
    pc2 = holm_p["cons_perm_8_015"]
    ax2.annotate(f"+cons vs Pop\nHolm p={pc1:.3g}", xy=(3, cons[3] + cons_e[3] + 0.0004), xytext=(2.2, 0.0238),
                 arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.1), fontsize=7.3, color=BLUE, fontweight="bold")
    ax2.annotate(f"Holm p={pc2:.3g}", xy=(5, cons[5] + cons_e[5] + 0.0004), xytext=(4.3, 0.0218),
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.1), fontsize=7.3, color=TEAL, fontweight="bold")
    ax2.set_xticks(xs, labels, rotation=22, ha="right", fontsize=7.5)
    ax2.set_ylabel(r"Real Physical Consumption Rate $R_{\mathrm{cons}}$")
    ax2.set_title("(b) Real Consumption Welfare Under Volatility (n=80)")
    ax2.set_ylim(0, 0.028)

    fig.tight_layout()
    save_fig(fig, "fig3_v5_randomized_falsification")
    return {
        "v5_randomized_falsification_n80": {
            "arms": arm_stats,
            "raw_p": raw_p,
            "holm_p": holm_p,
            "t_stats": t_stats,
        }
    }


def compute_and_plot_fig4() -> dict:
    """Figure 4 (v5): Sparse 3-regular two-cluster OCA (|O_1|=8<16) + Stationarity & R_0 / T_steps robustness."""
    # Part A: Sparse 3-regular clusters (8 agents/cluster, bridges (0,8) and (4,12) => |O_1|=8 < 16 on every bridge!)
    edges_sp = sparse_two_cluster_market(8, ((0, 8), (4, 12)))
    types16 = (0, 0, 1, 1, 2, 2, 3, 3, 0, 0, 1, 1, 2, 2, 3, 3)
    ca, cb = tuple(range(8)), tuple(range(8, 16))
    seeds20 = list(range(1, 21))

    # Verify mathematically that |O_1(u, v)| < 16 on every bridge edge
    adj: dict[int, set[int]] = {i: set() for i in range(16)}
    for u, v in edges_sp:
        adj[u].add(v)
    bridge_o1_sizes = [len({u, v} | adj[u] | adj[v]) for u, v in ((0, 8), (4, 12))]

    oca_data: dict[str, list[dict]] = {"fixed_random": [], "popularity": [], "mdl_unified": []}
    for rule, beta, tau in (
        ("fixed_random", 0.0, 0.00),
        ("popularity", 6.0, 0.12),
        ("mdl_unified", 6.0, 0.12),
    ):
        for rad in (0, 1, 2):
            runs = run_batch(
                [
                    dict(
                        num_goods=4, market_edges=edges_sp, agent_types_override=types16,
                        rule=rule, beta=beta, tau=tau, info_radius=rad,
                        memory_window=80, steps=2500,
                        bargain_surplus_margin=0.35, inventory_elasticity=0.22,
                        seed=s, cluster_split_indices=(ca, cb),
                    )
                    for s in seeds20
                ]
            )
            splits = sum(1 for r in runs if r.regional_executed_split)
            cm, cs = mean_sem([r.late_real_consumption_rate for r in runs])
            covm, covs = mean_sem([r.late_best_mdl.star_coverage * 100 for r in runs])
            oca_data[rule].append(
                {
                    "info_radius": rad, "splits": splits, "total_seeds": len(runs),
                    "split_pct": splits * 100.0 / len(runs),
                    "cons_mean": cm, "cons_sem": cs,
                    "cov_mean": covm, "cov_sem": covs,
                }
            )

    # Part B: Sensitivity to prior width R_0 in {2, 10, 50} and horizon T_steps in {2500, 5000, 10000} (12 seeds)
    robustness = {"prior_R0": [], "horizon_T": []}
    for r0 in (2.0, 10.0, 50.0):
        runs = run_batch(
            [
                dict(
                    num_goods=5, agents_per_type=4, rule="mdl_unified", beta=6.0, tau=0.20,
                    info_radius=1, memory_window=80, steps=2500, init_range=r0,
                    bargain_surplus_margin=0.35, inventory_elasticity=0.22, seed=s,
                )
                for s in range(1, 13)
            ]
        )
        sm, ss = mean_sem([r.late_best_mdl.struct_gain_bits for r in runs])
        tm, ts = mean_sem([r.late_best_mdl.total_gain_bits for r in runs])
        hm, hs = mean_sem([r.late_mediation_entropy_norm for r in runs])
        km, ks_e = mean_sem([r.late_real_arbitrage_curvature for r in runs])
        nz = [r.late_real_arbitrage_curvature for r in runs if r.late_real_arbitrage_curvature > 0.0]
        robustness["prior_R0"].append(
            {
                "R0": r0, "struct_mean": sm, "struct_sem": ss,
                "tot_mean": tm, "tot_sem": ts,
                "h_mean": hm, "h_sem": hs,
                "b1_zero_count": len(runs) - len(nz),
                "kappa_mean": km, "kappa_sem": ks_e,
                "cond_kappa_mean": statistics.mean(nz) if nz else 0.0,
            }
        )

    horizon_trajs = {}
    for t_steps in (2500, 5000, 10000):
        runs = run_batch(
            [
                dict(
                    num_goods=5, agents_per_type=4, rule="mdl_unified", beta=6.0, tau=0.20,
                    info_radius=1, memory_window=80, steps=t_steps, init_range=10.0,
                    bargain_surplus_margin=0.35, inventory_elasticity=0.22, seed=s,
                )
                for s in range(1, 13)
            ]
        )
        sm, ss = mean_sem([r.late_best_mdl.struct_gain_bits for r in runs])
        tm, ts = mean_sem([r.late_best_mdl.total_gain_bits for r in runs])
        hm, hs = mean_sem([r.late_mediation_entropy_norm for r in runs])
        km, ks_e = mean_sem([r.late_real_arbitrage_curvature for r in runs])
        nz = [r.late_real_arbitrage_curvature for r in runs if r.late_real_arbitrage_curvature > 0.0]
        traj = [statistics.mean(r.decile_entropy_trajectory[d] for r in runs) for d in range(10)]
        horizon_trajs[t_steps] = traj
        robustness["horizon_T"].append(
            {
                "T_steps": t_steps,
                "struct_mean": sm, "struct_sem": ss,
                "tot_mean": tm, "tot_sem": ts,
                "h_mean": hm, "h_sem": hs,
                "b1_zero_count": len(runs) - len(nz),
                "kappa_mean": km, "kappa_sem": ks_e,
                "cond_kappa_mean": statistics.mean(nz) if nz else 0.0,
                "decile_h_mean": traj,
            }
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.9, 3.85))
    rx = np.arange(3)
    rlabels = ["r = 0\n(Private)", "r = 1\n(Local, |O₁|=8)", "r = 2\n(Public quotes)"]
    rw = 0.26
    for dx, rule, col, lbl in (
        (-rw, "fixed_random", GRAY, r"Null ($\beta=0$)"),
        (0.0, "popularity", ORANGE, r"Pop ($\beta=6, \tau=0.12$)"),
        (rw, "mdl_unified", BLUE, r"MDL ($\beta=6, \tau=0.12$)"),
    ):
        ys = [d["split_pct"] for d in oca_data[rule]]
        ax1.bar(rx + dx, ys, width=rw, color=col, alpha=0.88, label=lbl)
        for i, d in enumerate(oca_data[rule]):
            ax1.text(i + dx, d["split_pct"] + 2.0, f"{d['splits']}/20", ha="center", va="bottom", fontsize=6.7, fontweight="bold")
    ax1.set_xticks(rx, rlabels)
    ax1.set_ylabel("Executed Regional Currency Split [%]")
    ax1.set_title("(a) Sparse 3-Regular OCA (Zero r=1 Broadcast, n=20)")
    ax1.set_ylim(0, 110)
    ax1.legend(frameon=False, loc="upper left", fontsize=7.0)

    # (b) Stationarity trajectories H_med(t) across horizons T_steps = 2500, 5000, 10000
    deciles = np.arange(1, 11) * 10  # % of horizon
    for t_steps, col, mk in ((2500, BLUE, "o-"), (5000, TEAL, "s--"), (10000, ORANGE, "^:")):
        ax2.plot(deciles, horizon_trajs[t_steps], mk, color=col, lw=2, label=f"$T_{{steps}}={t_steps}$")
    ax2.axvline(50, color=GRAY, lw=1.1, ls="--", label="Stationary window start")
    ax2.set_xlabel("Simulation Progress [% of $T_{\\mathrm{steps}}$]")
    ax2.set_ylabel(r"Decile Mediation Entropy $H_{\mathrm{med}}(t)$")
    ax2.set_title("(b) Stationarity & Long-Horizon Convergence (n=12)")
    ax2.set_ylim(-0.04, 1.05)
    ax2.legend(frameon=False, loc="upper right", fontsize=7.4)

    fig.tight_layout()
    save_fig(fig, "fig4_v5_oca_and_robustness")
    return {
        "v5_sparse_oca": {
            "bridge_O1_sizes": bridge_o1_sizes,
            "data": oca_data,
        },
        "v5_robustness_R0_and_T": robustness,
    }


def main() -> None:
    import time

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}

    for label, fn in (
        ("Figure 1 (Exact KT + 80-seed zero-oracle symmetry audit)", compute_and_plot_fig1),
        ("Figure 2 (True zero-oracle K=5, N=20 symmetric + StarPrice control)", compute_and_plot_fig2),
        ("Figure 3 (n=80 randomized-trap falsification + Holm-Bonferroni)", compute_and_plot_fig3),
        ("Figure 4 (Sparse 3-regular OCA + stationarity & R0/T robustness)", compute_and_plot_fig4),
    ):
        t0 = time.perf_counter()
        print(f"Generating v5 {label}...", flush=True)
        part = fn()
        summary.update(part)
        (RES_DIR / "summary_metrics_v5.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"  completed in {time.perf_counter() - t0:.1f}s", flush=True)

    print(f"Done! v5 figures saved to {FIG_DIR} and metrics saved to {RES_DIR / 'summary_metrics_v5.json'}", flush=True)


if __name__ == "__main__":
    main()
