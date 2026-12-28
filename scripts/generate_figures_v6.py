"""Generate v6 publication-quality vector figures (PDF, SVG, PNG) and archived JSON metrics
for the Analytical & Evolutionary Monetary Theory Paper (`paper/manuscript.tex`).

Preserves `results/summary_metrics_v5.json`, `paper-wolfram/`, and all v5/Wolfram scripts untouched,
writing exclusively to `paper/figures/fig{1..4}_v6_*` and `results/summary_metrics_v6.json`.

Four 2-panel figures covering all theoretical, empirical, and evolutionary pillars:
  - fig1_v6_shannon_kt_phase_diagram:
      (a) Exact Monte Carlo phase plane (theta x sigma) overlaid with the parameter-free
          closed-form Shannon-KT analytical critical boundary sigma_crit(theta; W, K).
      (b) 2D dynamic zero-oracle market phase frontier across (sigma x extra_producers)
          under continuous softmax buyer & seller rules (zero hardcoded buyer pivot).
  - fig2_v6_menger_complementarity_ablation:
      (a) 2x2 Mengerian strategic-complementarity ablation (Neutral/Softmax Buyer x
          Neutral/Logistic Seller) on star coverage and pure KT structural compression.
      (b) Zero-oracle price discovery from 1:1 cold start across the 2x2 ablation +
          Walrasian supply-adjusted & stable-subgrid equilibrium RMSE decomposition.
  - fig3_v6_hysteresis_and_dollarization:
      (a) Continuous forward-backward adiabatic volatility cycle (sigma: 0 -> 1.5 -> 0)
          on symmetric K=5, N=20 economies: macroscopic hysteresis loop & permanent
          post-stabilization currency substitution (Uribe 1997 remanence).
      (b) Spontaneous dollarization mirror dynamics: collapse of shocked incumbent g_inc^*
          paired with rise of emergent stable replacement star g_new^* != g_inc^*.
  - fig4_v6_public_good_and_evolution:
      (a) Single-market mixed coexistence f_MDL in {0, 0.25, 0.50, 0.75, 1.0} (n=48 paired
          seeds): Grossman-Stiglitz informational public-good vaccination + consumption gain.
      (b) Schlag (1998) + Ellison (1993) spatial evolutionary wave invasion across an 8-city
          ring (28 epochs, n=20 seeds): 25% MDL minority invades 75% Popularity under supply
          volatility, repels reverse invasion, and remains selectively neutral at sigma = 0.
"""

from __future__ import annotations

import json
import math
import random
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.mdl_exact import compute_exact_unified_mdl
from src.monetary_theory_v6 import (
    analytical_mdl_net_barrier_bits,
    exact_kt_lockin_barrier_bits,
    mean_field_dynamic_exit_sigma,
    run_coupled_evolutionary_invasion,
    run_mixed_market_immunity_trial,
    run_roundtrip_hysteresis_cycle,
    run_symmetric_softmax_market,
    shannon_kt_critical_sigma,
    sparse_two_cluster_market,
)
from src.wolfram_null import paired_t_and_perm_test


def holm_bonferroni(raw_p: dict[str, float]) -> dict[str, float]:
    m = len(raw_p)
    ordered = sorted(raw_p.items(), key=lambda kv: kv[1])
    adj: dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p_val) in enumerate(ordered):
        running_max = max(running_max, min(1.0, p_val * (m - rank)))
        adj[k] = running_max
    return adj

FIG_DIR = ROOT / "paper" / "figures"
RES_DIR = ROOT / "results"
WORKERS = 4

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 9.7,
        "axes.labelsize": 8.9,
        "legend.fontsize": 7.3,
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


def mean_sem(vals: list[float]) -> tuple[float, float]:
    m = statistics.mean(vals)
    s = statistics.stdev(vals) / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
    return m, s


def mcnemar_exact_two_sided(n10: int, n01: int) -> float:
    nd = n10 + n01
    if nd == 0:
        return 1.0
    k_min = min(n10, n01)
    return min(1.0, 2.0 * sum(math.comb(nd, x) * (0.5 ** nd) for x in range(k_min + 1)))


def _eval_phase_cell(args: tuple[float, float, int]) -> float:
    theta, sig, seed = args
    rng = random.Random(seed)
    goods = ["G1", "G2", "G3", "G4", "G5"]
    true_lv = {"G1": 0.0, "G2": 0.5, "G3": 1.0, "G4": 1.5, "G5": 2.0}
    w_len = 80
    diffs = []
    for _ in range(36):
        lv1 = 0.0
        trades = []
        for t in range(w_len):
            if t % 4 == 0:
                lv1 = 0.82 * lv1 + rng.gauss(0.0, sig)
            if rng.random() < theta:
                a, b = "G1", rng.choice(goods[1:])
            else:
                a, b = sorted(rng.sample(goods[1:], 2))
            r_ab = ((lv1 if a == "G1" else true_lv[a]) - (lv1 if b == "G1" else true_lv[b])) + rng.gauss(0.0, 0.12)
            trades.append((a, b, r_ab))
        res = compute_exact_unified_mdl(goods, trades)
        # Positive => stable challenger G2 beats volatile G1!
        diffs.append((res["G1"].total_star_bits - res["G2"].total_star_bits) / w_len)
    return statistics.mean(diffs)


def _run_sym_kw(kw: dict):
    return run_symmetric_softmax_market(**kw)


def _run_hyst_kw(kw: dict):
    return run_roundtrip_hysteresis_cycle(**kw)


def _run_imm_kw(kw: dict):
    return run_mixed_market_immunity_trial(**kw)


def _run_evo_kw(kw: dict):
    return run_coupled_evolutionary_invasion(**kw)


def compute_and_plot_fig1(cached_dyn_rows: list[dict] | None = None) -> dict:
    """Figure 1: Analytical Shannon-KT Phase Diagram + Dynamic 2D (sigma x abundance) Frontier."""
    thetas = [0.40, 0.50, 0.60, 0.70, 0.78, 0.85, 0.91, 0.95]
    sigmas = [round(0.15 * i, 2) for i in range(13)]  # 0.00 .. 1.80

    tasks = [
        (th, sg, 10000 + 100 * i + j)
        for i, th in enumerate(thetas)
        for j, sg in enumerate(sigmas)
    ]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        flat_vals = list(pool.map(_eval_phase_cell, tasks))

    grid = np.array(flat_vals).reshape(len(thetas), len(sigmas))
    th_dense = [round(0.40 + 0.01 * i, 3) for i in range(56)]
    sig_theory_dense = [shannon_kt_critical_sigma(5, 80, th) for th in th_dense]
    kt_barriers = [exact_kt_lockin_barrier_bits(5, 80, th) for th in thetas]
    net_barriers = [analytical_mdl_net_barrier_bits(5, 80, th) for th in thetas]
    sig_theory_pts = [shannon_kt_critical_sigma(5, 80, th) for th in thetas]
    sig_dyn_mf = mean_field_dynamic_exit_sigma(num_goods=5, window_size=80, beta=7.5, tau=0.15, tremble_eps=0.03)

    # Empirical 0-crossing interpolation at each theta for R^2 validation against closed-form theory
    sig_emp_pts = []
    for i, th in enumerate(thetas):
        row = grid[i]
        if row[0] >= 0.0:
            sig_emp_pts.append(0.0)
            continue
        crossed = sigmas[-1]
        for j in range(len(sigmas) - 1):
            if row[j] <= 0.0 <= row[j + 1]:
                denom = max(1e-9, row[j + 1] - row[j])
                crossed = sigmas[j] + (-row[j] / denom) * (sigmas[j + 1] - sigmas[j])
                break
        sig_emp_pts.append(crossed)

    mean_emp = statistics.mean(sig_emp_pts)
    ss_tot = sum((y - mean_emp) ** 2 for y in sig_emp_pts)
    ss_res = sum((y - yhat) ** 2 for y, yhat in zip(sig_emp_pts, sig_theory_pts))
    r2_boundary = 1.0 - (ss_res / max(1e-9, ss_tot))

    dyn_sigmas = [0.0, 0.35, 0.70, 1.10]
    extra_list = [0, 2, 4]
    n_dyn_seeds = 25
    goods5 = ["G1", "G2", "G3", "G4", "G5"]
    if cached_dyn_rows is not None:
        dyn_rows = cached_dyn_rows
    else:
        dyn_rows = []
        with ProcessPoolExecutor(max_workers=WORKERS) as pool:
            for ex in extra_list:
                for sg in dyn_sigmas:
                    for rl in ("popularity", "mdl_unified"):
                        kws = [
                            dict(
                                num_goods=5, agents_per_type=4, rule=rl,
                                buyer_mode="continuous_softmax", seller_mode="continuous_logistic",
                                beta=7.0, tau=0.14, info_radius=1, memory_window=80, steps=2600,
                                volatile_good=goods5[(s - 1) % 5] if sg > 0 else None,
                                volatility_sigma=sg, shock_interval=6,
                                abundant_good=goods5[(s - 1) % 5] if ex > 0 else None,
                                abundance_extra_agents=ex, seed=s,
                            )
                            for s in range(1, n_dyn_seeds + 1)
                        ]
                        runs = list(pool.map(_run_sym_kw, kws))
                        hits = sum(1 for s, r in zip(range(1, n_dyn_seeds + 1), runs) if r.late_dominant_good == goods5[(s - 1) % 5])
                        cm, cs = mean_sem([r.late_real_consumption_rate for r in runs])
                        wm, ws = mean_sem([r.late_walrasian_adjusted_grid_rmse for r in runs])
                        dyn_rows.append(
                            {
                                "rule": rl, "extra_producers": ex, "sigma": sg,
                                "trap_hits": hits, "total_seeds": n_dyn_seeds,
                                "trap_adopt_pct": hits * 100.0 / n_dyn_seeds,
                                "cons_mean": cm, "cons_sem": cs,
                                "walras_rmse_mean": wm, "walras_rmse_sem": ws,
                            }
                        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    im = ax1.contourf(sigmas, thetas, grid, levels=np.linspace(-2.2, 2.2, 23), cmap="RdBu_r")
    cb = fig.colorbar(im, ax=ax1, pad=0.02)
    cb.set_label(r"Challenger Advantage $[\mathcal{L}(g_1)-\mathcal{L}(g_2)]/W$ [bits/trd]", fontsize=7.8)
    ax1.contour(sigmas, thetas, grid, levels=[0.0], colors=["black"], linewidths=1.8, linestyles="--")
    ax1.plot(sig_theory_dense, th_dense, color="#ffd700", lw=2.5, label=f"Analytical Prop. 1 ($R^2={r2_boundary:.2f}$)")
    ax1.axvline(sig_dyn_mf, color="#00d2ff", lw=1.5, ls=":", label=f"Subcritical exit $\\sigma_{{\\mathrm{{dyn}}}}^*={sig_dyn_mf:.2f}$")
    ax1.plot([], [], color="black", lw=1.8, ls="--", label="Empirical MC $\\Delta\\mathcal{L}=0$ contour")
    ax1.set_xlim(0.0, 1.80)
    ax1.set_ylim(0.40, 0.95)
    ax1.set_xlabel(r"Supply-Dilution Innovation Volatility $\sigma$")
    ax1.set_ylabel(r"Incumbent Star Share $\theta = \mathrm{cov}(g_1)$")
    ax1.set_title("(a) Shannon–KT Phase Diagram & Analytical Law")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.88, loc="lower right", fontsize=7.0)

    for ex, mk, ls in ((0, "o", ":"), (2, "s", "--"), (4, "^", "-")):
        p_ys = [d["trap_adopt_pct"] for d in dyn_rows if d["rule"] == "popularity" and d["extra_producers"] == ex]
        m_ys = [d["trap_adopt_pct"] for d in dyn_rows if d["rule"] == "mdl_unified" and d["extra_producers"] == ex]
        if ex == 4:
            ax2.plot(dyn_sigmas, p_ys, marker=mk, ls=ls, color=ORANGE, lw=2.1, label=f"Pop (+{ex} prod.)")
            ax2.plot(dyn_sigmas, m_ys, marker=mk, ls=ls, color=BLUE, lw=2.1, label=f"MDL (+{ex} prod.)")
        elif ex == 2:
            ax2.plot(dyn_sigmas, p_ys, marker=mk, ls=ls, color=ORANGE, lw=1.5, alpha=0.8, label=f"Pop (+{ex} prod.)")
            ax2.plot(dyn_sigmas, m_ys, marker=mk, ls=ls, color=BLUE, lw=1.5, alpha=0.8, label=f"MDL (+{ex} prod.)")
        else:
            ax2.plot(dyn_sigmas, m_ys, marker=mk, ls=ls, color=TEAL, lw=1.4, alpha=0.85, label="MDL (+0 sym. baseline)")
    ax2.axhline(20.0, color=GRAY, lw=1.0, ls="--", label="Uniform random (20%)")
    ax2.set_xlabel(r"Supply Volatility $\sigma$")
    ax2.set_ylabel("Shocked-Sector Currency Adoption [%]")
    ax2.set_title(r"(b) 2D Dynamic Frontier ($\sigma \times \Delta m$, Softmax Buyer)")
    ax2.set_ylim(-2, 85)
    ax2.legend(frameon=False, loc="upper right", fontsize=7.0, ncol=2)

    fig.tight_layout()
    save_fig(fig, "fig1_v6_shannon_kt_phase_diagram")
    return {
        "v6_shannon_kt_phase_diagram": {
            "thetas": thetas,
            "sigmas": sigmas,
            "kt_barriers_bits_per_trade": kt_barriers,
            "net_barriers_bits_per_trade": net_barriers,
            "sigma_crit_theory": sig_theory_pts,
            "sigma_crit_empirical_mc": sig_emp_pts,
            "boundary_r2": r2_boundary,
            "mean_field_dynamic_exit_sigma": sig_dyn_mf,
            "declared_parameters": {
                "K": 5, "W": 80, "alpha_0": 1.5, "beta_0": 0.01,
                "ewma_eta": 0.30, "sigma_0": 0.12, "rho_OU": 0.18,
                "L_trades": 4, "R_0": 10.0, "delta": 0.02, "Delta_q_sq": 1.0,
            },
        },
        "v6_dynamic_2d_frontier": dyn_rows,
    }


def compute_and_plot_fig2() -> dict:
    """Figure 2: 2x2 Mengerian Buyer x Seller Ablation (Zero Hardcoded Pivot) + Walrasian Price Benchmark."""
    seeds = list(range(1, 25))
    quads = [
        ("neutral_x_neutral", "Neutral Buyer\n× p=0.5 Seller", "mdl_unified", "neutral_random", "neutral_p05"),
        ("softmax_x_neutral", "Softmax Buyer\n× p=0.5 Seller", "mdl_unified", "continuous_softmax", "neutral_p05"),
        ("neutral_x_mdl",     "Neutral Buyer\n× MDL Seller",   "mdl_unified", "neutral_random", "continuous_logistic"),
        ("softmax_x_mdl",     "Softmax Buyer\n× MDL Seller",   "mdl_unified", "continuous_softmax", "continuous_logistic"),
        ("softmax_x_pop",     "Softmax Buyer\n× Pop Seller",   "popularity",  "continuous_softmax", "continuous_logistic"),
    ]
    ablation_rows = []
    store = {}
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for key, lbl, rl, bm, sm in quads:
            runs = list(
                pool.map(
                    _run_sym_kw,
                    [
                        dict(
                            num_goods=5, agents_per_type=4, rule=rl,
                            buyer_mode=bm, seller_mode=sm, beta=7.5, tau=0.16,
                            info_radius=1, memory_window=80, steps=2800, seed=s,
                        )
                        for s in seeds
                    ],
                )
            )
            store[key] = runs
            covm, covs = mean_sem([r.late_star_coverage * 100 for r in runs])
            ktm, kts = mean_sem([r.late_struct_gain_bits for r in runs])
            totm, tots = mean_sem([r.late_total_gain_bits for r in runs])
            hm, hs = mean_sem([r.late_mediation_entropy_norm for r in runs])
            b1_cnt = sum(1 for r in runs if r.late_b1_cycle_free)
            nz_k = [r.late_real_arbitrage_curvature for r in runs if not r.late_b1_cycle_free]
            km, ks = mean_sem([r.late_real_arbitrage_curvature for r in runs])
            grm, grs = mean_sem([r.late_fixed_grid_price_rmse for r in runs])
            cm, cs = mean_sem([r.late_real_consumption_rate for r in runs])
            bpcm, bpcs = mean_sem([r.late_eff_bits_per_cons for r in runs])
            ablation_rows.append(
                {
                    "key": key, "label": lbl.replace("\n", " "),
                    "rule": rl, "buyer_mode": bm, "seller_mode": sm,
                    "cov_mean": covm, "cov_sem": covs,
                    "kt_struct_mean": ktm, "kt_struct_sem": kts,
                    "tot_mdl_mean": totm, "tot_mdl_sem": tots,
                    "h_mean": hm, "h_sem": hs,
                    "b1_cycle_free_count": b1_cnt, "total_seeds": len(runs),
                    "cond_kappa_mean": statistics.mean(nz_k) if nz_k else 0.0,
                    "kappa_mean": km, "kappa_sem": ks,
                    "grid_rmse_mean": grm, "grid_rmse_sem": grs,
                    "cons_mean": cm, "cons_sem": cs,
                    "eff_bits_per_cons_mean": bpcm, "eff_bits_per_cons_sem": bpcs,
                }
            )

    # Superadditivity interaction test on star coverage: (Q11 - Q10) - (Q01 - Q00)
    inter_vals = [
        (r11.late_star_coverage - r10.late_star_coverage) - (r01.late_star_coverage - r00.late_star_coverage)
        for r00, r10, r01, r11 in zip(
            store["neutral_x_neutral"], store["softmax_x_neutral"],
            store["neutral_x_mdl"], store["softmax_x_mdl"],
        )
    ]
    t_inter, _, p_inter = paired_t_and_perm_test(inter_vals, [0.0] * len(inter_vals))

    # Also compute Walrasian supply-adjusted vs raw-technology RMSE under +4 extra producers (resolving Reviewer Point 4!)
    goods5 = ["G1", "G2", "G3", "G4", "G5"]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        walras_runs_mdl = list(
            pool.map(
                _run_sym_kw,
                [
                    dict(
                        num_goods=5, agents_per_type=4, rule="mdl_unified",
                        buyer_mode="continuous_softmax", seller_mode="continuous_logistic",
                        beta=7.0, tau=0.14, steps=2800,
                        volatile_good=goods5[(s - 1) % 5], volatility_sigma=0.70, shock_interval=6,
                        abundant_good=goods5[(s - 1) % 5], abundance_extra_agents=4, seed=s,
                    )
                    for s in seeds
                ],
            )
        )
        walras_runs_pop = list(
            pool.map(
                _run_sym_kw,
                [
                    dict(
                        num_goods=5, agents_per_type=4, rule="popularity",
                        buyer_mode="continuous_softmax", seller_mode="continuous_logistic",
                        beta=7.0, tau=0.14, steps=2800,
                        volatile_good=goods5[(s - 1) % 5], volatility_sigma=0.70, shock_interval=6,
                        abundant_good=goods5[(s - 1) % 5], abundance_extra_agents=4, seed=s,
                    )
                    for s in seeds
                ],
            )
        )

    walras_check = {
        "mdl_raw_tech_rmse": statistics.mean(r.late_fixed_grid_price_rmse for r in walras_runs_mdl),
        "mdl_walras_adj_rmse": statistics.mean(r.late_walrasian_adjusted_grid_rmse for r in walras_runs_mdl),
        "mdl_stable_subgrid_walras_rmse": statistics.mean(r.late_stable_subgrid_rmse for r in walras_runs_mdl),
        "pop_raw_tech_rmse": statistics.mean(r.late_fixed_grid_price_rmse for r in walras_runs_pop),
        "pop_walras_adj_rmse": statistics.mean(r.late_walrasian_adjusted_grid_rmse for r in walras_runs_pop),
        "pop_stable_subgrid_walras_rmse": statistics.mean(r.late_stable_subgrid_rmse for r in walras_runs_pop),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    xs = np.arange(len(ablation_rows))
    xlabels = [q[1] for q in quads]
    cols = [GRAY, PURPLE, ORANGE, BLUE, TEAL]

    covs = [r["cov_mean"] for r in ablation_rows]
    cove = [r["cov_sem"] for r in ablation_rows]
    bars = ax1.bar(xs, covs, yerr=cove, color=cols, capsize=3, width=0.56, alpha=0.88)
    for b, r in zip(bars, ablation_rows):
        kt_v = r["kt_struct_mean"]
        tag = f"{r['cov_mean']:.1f}%\n(KT {kt_v:+.1f}b)"
        ax1.text(b.get_x() + b.get_width() / 2, r["cov_mean"] + 2.2, tag, ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax1.set_xticks(xs, xlabels, fontsize=7.4)
    ax1.set_ylim(0, 116)
    ax1.set_ylabel("Star Coverage [%] & Pure KT Gain")
    ax1.set_title("(a) 2×2 Mengerian Complementarity (Zero Hardcoded Pivot)")

    rmses = [r["grid_rmse_mean"] for r in ablation_rows]
    rmsee = [r["grid_rmse_sem"] for r in ablation_rows]
    bars2 = ax2.bar(xs, rmses, yerr=rmsee, color=cols, capsize=3, width=0.56, alpha=0.88)
    for b, r in zip(bars2, ablation_rows):
        ax2.text(b.get_x() + b.get_width() / 2, r["grid_rmse_mean"] + 0.06, f"RMSE {r['grid_rmse_mean']:.2f}\nC={r['cons_mean']:.4f}", ha="center", va="bottom", fontsize=6.9)
    ax2.set_xticks(xs, xlabels, fontsize=7.4)
    ax2.set_ylim(0, max(rmses) + 0.45)
    ax2.set_ylabel(r"Zero-Oracle Fixed-Grid Price RMSE (all $\binom{K}{2}$ pairs)")
    ax2.set_title("(b) Endogenous Price Discovery & Real Consumption")

    fig.tight_layout()
    save_fig(fig, "fig2_v6_menger_complementarity_ablation")
    return {
        "v6_menger_2x2_ablation": ablation_rows,
        "v6_menger_interaction_test": {"mean_interaction": statistics.mean(inter_vals), "t": t_inter, "p_perm": p_inter},
        "v6_walrasian_rmse_decomposition": walras_check,
    }


def compute_and_plot_fig3() -> dict:
    """Figure 3: Adiabatic Forward-Backward Hysteresis Cycle & Spontaneous Dollarization."""
    seeds = list(range(1, 25))
    s_grid = (0.0, 0.20, 0.45, 0.75, 1.10, 1.50)

    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        pop_cycles = list(
            pool.map(
                _run_hyst_kw,
                [dict(rule="popularity", sigma_grid=s_grid, seed=s) for s in seeds],
            )
        )
        mdl_cycles = list(
            pool.map(
                _run_hyst_kw,
                [dict(rule="mdl_unified", sigma_grid=s_grid, seed=s) for s in seeds],
            )
        )

    def summarize_cycles(cycles):
        up_m, up_s, dn_m, dn_s = [], [], [], []
        up_new_m, dn_new_m = [], []
        for idx in range(len(s_grid)):
            um, us = mean_sem([c.up_incumbent_shares[idx] * 100 for c in cycles])
            dm, ds = mean_sem([c.down_incumbent_shares[idx] * 100 for c in cycles])
            up_m.append(um); up_s.append(us)
            dn_m.append(dm); dn_s.append(ds)
            # Replacement currency share = max share among non-incumbent goods (approximated by dominant when dominant != incumbent)
            up_new_m.append(
                statistics.mean(
                    max(0.0, c.up_dominant_shares[idx] - c.up_incumbent_shares[idx]) * 100
                    if c.up_dominant_shares[idx] > c.up_incumbent_shares[idx] + 1e-6 else 0.0
                    for c in cycles
                )
            )
            dn_new_m.append(
                statistics.mean(
                    c.down_dominant_shares[idx] * 100 if c.final_dominant_good != c.incumbent_good else 0.0
                    for c in cycles
                )
            )
        area_m, area_s = mean_sem([c.hysteresis_loop_area for c in cycles])
        rem_m, rem_s = mean_sem([c.permanent_remanence_drop * 100 for c in cycles])
        dethroned = sum(1 for c in cycles if c.final_dominant_good != c.incumbent_good)
        return {
            "sigma_grid": list(s_grid),
            "up_incumbent_pct_mean": up_m, "up_incumbent_pct_sem": up_s,
            "down_incumbent_pct_mean": dn_m, "down_incumbent_pct_sem": dn_s,
            "up_replacement_star_pct": up_new_m,
            "down_replacement_star_pct": dn_new_m,
            "loop_area_mean": area_m, "loop_area_sem": area_s,
            "remanence_drop_pct_mean": rem_m, "remanence_drop_pct_sem": rem_s,
            "permanent_substitution_count": dethroned, "total_seeds": len(cycles),
        }

    pop_sum = summarize_cycles(pop_cycles)
    mdl_sum = summarize_cycles(mdl_cycles)

    # Paired test on early inflation exit sensitivity at sigma = 0.20 and 0.45 (upward sweep: MDL exits faster than Pop!)
    t_s020, _, p_s020 = paired_t_and_perm_test(
        [c.up_incumbent_shares[1] for c in mdl_cycles],
        [c.up_incumbent_shares[1] for c in pop_cycles],
    )
    # Paired test on MDL hysteresis remanence at sigma=0 (up_inc[0] vs down_inc[0])
    t_rem, _, p_rem = paired_t_and_perm_test(
        [c.up_incumbent_shares[0] for c in mdl_cycles],
        [c.down_incumbent_shares[0] for c in mdl_cycles],
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    sg = list(s_grid)

    ax1.errorbar(sg, mdl_sum["up_incumbent_pct_mean"], yerr=mdl_sum["up_incumbent_pct_sem"],
                 fmt="o-", color=BLUE, lw=2.2, capsize=3, label=r"MDL Up-sweep ($\sigma \uparrow$)")
    ax1.errorbar(sg, mdl_sum["down_incumbent_pct_mean"], yerr=mdl_sum["down_incumbent_pct_sem"],
                 fmt="s--", color=TEAL, lw=2.2, capsize=3, label=r"MDL Down-sweep ($\sigma \downarrow$, stabilized)")
    ax1.fill_between(sg, mdl_sum["down_incumbent_pct_mean"], mdl_sum["up_incumbent_pct_mean"],
                     color=BLUE, alpha=0.14, label=f"MDL Hysteresis Loop ($\\mathcal{{A}}={mdl_sum['loop_area_mean']:.2f}$)")
    ax1.plot(sg, pop_sum["up_incumbent_pct_mean"], "^:", color=ORANGE, lw=1.8, label=r"Pop Up-sweep (delayed exit)")
    ax1.set_xlabel(r"Incumbent Supply Volatility $\sigma$ ($0 \to 1.50 \to 0$)")
    ax1.set_ylabel(r"Initial Incumbent Mediation Share [%]")
    ax1.set_title("(a) Adiabatic Hysteresis & Permanent Remanence (n=24)")
    ax1.set_ylim(-3, 102)
    ax1.legend(frameon=False, loc="upper right", fontsize=7.1)

    # Panel (b): Spontaneous Dollarization (Incumbent collapse vs Replacement Stable Star emergence in MDL)
    new_star_up = [
        statistics.mean(
            (c.up_dominant_shares[i] * 100) if c.up_dominant_shares[i] > c.up_incumbent_shares[i] + 1e-6 else 0.0
            for c in mdl_cycles
        )
        for i in range(len(sg))
    ]
    dom_overall_dn = [
        statistics.mean(c.down_dominant_shares[i] * 100 for c in mdl_cycles)
        for i in range(len(sg))
    ]
    ax2.plot(sg, mdl_sum["up_incumbent_pct_mean"], "o-", color=RED, lw=2.1, label=r"Shocked Incumbent $g_{\mathrm{inc}}^*$ ($\sigma \uparrow$)")
    ax2.plot(sg, new_star_up, "D-", color=BLUE, lw=2.1, label=r"New Stable Star $g_{\mathrm{new}}^* \neq g_{\mathrm{inc}}^*$ ($\sigma \uparrow$)")
    ax2.plot(sg, dom_overall_dn, "s--", color=TEAL, lw=2.0, label=r"Dominant Star on Return ($\sigma \downarrow \to 0$)")
    ax2.set_xlabel(r"Incumbent Supply Volatility $\sigma$")
    ax2.set_ylabel("Mediation Share [%]")
    ax2.set_title("(b) Spontaneous Dollarization onto New Stable Star")
    ax2.set_ylim(-3, 102)
    ax2.legend(frameon=False, loc="center right", fontsize=7.2)

    fig.tight_layout()
    save_fig(fig, "fig3_v6_hysteresis_and_dollarization")
    return {
        "v6_adiabatic_hysteresis": {
            "popularity": pop_sum,
            "mdl_unified": mdl_sum,
            "mdl_vs_pop_s020_up_test": {"t": t_s020, "p_perm": p_s020},
            "mdl_remanence_s0_test": {"t": t_rem, "p_perm": p_rem},
        }
    }


def compute_and_plot_fig4() -> dict:
    """Figure 4: Mixed-Market Informational Public-Good Vaccination + Schlag-Ellison Evolutionary Wave Invasion."""
    fracs = [0.0, 0.25, 0.50, 0.75, 1.0]
    n_imm_seeds = 48
    imm_rows = []
    runs_by_f = {}

    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for fm in fracs:
            rs = list(
                pool.map(
                    _run_imm_kw,
                    [
                        dict(
                            mdl_fraction=fm, sigma=0.80, holding_decay_coeff=0.0,
                            num_goods=5, agents_per_type=4, extra_trap_producers=4,
                            beta=7.0, tau=0.14, steps=3000, seed=s,
                        )
                        for s in range(1, n_imm_seeds + 1)
                    ],
                )
            )
            runs_by_f[fm] = rs
            hits = sum(1 for r in rs if r.trap_adopted)
            tsm, tss = mean_sem([r.trap_mediation_share * 100 for r in rs])
            cm, cs = mean_sem([r.real_consumption_all for r in rs])
            imm_rows.append(
                {
                    "mdl_fraction": fm,
                    "trap_hits": hits, "total_seeds": n_imm_seeds,
                    "trap_adopt_pct": hits * 100.0 / n_imm_seeds,
                    "trap_share_mean": tsm, "trap_share_sem": tss,
                    "market_cons_mean": cm, "market_cons_sem": cs,
                }
            )

    # Exact paired McNemar & consumption tests: pure MDL (1.0) vs pure Pop (0.0), and 25% MDL minority vs pure Pop!
    r_f0 = runs_by_f[0.0]
    r_f25 = runs_by_f[0.25]
    r_f1 = runs_by_f[1.0]
    n10_full = sum(1 for a, b in zip(r_f0, r_f1) if a.trap_adopted and not b.trap_adopted)
    n01_full = sum(1 for a, b in zip(r_f0, r_f1) if not a.trap_adopted and b.trap_adopted)
    p_mcnemar_full = mcnemar_exact_two_sided(n10_full, n01_full)

    n10_25 = sum(1 for a, b in zip(r_f0, r_f25) if a.trap_adopted and not b.trap_adopted)
    n01_25 = sum(1 for a, b in zip(r_f0, r_f25) if not a.trap_adopted and b.trap_adopted)
    p_mcnemar_25 = mcnemar_exact_two_sided(n10_25, n01_25)

    t_cons_full, _, p_cons_full = paired_t_and_perm_test(
        [r.real_consumption_all for r in r_f1],
        [r.real_consumption_all for r in r_f0],
    )

    # Panel (b): Schlag (1998) + Ellison (1993) spatial wave invasion across 8 cities over 20 epochs (n=16 seeds)
    n_evo_seeds = 16
    n_epochs = 20
    evo_specs = [
        ("mdl_25_invades", 2, 4, 0.85, "25% MDL Invades 75% Pop (Shocked)", BLUE, "o-"),
        ("pop_25_repelled", 6, 4, 0.85, "25% Pop Invades 75% MDL (Repelled)", TEAL, "s--"),
        ("calm_null_50",   4, 0, 0.00, "50% Balanced Null (Calm Symmetric)", GRAY, "^:"),
    ]
    evo_summary = {}
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for key, init_c, ex_p, sg, lbl, _, _ in evo_specs:
            rs = list(
                pool.map(
                    _run_evo_kw,
                    [
                        dict(
                            init_mdl_cities=init_c, num_cities=8, num_epochs=n_epochs,
                            epoch_steps=1500, extra_trap_producers=ex_p, sigma=sg,
                            imitation_gain=8.0, seed=s,
                        )
                        for s in range(1, n_evo_seeds + 1)
                    ],
                )
            )
            traj_m = [statistics.mean(r.mdl_share_trajectory[e] * 100 for r in rs) for e in range(n_epochs + 1)]
            traj_s = [mean_sem([r.mdl_share_trajectory[e] * 100 for r in rs])[1] for e in range(n_epochs + 1)]
            fm_end, fs_end = mean_sem([r.final_mdl_share * 100 for r in rs])
            evo_summary[key] = {
                "label": lbl, "init_pct": init_c * 100.0 / 8.0,
                "final_pct_mean": fm_end, "final_pct_sem": fs_end,
                "traj_mean": traj_m, "traj_sem": traj_s,
            }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    f_pcts = [int(f * 100) for f in fracs]
    adopt_ys = [r["trap_adopt_pct"] for r in imm_rows]
    ax1_twin = ax1.twinx()
    ax1_twin.spines["top"].set_visible(False)

    l1 = ax1.plot(f_pcts, adopt_ys, "o-", color=RED, lw=2.2, label="Volatile-Trap Lock-In [%]")
    ax1.axhline(20.0, color=GRAY, lw=1.0, ls="--")
    for x_p, r in zip(f_pcts, imm_rows):
        ax1.text(x_p, r["trap_adopt_pct"] + 2.8, f"{r['trap_hits']}/{n_imm_seeds}", ha="center", va="bottom", fontsize=7.3, color=RED, fontweight="bold")

    cons_ys = [r["market_cons_mean"] for r in imm_rows]
    cons_es = [r["market_cons_sem"] for r in imm_rows]
    l2 = ax1_twin.errorbar(f_pcts, cons_ys, yerr=cons_es, fmt="s--", color=BLUE, lw=2.0, capsize=3, label=r"Market Real Consumption $R_{\mathrm{cons}}$")

    ax1.set_xlabel("Coexisting MDL Agent Share $f_{\\mathrm{MDL}}$ in Single Market [%]")
    ax1.set_ylabel("Volatile-Trap Adoption [%]", color=RED)
    ax1_twin.set_ylabel(r"Real Consumption Rate $R_{\mathrm{cons}}$", color=BLUE)
    ax1.set_ylim(0, 82)
    ax1_twin.set_ylim(0.0167, 0.0191)
    ax1.set_xticks(f_pcts, [f"{p}%" for p in f_pcts])
    ax1.set_title("(a) Public-Good Vaccination in Single Market (n=48)")
    lines = l1 + [l2]
    ax1.legend(lines, [ln.get_label() for ln in lines], frameon=True, facecolor="white", framealpha=0.88, loc="upper right", fontsize=7.0)

    ep_xs = list(range(n_epochs + 1))
    for key, _, _, _, lbl, col, mk in evo_specs:
        d_e = evo_summary[key]
        ys = np.array(d_e["traj_mean"])
        es = np.array(d_e["traj_sem"])
        ax2.plot(ep_xs[::2], ys[::2], mk, color=col, lw=2.1, label=lbl)
        ax2.fill_between(ep_xs, ys - es, ys + es, color=col, alpha=0.14)
    ax2.axhline(50.0, color=GRAY, lw=0.9, ls=":")
    ax2.set_xlabel("Evolutionary Epoch (Schlag Proportional Imitation)")
    ax2.set_ylabel("Population Share of MDL Convention [%]")
    ax2.set_ylim(0, 102)
    ax2.set_title("(b) Ellison–Schlag Spatial Wave Invasion (8-City Ring)")
    ax2.legend(frameon=False, loc="lower right", fontsize=7.1)

    fig.tight_layout()
    save_fig(fig, "fig4_v6_public_good_and_evolution")
    return {
        "v6_single_market_public_good_immunity": {
            "rows": imm_rows,
            "mcnemar_full_100_vs_0": {"pop_only_trap": n10_full, "mdl_only_trap": n01_full, "p_exact": p_mcnemar_full},
            "mcnemar_minority_25_vs_0": {"pop_only_trap": n10_25, "mdl_25_trap": n01_25, "p_exact": p_mcnemar_25},
            "consumption_100_vs_0": {"t": t_cons_full, "p_perm": p_cons_full},
        },
        "v6_ellison_schlag_evolution": evo_summary,
    }


def compute_native_v6_closing_suite() -> dict:
    """Native v6 closing suite:
      1. Moderate-crisis hysteresis cycle (0 -> 0.60 -> 0, n=24) + paired exit tests at sigma=0.45, 0.75.
      2. Polymorphic optimum (75% MDL + 25% Pop) exact paired tests against BOTH pure populations (0% & 100% MDL)
         with Holm-Bonferroni correction, plus evolutionary wave permutation tests.
      3. Native Symmetric-Softmax Table 4 (ZERO v5 protocol stitching!):
         - Sensitivity across R_0 in {2, 10, 50}, W in {50, 80, 120}, eta in {0.15, 0.50},
           (m_s, gamma_inv) in {(0.28, 0.22), (0.42, 0.30)}, and horizon T_steps in {2800, 5600, 10000}.
         - Native Symmetric-Softmax Sparse 3-Regular OCA (K=4, N=16, |O_1|=8 < 16, r in {0, 1, 2}, n=20).
    """
    seeds24 = list(range(1, 25))
    mod_grid = (0.0, 0.20, 0.40, 0.60)
    full_grid = (0.0, 0.20, 0.45, 0.75, 1.10, 1.50)

    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        pop_mod = list(pool.map(_run_hyst_kw, [dict(rule="popularity", sigma_grid=mod_grid, seed=s) for s in seeds24]))
        mdl_mod = list(pool.map(_run_hyst_kw, [dict(rule="mdl_unified", sigma_grid=mod_grid, seed=s) for s in seeds24]))
        pop_full = list(pool.map(_run_hyst_kw, [dict(rule="popularity", sigma_grid=full_grid, seed=s) for s in seeds24]))
        mdl_full = list(pool.map(_run_hyst_kw, [dict(rule="mdl_unified", sigma_grid=full_grid, seed=s) for s in seeds24]))

    t_s045, _, p_s045 = paired_t_and_perm_test(
        [c.up_incumbent_shares[2] for c in mdl_full],
        [c.up_incumbent_shares[2] for c in pop_full],
    )
    t_s075, _, p_s075 = paired_t_and_perm_test(
        [c.up_incumbent_shares[3] for c in mdl_full],
        [c.up_incumbent_shares[3] for c in pop_full],
    )
    t_mod_peak, _, p_mod_peak = paired_t_and_perm_test(
        [c.up_incumbent_shares[-1] for c in mdl_mod],
        [c.up_incumbent_shares[-1] for c in pop_mod],
    )

    moderate_cycle_summary = {
        "sigma_grid": list(mod_grid),
        "pop_up_pct": [statistics.mean(c.up_incumbent_shares[i] * 100 for c in pop_mod) for i in range(len(mod_grid))],
        "pop_down_pct": [statistics.mean(c.down_incumbent_shares[i] * 100 for c in pop_mod) for i in range(len(mod_grid))],
        "pop_perm_subst": sum(1 for c in pop_mod if c.final_dominant_good != c.incumbent_good),
        "mdl_up_pct": [statistics.mean(c.up_incumbent_shares[i] * 100 for c in mdl_mod) for i in range(len(mod_grid))],
        "mdl_down_pct": [statistics.mean(c.down_incumbent_shares[i] * 100 for c in mdl_mod) for i in range(len(mod_grid))],
        "mdl_perm_subst": sum(1 for c in mdl_mod if c.final_dominant_good != c.incumbent_good),
        "total_seeds": len(seeds24),
        "mdl_vs_pop_s045_full_up": {"t": t_s045, "p_perm": p_s045},
        "mdl_vs_pop_s075_full_up": {"t": t_s075, "p_perm": p_s075},
        "mdl_vs_pop_s060_mod_peak": {"t": t_mod_peak, "p_perm": p_mod_peak},
    }

    # Exact paired tests for Polymorphic Optimum (75% MDL) vs BOTH pure populations (0% and 100% MDL), n=48
    seeds48 = list(range(1, 49))
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        r0 = list(pool.map(_run_imm_kw, [dict(mdl_fraction=0.0, sigma=0.80, steps=3000, seed=s) for s in seeds48]))
        r75 = list(pool.map(_run_imm_kw, [dict(mdl_fraction=0.75, sigma=0.80, steps=3000, seed=s) for s in seeds48]))
        r100 = list(pool.map(_run_imm_kw, [dict(mdl_fraction=1.0, sigma=0.80, steps=3000, seed=s) for s in seeds48]))

    n10_75_0 = sum(1 for a, b in zip(r0, r75) if a.trap_adopted and not b.trap_adopted)
    n01_75_0 = sum(1 for a, b in zip(r0, r75) if not a.trap_adopted and b.trap_adopted)
    p_mc_75_0 = mcnemar_exact_two_sided(n10_75_0, n01_75_0)

    n10_75_100 = sum(1 for a, b in zip(r100, r75) if a.trap_adopted and not b.trap_adopted)
    n01_75_100 = sum(1 for a, b in zip(r100, r75) if not a.trap_adopted and b.trap_adopted)
    p_mc_75_100 = mcnemar_exact_two_sided(n10_75_100, n01_75_100)

    t_c_75_0, _, p_c_75_0 = paired_t_and_perm_test(
        [r.real_consumption_all for r in r75], [r.real_consumption_all for r in r0]
    )
    t_c_75_100, _, p_c_75_100 = paired_t_and_perm_test(
        [r.real_consumption_all for r in r75], [r.real_consumption_all for r in r100]
    )
    raw_poly = {
        "mcnemar_75_vs_0": p_mc_75_0,
        "mcnemar_75_vs_100": p_mc_75_100,
        "cons_75_vs_0": p_c_75_0,
        "cons_75_vs_100": p_c_75_100,
    }
    holm_poly = holm_bonferroni(raw_poly)
    polymorphic_tests = {
        "mcnemar_75_vs_0": {"disc_0_only": n10_75_0, "disc_75_only": n01_75_0, "p_raw": p_mc_75_0, "p_holm": holm_poly["mcnemar_75_vs_0"]},
        "mcnemar_75_vs_100": {"disc_100_only": n10_75_100, "disc_75_only": n01_75_100, "p_raw": p_mc_75_100, "p_holm": holm_poly["mcnemar_75_vs_100"]},
        "cons_75_vs_0": {"t": t_c_75_0, "p_raw": p_c_75_0, "p_holm": holm_poly["cons_75_vs_0"]},
        "cons_75_vs_100": {"t": t_c_75_100, "p_raw": p_c_75_100, "p_holm": holm_poly["cons_75_vs_100"]},
    }

    # Native Symmetric-Softmax Table 4A: Broad Parameter & Horizon Sensitivity (K=5, N=20, n=12 seeds)
    seeds12 = list(range(1, 13))
    sens_configs = [
        ("R0=2.0",   dict(init_range=2.0, memory_window=80, ewma_alpha=0.30, bargain_surplus_margin=0.35, inventory_elasticity=0.22, steps=2800)),
        ("Baseline (R0=10, W=80, eta=.30)", dict(init_range=10.0, memory_window=80, ewma_alpha=0.30, bargain_surplus_margin=0.35, inventory_elasticity=0.22, steps=2800)),
        ("R0=50.0",  dict(init_range=50.0, memory_window=80, ewma_alpha=0.30, bargain_surplus_margin=0.35, inventory_elasticity=0.22, steps=2800)),
        ("W=50",     dict(init_range=10.0, memory_window=50, ewma_alpha=0.30, bargain_surplus_margin=0.35, inventory_elasticity=0.22, steps=2800)),
        ("W=120",    dict(init_range=10.0, memory_window=120, ewma_alpha=0.30, bargain_surplus_margin=0.35, inventory_elasticity=0.22, steps=2800)),
        ("eta=0.15", dict(init_range=10.0, memory_window=80, ewma_alpha=0.15, bargain_surplus_margin=0.35, inventory_elasticity=0.22, steps=2800)),
        ("eta=0.50", dict(init_range=10.0, memory_window=80, ewma_alpha=0.50, bargain_surplus_margin=0.35, inventory_elasticity=0.22, steps=2800)),
        ("ms=0.28, g=0.15", dict(init_range=10.0, memory_window=80, ewma_alpha=0.30, bargain_surplus_margin=0.28, inventory_elasticity=0.15, steps=2800)),
        ("ms=0.42, g=0.30", dict(init_range=10.0, memory_window=80, ewma_alpha=0.30, bargain_surplus_margin=0.42, inventory_elasticity=0.30, steps=2800)),
        ("T=5600",   dict(init_range=10.0, memory_window=80, ewma_alpha=0.30, bargain_surplus_margin=0.35, inventory_elasticity=0.22, steps=5600)),
        ("T=10000",  dict(init_range=10.0, memory_window=80, ewma_alpha=0.30, bargain_surplus_margin=0.35, inventory_elasticity=0.22, steps=10000)),
    ]
    sens_rows = []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for lbl, extra_kw in sens_configs:
            runs = list(
                pool.map(
                    _run_sym_kw,
                    [
                        dict(
                            num_goods=5, agents_per_type=4, rule="mdl_unified",
                            buyer_mode="continuous_softmax", seller_mode="continuous_logistic",
                            beta=7.5, tau=0.16, info_radius=1, seed=s, **extra_kw,
                        )
                        for s in seeds12
                    ],
                )
            )
            covm, covs = mean_sem([r.late_star_coverage * 100 for r in runs])
            hm, hs = mean_sem([r.late_mediation_entropy_norm for r in runs])
            ktm, kts = mean_sem([r.late_struct_gain_bits for r in runs])
            grm, grs = mean_sem([r.late_fixed_grid_price_rmse for r in runs])
            km, ks = mean_sem([r.late_real_arbitrage_curvature for r in runs])
            cm, cs = mean_sem([r.late_real_consumption_rate for r in runs])
            sens_rows.append(
                {
                    "label": lbl,
                    "cov_mean": covm, "cov_sem": covs,
                    "h_mean": hm, "h_sem": hs,
                    "kt_mean": ktm, "kt_sem": kts,
                    "grid_rmse_mean": grm, "grid_rmse_sem": grs,
                    "kappa_mean": km, "kappa_sem": ks,
                    "cons_mean": cm, "cons_sem": cs,
                }
            )

    # Native Symmetric-Softmax Table 4B: Sparse 3-Regular Two-Cluster OCA (K=4, N=16, |O_1|=8 < 16, n=20 seeds)
    edges16 = sparse_two_cluster_market(8, ((0, 8), (4, 12)))
    types16 = (0, 0, 1, 1, 2, 2, 3, 3, 0, 0, 1, 1, 2, 2, 3, 3)
    ca, cb = tuple(range(8)), tuple(range(8, 16))
    seeds20 = list(range(1, 21))
    oca_native = {}
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for key, rl, bm, sm, b_val, t_val in (
            ("null_neutral", "mdl_unified", "neutral_random", "neutral_p05", 0.0, 0.0),
            ("popularity_softmax", "popularity", "continuous_softmax", "continuous_logistic", 7.5, 0.16),
            ("mdl_softmax", "mdl_unified", "continuous_softmax", "continuous_logistic", 7.5, 0.16),
        ):
            oca_native[key] = []
            for rad in (0, 1, 2):
                runs = list(
                    pool.map(
                        _run_sym_kw,
                        [
                            dict(
                                num_goods=4, agents_per_type=4, rule=rl,
                                buyer_mode=bm, seller_mode=sm, beta=b_val, tau=t_val,
                                info_radius=rad, memory_window=80, steps=3600,
                                market_edges=edges16, cluster_split_indices=(ca, cb),
                                agent_types_override=types16, seed=s,
                            )
                            for s in seeds20
                        ],
                    )
                )
                splits = sum(1 for r in runs if r.regional_split)
                cm, cs = mean_sem([r.late_real_consumption_rate for r in runs])
                covm, _ = mean_sem([r.late_star_coverage * 100 for r in runs])
                oca_native[key].append(
                    {
                        "radius": rad, "splits": splits, "total": len(runs),
                        "split_pct": splits * 100.0 / len(runs),
                        "cov_mean": covm, "cons_mean": cm, "cons_sem": cs,
                    }
                )

    return {
        "v6_moderate_crisis_hysteresis": moderate_cycle_summary,
        "v6_polymorphic_optimum_tests": polymorphic_tests,
        "v6_native_softmax_sensitivity": sens_rows,
        "v6_native_softmax_sparse_oca": oca_native,
    }


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    out_json = RES_DIR / "summary_metrics_v6.json"
    only_fig = sys.argv[1] if len(sys.argv) > 1 else None
    summary: dict = json.loads(out_json.read_text(encoding="utf-8")) if (only_fig and out_json.exists()) else {}

    def fig1_fast_if_cached() -> dict:
        cached = summary.get("v6_dynamic_2d_frontier") if only_fig == "1_fast" else None
        return compute_and_plot_fig1(cached_dyn_rows=cached)

    steps_all = (
        ("1", "Figure 1 (Analytical Shannon-KT Phase Diagram & 2D Frontier)", compute_and_plot_fig1),
        ("1_fast", "Figure 1a Fast Update (Exact NIG Proposition 1 Overlay)", fig1_fast_if_cached),
        ("2", "Figure 2 (2x2 Mengerian Buyer-Seller Ablation & Walrasian Benchmark)", compute_and_plot_fig2),
        ("3", "Figure 3 (Adiabatic Hysteresis Loop & Spontaneous Dollarization)", compute_and_plot_fig3),
        ("4", "Figure 4 (Grossman-Stiglitz Public-Good Vaccination & Schlag-Ellison Evolution)", compute_and_plot_fig4),
        ("5", "Closing Suite (Moderate Hysteresis, Polymorphic Holm Tests, Native Softmax Table 4 & OCA)", compute_native_v6_closing_suite),
    )
    for fig_id, label, fn in steps_all:
        if only_fig and fig_id != only_fig:
            continue
        if not only_fig and fig_id == "1_fast":
            continue
        t0 = time.perf_counter()
        print(f"Generating v6 {label}...", flush=True)
        part = fn()
        summary.update(part)
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"  completed in {time.perf_counter() - t0:.1f}s", flush=True)

    print(f"All requested v6 figures and {out_json} generated!", flush=True)


if __name__ == "__main__":
    main()
