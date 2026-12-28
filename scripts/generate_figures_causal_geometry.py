"""Generate publication-quality vector figures (PDF, SVG, PNG) and reproducible JSON metrics
for the Causal Geometry of Liquidity & Memory paper (`paper-causal-geometry/`):

  - fig1_cg_branchial_ews_trajectories: n=40 shock vs n=40 stable controls — collapse-aligned
    trajectories of Branchial D_B, Non-Confluence chi_NC, and Trailing H_med + peak lead-time
    distribution with paired permutation tests.
  - fig2_cg_ews_roc_and_hgevolve_cone: Pre-collapse ROC-AUC across horizons Delta in [-300..-50]
    + exact 2-step hgevolve multiway cone expansion (1 vs 2 vs 3 competing mediators in K=3, K=4).
  - fig3_cg_kocherlakota_phase_diagram: 2D Space-Time Phase Diagram over (L_causal, c_verify)
    in K=5, N=20 (16 seeds/cell) + consumption welfare & monetary dissolution curves.
  - fig4_cg_spacetime_coexistence: Small-world Space-Time Coexistence (3-regular clusters +
    stranger meetings): causal-close credit vs causal-distant anonymous money across L_causal
    and across stranger-meeting fraction p_stranger in [0..1].
"""

from __future__ import annotations

import json
import math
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

from src.branchial_ews import (
    CrisisTrajectory,
    compute_roc_auc,
    measure_hgevolve_local_nonconfluence,
    run_currency_crisis_ews,
)
from src.kocherlakota_duality import KocherlakotaSummary, run_kocherlakota_duality
from src.unified_market import sparse_two_cluster_market
from src.wolfram_null import paired_t_and_perm_test

FIG_DIR = ROOT / "paper-causal-geometry" / "figures"
RES_DIR = ROOT / "results"
WORKERS = 4

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 9.8,
        "axes.labelsize": 9.0,
        "legend.fontsize": 7.5,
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


def _run_ews(kw: dict) -> CrisisTrajectory:
    return run_currency_crisis_ews(**kw)


def _run_koch(kw: dict) -> KocherlakotaSummary:
    return run_kocherlakota_duality(**kw)


def save_fig(fig: plt.Figure, stem: str) -> None:
    for ext in ("pdf", "svg", "png"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}", bbox_inches="tight", dpi=220)
    plt.close(fig)


def mean_sem(vals: list[float]) -> tuple[float, float]:
    m = statistics.mean(vals)
    s = statistics.stdev(vals) / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
    return m, s


def compute_and_plot_figs_1_and_2() -> dict:
    """Figures 1 & 2: Branchial EWS (n=40 shock vs n=40 stable controls) + exact 2-step hgevolve cone."""
    n_seeds = 40
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        shocks = list(
            pool.map(
                _run_ews,
                [
                    dict(
                        shock_regime=True, max_shock_sigma=1.8, beta=5.0, tau=0.05,
                        steps=3000, shock_start_step=1000, sample_every=50, seed=s,
                    )
                    for s in range(1, n_seeds + 1)
                ],
            )
        )
        ctrls = list(
            pool.map(
                _run_ews,
                [
                    dict(
                        shock_regime=False, beta=5.0, tau=0.05,
                        steps=3000, shock_start_step=1000, sample_every=50, seed=s,
                    )
                    for s in range(1, n_seeds + 1)
                ],
            )
        )

    n_shock_coll = sum(1 for r in shocks if r.collapsed)
    n_ctrl_coll = sum(1 for c in ctrls if c.collapsed)
    coll_pairs = [
        (r, c)
        for r, c in zip(shocks, ctrls)
        if r.collapsed and r.collapse_step is not None and r.collapse_step >= r.shock_start_step + 250
    ]

    # 1. Collapse-aligned anomalies (relative to pre-shock mean t < shock_start_step)
    rel_grid = list(range(-400, 150, 50))
    aligned = {
        dt: {"d_db": [], "d_nc": [], "d_th": [], "inc": []}
        for dt in rel_grid
    }
    peak_dt_db, peak_dt_nc, peak_dt_th = [], [], []

    for r, _ in coll_pairs:
        pre = [i for i, st in enumerate(r.sample_steps) if st < r.shock_start_step]
        b_db = statistics.mean(r.branchial_mediator_entropy[i] for i in pre)
        b_nc = statistics.mean(r.branchial_nonconfluence[i] for i in pre)
        b_th = statistics.mean(r.trailing_h_med[i] for i in pre)

        step_to_i = {st: i for i, st in enumerate(r.sample_steps)}
        for dt in rel_grid:
            st = r.collapse_step + dt
            if st in step_to_i:
                idx = step_to_i[st]
                aligned[dt]["d_db"].append(r.branchial_mediator_entropy[idx] - b_db)
                aligned[dt]["d_nc"].append(r.branchial_nonconfluence[idx] - b_nc)
                aligned[dt]["d_th"].append(r.trailing_h_med[idx] - b_th)
                aligned[dt]["inc"].append(r.trailing_incumbent_share[idx])

        w_idx = [i for i, st in enumerate(r.sample_steps) if r.shock_start_step <= st <= r.collapse_step + 100]
        peak_dt_db.append(r.sample_steps[max(w_idx, key=lambda i: r.branchial_mediator_entropy[i])] - r.collapse_step)
        peak_dt_nc.append(r.sample_steps[max(w_idx, key=lambda i: r.branchial_nonconfluence[i])] - r.collapse_step)
        peak_dt_th.append(r.sample_steps[max(w_idx, key=lambda i: r.trailing_h_med[i])] - r.collapse_step)

    t_db_th, _, p_db_th = paired_t_and_perm_test(peak_dt_db, peak_dt_th)
    t_nc_th, _, p_nc_th = paired_t_and_perm_test(peak_dt_nc, peak_dt_th)

    # Figure 1: Collapse-aligned curves + peak timing comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.85))
    ax1.axvline(0, color=RED, lw=1.3, ls="--", label="Realized collapse ($\\Delta t=0$)")
    for key, col, mk, lbl in (
        ("d_db", BLUE, "o-", r"Branchial $\Delta \mathcal{D}_B(t)$"),
        ("d_nc", TEAL, "s-", r"Non-confluence $\Delta \chi_{\mathrm{NC}}(t)$"),
        ("d_th", ORANGE, "^--", r"Trailing $\Delta H_{\mathrm{med}}(t)$"),
    ):
        ys = [mean_sem(aligned[dt][key])[0] for dt in rel_grid]
        es = [mean_sem(aligned[dt][key])[1] for dt in rel_grid]
        ax1.errorbar(rel_grid, ys, yerr=es, fmt=mk, color=col, lw=1.9, capsize=2.5, label=lbl)
    ax1.set_xlabel(r"Steps Relative to Realized Collapse $\Delta t = t - t_{\mathrm{collapse}}$")
    ax1.set_ylabel("Anomaly Above Pre-Shock Baseline")
    ax1.set_title(f"(a) Collapse-Aligned EWS Anomalies ($n={len(coll_pairs)}$ Crises)")
    ax1.legend(frameon=False, loc="upper left", fontsize=7.4)

    # (b) Peak lead-time bar chart
    m_db, s_db = mean_sem(peak_dt_db)
    m_nc, s_nc = mean_sem(peak_dt_nc)
    m_th, s_th = mean_sem(peak_dt_th)
    px = np.arange(3)
    pvals = [m_db, m_nc, m_th]
    perrs = [s_db, s_nc, s_th]
    ax2.axhline(0, color=RED, lw=1.1, ls="--")
    bars = ax2.bar(px, pvals, yerr=perrs, color=[BLUE, TEAL, ORANGE], capsize=3.5, width=0.52, alpha=0.88)
    for b, m, e in zip(bars, pvals, perrs):
        ax2.text(b.get_x() + b.get_width() / 2, m - e - 18, f"{m:+.0f}", ha="center", va="top", fontweight="bold", fontsize=8.0)
    ax2.set_xticks(px, [r"Branchial $\mathcal{D}_B$", r"Non-Conf. $\chi_{\mathrm{NC}}$", r"Trailing $H_{\mathrm{med}}$"])
    ax2.set_ylabel(r"Peak Time $t_{\mathrm{peak}} - t_{\mathrm{collapse}}$ [steps]")
    ax2.set_title(f"(b) Peak Anticipation Lead Time\nvs. $H_{{\\mathrm{{med}}}}$: $p_{{\\mathcal{{D}}_B}}={p_db_th:.4f}$, $p_{{\\chi_{{NC}}}}={p_nc_th:.4f}$")
    ax2.set_ylim(min(pvals) - 135, 65)

    fig.tight_layout()
    save_fig(fig, "fig1_cg_branchial_ews_trajectories")

    # 2. ROC-AUC across lead horizons + Exact 2-step hgevolve cone expansion
    deltas = [50, 100, 150, 200, 250, 300]
    roc_rows = []
    for delta in deltas:
        pos_db, pos_nc, pos_th = [], [], []
        neg_db, neg_nc, neg_th = [], [], []
        for r, c in coll_pairs:
            pre = [i for i, st in enumerate(r.sample_steps) if st < r.shock_start_step]
            br_db = statistics.mean(r.branchial_mediator_entropy[i] for i in pre)
            br_nc = statistics.mean(r.branchial_nonconfluence[i] for i in pre)
            br_th = statistics.mean(r.trailing_h_med[i] for i in pre)
            bc_db = statistics.mean(c.branchial_mediator_entropy[i] for i in pre)
            bc_nc = statistics.mean(c.branchial_nonconfluence[i] for i in pre)
            bc_th = statistics.mean(c.trailing_h_med[i] for i in pre)
            idx = max((i for i, st in enumerate(r.sample_steps) if st <= r.collapse_step - delta), default=None)
            if idx is not None and r.sample_steps[idx] >= r.shock_start_step:
                pos_db.append(r.branchial_mediator_entropy[idx] - br_db)
                pos_nc.append(r.branchial_nonconfluence[idx] - br_nc)
                pos_th.append(r.trailing_h_med[idx] - br_th)
                neg_db.append(c.branchial_mediator_entropy[idx] - bc_db)
                neg_nc.append(c.branchial_nonconfluence[idx] - bc_nc)
                neg_th.append(c.trailing_h_med[idx] - bc_th)
        roc_rows.append(
            {
                "delta": delta,
                "n_eval": len(pos_db),
                "auc_db": compute_roc_auc(pos_db, neg_db),
                "auc_nc": compute_roc_auc(pos_nc, neg_nc),
                "auc_th": compute_roc_auc(pos_th, neg_th),
            }
        )

    # Exact 2-step hgevolve cone expansion for K=3 and K=4 as competing mediators grow 1..K
    cone_data = {}
    for k in (3, 4):
        poss = {f"A{i + 1}": f"G{i + 1}" for i in range(k)}
        rows_k = []
        for m_allow in range(1, k + 1):
            allowed = {f"G{i + 1}" for i in range(m_allow)}
            nc, pairs, br = measure_hgevolve_local_nonconfluence(k, poss, allowed)
            rows_k.append({"m_allowed": m_allow, "pairs": pairs, "branchial_edges": br, "non_confluence": nc})
        cone_data[f"K{k}"] = rows_k

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.75))
    ax1.axhline(0.5, color=GRAY, lw=1.0, ls=":")
    ds_plot = [-r["delta"] for r in roc_rows]
    ax1.plot(ds_plot, [r["auc_db"] for r in roc_rows], "o-", color=BLUE, lw=2, label=r"Branchial $\Delta \mathcal{D}_B$")
    ax1.plot(ds_plot, [r["auc_nc"] for r in roc_rows], "s-", color=TEAL, lw=2, label=r"Non-confluence $\Delta \chi_{\mathrm{NC}}$")
    ax1.plot(ds_plot, [r["auc_th"] for r in roc_rows], "^--", color=ORANGE, lw=2, label=r"Trailing $\Delta H_{\mathrm{med}}$")
    ax1.set_xlabel(r"Lead Horizon $\Delta t = t - t_{\mathrm{collapse}}$ [steps]")
    ax1.set_ylabel("ROC-AUC (Crisis vs. Stable Control)")
    ax1.set_title("(a) Pre-Collapse Crisis Discrimination (ROC-AUC)")
    ax1.set_ylim(0.45, 1.03)
    ax1.legend(frameon=False, loc="lower left")

    # (b) Exact 2-step hgevolve cone branchial edges vs number of competing allowed mediators
    for k, col, mk in ((3, BLUE, "o-"), (4, TEAL, "s--")):
        xs_c = [r["m_allowed"] for r in cone_data[f"K{k}"]]
        ys_c = [r["branchial_edges"] for r in cone_data[f"K{k}"]]
        ax2.plot(xs_c, ys_c, mk, color=col, lw=2.2, ms=6, label=f"$K={k}$ exact 2-step cone")
        for x0, y0 in zip(xs_c, ys_c):
            ax2.text(x0, y0 + (4 if k == 4 else -5), str(y0), ha="center", va="bottom" if k == 4 else "top", fontsize=7.6, color=col, fontweight="bold")
    ax2.set_xticks([1, 2, 3, 4])
    ax2.set_xlabel("Competing Mediators in Active Foliation")
    ax2.set_ylabel("2-Step Multiway Branchial Edges (Exact)")
    ax2.set_title("(b) Exact hgevolve 2-Step Cone Expansion")
    ax2.legend(frameon=False, loc="upper left")

    fig.tight_layout()
    save_fig(fig, "fig2_cg_ews_roc_and_hgevolve_cone")

    return {
        "ews_summary": {
            "n_shock_total": n_seeds,
            "n_shock_collapsed": n_shock_coll,
            "n_ctrl_collapsed": n_ctrl_coll,
            "n_eval_pairs": len(coll_pairs),
            "peak_dt_db_mean": m_db, "peak_dt_db_sem": s_db,
            "peak_dt_nc_mean": m_nc, "peak_dt_nc_sem": s_nc,
            "peak_dt_th_mean": m_th, "peak_dt_th_sem": s_th,
            "paired_db_vs_th_t": t_db_th, "paired_db_vs_th_p_perm": p_db_th,
            "paired_nc_vs_th_t": t_nc_th, "paired_nc_vs_th_p_perm": p_nc_th,
            "roc_by_delta": roc_rows,
        },
        "hgevolve_exact_2step_cone": cone_data,
    }


def compute_and_plot_fig3() -> dict:
    """Figure 3: 2D Kocherlakota Space-Time Phase Diagram over (L_causal, c_verify) in K=5, N=20."""
    ls = [0, 1, 2, 3]
    cvs = [0.02, 0.12, 0.25, 0.45, 0.65, 0.90]
    seeds = list(range(1, 17))

    grid_credit = np.zeros((len(ls), len(cvs)))
    grid_cons = np.zeros((len(ls), len(cvs)))
    grid_hmon = np.zeros((len(ls), len(cvs)))
    cells = []

    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for i, l_h in enumerate(ls):
            for j, c_v in enumerate(cvs):
                runs = list(
                    pool.map(
                        _run_koch,
                        [
                            dict(
                                num_goods=5, agents_per_type=4, causal_horizon=l_h,
                                verify_cost_per_hop=c_v, carry_cost=0.35,
                                beta_money=24.0, tau_money=0.0, steps=2500, seed=s,
                            )
                            for s in seeds
                        ],
                    )
                )
                cm, cs = mean_sem([r.credit_share * 100.0 for r in runs])
                wm, ws = mean_sem([r.late_consumption_rate for r in runs])
                hm, hs = mean_sem([r.late_money_entropy_norm for r in runs])
                grid_credit[i, j] = cm
                grid_cons[i, j] = wm
                grid_hmon[i, j] = hm
                cells.append(
                    {
                        "L_causal": l_h, "c_verify": c_v,
                        "credit_pct_mean": cm, "credit_pct_sem": cs,
                        "money_pct_mean": 100.0 - cm,
                        "cons_mean": wm, "cons_sem": ws,
                        "h_money_mean": hm, "h_money_sem": hs,
                    }
                )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.9))

    # (a) 2D Phase Diagram Heatmap of Causal Credit Share [%]
    im = ax1.imshow(grid_credit, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=100)
    for i in range(len(ls)):
        for j in range(len(cvs)):
            val = grid_credit[i, j]
            txt_col = "white" if val < 55 else "black"
            ax1.text(j, i, f"{val:.0f}%", ha="center", va="center", color=txt_col, fontsize=8.0, fontweight="bold")
    ax1.set_xticks(range(len(cvs)), [f"{c:.2f}" for c in cvs])
    ax1.set_yticks(range(len(ls)), [f"L={l}" for l in ls])
    ax1.set_xlabel(r"Causal Verification Cost per Hop $c_{\mathrm{verify}}$")
    ax1.set_ylabel(r"Causal Cone Horizon $L_{\mathrm{causal}}$")
    ax1.set_title("(a) Space-Time Phase Diagram: Causal Credit Share [%]")
    ax1.grid(False)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("Credit Share [%]")

    # (b) Consumption welfare & monetary dissolution curves for low vs high c_verify
    c_low = [c for c in cells if math.isclose(c["c_verify"], 0.02)]
    c_mid = [c for c in cells if math.isclose(c["c_verify"], 0.45)]
    c_hi = [c for c in cells if math.isclose(c["c_verify"], 0.90)]
    lx = np.arange(len(ls))
    for sub, col, mk, lbl in (
        (c_low, TEAL, "o-", r"Low cost ($c_{\mathrm{verify}}=0.02$)"),
        (c_mid, BLUE, "s--", r"Mid cost ($c_{\mathrm{verify}}=0.45$)"),
        (c_hi, ORANGE, "^:", r"High cost ($c_{\mathrm{verify}}=0.90$)"),
    ):
        ax2.errorbar(
            lx, [r["cons_mean"] for r in sub], yerr=[r["cons_sem"] for r in sub],
            fmt=mk, color=col, lw=2, capsize=3, label=lbl,
        )
    ax2.set_xticks(lx, [f"L={l}" for l in ls])
    ax2.set_xlabel(r"Causal Cone Horizon $L_{\mathrm{causal}}$")
    ax2.set_ylabel("Real Consumption Rate [per agent-step]")
    ax2.set_title("(b) Welfare Gain from Causal Memory Expansion")
    ax2.legend(frameon=False, loc="upper left", fontsize=7.5)

    fig.tight_layout()
    save_fig(fig, "fig3_cg_kocherlakota_phase_diagram")
    return {"kocherlakota_phase_diagram": cells}


def compute_and_plot_fig4() -> dict:
    """Figure 4: Small-world Space-Time Coexistence (local credit + anonymous stranger money)."""
    edges_sp = sparse_two_cluster_market(8, ((0, 8), (4, 12)))
    types16 = (0, 0, 1, 1, 2, 2, 3, 3, 0, 0, 1, 1, 2, 2, 3, 3)
    seeds = list(range(1, 21))

    by_l = []
    by_p = []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        # (a) Sweep L_causal at fixed p_stranger = 0.35
        for l_h in (0, 1, 2, 3, 4):
            runs = list(
                pool.map(
                    _run_koch,
                    [
                        dict(
                            num_goods=4, market_edges=edges_sp, stranger_meeting_prob=0.35,
                            agent_types_override=types16, causal_horizon=l_h,
                            verify_cost_per_hop=0.05, carry_cost=0.35,
                            causal_memory_edges=4, beta_money=20.0, tau_money=0.0,
                            steps=2500, seed=s,
                        )
                        for s in seeds
                    ],
                )
            )
            cm, cs = mean_sem([r.credit_share * 100 for r in runs])
            clm, cls = mean_sem([r.close_credit_share * 100 for r in runs])
            dm, ds = mean_sem([r.distant_money_share * 100 for r in runs])
            wm, ws = mean_sem([r.late_consumption_rate for r in runs])
            by_l.append(
                {
                    "L_causal": l_h,
                    "credit_pct_mean": cm, "credit_pct_sem": cs,
                    "close_credit_pct_mean": clm, "close_credit_pct_sem": cls,
                    "distant_money_pct_mean": dm, "distant_money_pct_sem": ds,
                    "cons_mean": wm, "cons_sem": ws,
                }
            )

        # (b) Sweep stranger_meeting_prob at fixed L_causal = 1 (village -> mixed -> anonymous metropolis)
        for p_str in (0.0, 0.15, 0.35, 0.60, 0.85, 1.0):
            runs = list(
                pool.map(
                    _run_koch,
                    [
                        dict(
                            num_goods=4, market_edges=edges_sp, stranger_meeting_prob=p_str,
                            agent_types_override=types16, causal_horizon=1,
                            verify_cost_per_hop=0.05, carry_cost=0.35,
                            causal_memory_edges=4, beta_money=20.0, tau_money=0.0,
                            steps=2500, seed=s,
                        )
                        for s in seeds
                    ],
                )
            )
            cm, cs = mean_sem([r.credit_share * 100 for r in runs])
            mm, ms = mean_sem([r.money_share * 100 for r in runs])
            wm, ws = mean_sem([r.late_consumption_rate for r in runs])
            by_p.append(
                {
                    "p_stranger": p_str,
                    "credit_pct_mean": cm, "credit_pct_sem": cs,
                    "money_pct_mean": mm, "money_pct_sem": ms,
                    "cons_mean": wm, "cons_sem": ws,
                }
            )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.9, 3.8))

    # (a) Space-time segregation by L_causal
    lx = np.arange(len(by_l))
    ax1.errorbar(lx, [r["close_credit_pct_mean"] for r in by_l], yerr=[r["close_credit_pct_sem"] for r in by_l],
                 fmt="o-", color=TEAL, lw=2, capsize=3, label=r"Credit inside causal cone ($d \leq L$)")
    ax1.errorbar(lx, [r["distant_money_pct_mean"] for r in by_l], yerr=[r["distant_money_pct_sem"] for r in by_l],
                 fmt="s--", color=BLUE, lw=2, capsize=3, label=r"Money outside causal cone ($d > L$)")
    ax1.errorbar(lx, [r["credit_pct_mean"] for r in by_l], yerr=[r["credit_pct_sem"] for r in by_l],
                 fmt="^:", color=ORANGE, lw=1.8, capsize=3, label="Aggregate credit share")
    ax1.set_xticks(lx, [f"L={r['L_causal']}" for r in by_l])
    ax1.set_xlabel(r"Causal Horizon $L_{\mathrm{causal}}$ ($p_{\mathrm{stranger}}=0.35$)")
    ax1.set_ylabel("Settlement Share [%]")
    ax1.set_title("(a) Space-Time Coexistence: Local Credit vs. Stranger Money")
    ax1.set_ylim(-5, 112)
    ax1.legend(frameon=False, loc="lower right", fontsize=7.2)

    # (b) Village (p=0) -> Anonymous Metropolis (p=1) at L=1
    ps = [r["p_stranger"] * 100 for r in by_p]
    ax2.errorbar(ps, [r["credit_pct_mean"] for r in by_p], yerr=[r["credit_pct_sem"] for r in by_p],
                 fmt="o-", color=TEAL, lw=2, capsize=3, label="Causal credit share [%]")
    ax2.errorbar(ps, [r["money_pct_mean"] for r in by_p], yerr=[r["money_pct_sem"] for r in by_p],
                 fmt="s--", color=BLUE, lw=2, capsize=3, label="Spatial money share [%]")
    ax2.set_xlabel("Stranger-Encounter Fraction $p_{\\mathrm{stranger}}$ [%]")
    ax2.set_ylabel("Settlement Share [%]")
    ax2.set_title("(b) From Credit Village to Monetary Metropolis ($L=1$)")
    ax2.set_ylim(-5, 108)
    ax2.legend(frameon=False, loc="center right", fontsize=7.5)

    fig.tight_layout()
    save_fig(fig, "fig4_cg_spacetime_coexistence")
    return {
        "small_world_by_L": by_l,
        "small_world_by_p_stranger": by_p,
    }


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}
    for label, fn in (
        ("Figs 1 & 2 (Branchial EWS n=40 + exact hgevolve 2-step cone)", compute_and_plot_figs_1_and_2),
        ("Fig 3 (2D Kocherlakota Phase Diagram 4x6, n=16)", compute_and_plot_fig3),
        ("Fig 4 (Small-World Space-Time Coexistence, n=20)", compute_and_plot_fig4),
    ):
        t0 = time.perf_counter()
        print(f"Generating Causal Geometry {label}...", flush=True)
        summary.update(fn())
        (RES_DIR / "summary_metrics_causal_geometry.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(f"  completed in {time.perf_counter() - t0:.1f}s", flush=True)
    print("Done! All Causal Geometry figures and JSON metrics generated.", flush=True)


if __name__ == "__main__":
    main()
