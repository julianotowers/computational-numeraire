"""Verification suite for the Causal Geometry of Liquidity & Memory paper:
  1. Exact 2-step hgevolve multiway cone branching scaling with competing foliations (1 vs 2 vs 3).
  2. Branchial Early Warning Signal (EWS): counterfactual branchial entropy D_B(t) and
     non-confluence rate chi_NC(t) peak significantly BEFORE realized currency collapse
     and BEFORE trailing H_med(t), with high pre-collapse ROC-AUC and 0% false collapses.
  3. Kocherlakota Space-Time Duality: phase transition from Spatial Commodity Money (L=0 or
     high c_verify) to Causal-Graph Credit (deep L, low c_verify) with >50% real consumption gain.
  4. Small-world Space-Time Coexistence: credit dominates inside causal cones (d <= L) while
     anonymous spatial money handles 100% of causally distant strangers (d > L).
"""

from __future__ import annotations

import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.branchial_ews import (
    compute_roc_auc,
    measure_hgevolve_local_nonconfluence,
    run_currency_crisis_ews,
)
from src.kocherlakota_duality import run_kocherlakota_duality
from src.unified_market import sparse_two_cluster_market
from src.wolfram_null import paired_t_and_perm_test


def test_hgevolve_exact_2step_cone_expands_with_competing_mediators():
    """Opening competing mediators in hgevolve expands branchial edges strictly: 1 < 2 < 3."""
    poss3 = {"A1": "G1", "A2": "G2", "A3": "G3"}
    _, p1, b1 = measure_hgevolve_local_nonconfluence(3, poss3, {"G1"})
    _, p2, b2 = measure_hgevolve_local_nonconfluence(3, poss3, {"G1", "G2"})
    _, p3, b3 = measure_hgevolve_local_nonconfluence(3, poss3, {"G1", "G2", "G3"})
    assert p1 == 0 and p2 > p1 and p3 > p2
    assert b1 < b2 < b3


def test_branchial_ews_anticipates_currency_collapse_before_trailing_h():
    """Counterfactual branchial D_B and non-confluence chi_NC peak strictly earlier than trailing H_med."""
    seeds = list(range(1, 17))
    shocks = [
        run_currency_crisis_ews(
            shock_regime=True, max_shock_sigma=1.8, beta=5.0, tau=0.05,
            steps=3000, shock_start_step=1000, sample_every=50, seed=s,
        )
        for s in seeds
    ]
    ctrls = [
        run_currency_crisis_ews(
            shock_regime=False, beta=5.0, tau=0.05,
            steps=3000, shock_start_step=1000, sample_every=50, seed=s,
        )
        for s in seeds
    ]

    assert sum(c.collapsed for c in ctrls) == 0
    coll = [(r, c) for r, c in zip(shocks, ctrls) if r.collapsed and r.collapse_step >= r.shock_start_step + 200]
    assert len(coll) >= 6

    peak_db, peak_nc, peak_th = [], [], []
    pos_nc, neg_nc = [], []
    for r, c in coll:
        w_idx = [i for i, st in enumerate(r.sample_steps) if r.shock_start_step <= st <= r.collapse_step + 100]
        peak_db.append(r.sample_steps[max(w_idx, key=lambda i: r.branchial_mediator_entropy[i])] - r.collapse_step)
        peak_nc.append(r.sample_steps[max(w_idx, key=lambda i: r.branchial_nonconfluence[i])] - r.collapse_step)
        peak_th.append(r.sample_steps[max(w_idx, key=lambda i: r.trailing_h_med[i])] - r.collapse_step)

        pre = [i for i, st in enumerate(r.sample_steps) if st < r.shock_start_step]
        idx = max(i for i, st in enumerate(r.sample_steps) if st <= r.collapse_step - 100)
        pos_nc.append(r.branchial_nonconfluence[idx] - statistics.mean(r.branchial_nonconfluence[i] for i in pre))
        neg_nc.append(c.branchial_nonconfluence[idx] - statistics.mean(c.branchial_nonconfluence[i] for i in pre))

    # Branchial observables peak well BEFORE collapse and strictly earlier than trailing H_med
    assert statistics.mean(peak_db) < -100.0
    assert statistics.mean(peak_nc) < -100.0
    assert statistics.mean(peak_db) < statistics.mean(peak_th) - 80.0
    _, _, p_db = paired_t_and_perm_test(peak_db, peak_th)
    assert p_db < 0.05
    assert compute_roc_auc(pos_nc, neg_nc) > 0.75


def test_kocherlakota_space_time_phase_transition_and_welfare_gain():
    """Expanding causal horizon dissolves money into credit and raises real welfare; high c_verify restores money."""
    seeds = [1, 2, 3, 4, 5, 6]
    r_l0 = [
        run_kocherlakota_duality(
            num_goods=5, agents_per_type=4, causal_horizon=0, verify_cost_per_hop=0.02,
            beta_money=24.0, tau_money=0.0, steps=2500, seed=s,
        )
        for s in seeds
    ]
    r_l3_cheap = [
        run_kocherlakota_duality(
            num_goods=5, agents_per_type=4, causal_horizon=3, verify_cost_per_hop=0.02,
            beta_money=24.0, tau_money=0.0, steps=2500, seed=s,
        )
        for s in seeds
    ]
    r_l3_exp = [
        run_kocherlakota_duality(
            num_goods=5, agents_per_type=4, causal_horizon=3, verify_cost_per_hop=0.80,
            beta_money=24.0, tau_money=0.0, steps=2500, seed=s,
        )
        for s in seeds
    ]

    assert statistics.mean(r.credit_share for r in r_l0) == 0.0
    assert statistics.mean(r.money_share for r in r_l0) == 1.0
    assert statistics.mean(r.credit_share for r in r_l3_cheap) > 0.80
    assert statistics.mean(r.late_consumption_rate for r in r_l3_cheap) > 1.5 * statistics.mean(
        r.late_consumption_rate for r in r_l0
    )
    # Raising verification cost restores spatial commodity money dominance even at L=3
    assert statistics.mean(r.money_share for r in r_l3_exp) > 0.65


def test_kocherlakota_small_world_space_time_coexistence():
    """On small-world networks (3-regular + 35% strangers, L=2), credit settles close partners and money settles strangers."""
    edges_sp = sparse_two_cluster_market(8, ((0, 8), (4, 12)))
    types16 = (0, 0, 1, 1, 2, 2, 3, 3, 0, 0, 1, 1, 2, 2, 3, 3)
    runs = [
        run_kocherlakota_duality(
            num_goods=4, market_edges=edges_sp, stranger_meeting_prob=0.35,
            agent_types_override=types16, causal_horizon=2, verify_cost_per_hop=0.05,
            causal_memory_edges=4, beta_money=20.0, tau_money=0.0, steps=2500, seed=s,
        )
        for s in range(1, 9)
    ]
    assert statistics.mean(r.close_credit_share for r in runs) > 0.55
    assert statistics.mean(r.distant_money_share for r in runs) == 1.0
    assert 0.30 < statistics.mean(r.credit_share for r in runs) < 0.75
