"""Verification suite for Experiments 05 and 06 (publication-grade rigor checks):
  - 48-seed Chi-square uniformity audit for strictly local decentralized agents (no G4/vertex bias)
  - Wolfram branchial density collapse + causal density rise across lambda_c (both global & local)
  - Strictly local agents preserve regional currency split on K=6 modular two-cluster markets
  - Hub Absorption Theorem holds strictly (G2 == 0) even with multi-unit hub inventory C(A1)=2
"""

from __future__ import annotations

import statistics
import sys
from collections import Counter
from pathlib import Path

import hgevolve as hg

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.exp05_decentralized_and_branchial import chi2_uniform_df3
from experiments.exp06_hub_capacity_and_theorem import (
    analyze_multiset_result,
    build_hub_capacity_initial,
)
from src.adaptive import run_adaptive_compression_observer
from src.extensions import MultiAgentSpec, compute_arbitrage_curvature, run_multiagent_adaptive
from src.model import BarterSpec, build_barter_rules
from src.topologies import two_cluster_bridge_market


def test_exp05_local_decentralized_symmetry_chi2_audit():
    """Strictly local agents show statistically unbiased spontaneous symmetry breaking (p > 0.05)."""
    spec = BarterSpec(num_goods=4)
    runs = [
        run_adaptive_compression_observer(
            spec,
            compression_pressure=8.0,
            observer_mode="local",
            epochs=12,
            epoch_steps=5,
            epoch_budget=30,
            memory_decay=0.60,
            seed=100 + s,
        )
        for s in range(48)
    ]
    winners = dict(sorted(Counter(r.late_dominant_good for r in runs).items()))
    chi2, p_val = chi2_uniform_df3(winners, ["G1", "G2", "G3", "G4"])

    assert len(winners) == 4
    assert p_val > 0.05, f"Winner distribution deviated from uniform: {winners}, chi2={chi2:.2f}, p={p_val:.3f}"
    assert statistics.mean(r.late_mediation_entropy_norm for r in runs) < 0.35


def test_exp05_wolfram_branchial_collapse_and_local_emergence():
    """Emergence of a single money collapses branchial density and raises causal density in BOTH modes."""
    spec = BarterSpec(num_goods=4)
    seeds = list(range(1, 9))

    for mode, high_lam in (("global", 8.0), ("local", 16.0)):
        low_runs = [
            run_adaptive_compression_observer(
                spec, compression_pressure=0.0, observer_mode=mode,
                epochs=12, epoch_steps=5, epoch_budget=30, memory_decay=0.60, seed=s,
            )
            for s in seeds
        ]
        high_runs = [
            run_adaptive_compression_observer(
                spec, compression_pressure=high_lam, observer_mode=mode,
                epochs=12, epoch_steps=5, epoch_budget=30, memory_decay=0.60, seed=s,
            )
            for s in seeds
        ]
        low_b = statistics.mean(r.late_branchial_density for r in low_runs)
        high_b = statistics.mean(r.late_branchial_density for r in high_runs)
        low_c = statistics.mean(r.late_causal_density for r in low_runs)
        high_c = statistics.mean(r.late_causal_density for r in high_runs)
        high_mdl = statistics.mean(r.late_best_pivot.compression_gain_bits for r in high_runs)

        # Branchial width collapses by >50% while causal density rises and MDL turns positive
        assert high_b < 0.5 * low_b
        assert high_c > low_c
        assert high_mdl > 0.0


def test_exp05_local_agents_sustain_regional_split_vs_global_unification():
    """On modular K=6 two-cluster markets, global observer unifies while local agents sustain regional currencies."""
    aligned_edges = tuple(
        sorted(set(two_cluster_bridge_market((0, 1, 2), (3, 4, 5), (2, 3))) | {(5, 0), (0, 5)})
    )
    spec = BarterSpec(num_goods=6, market_edges=aligned_edges)
    seeds = list(range(1, 9))

    global_runs = [
        run_adaptive_compression_observer(
            spec, compression_pressure=16.0, observer_mode="global",
            epochs=12, epoch_steps=5, epoch_budget=35, memory_decay=0.60, seed=s,
        )
        for s in seeds
    ]
    local_runs = [
        run_adaptive_compression_observer(
            spec, compression_pressure=16.0, observer_mode="local",
            epochs=12, epoch_steps=5, epoch_budget=35, memory_decay=0.60, seed=s,
        )
        for s in seeds
    ]

    assert statistics.mean(r.late_best_pivot.compression_gain_bits for r in global_runs) > 5.0
    assert statistics.mean(r.late_dominant_share for r in global_runs) > 0.75

    split_count = 0
    for r in local_runs:
        top_a = Counter(r.agent_top_goods[a] for a in ("A1", "A2", "A3")).most_common(1)[0][0]
        top_b = Counter(r.agent_top_goods[a] for a in ("A4", "A5", "A6")).most_common(1)[0][0]
        if top_a != top_b:
            split_count += 1
    assert split_count >= 5  # majority of local runs retain two distinct regional monies


def test_exp06_hub_absorption_theorem_holds_with_multi_unit_inventory():
    """Hub Absorption Theorem: G2 has strictly 0 mediation even when hub A1 holds C(A1)=2 units."""
    rules = build_barter_rules()
    for k in (3, 4, 5, 6):
        init = build_hub_capacity_initial(k, hub_capacity=2)
        res = hg.evolve(
            rules,
            init,
            6,
            canonicalize_states="Full",
            max_states_per_step=150,
            branchial_step="all",
            data=["states", "events", "num_states", "num_events", "num_branchial_edges"],
        )
        info = analyze_multiset_result(res, k)
        assert info["trades"] > 0
        assert info["g2_med"] == 0


def test_exp07_unit_of_account_zero_arbitrage_and_multiagent_transition():
    """Star-only trades yield exact zero triangular arbitrage; N=8 global collapses curvature to 0."""
    goods = ["G1", "G2", "G3", "G4"]
    star_only = Counter({("G1", "G2"): 40, ("G1", "G3"): 40, ("G1", "G4"): 40})
    kappa_star, coh_star = compute_arbitrage_curvature(goods, star_only, "G1", seed=7)
    assert kappa_star == 0.0
    assert coh_star == 1.0

    # Direct bilateral noise produces strictly positive triangular curvature
    bilateral = Counter(
        {("G1", "G2"): 20, ("G1", "G3"): 20, ("G1", "G4"): 20,
         ("G2", "G3"): 20, ("G2", "G4"): 20, ("G3", "G4"): 20}
    )
    kappa_bil, coh_bil = compute_arbitrage_curvature(goods, bilateral, "G1", seed=7)
    assert kappa_bil > 0.0
    assert coh_bil < 1.0

    # N=8 (2 agents/type, K=4) global transition collapses H, branchial density, and arbitrage curvature
    spec = MultiAgentSpec(num_goods=4, agents_per_type=2)
    low = [
        run_multiagent_adaptive(spec, compression_pressure=0.0, observer_mode="global",
                                epochs=10, epoch_steps=4, epoch_budget=35, seed=s)
        for s in (1, 2, 3, 4)
    ]
    high = [
        run_multiagent_adaptive(spec, compression_pressure=16.0, observer_mode="global",
                                epochs=10, epoch_steps=4, epoch_budget=35, seed=s)
        for s in (1, 2, 3, 4)
    ]
    assert statistics.mean(r.late_mediation_entropy_norm for r in low) > 0.85
    assert statistics.mean(r.late_mediation_entropy_norm for r in high) < 0.05
    assert statistics.mean(r.late_arbitrage_curvature for r in high) < 0.1 * statistics.mean(
        r.late_arbitrage_curvature for r in low
    )
    assert statistics.mean(r.late_branchial_density for r in high) < 0.4 * statistics.mean(
        r.late_branchial_density for r in low
    )
