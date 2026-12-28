"""Verification suite for Experiments 02, 03, and 04:
  - Exp 02: Quadratic O(K^2) -> O(K) MDL gain scaling across K=3..7
  - Exp 03: Spontaneous symmetry breaking phase transition under pure compression pressure
  - Exp 04: Hub Absorption Law (G2 = 0% across K=3..5) and regional/bridge monetary split
"""

from __future__ import annotations

import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.exp04_market_topologies import analyze_cluster_flows
from src.adaptive import run_adaptive_compression_observer
from src.model import BarterSpec, evolve_bounded_observer, evolve_exact
from src.observer import analyze_evolution, make_kiyotaki_wright_cost_fn
from src.topologies import star_hub_market, two_cluster_bridge_market


def test_exp02_mdl_gain_scales_monotonically_from_k4_to_k7():
    """As K increases from 4 to 7, O(K^2)->O(K) numeraire MDL compression gain grows strictly.

    With explicit log2(K) pivot-selection cost included, net gain over the same-T uniform
    null is positive from K=4 onward, while raw gain turns strictly positive at K >= 5.
    """
    gains: list[float] = []
    for k in (4, 5, 6, 7):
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
        assert p1.net_gain_over_null_bits > 0.0
        if k >= 5:
            assert p1.compression_gain_bits > 0.0
        gains.append(p1.compression_gain_bits)

    assert gains[0] < gains[1] < gains[2] < gains[3]


def test_exp03_spontaneous_symmetry_breaking_phase_transition():
    """With zero exogenous asymmetry, high compression pressure collapses entropy and flips MDL > 0."""
    spec = BarterSpec(num_goods=4)
    seeds = list(range(1, 9))

    low_runs = [
        run_adaptive_compression_observer(
            spec, compression_pressure=0.0, epochs=12, epoch_steps=5, epoch_budget=30,
            memory_decay=0.60, seed=s,
        )
        for s in seeds
    ]
    high_runs = [
        run_adaptive_compression_observer(
            spec, compression_pressure=8.0, epochs=12, epoch_steps=5, epoch_budget=30,
            memory_decay=0.60, seed=s,
        )
        for s in seeds
    ]

    low_h = statistics.mean(r.late_mediation_entropy_norm for r in low_runs)
    high_h = statistics.mean(r.late_mediation_entropy_norm for r in high_runs)
    low_mdl = statistics.mean(r.late_best_pivot.compression_gain_bits for r in low_runs)
    high_mdl = statistics.mean(r.late_best_pivot.compression_gain_bits for r in high_runs)

    # Sharp entropy drop and MDL sign flip from negative (unbounded) to positive (bounded)
    assert low_h > 0.85
    assert high_h < 0.45
    assert low_mdl < 0.0
    assert high_mdl > 0.0

    # Genuine spontaneous symmetry breaking: multiple distinct goods emerge as winners across seeds
    distinct_winners = {r.late_dominant_good for r in high_runs}
    assert len(distinct_winners) >= 3


def test_exp04_hub_absorption_law_generalizes():
    """In a star market with hub A1 (wants G2), G2 has strictly 0% mediation for K=3, 4, 5."""
    for k in (3, 4, 5):
        spec = BarterSpec(num_goods=k, market_edges=star_hub_market(k, hub=0))
        cap = 0 if k == 3 else 200
        res = evolve_exact(spec, steps=6, max_states_per_step=cap)
        rep = analyze_evolution(res)
        assert rep.num_mediated_trades > 0
        assert rep.mediation_counts["G2"] == 0


def test_exp04_two_cluster_regional_currencies_and_bridge_layer():
    """Misaligned bridge isolates two regional currencies (G1, G4); aligned bridges create bridge trade."""
    # Misaligned bridge A1-A4: zero cross-bridge mediation, G1 dominates A, G4 dominates B
    spec_iso = BarterSpec(
        num_goods=6,
        market_edges=two_cluster_bridge_market((0, 1, 2), (3, 4, 5), (0, 3)),
    )
    flows_iso = analyze_cluster_flows(
        spec_iso, steps=6, cluster_a={"A1", "A2", "A3"}, cluster_b={"A4", "A5", "A6"},
        max_states_per_step=250,
    )
    assert sum(flows_iso["bridge"].values()) == 0
    assert flows_iso["cluster_a"]["G1"] / sum(flows_iso["cluster_a"].values()) > 0.90
    assert flows_iso["cluster_b"]["G4"] / sum(flows_iso["cluster_b"].values()) > 0.90

    # Trade-aligned bridges A3-A4 and A6-A1: bridge trade unlocks, dominated by border goods G3 & G6
    aligned_edges = tuple(
        sorted(set(two_cluster_bridge_market((0, 1, 2), (3, 4, 5), (2, 3))) | {(5, 0), (0, 5)})
    )
    spec_aligned = BarterSpec(num_goods=6, market_edges=aligned_edges)
    flows_al = analyze_cluster_flows(
        spec_aligned, steps=6, cluster_a={"A1", "A2", "A3"}, cluster_b={"A4", "A5", "A6"},
        max_states_per_step=250,
    )
    assert sum(flows_al["bridge"].values()) > 0
    assert max(flows_al["cluster_a"], key=flows_al["cluster_a"].get) == "G1"
    assert max(flows_al["cluster_b"], key=flows_al["cluster_b"].get) == "G4"
    # Cross-cluster goods G3/G6 penetrate the opposite cluster via the bridge while domestic G1/G4 stay segregated
    assert flows_al["cluster_a"]["G1"] > 5 * flows_al["cluster_a"]["G4"]
    assert flows_al["cluster_b"]["G4"] > 5 * flows_al["cluster_b"]["G1"]
    assert flows_al["bridge"].most_common(1)[0][0] in {"G3", "G6"}
