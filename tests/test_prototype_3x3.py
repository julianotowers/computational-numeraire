"""Verification suite for the 3x3 Kiyotaki-Wright hypergraph prototype."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model import BarterSpec, decode_state, evolve_bounded_observer, evolve_exact
from src.observer import analyze_evolution, compute_mdl_comparison, make_kiyotaki_wright_cost_fn


def test_exact_3x3_symmetry_and_state_space():
    """With symmetric market and rules, all three goods must have identical mediation stats."""
    spec = BarterSpec(num_goods=3)
    res = evolve_exact(spec, steps=8)
    rep = analyze_evolution(res)

    # 26 of 27 possible possession assignments are reachable; only the reverse-blocked
    # permutation {A1: G3, A2: G1, A3: G2} is unreachable from the initial cycle.
    assert rep.num_canonical_states == 26
    assert len(rep.unreachable_possessions) == 1
    assert dict(rep.unreachable_possessions[0]) == {"A1": "G3", "A2": "G1", "A3": "G2"}

    # Exact 1/3 : 1/3 : 1/3 symmetry across G1, G2, G3
    assert rep.mediation_counts["G1"] == rep.mediation_counts["G2"] == rep.mediation_counts["G3"]
    assert rep.mediation_counts["G1"] > 0
    assert math.isclose(rep.mediation_entropy_norm, 1.0, abs_tol=1e-9)

    # Exact symmetry across all 3 unordered trade pairs
    pair_vals = list(rep.trade_pair_counts.values())
    assert len(pair_vals) == 3
    assert pair_vals[0] == pair_vals[1] == pair_vals[2]

    # Exact symmetry across MDL pivot scores AND no false positive gain under symmetric barter
    mdl_totals = [rep.pivot_mdl[g].total_bits for g in ("G1", "G2", "G3")]
    assert math.isclose(mdl_totals[0], mdl_totals[1], rel_tol=1e-9)
    assert math.isclose(mdl_totals[1], mdl_totals[2], rel_tol=1e-9)
    for g in ("G1", "G2", "G3"):
        assert rep.pivot_mdl[g].compression_gain_bits < 0.0


def test_conservation_and_minimum_full_consumption_cycle():
    """Every reachable state preserves 3 agents, wants/produces, and finishes full cycle in 5 steps."""
    spec = BarterSpec(num_goods=3)
    res = evolve_exact(spec, steps=6)

    for i in range(len(res.states)):
        poss, wants, produces = decode_state(res.states.edges[i])
        assert set(poss.keys()) == {"A1", "A2", "A3"}
        assert wants == {"A1": "G2", "A2": "G3", "A3": "G1"}
        assert produces == {"A1": "G1", "A2": "G2", "A3": "G3"}

    rep = analyze_evolution(res)
    # Minimum full cycle where A1, A2, A3 all consume once:
    # 1 mediated trade + 1 double-coincidence trade + 3 consumption events = 5 steps
    assert rep.min_full_cycle_steps == 5
    assert rep.min_full_cycle_mediators["G1"] == rep.min_full_cycle_mediators["G2"]
    assert rep.min_full_cycle_mediators["G2"] == rep.min_full_cycle_mediators["G3"]


def test_mdl_compression_gain_for_star_monopoly():
    """When 100% of trades route through one pivot good g*, star MDL strictly beats bilateral."""
    goods = ["G1", "G2", "G3", "G4"]
    star_pairs = {("G1", "G2"): 50, ("G1", "G3"): 50, ("G1", "G4"): 50}
    bilateral, pivots = compute_mdl_comparison(goods, star_pairs)

    assert pivots["G1"].star_coverage == 1.0
    assert pivots["G1"].non_pivot_trades == 0
    assert pivots["G1"].compression_gain_bits > 0.0
    assert pivots["G1"].total_bits < bilateral
    for other in ("G2", "G3", "G4"):
        assert pivots["G1"].total_bits < pivots[other].total_bits


def test_bounded_observer_emergence_under_storage_asymmetry():
    """Under lower storage cost for G1, BestFirst bounded observer collapses onto G1 mediation."""
    spec = BarterSpec(num_goods=3)
    cost_fn = make_kiyotaki_wright_cost_fn(
        storage_costs={"G1": 0.05, "G2": 0.50, "G3": 0.50},
        consume_cost=0.05,
        base_trade_cost=0.50,
        multi_mediator_penalty=0.5,
    )
    res = evolve_bounded_observer(spec, steps=10, transition_cost=cost_fn, search_budget=200, random_seed=42)
    rep = analyze_evolution(res)

    assert rep.num_mediated_trades > 0
    assert rep.mediation_shares["G1"] > 0.75
    assert rep.mediation_shares["G1"] > rep.mediation_shares["G2"]
    assert rep.mediation_shares["G1"] > rep.mediation_shares["G3"]
    assert rep.mediation_entropy_norm < 0.65
    # G1 has strictly lower MDL than the symmetric-cost competitor G3
    assert rep.pivot_mdl["G1"].total_bits < rep.pivot_mdl["G3"].total_bits

    # Under stronger liquidity edge, G1 achieves 100% star coverage and strict positive MDL gain
    cost_strong = make_kiyotaki_wright_cost_fn(
        storage_costs={"G1": 0.05, "G2": 1.50, "G3": 1.50},
        consume_cost=0.05,
        base_trade_cost=0.50,
        multi_mediator_penalty=0.5,
    )
    res_strong = evolve_bounded_observer(spec, steps=10, transition_cost=cost_strong, search_budget=50, random_seed=42)
    rep_strong = analyze_evolution(res_strong)
    assert rep_strong.mediation_shares["G1"] == 1.0
    assert rep_strong.pivot_mdl["G1"].star_coverage == 1.0
    assert rep_strong.pivot_mdl["G1"].compression_gain_bits > 0.0


def test_pure_topology_hub_breaks_symmetry_without_cost_bias():
    """Making A1 the market hub breaks monetary symmetry purely via graph topology."""
    hub_market = ((0, 1), (1, 0), (0, 2), (2, 0))
    spec = BarterSpec(num_goods=3, market_edges=hub_market)
    res = evolve_exact(spec, steps=8)
    rep = analyze_evolution(res)

    assert rep.num_mediated_trades > 0
    assert rep.mediation_entropy_norm < 1.0
    assert rep.min_full_cycle_steps is not None
