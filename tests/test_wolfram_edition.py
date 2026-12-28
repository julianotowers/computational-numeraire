"""Verification suite for the Wolfram Edition multi-token hypergraph engine."""

from __future__ import annotations

import sys
from pathlib import Path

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


def test_wolfram_multitoken_emergent_scarcity_ordering_and_divisibility():
    """With physical harvests y=(3,2,1), pure multiway rewriting produces rational ratios
    respecting scarcity ordering v_3 > v_2 > v_1 and favors the most divisible good G1 as mediator.
    """
    spec = MultiTokenSpec(num_goods=3, harvests=(3, 2, 1))
    res = evolve_multitoken_exact(spec, steps=3, max_states_per_step=50, random_seed=42)
    rep = analyze_multitoken_result(res, spec)

    assert rep.num_trade_events > 100
    assert len(rep.ratio_counts) >= 4  # multiple distinct rational ratios fire natively
    # Scarcity ordering: G1 (y=3, abundant) trades at discount vs G2 (y=2) and G3 (y=1)
    assert rep.mean_pair_log_ratios[("G1", "G2")] < 0.0
    assert rep.mean_pair_log_ratios[("G1", "G3")] < rep.mean_pair_log_ratios[("G1", "G2")]
    # Highest-divisibility commodity G1 dominates pure multiway mediation
    assert rep.mediation_counts["G1"] > rep.mediation_counts["G2"]
    assert rep.mediation_counts["G1"] > rep.mediation_counts["G3"]


def test_wolfram_multitoken_hub_absorption_proposition():
    """Extended Hub Absorption Property: M(G2) == 0 strictly across ALL multi-token rational ratios."""
    spec = MultiTokenSpec(num_goods=3, harvests=(3, 2, 1), market_edges=star_hub_market(3, hub=0))
    res = evolve_multitoken_exact(spec, steps=3, max_states_per_step=50, random_seed=42)
    rep = analyze_multitoken_result(res, spec)

    assert rep.num_trade_events > 50
    assert rep.mediation_counts["G2"] == 0
    assert rep.mediation_counts["G1"] > 0 and rep.mediation_counts["G3"] > 0


def test_wolfram_multitoken_symmetric_harvests_control():
    """With symmetric harvests y=(2,2,2) and symmetric rules, multiway mediation is balanced."""
    spec = MultiTokenSpec(num_goods=3, harvests=(2, 2, 2))
    res = evolve_multitoken_exact(spec, steps=3, max_states_per_step=0)
    rep = analyze_multitoken_result(res, spec)

    assert rep.num_trade_events > 0
    assert rep.mediation_counts["G1"] == rep.mediation_counts["G2"] == rep.mediation_counts["G3"]
    assert rep.mediation_entropy_norm > 0.9999


def test_wolfram_k6_budget_sensitivity_runs_cleanly():
    """Budget sensitivity check confirms pruning share remains dominant across budgets."""
    rows = run_k6_budget_sensitivity(budgets=(180, 360), seeds=[1, 2, 3, 4])
    assert len(rows) == 2
    for r in rows:
        assert r["null_branch"] < r["unpruned_branch"]
        assert r["pruning_share_pct"] > 50.0
