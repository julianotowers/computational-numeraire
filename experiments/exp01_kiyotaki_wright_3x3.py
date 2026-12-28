"""Experiment 01: Minimal 3x3 Kiyotaki-Wright Pure-Barter Cycle in hgevolve.

Runs three controlled experiments on the 3-agent, 3-good cycle (no money built in):
  A) Exact symmetric multiway evolution (6, 8, 10 steps): zero-bias verification,
     complete canonical state space, shortest full-consumption cycle, MDL baseline.
  B) Bounded-observer BestFirst with Kiyotaki-Wright storage-cost asymmetry on G1:
     tests emergence of G1 as dominant medium of exchange and MDL pivot gain.
  C) Pure topological hub asymmetry (no storage cost difference; A1 is a market hub
     while A2 and A3 cannot meet directly): tests whether graph topology alone
     induces monetary emergence and MDL compression in the exact multiway graph.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model import BarterSpec, evolve_bounded_observer, evolve_exact
from src.observer import EvolutionReport, analyze_evolution, make_kiyotaki_wright_cost_fn


def print_report(title: str, report: EvolutionReport, elapsed_s: float) -> None:
    print("=" * 78)
    print(f"{title}  ({elapsed_s:.3f}s)")
    print("-" * 78)
    print(
        f"States: {report.num_canonical_states} "
        f"(distinct possession configs: {len(report.reachable_possessions)}/{report.num_goods ** report.num_goods})"
        f" | Events: {report.num_events} "
        f"(consume={report.num_consume_events}, trade={report.num_trade_events})"
    )
    print(
        f"Trades breakdown: double_coincidence={report.num_double_coincidence}, "
        f"mediated={report.num_mediated_trades}"
    )
    print(
        f"Wolfram graph:    causal_edges={report.num_causal_edges}, "
        f"branchial_edges={report.num_branchial_edges}"
    )
    if report.unreachable_possessions:
        unreach_str = [dict(cfg) for cfg in report.unreachable_possessions]
        print(f"Unreachable cfg:  {unreach_str}")
    print(
        f"Min full cycle:   {report.min_full_cycle_steps} steps "
        f"| mediators on shortest cycles: {report.min_full_cycle_mediators}"
    )
    shares_fmt = ", ".join(
        f"{g}={report.mediation_counts[g]} ({report.mediation_shares[g]*100:.1f}%)"
        for g in sorted(report.mediation_counts)
    )
    print(f"Mediation share:  {shares_fmt}")
    print(f"Mediation H_norm: {report.mediation_entropy_norm:.4f}  (1.0=symmetric, 0.0=single money)")
    print(f"Trade pairs:      {report.trade_pair_counts}")
    print(f"MDL bilateral:    {report.bilateral_mdl_bits:.2f} bits")
    for g in sorted(report.pivot_mdl):
        p = report.pivot_mdl[g]
        print(
            f"  Pivot {g}: coverage={p.star_coverage*100:5.1f}%, "
            f"off_star={p.non_pivot_trades:4d}, "
            f"total={p.total_bits:8.2f} bits, "
            f"gain={p.compression_gain_bits:+8.2f} bits"
        )


def main() -> None:
    spec_sym = BarterSpec(num_goods=3)

    # A) Exact symmetric multiway evolution (6, 8, 10 steps)
    for steps in (6, 8, 10):
        t0 = time.perf_counter()
        res = evolve_exact(spec_sym, steps=steps)
        dt = time.perf_counter() - t0
        rep = analyze_evolution(res)
        print_report(f"A) EXACT SYMMETRIC 3x3 MULTIWAY (steps={steps})", rep, dt)

    # B) Bounded observer BestFirst with small Kiyotaki-Wright storage asymmetry on G1
    cost_kw = make_kiyotaki_wright_cost_fn(
        storage_costs={"G1": 0.05, "G2": 0.50, "G3": 0.50},
        consume_cost=0.05,
        base_trade_cost=0.50,
        multi_mediator_penalty=0.5,
    )
    t0 = time.perf_counter()
    res_kw = evolve_bounded_observer(spec_sym, steps=10, transition_cost=cost_kw, search_budget=200)
    dt = time.perf_counter() - t0
    rep_kw = analyze_evolution(res_kw)
    print_report("B) BOUNDED OBSERVER BestFirst (G1 low storage cost + compression, budget=200)", rep_kw, dt)

    # B2) Tighter storage gap (pure single-money regime)
    cost_kw_strong = make_kiyotaki_wright_cost_fn(
        storage_costs={"G1": 0.05, "G2": 1.50, "G3": 1.50},
        consume_cost=0.05,
        base_trade_cost=0.50,
        multi_mediator_penalty=0.5,
    )
    t0 = time.perf_counter()
    res_kw_strong = evolve_bounded_observer(spec_sym, steps=10, transition_cost=cost_kw_strong, search_budget=50)
    dt = time.perf_counter() - t0
    rep_kw_strong = analyze_evolution(res_kw_strong)
    print_report("B2) BOUNDED OBSERVER BestFirst (strong G1 liquidity edge, budget=50)", rep_kw_strong, dt)

    # C) Pure topological asymmetry: A1 is the hub (A2 and A3 cannot meet directly), exact multiway
    # Agents indices: 0=A1 (produces G1), 1=A2 (produces G2), 2=A3 (produces G3)
    hub_market = ((0, 1), (1, 0), (0, 2), (2, 0))
    spec_hub = BarterSpec(num_goods=3, market_edges=hub_market)
    t0 = time.perf_counter()
    res_hub = evolve_exact(spec_hub, steps=10)
    dt = time.perf_counter() - t0
    rep_hub = analyze_evolution(res_hub)
    print_report("C) EXACT MULTIWAY WITH PURE TOPOLOGY HUB (A1 hub, no cost bias, steps=10)", rep_hub, dt)


if __name__ == "__main__":
    main()
