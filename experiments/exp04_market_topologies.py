"""Experiment 04: Market Topologies — Hub Absorption Law, Rings, and Two-Cluster Bridge Currencies.

Tests how pure network topology (with ZERO exogenous storage-cost asymmetry) shapes
monetary emergence, branchial divergence, and regional vs bridge currencies:
  Part 1: Star/Hub topology across K = 3, 4, 5, 6 (exact multiway / capped exact) —
          verifies whether the Hub Absorption Law (the good wanted by the hub drops
          to 0% mediation) generalizes to arbitrary K.
  Part 2: K = 6 topology comparison (Complete vs Star-Hub vs Ring vs Two-Cluster Bridge)
          under the endogenous compression observer (lambda = 8.0) and exact evolution,
          measuring regional vs cross-bridge currency emergence.
"""

from __future__ import annotations

import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.adaptive import run_adaptive_compression_observer
from src.model import BarterSpec, decode_state, evolve_exact
from src.observer import analyze_evolution
from src.topologies import (
    complete_market,
    ring_market,
    star_hub_market,
    two_cluster_bridge_market,
)


def analyze_cluster_flows(
    spec: BarterSpec,
    steps: int,
    cluster_a: set[str],
    cluster_b: set[str],
    max_states_per_step: int = 300,
) -> dict[str, Counter[str]]:
    """Classify mediation events by region: inside Cluster A, inside Cluster B, or across the bridge."""
    res = evolve_exact(spec, steps=steps, max_states_per_step=max_states_per_step)
    cid_to_poss: dict[int, dict[str, str]] = {}
    wants_map: dict[str, str] = {}
    for i in range(len(res.states)):
        cid = int(res.states.canonical_id[i])
        if cid not in cid_to_poss:
            poss, wants, _ = decode_state(res.states.edges[i])
            cid_to_poss[cid] = poss
            wants_map = wants

    flows: dict[str, Counter[str]] = {
        "cluster_a": Counter(),
        "cluster_b": Counter(),
        "bridge": Counter(),
    }
    for ridx, cin, cout in zip(
        res.events.rule_index,
        res.events.canonical_input_state,
        res.events.canonical_output_state,
    ):
        if int(ridx) != 1:
            continue
        p_in = cid_to_poss[int(cin)]
        p_out = cid_to_poss[int(cout)]
        changed = [a for a in p_in if p_in[a] != p_out[a]]
        if len(changed) != 2:
            continue
        a, b = changed
        if a in cluster_a and b in cluster_a:
            zone = "cluster_a"
        elif a in cluster_b and b in cluster_b:
            zone = "cluster_b"
        else:
            zone = "bridge"
        if wants_map[a] != p_out[a]:
            flows[zone][p_out[a]] += 1
        if wants_map[b] != p_out[b]:
            flows[zone][p_out[b]] += 1
    return flows


def main() -> None:
    print("=" * 98)
    print("EXP 04 PART 1 — HUB ABSORPTION LAW ACROSS K = 3, 4, 5, 6 (A1 HUB PRODUCES G1, WANTS G2)")
    print("=" * 98)
    print(
        f"{'K':>2} | {'Steps':>5} | {'Time':>6} | {'States':>6} | {'Events':>6} | "
        f"{'Branch':>6} | {'G2 Med%':>7} | {'H_med':>6} | {'Top mediators'}"
    )
    print("-" * 98)

    for k, steps, cap in ((3, 8, 0), (4, 7, 250), (5, 7, 250), (6, 7, 250)):
        spec = BarterSpec(num_goods=k, market_edges=star_hub_market(k, hub=0))
        t0 = time.perf_counter()
        res = evolve_exact(spec, steps=steps, max_states_per_step=cap)
        dt = time.perf_counter() - t0
        rep = analyze_evolution(res)
        top = ", ".join(
            f"{g}:{rep.mediation_shares[g]*100:.1f}%"
            for g, _ in sorted(rep.mediation_shares.items(), key=lambda kv: -kv[1])[:4]
        )
        print(
            f"{k:2d} | {steps:5d} | {dt:5.2f}s | {rep.num_canonical_states:6d} | "
            f"{rep.num_events:6d} | {rep.num_branchial_edges:6d} | "
            f"{rep.mediation_shares['G2']*100:6.1f}% | {rep.mediation_entropy_norm:6.3f} | {top}"
        )

    print()
    print("=" * 98)
    print("EXP 04 PART 2 — K=6 TOPOLOGY COMPARISON UNDER ENDOGENOUS COMPRESSION OBSERVER (lambda=8, 8 SEEDS)")
    print("=" * 98)
    topos = {
        "Complete (K6)": complete_market(6),
        "Star Hub (A1)": star_hub_market(6, hub=0),
        "Ring (C6)": ring_market(6),
        "2-Cluster (misalign)": two_cluster_bridge_market((0, 1, 2), (3, 4, 5), (0, 3)),
        "2-Cluster (trade)": tuple(
            sorted(
                set(two_cluster_bridge_market((0, 1, 2), (3, 4, 5), (2, 3)))
                | {(5, 0), (0, 5)}
            )
        ),
    }
    print(
        f"{'Topology':<20} | {'Time':>6} | {'Late H':>6} | {'Late Dom%':>9} | "
        f"{'Late Cov%':>9} | {'Late MDL':>9} | {'Winners across 8 seeds'}"
    )
    print("-" * 98)
    for name, edges in topos.items():
        spec = BarterSpec(num_goods=6, market_edges=edges)
        t0 = time.perf_counter()
        runs = [
            run_adaptive_compression_observer(
                spec,
                compression_pressure=8.0,
                epochs=10,
                epoch_steps=5,
                epoch_budget=35,
                memory_decay=0.60,
                seed=s,
            )
            for s in range(1, 9)
        ]
        dt = time.perf_counter() - t0
        mean_h = statistics.mean(r.late_mediation_entropy_norm for r in runs)
        mean_dom = statistics.mean(r.late_dominant_share for r in runs) * 100.0
        mean_cov = statistics.mean(r.late_best_pivot.star_coverage for r in runs) * 100.0
        mean_mdl = statistics.mean(r.late_best_pivot.compression_gain_bits for r in runs)
        winners = dict(sorted(Counter(r.late_dominant_good for r in runs).items()))
        print(
            f"{name:<20} | {dt:5.2f}s | {mean_h:6.3f} | {mean_dom:8.1f}% | "
            f"{mean_cov:8.1f}% | {mean_mdl:+8.2f}b | {winners}"
        )

    print()
    print("=" * 98)
    print("EXP 04 PART 3 — REGIONAL VS BRIDGE MEDIATION IN TWO-CLUSTER K=6")
    print("=" * 98)
    bridge_variants = {
        "Misaligned bridge (A1-A4)": two_cluster_bridge_market((0, 1, 2), (3, 4, 5), (0, 3)),
        "Trade-aligned bridges (A3-A4, A6-A1)": tuple(
            sorted(
                set(two_cluster_bridge_market((0, 1, 2), (3, 4, 5), (2, 3)))
                | {(5, 0), (0, 5)}
            )
        ),
    }
    for label, edges in bridge_variants.items():
        print(f"\n[{label}]")
        spec_bridge = BarterSpec(num_goods=6, market_edges=edges)
        flows = analyze_cluster_flows(
            spec_bridge,
            steps=7,
            cluster_a={"A1", "A2", "A3"},
            cluster_b={"A4", "A5", "A6"},
            max_states_per_step=300,
        )
        for zone in ("cluster_a", "bridge", "cluster_b"):
            cnt = dict(sorted(flows[zone].items()))
            tot = sum(cnt.values())
            shares = {g: f"{v/tot*100:.1f}%" for g, v in cnt.items()} if tot > 0 else {}
            print(f"  {zone:<10} (n={tot:4d}): counts={cnt} | shares={shares}")


if __name__ == "__main__":
    main()
