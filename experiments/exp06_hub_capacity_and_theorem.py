"""Experiment 06: Hub Absorption Theorem Verification & Multi-Unit Hub Inventory (C(h) = 1 vs 2).

Theorem (Hub Absorption Law):
  In any K-agent (K >= 3) star market centered at hub h under unilateral-want barter
  with distinct goods (g1 != g2), if good g_w is uniquely wanted by h (w(h) = g_w and
  w(v) != g_w for every leaf v != h), then g_w has STRICTLY ZERO mediation events for
  every K >= 3, every evolution horizon T, and every inventory capacity C(h) >= 1.

Proof (4 lines):
  Every trade involves the hub h and some leaf v (leaves have no edges between them):
    1. If h is the buyer (wants g_2 = g_w) and pays g_1 to leaf v, distinctness requires
       g_1 != g_2 = g_w, so leaf v never receives g_w.
    2. If leaf v is the buyer (wants g_2 = w(v) != g_w) and pays g_1 = g_w to hub h,
       then h ALSO wants g_w (double coincidence of wants), so it is not mediation.
    3. If leaf v pays g_1 != g_w to hub h, the mediator is not g_w.
  Since cases 1-3 are exhaustive regardless of C(h) >= 1, mediation(g_w) == 0. Q.E.D.

This experiment:
  Part 1: Verifies mediation(G2) == 0 numerically in hgevolve for K = 3, 4, 5, 6 with
          BOTH C(A1) = 1 and C(A1) = 2 inventory units at the hub.
  Part 2: Tests whether giving the hub C(A1) = 2 inventory capacity unlocks star-MDL
          compression (resolving whether the MDL block found in Exp 04 was caused by
          unit-inventory saturation at the hub).
"""

from __future__ import annotations

import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

import hgevolve as hg

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model import BarterSpec, build_barter_rules
from src.observer import compute_mdl_comparison
from src.topologies import star_hub_market


def decode_multiset_edges(
    edge_vertices: Iterable[Sequence[int]],
) -> tuple[dict[str, Counter[str]], dict[str, str], dict[str, str]]:
    """Decode hypergraph edges allowing multi-unit inventories per agent."""
    verts = [list(e) for e in edge_vertices]
    anchor_deg = Counter(e[0] for e in verts if len(e) == 6)
    good_name = {v: f"G{deg}" for v, deg in anchor_deg.items()}

    agent_name: dict[int, str] = {}
    wants: dict[str, str] = {}
    produces: dict[str, str] = {}
    for e in verts:
        if len(e) == 4:
            a, w, p, _ = e
            g_prod = good_name[p]
            label = f"A{g_prod[1:]}"
            agent_name[a] = label
            wants[label] = good_name[w]
            produces[label] = g_prod

    inventories: dict[str, Counter[str]] = {label: Counter() for label in wants}
    for e in verts:
        if len(e) == 3:
            a, g, _ = e
            inventories[agent_name[a]][good_name[g]] += 1

    return inventories, wants, produces


def build_hub_capacity_initial(k: int, hub_capacity: int) -> list[list[int]]:
    """Build star-hub KxK initial hypergraph where hub A1 holds `hub_capacity` units of G1."""
    spec = BarterSpec(num_goods=k, market_edges=star_hub_market(k, hub=0))
    edges = spec.build_initial_hypergraph()
    hub_agent = spec.agent_ids()[0]
    hub_good = spec.good_ids()[0]
    for _ in range(hub_capacity - 1):
        edges.append([hub_agent, hub_good, hub_agent])
    return edges


def analyze_multiset_result(res: hg.Result, k: int) -> dict[str, object]:
    """Extract mediation counts, H_norm, trade pairs, and MDL for multi-unit inventories."""
    cid_inv: dict[int, dict[str, Counter[str]]] = {}
    wants_map: dict[str, str] = {}
    for i in range(len(res.states)):
        cid = int(res.states.canonical_id[i])
        if cid not in cid_inv:
            verts = [v.tolist() for _, v in res.states.edges[i]]
            inv, wants, _ = decode_multiset_edges(verts)
            cid_inv[cid] = inv
            wants_map = wants

    goods = [f"G{i + 1}" for i in range(k)]
    agents = sorted(wants_map.keys())
    med_counts: Counter[str] = Counter({g: 0 for g in goods})
    pair_counts: Counter[tuple[str, str]] = Counter()
    trades = 0
    consumes = 0

    for ridx, cin, cout in zip(
        res.events.rule_index,
        res.events.canonical_input_state,
        res.events.canonical_output_state,
    ):
        r = int(ridx)
        if r == 0:
            consumes += 1
        elif r == 1:
            trades += 1
            inv_in = cid_inv[int(cin)]
            inv_out = cid_inv[int(cout)]
            changed = [a for a in agents if inv_in[a] != inv_out[a]]
            if len(changed) != 2:
                continue
            a, b = changed
            ga_new = next(iter((inv_out[a] - inv_in[a]).elements()))
            gb_new = next(iter((inv_out[b] - inv_in[b]).elements()))
            pair = (ga_new, gb_new) if ga_new < gb_new else (gb_new, ga_new)
            pair_counts[pair] += 1
            if wants_map[a] != ga_new:
                med_counts[ga_new] += 1
            if wants_map[b] != gb_new:
                med_counts[gb_new] += 1

    tot_med = sum(med_counts.values())
    h_norm = 0.0
    if tot_med > 0:
        h = -sum((c / tot_med) * math.log2(c / tot_med) for c in med_counts.values() if c > 0)
        h_norm = h / math.log2(k)
    bilateral, pivots = compute_mdl_comparison(goods, pair_counts)
    best_pivot = min(pivots.values(), key=lambda p: p.total_bits)
    return {
        "states": int(res.num_states),
        "events": int(res.num_events),
        "trades": trades,
        "consumes": consumes,
        "branchial": int(res.num_branchial_edges),
        "med_counts": dict(sorted(med_counts.items())),
        "g2_med": med_counts["G2"],
        "h_norm": h_norm,
        "bilateral": bilateral,
        "best_pivot": best_pivot,
        "pivots": pivots,
    }


def make_multiset_kw_cost(storage_costs: dict[str, float]):
    def cost(parent_edges: list[list[int]], child_edges: list[list[int]]) -> float:
        inv_in, wants, _ = decode_multiset_edges(parent_edges)
        inv_out, _, _ = decode_multiset_edges(child_edges)
        changed = [a for a in inv_in if inv_in[a] != inv_out[a]]
        if len(changed) == 1:
            return 0.05
        c = 0.50
        for a in changed:
            gained = list((inv_out[a] - inv_in[a]).elements())
            for g in gained:
                if wants[a] != g:
                    c += storage_costs.get(g, 0.0)
        return c

    return cost


def main() -> None:
    rules = build_barter_rules()

    print("=" * 102)
    print("EXP 06 PART 1 — HUB ABSORPTION THEOREM CHECK: C(A1)=1 vs C(A1)=2 (EXACT/CAPPED MULTIWAY)")
    print("=" * 102)
    print(
        f"{'K':>2} | {'C(A1)':>5} | {'Time':>6} | {'Events':>6} | {'Trades':>6} | "
        f"{'G2 Med':>6} | {'H_med':>6} | {'Mediation counts'}"
    )
    print("-" * 102)
    for k in (3, 4, 5, 6):
        for cap_hub in (1, 2):
            init = build_hub_capacity_initial(k, cap_hub)
            t0 = time.perf_counter()
            res = hg.evolve(
                rules,
                init,
                6,
                canonicalize_states="Full",
                max_states_per_step=200,
                branchial_step="all",
                data=["states", "events", "num_states", "num_events", "num_branchial_edges"],
            )
            dt = time.perf_counter() - t0
            info = analyze_multiset_result(res, k)
            print(
                f"{k:2d} | {cap_hub:5d} | {dt:5.2f}s | {info['events']:6d} | {info['trades']:6d} | "
                f"{info['g2_med']:6d} | {info['h_norm']:6.3f} | {info['med_counts']}"
            )

    print()
    print("=" * 102)
    print("EXP 06 PART 2 — DOES HUB CAPACITY C(A1)=2 UNLOCK STAR-MDL COMPRESSION? (BestFirst, G1 low cost)")
    print("=" * 102)
    print(
        f"{'K':>2} | {'C(A1)':>5} | {'Trades':>6} | {'G2 Med':>6} | {'G1 Med%':>7} | "
        f"{'H_med':>6} | {'G1 Cov%':>7} | {'G1 MDL Gain':>11} | {'Best Pivot'}"
    )
    print("-" * 102)
    for k in (4, 5, 6):
        costs = {f"G{i + 1}": (0.05 if i == 0 else 1.20) for i in range(k)}
        cost_fn = make_multiset_kw_cost(costs)
        for cap_hub in (1, 2):
            init = build_hub_capacity_initial(k, cap_hub)
            res = hg.evolve(
                rules,
                init,
                14,
                canonicalize_states="None",
                branchial_step="all",
                search="BestFirst",
                search_budget=220,
                transition_cost=cost_fn,
                random_seed=42,
                data=["states", "events", "num_states", "num_events", "num_branchial_edges"],
            )
            info = analyze_multiset_result(res, k)
            med_tot = sum(info["med_counts"].values())
            g1_pct = (info["med_counts"]["G1"] / med_tot * 100.0) if med_tot > 0 else 0.0
            p1 = info["pivots"]["G1"]
            bp = info["best_pivot"]
            print(
                f"{k:2d} | {cap_hub:5d} | {info['trades']:6d} | {info['g2_med']:6d} | {g1_pct:6.1f}% | "
                f"{info['h_norm']:6.3f} | {p1.star_coverage*100:6.1f}% | {p1.compression_gain_bits:+10.2f}b | "
                f"{bp.pivot} ({bp.compression_gain_bits:+.2f}b)"
            )


if __name__ == "__main__":
    main()
