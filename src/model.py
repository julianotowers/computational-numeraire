"""Hypergraph rewriting model for the KxK Kiyotaki-Wright pure-barter cycle.

Encoding uses disjoint hyperedge arities so every structural role is purely
relational and rules never match across roles:
  - arity 2: [a, b]                 directed market access (a can trade with b)
  - arity 3: [a, g, a]              inventory possession (agent a holds good g)
  - arity 4: [a, w, p, a]           agent type (wants good w, produces good p)
  - arity 5: [g1, g2, g1, g2, g1]   explicit good inequality (g1 != g2)
  - arity 6: [g, x, x, x, x, x]     identity anchors (invisible to rules,
                                    prevent Full canonicalization from permuting
                                    distinct good labels)
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import hgevolve as hg


@dataclass(frozen=True)
class BarterSpec:
    """Configuration of a K-good, K-agent Kiyotaki-Wright barter economy."""

    num_goods: int = 3
    market_edges: tuple[tuple[int, int], ...] | None = None

    def good_ids(self) -> list[int]:
        return [10 * (i + 1) for i in range(self.num_goods)]

    def agent_ids(self) -> list[int]:
        return [i + 1 for i in range(self.num_goods)]

    def build_initial_hypergraph(self) -> list[list[int]]:
        """Build the initial pure-barter hypergraph with no double coincidence."""
        k = self.num_goods
        if k < 3:
            raise ValueError("Kiyotaki-Wright cycle requires at least 3 goods/agents")

        agents = self.agent_ids()
        goods = self.good_ids()

        if self.market_edges is None:
            market = [
                [agents[i], agents[j]]
                for i in range(k)
                for j in range(k)
                if i != j
            ]
        else:
            market = [[agents[i], agents[j]] for i, j in self.market_edges]

        # Agent i initially holds good i, produces good i, and wants good (i + 1) % k
        possessions = [[agents[i], goods[i], agents[i]] for i in range(k)]
        specs = [
            [agents[i], goods[(i + 1) % k], goods[i], agents[i]]
            for i in range(k)
        ]

        distinct_goods = [
            [x, y, x, y, x] for x in goods for y in goods if x != y
        ]

        # Arity-6 anchors: good i gets (i + 1) unique auxiliary vertices
        anchors: list[list[int]] = []
        aux = 1000
        for idx, g in enumerate(goods):
            for _ in range(idx + 1):
                anchors.append([g, aux, aux, aux, aux, aux])
                aux += 1

        return market + possessions + specs + distinct_goods + anchors


def build_barter_rules() -> list[tuple[list[list[str]], list[list[str]]]]:
    """Return [rule_consume, rule_trade] with zero monetary bias.

    Rule 0 (consume + replenish):
      An agent holding the good it wants consumes it and produces its specialty good.
    Rule 1 (unilateral-want bilateral barter):
      Connected agents a and b swap distinct goods g1 != g2 when a wants g2.
      Covers both double coincidence (b also wants g1) and indirect mediation
      (b accepts g1 as a medium of exchange even though b does not want g1).
    """
    rule_consume = (
        [["a", "w", "a"], ["a", "w", "p", "a"]],
        [["a", "p", "a"], ["a", "w", "p", "a"]],
    )
    rule_trade = (
        [
            ["a", "b"],
            ["a", "g1", "a"],
            ["b", "g2", "b"],
            ["a", "g2", "pa", "a"],
            ["g1", "g2", "g1", "g2", "g1"],
        ],
        [
            ["a", "b"],
            ["a", "g2", "a"],
            ["b", "g1", "b"],
            ["a", "g2", "pa", "a"],
            ["g1", "g2", "g1", "g2", "g1"],
        ],
    )
    return [rule_consume, rule_trade]


def decode_edges(
    edge_vertices: Iterable[Sequence[int]],
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Decode raw hypergraph edge vertices into semantic maps.

    Returns (possessions, wants, produces), each mapping 'A1'..'AK' -> 'G1'..'GK'.
    Immune to internal vertex renumbering performed by hgevolve.
    """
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
            idx = g_prod[1:]
            label = f"A{idx}"
            agent_name[a] = label
            wants[label] = good_name[w]
            produces[label] = g_prod

    possessions: dict[str, str] = {}
    for e in verts:
        if len(e) == 3:
            a, g, _ = e
            possessions[agent_name[a]] = good_name[g]

    return possessions, wants, produces


def decode_state(
    state_edge_list: Iterable[tuple[int, Sequence[int]]],
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Decode an hgevolve state's EdgeLists entry [(edge_id, vertex_array), ...]."""
    return decode_edges(v.tolist() if hasattr(v, "tolist") else v for _, v in state_edge_list)


def evolve_exact(
    spec: BarterSpec,
    steps: int,
    *,
    canonicalize_states: str = "Full",
    explore_from_canonical_states_only: bool = True,
    branchial_step: str | int = "all",
    max_states_per_step: int = 0,
    random_seed: int = 42,
) -> hg.Result:
    """Run exact multiway hypergraph evolution for the barter economy."""
    rules = build_barter_rules()
    initial = spec.build_initial_hypergraph()
    options: dict[str, object] = {
        "canonicalize_states": canonicalize_states,
        "explore_from_canonical_states_only": explore_from_canonical_states_only,
        "branchial_step": branchial_step,
        "data": [
            "states",
            "events",
            "causal_edges",
            "branchial_edges",
            "global_edges",
            "num_states",
            "num_events",
            "num_causal_edges",
            "num_branchial_edges",
        ],
    }
    if max_states_per_step > 0:
        options["max_states_per_step"] = max_states_per_step
        options["random_seed"] = random_seed
    return hg.evolve(rules, initial, steps, **options)


def evolve_bounded_observer(
    spec: BarterSpec,
    steps: int,
    transition_cost: Callable[[list[list[int]], list[list[int]]], float],
    *,
    search_budget: int = 300,
    canonicalize_states: str = "None",
    branchial_step: str | int = "all",
    random_seed: int = 42,
) -> hg.Result:
    """Run BestFirst evolution guided by a computationally bounded observer cost.

    Uses canonicalize_states='None' by default so recurring production-consumption
    cycles remain open temporal trajectories instead of halting after visiting each
    canonical quotient state once.
    """
    rules = build_barter_rules()
    initial = spec.build_initial_hypergraph()
    return hg.evolve(
        rules,
        initial,
        steps,
        canonicalize_states=canonicalize_states,
        branchial_step=branchial_step,
        search="BestFirst",
        search_budget=search_budget,
        transition_cost=transition_cost,
        random_seed=random_seed,
        data=[
            "states",
            "events",
            "causal_edges",
            "branchial_edges",
            "global_edges",
            "num_states",
            "num_events",
            "num_causal_edges",
            "num_branchial_edges",
        ],
    )
