"""Multi-token rational-ratio hypergraph rewriting economy in hgevolve (Wolfram Edition).

Extends the disjoint-arity relational encoding from 1:1 unit barter to discrete multi-token
portfolios (multisets of arity-3 hyperedges) with endogenous rational exchange ratios
q_pay : q_want in {(1,1), (2,1), (1,2), (3,1), (1,3), (3,2), (2,3)} and heterogeneous
physical harvests y_k in {1, 2, 3}:

  - arity 2: [a, b]                     directed market-access edge
  - arity 3: [a, g, a]                  one discrete physical token of good g held by agent a
  - arity 4: [a, w, w, a]               uniform agent consumption desire (wants good w)
  - arity 5: [g1, g2, g1, g2, g1]       explicit good distinctness (g1 != g2)
  - arity 6: [g, x, x, x, x, x]         good identity anchors (multiplicity i+1, invisible to rules)
  - arity 7: [a, w, p, a, a, a, a]      consumption rule anchor: consuming w harvests 1 token of p
  - arity 8: [a, w, p, p, a, a, a, a]   consumption rule anchor: consuming w harvests 2 tokens of p
  - arity 9: [a, w, p, p, p, a, a, a, a] consumption rule anchor: consuming w harvests 3 tokens of p

Every trade rewrite event in hgevolve natively realizes a discrete rational exchange ratio
p = q_pay / q_want, enabling direct evaluation of:
  1. Extended Hub Absorption Property (Proposition 1) under arbitrary multi-token ratios.
  2. Exact Kraft-valid KT + prequential Student-t MDL directly on hgevolve multiway events.
  3. Genuine paired-replicate branchial null decomposition (random derangements) and
     search-budget sensitivity (budget in {180, 360, 600}) to separate structural effects
     from BestFirst truncation.
"""

from __future__ import annotations

import itertools
import math
import statistics
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Sequence

import hgevolve as hg

from .mdl_exact import UnifiedMDL, compute_exact_unified_mdl
from .topologies import complete_market, star_hub_market
from .wolfram_null import (
    decompose_branchial_drop,
    paired_t_and_perm_test,
    run_branchial_null_comparison,
)

DEFAULT_RATIOS: tuple[tuple[int, int], ...] = (
    (1, 1),
    (2, 1),
    (1, 2),
    (3, 1),
    (1, 3),
    (3, 2),
    (2, 3),
)


@dataclass(frozen=True)
class MultiTokenSpec:
    """Configuration for a K-good multi-token rational-ratio barter hypergraph."""

    num_goods: int = 3
    harvests: tuple[int, ...] = (3, 2, 1)  # physical tokens produced per harvest (scarcity!)
    market_edges: tuple[tuple[int, int], ...] | None = None
    ratios: tuple[tuple[int, int], ...] = DEFAULT_RATIOS

    def build_initial_hypergraph(self) -> list[list[int]]:
        k = self.num_goods
        if len(self.harvests) != k:
            raise ValueError(f"Expected {k} harvest values, got {len(self.harvests)}")
        if any(y not in (1, 2, 3) for y in self.harvests):
            raise ValueError("Supported harvest multiplicities are {1, 2, 3}")

        agents = [i + 1 for i in range(k)]
        goods = [10 * (i + 1) for i in range(k)]

        edges_m = complete_market(k) if self.market_edges is None else self.market_edges
        market = [[agents[i], agents[j]] for i, j in edges_m]

        # Initial token multisets: agent i starts with y_i physical tokens of G_i
        tokens: list[list[int]] = []
        wants_edges: list[list[int]] = []
        harvest_edges: list[list[int]] = []
        for i in range(k):
            a = agents[i]
            g_prod = goods[i]
            g_want = goods[(i + 1) % k]
            y = self.harvests[i]
            for _ in range(y):
                tokens.append([a, g_prod, a])
            wants_edges.append([a, g_want, g_want, a])
            if y == 1:
                harvest_edges.append([a, g_want, g_prod, a, a, a, a])
            elif y == 2:
                harvest_edges.append([a, g_want, g_prod, g_prod, a, a, a, a])
            else:
                harvest_edges.append([a, g_want, g_prod, g_prod, g_prod, a, a, a, a])

        distinct_goods = [[x, y, x, y, x] for x in goods for y in goods if x != y]

        anchors: list[list[int]] = []
        aux = 1000
        for idx, g in enumerate(goods):
            for _ in range(idx + 1):
                anchors.append([g, aux, aux, aux, aux, aux])
                aux += 1

        return market + tokens + wants_edges + harvest_edges + distinct_goods + anchors


def build_multitoken_rules(
    ratios: Sequence[tuple[int, int]] = DEFAULT_RATIOS,
) -> list[tuple[list[list[str]], list[list[str]]]]:
    """Return [consume_y1, consume_y2, consume_y3, trade_r0, trade_r1, ...] rules.

    All trade rules are 100% good-symmetric: buyer `a` (wanting `g2`) exchanges `q_pay`
    tokens of `g1` for `q_want` tokens of `g2` held by seller `b`, for g1 != g2.
    """
    rule_c1 = (
        [["a", "w", "a"], ["a", "w", "p", "a", "a", "a", "a"]],
        [["a", "p", "a"], ["a", "w", "p", "a", "a", "a", "a"]],
    )
    rule_c2 = (
        [["a", "w", "a"], ["a", "w", "p", "p", "a", "a", "a", "a"]],
        [["a", "p", "a"], ["a", "p", "a"], ["a", "w", "p", "p", "a", "a", "a", "a"]],
    )
    rule_c3 = (
        [["a", "w", "a"], ["a", "w", "p", "p", "p", "a", "a", "a", "a"]],
        [
            ["a", "p", "a"],
            ["a", "p", "a"],
            ["a", "p", "a"],
            ["a", "w", "p", "p", "p", "a", "a", "a", "a"],
        ],
    )
    rules: list[tuple[list[list[str]], list[list[str]]]] = [rule_c1, rule_c2, rule_c3]

    for q_pay, q_want in ratios:
        lhs = (
            [["a", "b"]]
            + [["a", "g1", "a"] for _ in range(q_pay)]
            + [["b", "g2", "b"] for _ in range(q_want)]
            + [["a", "g2", "g2", "a"], ["g1", "g2", "g1", "g2", "g1"]]
        )
        rhs = (
            [["a", "b"]]
            + [["a", "g2", "a"] for _ in range(q_want)]
            + [["b", "g1", "b"] for _ in range(q_pay)]
            + [["a", "g2", "g2", "a"], ["g1", "g2", "g1", "g2", "g1"]]
        )
        rules.append((lhs, rhs))

    return rules


def decode_multitoken_edges(
    edge_vertices: Iterable[Sequence[int]],
) -> tuple[dict[str, Counter[str]], dict[str, str], dict[str, str]]:
    """Decode multi-token hypergraph edges into (inventories, wants, produces)."""
    verts = [list(e) for e in edge_vertices]
    anchor_deg = Counter(e[0] for e in verts if len(e) == 6)
    good_name = {v: f"G{deg}" for v, deg in anchor_deg.items()}

    agent_name: dict[int, str] = {}
    wants: dict[str, str] = {}
    produces: dict[str, str] = {}
    for e in verts:
        if len(e) in (7, 8, 9):
            a, w, p = e[0], e[1], e[2]
            gp = good_name[p]
            lbl = f"A{gp[1:]}"
            agent_name[a] = lbl
            wants[lbl] = good_name[w]
            produces[lbl] = gp

    inv: dict[str, Counter[str]] = {lbl: Counter() for lbl in wants}
    for e in verts:
        if len(e) == 3:
            a, g, _ = e
            inv[agent_name[a]][good_name[g]] += 1

    return inv, wants, produces


@dataclass(frozen=True)
class MultiTokenReport:
    num_goods: int
    num_states: int
    num_events: int
    num_consume_events: int
    num_trade_events: int
    num_causal_edges: int
    num_branchial_edges: int
    branchial_density: float
    causal_density: float
    mediation_counts: dict[str, int]
    mediation_entropy_norm: float
    ratio_counts: dict[str, int]
    mean_pair_log_ratios: dict[tuple[str, str], float]
    realized_kappa: float
    best_unified_mdl: UnifiedMDL


def analyze_multitoken_result(res: hg.Result, spec: MultiTokenSpec) -> MultiTokenReport:
    """Extract multi-token rational exchange ratios, mediation counts, kappa, and exact MDL."""
    cid_inv: dict[int, dict[str, Counter[str]]] = {}
    wants_map: dict[str, str] = {}
    for i in range(len(res.states)):
        cid = int(res.states.canonical_id[i])
        if cid not in cid_inv:
            verts = [v.tolist() for _, v in res.states.edges[i]]
            inv, wants, _ = decode_multitoken_edges(verts)
            cid_inv[cid] = inv
            wants_map = wants

    k = spec.num_goods
    goods = [f"G{i + 1}" for i in range(k)]
    agents = sorted(wants_map.keys())
    med_counts: Counter[str] = Counter({g: 0 for g in goods})
    ratio_counts: Counter[str] = Counter()
    trades_seq: list[tuple[str, str, float]] = []
    pair_r: dict[tuple[str, str], list[float]] = {}
    num_consume = 0
    num_trade = 0

    for ridx, cin, cout in zip(
        res.events.rule_index,
        res.events.canonical_input_state,
        res.events.canonical_output_state,
    ):
        r = int(ridx)
        if r < 3:
            num_consume += 1
        else:
            num_trade += 1
            q_pay, q_want = spec.ratios[r - 3]
            ratio_counts[f"{q_pay}:{q_want}"] += 1

            inv_in = cid_inv[int(cin)]
            inv_out = cid_inv[int(cout)]
            changed = [a for a in agents if inv_in[a] != inv_out[a]]
            if len(changed) != 2:
                continue
            a, b = changed
            gained_a = inv_out[a] - inv_in[a]
            gained_b = inv_out[b] - inv_in[b]
            if not gained_a or not gained_b:
                continue
            ga, qa = next(iter(gained_a.items()))
            gb, qb = next(iter(gained_b.items()))
            # Identify buyer (wants received good) and log ratio r = log(q_pay / q_want) = log(v_want / v_pay)
            if wants_map[a] == ga:
                g_want, q_w, g_pay, q_p = ga, qa, gb, qb
                if wants_map[b] != gb:
                    med_counts[gb] += 1
            else:
                g_want, q_w, g_pay, q_p = gb, qb, ga, qa
                if wants_map[a] != ga:
                    med_counts[ga] += 1

            r_val = math.log(q_p / q_w)
            trades_seq.append((g_want, g_pay, r_val))
            if g_want < g_pay:
                pair_r.setdefault((g_want, g_pay), []).append(r_val)
            else:
                pair_r.setdefault((g_pay, g_want), []).append(-r_val)

    tot_med = sum(med_counts.values())
    h_norm = 0.0
    if tot_med > 0 and k > 1:
        h = -sum((c / tot_med) * math.log2(c / tot_med) for c in med_counts.values() if c > 0)
        h_norm = h / math.log2(k)

    mean_r: dict[tuple[str, str], float] = {}
    for (x, y), vals in pair_r.items():
        mv = sum(vals) / len(vals)
        mean_r[(x, y)] = mv
        mean_r[(y, x)] = -mv

    tris = []
    for gi, gj, gk in itertools.combinations(goods, 3):
        if (gi, gj) in mean_r and (gj, gk) in mean_r and (gk, gi) in mean_r:
            tris.append(abs(mean_r[(gi, gj)] + mean_r[(gj, gk)] + mean_r[(gk, gi)]))
    kappa = (sum(tris) / len(tris)) if tris else 0.0

    umdl = compute_exact_unified_mdl(goods, trades_seq)
    best_u = min(umdl.values(), key=lambda u: u.total_star_bits)
    ev = max(1, int(res.num_events))

    return MultiTokenReport(
        num_goods=k,
        num_states=int(res.num_states),
        num_events=int(res.num_events),
        num_consume_events=num_consume,
        num_trade_events=num_trade,
        num_causal_edges=int(res.num_causal_edges),
        num_branchial_edges=int(res.num_branchial_edges),
        branchial_density=int(res.num_branchial_edges) / ev,
        causal_density=int(res.num_causal_edges) / ev,
        mediation_counts=dict(sorted(med_counts.items())),
        mediation_entropy_norm=h_norm,
        ratio_counts=dict(sorted(ratio_counts.items())),
        mean_pair_log_ratios={p: mean_r[p] for p in sorted(pair_r.keys())},
        realized_kappa=kappa,
        best_unified_mdl=best_u,
    )


def evolve_multitoken_exact(
    spec: MultiTokenSpec,
    steps: int = 4,
    *,
    max_states_per_step: int = 120,
    random_seed: int = 42,
) -> hg.Result:
    """Run canonicalized multiway evolution of the multi-token rational-ratio hypergraph."""
    rules = build_multitoken_rules(spec.ratios)
    init = spec.build_initial_hypergraph()
    opts: dict[str, object] = {
        "canonicalize_states": "Full",
        "branchial_step": "all",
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
        opts["max_states_per_step"] = max_states_per_step
        opts["random_seed"] = random_seed
    return hg.evolve(rules, init, steps, **opts)


def run_k6_budget_sensitivity(
    budgets: tuple[int, ...] = (180, 360, 600),
    *,
    seeds: list[int] | None = None,
) -> list[dict]:
    """Test whether K=6 non-significance in branchial null test is search-budget truncation."""
    if seeds is None:
        seeds = list(range(1, 21))
    out = []
    for b in budgets:
        res = run_branchial_null_comparison(num_goods=6, steps=12, search_budget=b, seeds=seeds)
        unpr_b = [r.branchial_density for r in res["unpruned_baseline"]]
        null_b = [r.branchial_density for r in res["random_pruning_null"]]
        mon_b = [r.branchial_density for r in res["monetary_pivot"]]
        null_c = [r.consume_fraction * 100 for r in res["random_pruning_null"]]
        mon_c = [r.consume_fraction * 100 for r in res["monetary_pivot"]]
        tb, _, pb = paired_t_and_perm_test(mon_b, null_b)
        tc, _, pc = paired_t_and_perm_test(mon_c, null_c)
        dec = decompose_branchial_drop(
            statistics.mean(unpr_b), statistics.mean(null_b), statistics.mean(mon_b)
        )
        out.append(
            {
                "budget": b,
                "n_seeds": len(seeds),
                "unpruned_branch": statistics.mean(unpr_b),
                "null_branch": statistics.mean(null_b),
                "monetary_branch": statistics.mean(mon_b),
                "branch_t": tb,
                "branch_p_perm": pb,
                "pruning_share_pct": dec["pruning_share_of_total_drop_pct"],
                "coherence_share_pct": dec["coherence_share_of_total_drop_pct"],
                "rel_vs_null_pct": dec["monetary_rel_change_vs_null_pct"],
                "null_consume_pct": statistics.mean(null_c),
                "monetary_consume_pct": statistics.mean(mon_c),
                "consume_t": tc,
                "consume_p_perm": pc,
            }
        )
    return out
