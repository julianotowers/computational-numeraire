"""Bounded-observer metrics (MDL compression, mediation entropy, causal/branchial stats)
and BestFirst transition-cost functions for Kiyotaki-Wright hypergraph evolutions.
"""

from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass
from typing import Callable, Mapping

import hgevolve as hg

from .model import decode_edges, decode_state


@dataclass(frozen=True)
class PivotMDL:
    """Description-length breakdown when compressing trade pairs via one pivot good."""

    pivot: str
    star_coverage: float
    non_pivot_trades: int
    model_bits: float
    pivot_index_bits: float
    star_data_bits: float
    residual_bits: float
    total_bits: float
    compression_gain_bits: float  # bilateral_bits - total_bits (includes log2(K) pivot cost)
    gain_bits_per_trade: float    # compression_gain_bits / T
    null_diffuse_gain_bits: float # gain of exact uniform diffuse null at the SAME T
    net_gain_over_null_bits: float  # compression_gain_bits - null_diffuse_gain_bits (0 for uniform)


@dataclass(frozen=True)
class EvolutionReport:
    """Complete summary of an exact or bounded-observer multiway barter run."""

    num_goods: int
    num_canonical_states: int
    reachable_possessions: tuple[tuple[tuple[str, str], ...], ...]
    unreachable_possessions: tuple[tuple[tuple[str, str], ...], ...]
    num_events: int
    num_consume_events: int
    num_trade_events: int
    num_double_coincidence: int
    num_mediated_trades: int
    num_causal_edges: int
    num_branchial_edges: int
    step_state_counts: dict[int, int]
    mediation_counts: dict[str, int]
    mediation_shares: dict[str, float]
    mediation_entropy_norm: float
    trade_pair_counts: dict[tuple[str, str], int]
    bilateral_mdl_bits: float
    pivot_mdl: dict[str, PivotMDL]
    min_full_cycle_steps: int | None
    min_full_cycle_mediators: dict[str, int]


def _shannon_entropy_bits(counts: Mapping[object, int]) -> float:
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    h = 0.0
    for c in counts.values():
        if c > 0:
            p = c / total
            h -= p * math.log2(p)
    return h


def _uniform_null_pivot_gain(k: int, total_trades: int) -> float:
    """Exact MDL gain of a star pivot under perfectly uniform diffuse barter at the same T.

    In small-T / large-K regimes, the BIC parameter term 0.5*C(K-1,2)*log2(T+1) can
    exceed the per-trade residual penalty even under uniform barter. Computing the exact
    same-T uniform diffuse baseline lets us report `net_gain_over_null_bits`, which is
    identically 0.0 for uniform barter at every (K, T).
    """
    num_pairs = k * (k - 1) // 2
    num_off_star = (k - 1) * (k - 2) // 2
    if total_trades <= 0 or num_pairs <= 1:
        return 0.0
    log_t = math.log2(total_trades + 1)
    bilateral = 0.5 * num_pairs * log_t + total_trades * math.log2(num_pairs)

    p_star = (k - 1) / num_pairs
    p_res = 1.0 - p_star
    t_star = total_trades * p_star
    t_res = total_trades * p_res
    h2 = -(p_star * math.log2(p_star) + p_res * math.log2(p_res))
    star_param = 0.5 * ((k - 1) + 1) * log_t + math.log2(k)
    star_data = total_trades * h2 + t_star * math.log2(k - 1)
    res_data = t_res * (1.0 + math.log2(max(1, num_off_star)))
    return bilateral - (star_param + star_data + res_data)


def compute_mdl_comparison(
    goods: list[str],
    pair_counts: Mapping[tuple[str, str], int],
) -> tuple[float, dict[str, PivotMDL]]:
    """Compare bilateral O(K^2) trade description against O(K) star-pivot numeraire MDL.

    Uses a Kraft-valid two-part Rissanen/BIC MDL code with explicit pivot selection cost:
      - Bilateral baseline:
          model_bits = 0.5 * C(K, 2) * log2(T + 1)
          data_bits  = T * H(pairs)
      - Star-pivot model for g* (numeraire candidate):
          1. Pivot selection cost: log2(K) bits to identify g* among K goods.
          2. Structural parameters: 0.5 * ((K - 1) + 1_{T_res>0}) * log2(T + 1).
          3. Mixture flag (star vs off-star exception): T * H2(T_star / T).
          4. Star data bits: T_star * H(star_pairs).
          5. Off-star residual penalty: T_res * (1 + log2(max(1, C(K-1, 2)))).
      - Same-T uniform diffuse null subtraction (`net_gain_over_null_bits`):
          Removes finite-T BIC model-complexity artifacts so perfectly diffuse barter
          yields identically 0 net gain for every K and T.
    """
    k = len(goods)
    num_pairs = k * (k - 1) // 2
    num_off_star_pairs = (k - 1) * (k - 2) // 2
    total_trades = sum(pair_counts.values())

    if total_trades == 0 or num_pairs <= 1:
        empty = {
            g: PivotMDL(g, 0.0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            for g in goods
        }
        return 0.0, empty

    log_t = math.log2(total_trades + 1)
    pivot_idx_bits = math.log2(k)
    bilateral_param_bits = 0.5 * num_pairs * log_t
    bilateral_data_bits = total_trades * _shannon_entropy_bits(pair_counts)
    bilateral_total = bilateral_param_bits + bilateral_data_bits
    null_gain = _uniform_null_pivot_gain(k, total_trades)

    pivot_results: dict[str, PivotMDL] = {}
    for g in goods:
        star_counts = {p: c for p, c in pair_counts.items() if g in p and c > 0}
        res_counts = {p: c for p, c in pair_counts.items() if g not in p and c > 0}
        t_star = sum(star_counts.values())
        t_res = sum(res_counts.values())

        has_exceptions = t_res > 0
        star_param_bits = 0.5 * ((k - 1) + (1 if has_exceptions else 0)) * log_t
        flag_bits = total_trades * _shannon_entropy_bits({"star": t_star, "res": t_res})
        star_data_bits = flag_bits + t_star * _shannon_entropy_bits(star_counts)

        if t_res > 0:
            per_res_bits = 1.0 + math.log2(max(1, num_off_star_pairs))
            residual_bits = t_res * per_res_bits
        else:
            residual_bits = 0.0

        total_bits = pivot_idx_bits + star_param_bits + star_data_bits + residual_bits
        gain = bilateral_total - total_bits

        pivot_results[g] = PivotMDL(
            pivot=g,
            star_coverage=t_star / total_trades,
            non_pivot_trades=t_res,
            model_bits=star_param_bits,
            pivot_index_bits=pivot_idx_bits,
            star_data_bits=star_data_bits,
            residual_bits=residual_bits,
            total_bits=total_bits,
            compression_gain_bits=gain,
            gain_bits_per_trade=gain / total_trades,
            null_diffuse_gain_bits=null_gain,
            net_gain_over_null_bits=gain - null_gain,
        )

    return bilateral_total, pivot_results


def _find_min_full_consumption_cycles(
    cid_to_poss: dict[int, dict[str, str]],
    wants: dict[str, str],
    transitions: list[tuple[int, int, int]],
    initial_cid: int,
) -> tuple[int | None, dict[str, int]]:
    """BFS over canonical transitions to find shortest paths where ALL agents consume >= 1 time.

    Returns (min_steps, {good: count_of_shortest_cycles_mediated_by_good}).
    """
    agents = sorted(wants.keys())
    all_mask = (1 << len(agents)) - 1
    agent_bit = {a: 1 << i for i, a in enumerate(agents)}

    adj: dict[int, list[tuple[int, int, str | None, str | None]]] = {cid: [] for cid in cid_to_poss}
    for ridx, cin, cout in transitions:
        p_in = cid_to_poss[cin]
        p_out = cid_to_poss[cout]
        if ridx == 0:
            consumed_by = [a for a in agents if p_in[a] != p_out[a]]
            consumer = consumed_by[0] if len(consumed_by) == 1 else None
            adj[cin].append((cout, ridx, consumer, None))
        elif ridx == 1:
            changed = [a for a in agents if p_in[a] != p_out[a]]
            mediator_good = None
            if len(changed) == 2:
                a, b = changed
                if wants[a] != p_out[a]:
                    mediator_good = p_out[a]
                elif wants[b] != p_out[b]:
                    mediator_good = p_out[b]
            adj[cin].append((cout, ridx, None, mediator_good))

    # State for BFS: (cid, consumed_mask) -> (min_dist, Counter of mediator multisets)
    start = (initial_cid, 0)
    dist: dict[tuple[int, int], int] = {start: 0}
    queue: deque[tuple[int, int, int, tuple[str, ...]]] = deque([(initial_cid, 0, 0, ())])

    best_steps: int | None = None
    mediator_tally: Counter[str] = Counter()

    while queue:
        cid, mask, d, meds = queue.popleft()
        if best_steps is not None and d > best_steps:
            break
        if mask == all_mask:
            best_steps = d
            for g in set(meds):
                mediator_tally[g] += 1
            continue
        if d > dist.get((cid, mask), 10**9):
            continue
        for nxt, _ridx, consumer, med_good in adj.get(cid, ()):
            new_mask = mask | (agent_bit[consumer] if consumer is not None else 0)
            new_meds = meds + ((med_good,) if med_good is not None else ())
            key = (nxt, new_mask)
            nd = d + 1
            if nd <= dist.get(key, 10**9):
                dist[key] = nd
                queue.append((nxt, new_mask, nd, new_meds))

    return best_steps, dict(sorted(mediator_tally.items()))


def analyze_evolution(result: hg.Result) -> EvolutionReport:
    """Extract economic, MDL compression, and causal/branchial metrics from an hgevolve Result."""
    cid_to_poss: dict[int, dict[str, str]] = {}
    step_counts: Counter[int] = Counter()
    wants_global: dict[str, str] = {}
    initial_cid: int = 0

    for i in range(len(result.states)):
        cid = int(result.states.canonical_id[i])
        step = int(result.states.step[i])
        step_counts[step] += 1
        if int(result.states.is_initial[i]) == 1:
            initial_cid = cid
        if cid not in cid_to_poss:
            poss, wants, _ = decode_state(result.states.edges[i])
            cid_to_poss[cid] = poss
            wants_global = wants

    agents = sorted(wants_global.keys())
    k = len(agents)
    goods = [f"G{i + 1}" for i in range(k)]

    mediation_counts: Counter[str] = Counter({g: 0 for g in goods})
    pair_counts: Counter[tuple[str, str]] = Counter()
    num_consume = 0
    num_trade = 0
    num_double = 0
    num_mediated = 0
    unique_transitions: set[tuple[int, int, int]] = set()

    for ridx, cin, cout in zip(
        result.events.rule_index,
        result.events.canonical_input_state,
        result.events.canonical_output_state,
    ):
        r = int(ridx)
        c_in = int(cin)
        c_out = int(cout)
        unique_transitions.add((r, c_in, c_out))
        if r == 0:
            num_consume += 1
        elif r == 1:
            num_trade += 1
            p_in = cid_to_poss[c_in]
            p_out = cid_to_poss[c_out]
            changed = [a for a in agents if p_in[a] != p_out[a]]
            if len(changed) != 2:
                raise AssertionError(f"Trade event changed {len(changed)} agents: {p_in} -> {p_out}")
            a, b = changed
            ga_new, gb_new = p_out[a], p_out[b]
            if ga_new == gb_new:
                raise AssertionError(f"Self-trade detected between identical goods: {ga_new}")
            pair = (ga_new, gb_new) if ga_new < gb_new else (gb_new, ga_new)
            pair_counts[pair] += 1

            a_wants = wants_global[a] == ga_new
            b_wants = wants_global[b] == gb_new
            if a_wants and b_wants:
                num_double += 1
            else:
                num_mediated += 1
                if not a_wants:
                    mediation_counts[ga_new] += 1
                if not b_wants:
                    mediation_counts[gb_new] += 1

    total_med = sum(mediation_counts.values())
    med_shares = {
        g: (mediation_counts[g] / total_med if total_med > 0 else 0.0)
        for g in goods
    }
    med_entropy_norm = (
        _shannon_entropy_bits(mediation_counts) / math.log2(k) if total_med > 0 and k > 1 else 0.0
    )

    bilateral_bits, pivot_mdl = compute_mdl_comparison(goods, pair_counts)

    # Enumerate reachable vs unreachable possession tuples (only feasible for small K <= 4)
    reachable_set = {tuple(sorted(p.items())) for p in cid_to_poss.values()}
    unreachable: list[tuple[tuple[str, str], ...]] = []
    if k <= 4:
        from itertools import product

        for combo in product(goods, repeat=k):
            cfg = tuple(zip(agents, combo))
            if cfg not in reachable_set:
                unreachable.append(cfg)

    min_steps, min_meds = _find_min_full_consumption_cycles(
        cid_to_poss, wants_global, sorted(unique_transitions), initial_cid
    )

    return EvolutionReport(
        num_goods=k,
        num_canonical_states=len(cid_to_poss),
        reachable_possessions=tuple(sorted(reachable_set)),
        unreachable_possessions=tuple(sorted(unreachable)),
        num_events=int(result.num_events),
        num_consume_events=num_consume,
        num_trade_events=num_trade,
        num_double_coincidence=num_double,
        num_mediated_trades=num_mediated,
        num_causal_edges=int(result.num_causal_edges),
        num_branchial_edges=int(result.num_branchial_edges),
        step_state_counts=dict(sorted(step_counts.items())),
        mediation_counts=dict(sorted(mediation_counts.items())),
        mediation_shares=med_shares,
        mediation_entropy_norm=med_entropy_norm,
        trade_pair_counts=dict(sorted(pair_counts.items())),
        bilateral_mdl_bits=bilateral_bits,
        pivot_mdl=pivot_mdl,
        min_full_cycle_steps=min_steps,
        min_full_cycle_mediators=min_meds,
    )


def make_kiyotaki_wright_cost_fn(
    storage_costs: Mapping[str, float],
    *,
    consume_cost: float = 0.05,
    base_trade_cost: float = 1.0,
    multi_mediator_penalty: float = 0.0,
) -> Callable[[list[list[int]], list[list[int]]], float]:
    """Build a BestFirst transition_cost(parent_edges, child_edges) -> float.

    Models two transparent economic forces:
      1. Kiyotaki-Wright storage/liquidity friction: holding good g in inventory
         as an unconsumed medium of exchange incurs `storage_costs[g]`.
      2. Bounded-observer compression pressure (`multi_mediator_penalty`):
         a symmetry-neutral penalty on the number of DISTINCT goods simultaneously
         held as unconsumed intermediaries in the child state (0 or 1 mediator = 0
         extra cost; 2+ simultaneous competing mediators = penalty).
    """

    def cost(parent_edges: list[list[int]], child_edges: list[list[int]]) -> float:
        p_in, wants, produces = decode_edges(parent_edges)
        p_out, _, _ = decode_edges(child_edges)
        changed = [a for a in p_in if p_in[a] != p_out[a]]

        # Consume + replenish event (1 agent changes possession from wanted -> produced)
        if len(changed) == 1:
            return float(consume_cost)

        # Trade event (2 agents swap)
        step_cost = float(base_trade_cost)
        for a in changed:
            g_new = p_out[a]
            if wants[a] != g_new:
                # Accepted as medium of exchange -> pays storage/liquidity cost
                step_cost += float(storage_costs.get(g_new, 0.0))

        if multi_mediator_penalty > 0.0:
            # Count distinct goods currently held purely as intermediaries
            # (neither produced nor wanted by their current holder)
            active_mediators = {
                g
                for a, g in p_out.items()
                if g != produces[a] and g != wants[a]
            }
            if len(active_mediators) > 1:
                step_cost += float(multi_mediator_penalty) * (len(active_mediators) - 1)

        return step_cost

    return cost
