"""Truly decentralized sequential barter dynamics (zero global trajectory selection).

Addresses the core methodological critique of global BestFirst search:
  - Encounters occur sequentially along random edges of the market graph.
  - Double-coincidence trades are accepted immediately (p = 1).
  - Unilateral-want (mediation) offers are accepted or rejected STRICTLY LOCALLY
    by the receiving agent using one of four ablated decision rules:
      1. `mdl_marginal`: agent computes the exact marginal change in its OWN local
         star-MDL bits-per-trade upon adding the candidate trade pair (g_in, g_out).
      2. `popularity`: pure preferential attachment on local good frequency.
      3. `shuffled`: same MDL-marginal calculator applied to randomly permuted good
         labels in memory (destroys good-specific lock-in while preserving noise).
      4. `fixed_random`: constant acceptance probability (no learning baseline).
  - Supports both private memory (`info_radius=0`: agent observes only its own trades)
    and local neighborhood observation (`info_radius=1`: agent observes trades of its
    direct market neighbors, modeling local price-posting / gossip without a global planner).
  - Measures genuine economic welfare: consumption rate per agent-step, mean waiting
    time between consumptions, and encounter rejection rate.
"""

from __future__ import annotations

import math
import random
from collections import Counter, deque
from dataclasses import dataclass
from typing import Literal

from .observer import PivotMDL, compute_mdl_comparison

DecisionRule = Literal["mdl_marginal", "popularity", "shuffled", "fixed_random"]


@dataclass(frozen=True)
class DecentralizedSummary:
    """Complete economic, MDL, and welfare metrics from one decentralized run."""

    num_goods: int
    agents_per_type: int
    num_agents: int
    rule: DecisionRule
    beta: float
    info_radius: int
    steps: int
    seed: int
    total_trades: int
    late_trades: int
    total_consumptions: int
    late_consumptions: int
    late_consumption_rate: float      # consumptions per (agent * step) in second half
    mean_wait_between_consumptions: float
    late_rejection_rate: float        # rejected unilateral offers / total unilateral offers
    late_mediation_counts: dict[str, int]
    late_mediation_entropy_norm: float
    late_dominant_good: str
    late_dominant_share: float
    late_best_pivot: PivotMDL
    late_agent_consensus: float
    regional_split: bool | None       # For 2-cluster markets, True if clusters pick different top goods


def _shannon_entropy(counts: Counter[str]) -> float:
    tot = sum(counts.values())
    if tot <= 0:
        return 0.0
    return -sum((c / tot) * math.log2(c / tot) for c in counts.values() if c > 0)


def _unbiased_argmax(values: dict[str, float], rng: random.Random) -> str:
    mv = max(values.values())
    tied = [k for k, v in values.items() if math.isclose(v, mv, rel_tol=1e-12, abs_tol=1e-12)]
    return rng.choice(tied)


def _min_star_total_bits(
    goods: list[str],
    pair_counts: Counter[tuple[str, str]],
) -> float:
    """Compute min_{g*} L_star(g* | pair_counts) in bits for an agent's local trade history."""
    t = sum(pair_counts.values())
    if t <= 0:
        return 0.0
    _, pivots = compute_mdl_comparison(goods, pair_counts)
    return min(p.total_bits for p in pivots.values())


def _logistic(x: float) -> float:
    if x >= 40.0:
        return 1.0
    if x <= -40.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def run_decentralized_barter(
    *,
    num_goods: int = 4,
    agents_per_type: int = 1,
    market_edges: tuple[tuple[int, int], ...] | None = None,
    rule: DecisionRule = "mdl_marginal",
    beta: float = 8.0,
    info_radius: int = 0,
    memory_window: int = 60,
    steps: int = 2000,
    fixed_accept_prob: float = 0.5,
    seed: int = 1,
    cluster_split_indices: tuple[tuple[int, ...], tuple[int, ...]] | None = None,
) -> DecentralizedSummary:
    """Simulate a strictly decentralized sequential Kiyotaki-Wright barter economy.

    No global trajectory selector or central planner exists: at every step, one random
    undirected market edge (a, b) is sampled, agents decide locally whether to accept
    any unilateral-want offer, and any agent holding its wanted good consumes it and
    immediately replenishes its specialty good.
    """
    rng = random.Random(seed)
    k = num_goods
    m = agents_per_type
    n = k * m
    goods = [f"G{i + 1}" for i in range(k)]

    # Build undirected edge list and adjacency for optional local neighborhood gossip
    if market_edges is None:
        undirected_edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
    else:
        edge_set = {(min(u, v), max(u, v)) for u, v in market_edges if u != v}
        undirected_edges = sorted(edge_set)

    neighbors: list[set[int]] = [set() for _ in range(n)]
    for u, v in undirected_edges:
        neighbors[u].add(v)
        neighbors[v].add(u)

    # Agent specifications: agent idx of type t produces G_{t+1} and wants G_{(t+1)%k + 1}
    produces = [goods[idx // m] for idx in range(n)]
    wants = [goods[((idx // m) + 1) % k] for idx in range(n)]
    inv = list(produces)  # initial inventory: each agent holds its produced good

    # Per-agent finite sliding memory of observed trade pairs and mediation goods
    pair_mem: list[deque[tuple[str, str]]] = [deque(maxlen=memory_window) for _ in range(n)]
    pair_counts: list[Counter[tuple[str, str]]] = [Counter() for _ in range(n)]
    good_mem: list[deque[str]] = [deque(maxlen=memory_window) for _ in range(n)]
    good_counts: list[Counter[str]] = [Counter() for _ in range(n)]

    def record_observation(agent: int, pair: tuple[str, str], med_good: str | None) -> None:
        if len(pair_mem[agent]) == memory_window:
            old_p = pair_mem[agent].popleft()
            pair_counts[agent][old_p] -= 1
            if pair_counts[agent][old_p] <= 0:
                del pair_counts[agent][old_p]
        pair_mem[agent].append(pair)
        pair_counts[agent][pair] += 1

        # Track goods observed in trades (or specifically mediating)
        obs_goods = (med_good,) if med_good is not None else pair
        for g in obs_goods:
            if len(good_mem[agent]) == memory_window:
                old_g = good_mem[agent].popleft()
                good_counts[agent][old_g] -= 1
                if good_counts[agent][old_g] <= 0:
                    del good_counts[agent][old_g]
            good_mem[agent].append(g)
            good_counts[agent][g] += 1

    def decide_accept(receiver: int, g_in: str, g_out: str) -> bool:
        if rule == "fixed_random" or beta == 0.0:
            return rng.random() < fixed_accept_prob

        if rule == "popularity":
            tot = sum(good_counts[receiver].values())
            if tot < 2:
                return rng.random() < fixed_accept_prob
            # Symmetric swap comparison: accept g_in over g_out when g_in is more frequent
            # in receiver's local history (pure preferential attachment / conformity).
            freq_in = good_counts[receiver][g_in] / tot
            freq_out = good_counts[receiver][g_out] / tot
            return rng.random() < _logistic(beta * (freq_in - freq_out))

        # `mdl_marginal` or `shuffled`
        counts = pair_counts[receiver]
        t_cur = sum(counts.values())
        if t_cur < 2:
            return rng.random() < fixed_accept_prob

        if rule == "shuffled":
            # Permute ONLY memory labels while keeping (g_in, g_out) unpermuted:
            # preserves exact statistical distribution of MDL differences while destroying
            # persistent good-specific reinforcement.
            perm = list(goods)
            rng.shuffle(perm)
            rmap = dict(zip(goods, perm))
            mapped: Counter[tuple[str, str]] = Counter()
            for (x, y), c in counts.items():
                mx, my = rmap[x], rmap[y]
                mapped[(mx, my) if mx < my else (my, mx)] += c
            eval_counts = mapped
        else:
            eval_counts = counts

        # Direct MDL swap advantage (bits/trade saved by holding g_in as pivot vs g_out):
        # positive when g_in is a strictly better star compressor of receiver's local
        # trade history than g_out; negative when g_out is already the better compressor
        # (so agents accept the emergent numeraire and refuse to give it up for illiquid goods).
        _, pivots = compute_mdl_comparison(goods, eval_counts)
        mdl_swap_advantage = (pivots[g_out].total_bits - pivots[g_in].total_bits) / t_cur
        return rng.random() < _logistic(beta * mdl_swap_advantage)

    late_start = steps // 2
    total_trades = 0
    late_trades = 0
    total_consumptions = 0
    late_consumptions = 0
    late_unilateral_offers = 0
    late_unilateral_rejections = 0

    late_med: Counter[str] = Counter({g: 0 for g in goods})
    late_pairs: Counter[tuple[str, str]] = Counter()

    # Track waiting times between consecutive consumptions per agent
    last_consume_step = [0] * n
    wait_times: list[int] = []

    for step in range(1, steps + 1):
        # 1. Sample one random encounter along the market graph
        u, v = rng.choice(undirected_edges)
        if rng.random() < 0.5:
            u, v = v, u
        gu, gv = inv[u], inv[v]

        if gu != gv:
            u_wants_v = wants[u] == gv
            v_wants_u = wants[v] == gu
            executed = False
            mediator_good: str | None = None

            if u_wants_v and v_wants_u:
                # Double coincidence of wants: immediate mutual trade
                executed = True
            elif u_wants_v and not v_wants_u:
                if step >= late_start:
                    late_unilateral_offers += 1
                if decide_accept(v, gu, gv):
                    executed = True
                    mediator_good = gu
                elif step >= late_start:
                    late_unilateral_rejections += 1
            elif v_wants_u and not u_wants_v:
                if step >= late_start:
                    late_unilateral_offers += 1
                if decide_accept(u, gv, gu):
                    executed = True
                    mediator_good = gv
                elif step >= late_start:
                    late_unilateral_rejections += 1

            if executed:
                inv[u], inv[v] = gv, gu
                pair = (gu, gv) if gu < gv else (gv, gu)
                total_trades += 1
                if step >= late_start:
                    late_trades += 1
                    late_pairs[pair] += 1
                    if mediator_good is not None:
                        late_med[mediator_good] += 1

                # Local information propagation strictly within `info_radius`
                observers = {u, v}
                if info_radius >= 1:
                    observers |= neighbors[u] | neighbors[v]
                if info_radius >= 2:
                    observers = set(range(n))
                for obs in observers:
                    record_observation(obs, pair, mediator_good)

        # 2. Immediate consumption & replenishment for any agent holding its wanted good
        for idx in (u, v):
            if inv[idx] == wants[idx]:
                inv[idx] = produces[idx]
                total_consumptions += 1
                if step >= late_start:
                    late_consumptions += 1
                    if last_consume_step[idx] > 0:
                        wait_times.append(step - last_consume_step[idx])
                last_consume_step[idx] = step

    late_steps = max(1, steps - late_start + 1)
    late_cons_rate = late_consumptions / (n * late_steps)
    mean_wait = (sum(wait_times) / len(wait_times)) if wait_times else float(late_steps)
    late_rej_rate = (
        late_unilateral_rejections / late_unilateral_offers if late_unilateral_offers > 0 else 0.0
    )

    lm_sum = sum(late_med.values())
    l_shares = {g: (late_med[g] / lm_sum if lm_sum > 0 else 0.0) for g in goods}
    l_h = _shannon_entropy(late_med) / math.log2(k) if lm_sum > 0 and k > 1 else 0.0
    l_dom = _unbiased_argmax(l_shares, rng)
    _, pivots = compute_mdl_comparison(goods, late_pairs)
    best_piv = min(pivots.values(), key=lambda p: p.total_bits)

    # Measure inter-agent consensus on each agent's own best local star pivot
    agent_pivots: list[str] = []
    for a in range(n):
        if sum(pair_counts[a].values()) > 0:
            _, ap = compute_mdl_comparison(goods, pair_counts[a])
            # Break ties unbiasedly
            min_b = min(p.total_bits for p in ap.values())
            tied = [g for g, p in ap.items() if math.isclose(p.total_bits, min_b, rel_tol=1e-12, abs_tol=1e-12)]
            agent_pivots.append(rng.choice(tied))
        else:
            agent_pivots.append(rng.choice(goods))

    consensus = max(Counter(agent_pivots).values()) / n
    reg_split: bool | None = None
    if cluster_split_indices is not None:
        ca, cb = cluster_split_indices
        top_a = Counter(agent_pivots[i] for i in ca).most_common(1)[0][0]
        top_b = Counter(agent_pivots[i] for i in cb).most_common(1)[0][0]
        reg_split = top_a != top_b

    return DecentralizedSummary(
        num_goods=k,
        agents_per_type=m,
        num_agents=n,
        rule=rule,
        beta=beta,
        info_radius=info_radius,
        steps=steps,
        seed=seed,
        total_trades=total_trades,
        late_trades=late_trades,
        total_consumptions=total_consumptions,
        late_consumptions=late_consumptions,
        late_consumption_rate=late_cons_rate,
        mean_wait_between_consumptions=mean_wait,
        late_rejection_rate=late_rej_rate,
        late_mediation_counts=dict(sorted(late_med.items())),
        late_mediation_entropy_norm=l_h,
        late_dominant_good=l_dom,
        late_dominant_share=l_shares[l_dom],
        late_best_pivot=best_piv,
        late_agent_consensus=consensus,
        regional_split=reg_split,
    )
