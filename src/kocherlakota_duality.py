"""Space-Time Duality of Money vs. Credit in Causal Graphs (Multicomputational Kocherlakota Test).

Tests Kocherlakota's (1998) "Money is Memory" principle directly inside a causal-graph economy
where two settlement technologies compete endogenously:
  1. Spatial Commodity Money (present spatial hypergraph):
     Buyer pays with a physical token held locally — requires ZERO causal-past verification
     (anonymous settlement across arbitrary causal distances) but requires indirect mediation
     and carries a small holding/liquidity friction `c_carry`.
  2. Causal-Graph Credit / Ledger (past causal cone):
     Seller queries the past causal event graph up to causal horizon depth `L_causal` to
     verify whether buyer `u` has non-negative verifiable social credit (i.e., a causal path
     of length d <= L_causal links a recent contribution of `u` to `v`). Verification costs
     `c_verify * d`. When `d > L_causal` (strangers beyond the causal light cone), credit
     cannot be verified and spatial commodity money must bridge the gap!

Produces:
  - 2D Phase Diagram over (L_causal, c_verify):
      * Regime I  (Short causal cone / high verify cost): Spatial Commodity Money dominates.
      * Regime II (Deep causal cone / low verify cost): Causal Credit dominates & lifts real
                  consumption welfare above commodity money (dissolving money!).
      * Regime III (Intermediate horizon on modular/sparse graphs): Endogenous Space-Time
                  Coexistence — Credit settles causally close interactions (d <= L_causal)
                  while Commodity Money settles causally distant strangers (d > L_causal)!
"""

from __future__ import annotations

import math
import random
from collections import Counter, deque
from dataclasses import dataclass

from .mdl_exact import compute_exact_structural_mdl
from .unified_market import _logistic, _shannon_entropy, sparse_two_cluster_market


@dataclass(frozen=True)
class KocherlakotaSummary:
    num_goods: int
    num_agents: int
    causal_horizon: int
    verify_cost_per_hop: float
    carry_cost: float
    steps: int
    seed: int
    late_total_settlements: int
    late_double_coincidence: int
    late_credit_settlements: int
    late_money_settlements: int
    credit_share: float             # credit / (credit + money)
    money_share: float              # money / (credit + money)
    late_consumption_rate: float    # consumptions per agent-step
    late_money_entropy_norm: float  # H_med among monetary settlements
    late_money_star_coverage: float
    late_kt_struct_gain: float
    # Space-time stratification (on causal-close vs causal-distant encounters)
    close_credit_share: float       # credit share when d_causal <= L_causal
    distant_money_share: float      # money share when d_causal > L_causal (strangers)
    close_encounters: int
    distant_encounters: int


def _causal_distance(
    causal_adj: dict[int, deque[int]],
    src: int,
    dst: int,
    max_depth: int,
) -> int | None:
    """Shortest path length from `src` to `dst` in the recent causal interaction graph (<= max_depth)."""
    if src == dst:
        return 0
    if max_depth <= 0:
        return None
    visited = {src}
    queue: deque[tuple[int, int]] = deque([(src, 0)])
    while queue:
        node, d = queue.popleft()
        if d >= max_depth:
            continue
        for nbr in causal_adj.get(node, ()):
            if nbr == dst:
                return d + 1
            if nbr not in visited:
                visited.add(nbr)
                queue.append((nbr, d + 1))
    return None


def run_kocherlakota_duality(
    *,
    num_goods: int = 5,
    agents_per_type: int = 4,
    market_edges: tuple[tuple[int, int], ...] | None = None,
    stranger_meeting_prob: float = 0.0,
    agent_types_override: tuple[int, ...] | None = None,
    causal_horizon: int = 2,
    verify_cost_per_hop: float = 0.20,
    carry_cost: float = 0.35,
    credit_limit: int = -3,
    causal_memory_edges: int = 8,
    beta_choice: float = 10.0,
    beta_money: float = 12.0,
    tau_money: float = 0.12,
    memory_window: int = 80,
    steps: int = 2500,
    seed: int = 1,
) -> KocherlakotaSummary:
    """Simulate endogenous competition between Spatial Commodity Money and Causal-Graph Credit."""
    rng = random.Random(seed)
    k = num_goods
    goods = [f"G{i + 1}" for i in range(k)]

    if agent_types_override is not None:
        agent_types = list(agent_types_override)
    else:
        agent_types = [t for t in range(k) for _ in range(agents_per_type)]
    n = len(agent_types)
    produces = [goods[t] for t in agent_types]
    wants = [goods[(t + 1) % k] for t in agent_types]

    if market_edges is None:
        undirected_edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
    else:
        edge_set = {(min(u, v), max(u, v)) for u, v in market_edges if u != v}
        undirected_edges = sorted(edge_set)

    # Inventories: 1 unit of specialty good initially (can hold multiple units via credit/production)
    inv = [produces[a] for a in range(n)]
    # Social credit balance in the causal ledger (sum of balances == 0 at all times!)
    balance = [0] * n
    # Recent causal interaction graph: each agent stores its last `causal_memory_edges` partners
    causal_adj: dict[int, deque[int]] = {i: deque(maxlen=causal_memory_edges) for i in range(n)}
    # Recent monetary pair history for local KT star-money coordination
    money_pairs_hist: deque[tuple[str, str]] = deque(maxlen=memory_window)
    pair_counts_win: Counter[tuple[str, str]] = Counter()

    def record_causal_link(a: int, b: int) -> None:
        causal_adj[a].append(b)
        causal_adj[b].append(a)

    def record_money_pair(g1: str, g2: str) -> None:
        p = (g1, g2) if g1 < g2 else (g2, g1)
        if len(money_pairs_hist) == memory_window:
            old = money_pairs_hist.popleft()
            pair_counts_win[old] -= 1
            if pair_counts_win[old] <= 0:
                del pair_counts_win[old]
        money_pairs_hist.append(p)
        pair_counts_win[p] += 1

    def money_acceptance_cost(g_in: str, g_out: str) -> float:
        """Effective holding/illiquidity cost of accepting physical token `g_in` vs `g_out`."""
        t_w = len(money_pairs_hist)
        if t_w < 4:
            return carry_cost
        # Coverage-based illiquidity penalty (0 extra cost for universal numeraire, high for illiquid goods)
        cov_in = sum(c for p, c in pair_counts_win.items() if g_in in p) / t_w
        cov_out = sum(c for p, c in pair_counts_win.items() if g_out in p) / t_w
        return carry_cost + max(0.0, 0.80 * (1.0 - cov_in)) - 0.30 * (cov_in - cov_out)

    def accept_money_prob(g_in: str, g_out: str) -> float:
        t_w = len(money_pairs_hist)
        if t_w < 4:
            return 0.5
        cov_in = sum(c for p, c in pair_counts_win.items() if g_in in p) / t_w
        cov_out = sum(c for p, c in pair_counts_win.items() if g_out in p) / t_w
        return _logistic(beta_money * (cov_in - cov_out - tau_money))

    late_start = steps // 2
    late_double = 0
    late_credit = 0
    late_money = 0
    late_consumptions = 0
    late_med_counts: Counter[str] = Counter({g: 0 for g in goods})
    late_money_pairs: Counter[tuple[str, str]] = Counter()
    close_credit = 0
    close_total = 0
    dist_money = 0
    dist_total = 0

    for step in range(1, steps + 1):
        if stranger_meeting_prob > 0.0 and rng.random() < stranger_meeting_prob:
            u = rng.randrange(n)
            v = rng.randrange(n - 1)
            if v >= u:
                v += 1
        else:
            u, v = rng.choice(undirected_edges)
        if rng.random() < 0.5:
            u, v = v, u

        # Determine if u wants what v holds (or vice versa)
        buyer, seller = -1, -1
        if inv[v] == wants[u]:
            buyer, seller = u, v
        elif inv[u] == wants[v]:
            buyer, seller = v, u

        if buyer != -1:
            g_want = inv[seller]
            g_pay = inv[buyer]
            is_double = wants[seller] == g_pay and g_pay != g_want

            if is_double:
                # Immediate double coincidence of wants (no money or credit needed)
                inv[buyer], inv[seller] = g_want, g_pay
                record_causal_link(buyer, seller)
                if step >= late_start:
                    late_double += 1
            elif g_pay != g_want:
                # Unilateral want: COMPETE Causal Credit vs. Spatial Commodity Money!
                d_causal = _causal_distance(causal_adj, buyer, seller, causal_horizon)
                credit_feasible = (d_causal is not None) and (balance[buyer] > credit_limit)

                # Compute seller's effective cost of both settlement modes
                c_credit = (verify_cost_per_hop * d_causal) if credit_feasible else float("inf")
                c_money = money_acceptance_cost(g_pay, g_want)

                use_credit = False
                use_money = False

                if credit_feasible:
                    # Endogenous local choice between causal credit and spatial token money
                    p_credit = _logistic(beta_choice * (c_money - c_credit))
                    if rng.random() < p_credit:
                        use_credit = True
                    elif rng.random() < accept_money_prob(g_pay, g_want):
                        use_money = True
                else:
                    # Buyer is beyond seller's causal horizon (anonymous stranger) -> ONLY spatial money works!
                    if rng.random() < accept_money_prob(g_pay, g_want):
                        use_money = True

                if use_credit:
                    # Causal credit transfer: seller gives g_want directly to buyer, records ledger credit!
                    # Seller immediately replenishes specialty good (or continues with credit balance +1)
                    inv[buyer] = g_want
                    inv[seller] = produces[seller]
                    balance[seller] += 1
                    balance[buyer] -= 1
                    record_causal_link(buyer, seller)
                    if step >= late_start:
                        late_credit += 1
                        close_credit += 1
                        close_total += 1
                elif use_money:
                    # Spatial commodity-money swap: buyer gives token g_pay, receives g_want
                    inv[buyer], inv[seller] = g_want, g_pay
                    record_causal_link(buyer, seller)
                    record_money_pair(g_want, g_pay)
                    if step >= late_start:
                        late_money += 1
                        late_med_counts[g_pay] += 1
                        p = (g_want, g_pay) if g_want < g_pay else (g_pay, g_want)
                        late_money_pairs[p] += 1
                        if d_causal is not None:
                            close_total += 1
                        else:
                            dist_money += 1
                            dist_total += 1
                else:
                    # Rejected encounter (tracks close vs distant denominator if desired)
                    pass

        # Immediate consumption & replenishment
        for ag in (u, v):
            if inv[ag] == wants[ag]:
                inv[ag] = produces[ag]
                if step >= late_start:
                    late_consumptions += 1

    late_steps = max(1, steps - late_start + 1)
    cons_rate = late_consumptions / (n * late_steps)
    cm_tot = late_credit + late_money
    credit_share = (late_credit / cm_tot) if cm_tot > 0 else 0.0
    money_share = (late_money / cm_tot) if cm_tot > 0 else 0.0

    lm_sum = sum(late_med_counts.values())
    h_money = (_shannon_entropy(late_med_counts) / math.log2(k)) if lm_sum > 0 and k > 1 else 0.0
    if late_money_pairs:
        _, sm = compute_exact_structural_mdl(goods, late_money_pairs)
        best_sm = max(sm.values(), key=lambda x: x.gain_bits)
        star_cov = best_sm.star_coverage
        kt_gain = best_sm.gain_bits
    else:
        star_cov = 0.0
        kt_gain = 0.0

    return KocherlakotaSummary(
        num_goods=k,
        num_agents=n,
        causal_horizon=causal_horizon,
        verify_cost_per_hop=verify_cost_per_hop,
        carry_cost=carry_cost,
        steps=steps,
        seed=seed,
        late_total_settlements=late_double + cm_tot,
        late_double_coincidence=late_double,
        late_credit_settlements=late_credit,
        late_money_settlements=late_money,
        credit_share=credit_share,
        money_share=money_share,
        late_consumption_rate=cons_rate,
        late_money_entropy_norm=h_money,
        late_money_star_coverage=star_cov,
        late_kt_struct_gain=kt_gain,
        close_credit_share=(close_credit / close_total) if close_total > 0 else 0.0,
        distant_money_share=(dist_money / dist_total) if dist_total > 0 else 0.0,
        close_encounters=close_total,
        distant_encounters=dist_total,
    )
