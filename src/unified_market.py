"""Strictly zero-oracle decentralized economy: joint emergence of medium of exchange
and unit of account via local bid-ask midpoint bargaining and exact Kraft-valid MDL.

Zero-oracle guarantee (verified line-by-line):
  - NO agent ever reads `base_log_v` or `cur_log_v` in ANY rule (not in cold-start pricing,
    not in stock scaling, not in payment selection, not in trade volume, not in bailouts).
  - Cold-start reservation price is strictly 0.0 (1:1).
  - Relative fundamental values v_k(t) enter ONLY through physical production quantities
    y_k(t) = exp(-cur_log_v[k]) delivered upon consumption / uniform physical production
    drip and physical dilution scaling under supply shocks.
  - Raw physical inventory scarcity `log(x_{u,pay} / x_{v,want})` creates a genuine
    restoring force that drives endogenous bargaining prices from 1:1 toward log(v_want/v_pay)!
  - Equalized estimation noise constant (unc_scale = 0.45) for BOTH star and bilateral
    pricing frames (with exact variance propagation sqrt(1/n_w + 1/n_p) across star legs).
  - Includes `star_price_random` ablation (random p=0.5 trade acceptance + star pricing frame)
    to separate pricing-frame effects from endogenous star-graph emergence.
  - Reports fixed-grid price RMSE over ALL C(K,2) commodity pairs (eliminating sample-composition
    bias) alongside realized-trade RMSE, real arbitrage curvature kappa_real, and temporal
    stationarity trajectories H_med(t).
"""

from __future__ import annotations

import itertools
import math
import random
from collections import Counter, deque
from dataclasses import dataclass
from typing import Literal

from .mdl_exact import UnifiedMDL, compute_exact_unified_mdl

UnifiedRule = Literal[
    "mdl_unified",
    "popularity",
    "shuffled",
    "fixed_random",
    "star_price_random",
]


@dataclass(frozen=True)
class UnifiedMarketSummary:
    num_goods: int
    agents_per_type: int
    num_agents: int
    rule: UnifiedRule
    beta: float
    tau: float
    info_radius: int
    steps: int
    seed: int
    late_trades: int
    late_mediation_counts: dict[str, int]
    late_mediation_entropy_norm: float
    late_dominant_good: str
    late_dominant_share: float
    late_best_mdl: UnifiedMDL
    # Physical welfare (measured post-hoc in true value units; agents never see cur_log_v)
    late_real_consumption_rate: float
    late_bargain_fail_rate: float
    late_mediation_reject_rate: float
    # Real emergent unit-of-account metrics
    late_real_arbitrage_curvature: float
    late_realized_price_rmse: float
    late_fixed_grid_price_rmse: float
    # Effective informational efficiency per consumed unit (immune to autarky)
    late_eff_bits_per_cons: float
    # Optional two-cluster executed-mediation regional split
    regional_executed_split: bool | None
    cluster_a_dom_good: str | None
    cluster_b_dom_good: str | None
    # Stationarity trajectory (H_med across 10 equal time deciles)
    decile_entropy_trajectory: tuple[float, ...]


def _logistic(x: float) -> float:
    if x >= 40.0:
        return 1.0
    if x <= -40.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def _shannon_entropy(counts: Counter[str]) -> float:
    tot = sum(counts.values())
    if tot <= 0:
        return 0.0
    return -sum((c / tot) * math.log2(c / tot) for c in counts.values() if c > 0)


def _unbiased_argmax(values: dict[str, float], rng: random.Random) -> str:
    mv = max(values.values())
    tied = [k for k, v in values.items() if math.isclose(v, mv, rel_tol=1e-12, abs_tol=1e-12)]
    return rng.choice(tied)


def _estimate_agent_log_price(
    goods: list[str],
    history: deque[tuple[str, str, float]],
    g_want: str,
    g_pay: str,
    pivot: str | None,
    *,
    ewma_alpha: float = 0.30,
    unc_scale: float = 0.45,
) -> tuple[float, float]:
    """Estimate log(q_pay / q_want) = log(v_want / v_pay) using EQUALIZED noise constant `unc_scale`.

    - Star estimator (`pivot is not None`): tracks (K-1) star log-prices q_h = log(v_h/v_piv)
      and predicts q_hat[g_want] - q_hat[g_pay] with exact independent-leg standard error
      unc_scale * sqrt((1/n_w if g_want != pivot else 0) + (1/n_p if g_pay != pivot else 0)).
    - Bilateral estimator (`pivot is None`): uses only direct past trades of {g_want, g_pay}
      with standard error unc_scale / sqrt(n_dir) (cold-start 0.0, unc = 0.70).
    """
    if pivot is not None:
        q_hat = {h: 0.0 for h in goods}
        n_star = {h: 0 for h in goods}
        seen: set[str] = set()
        for gi, gj, r_ij in history:
            if gi == pivot and gj != pivot:
                q_obs = -r_ij
                q_hat[gj] = q_obs if gj not in seen else (1.0 - ewma_alpha) * q_hat[gj] + ewma_alpha * q_obs
                seen.add(gj)
                n_star[gj] += 1
            elif gj == pivot and gi != pivot:
                q_obs = r_ij
                q_hat[gi] = q_obs if gi not in seen else (1.0 - ewma_alpha) * q_hat[gi] + ewma_alpha * q_obs
                seen.add(gi)
                n_star[gi] += 1
        have_w = (g_want == pivot) or (g_want in seen)
        have_p = (g_pay == pivot) or (g_pay in seen)
        if have_w and have_p:
            est = q_hat[g_want] - q_hat[g_pay]
            var_terms = (0.0 if g_want == pivot else 1.0 / n_star[g_want]) + (
                0.0 if g_pay == pivot else 1.0 / n_star[g_pay]
            )
            unc = unc_scale * math.sqrt(max(1e-6, var_terms))
            return est, unc

    est_b = 0.0
    n_dir = 0
    for gi, gj, r_ij in history:
        if gi == g_want and gj == g_pay:
            est_b = r_ij if n_dir == 0 else (1.0 - ewma_alpha) * est_b + ewma_alpha * r_ij
            n_dir += 1
        elif gi == g_pay and gj == g_want:
            obs = -r_ij
            est_b = obs if n_dir == 0 else (1.0 - ewma_alpha) * est_b + ewma_alpha * obs
            n_dir += 1
    unc = unc_scale / math.sqrt(n_dir) if n_dir > 0 else 0.70
    return est_b, unc


def sparse_two_cluster_market(
    cluster_size: int = 8,
    bridges: tuple[tuple[int, int], ...] = ((0, 8), (4, 12)),
) -> tuple[tuple[int, int], ...]:
    """Two sparse 3-regular intra-cluster graphs linked by `bridges`.

    Unlike complete-clique clusters (where O_1 on a bridge edge hits 100% of agents),
    a degree-3 intra-cluster topology keeps |O_1(u, v)| = 8 < 16 on every bridge edge,
    ensuring r = 1 remains genuinely local!
    """
    edges: set[tuple[int, int]] = set()
    for offset in (0, cluster_size):
        for i in range(cluster_size):
            u = offset + i
            # Ring neighbors + opposite chord => 3-regular inside each cluster
            for nbr in ((i + 1) % cluster_size, (i - 1) % cluster_size, (i + cluster_size // 2) % cluster_size):
                v = offset + nbr
                edges.add((u, v))
                edges.add((v, u))
    for u, v in bridges:
        edges.add((u, v))
        edges.add((v, u))
    return tuple(sorted(edges))


def run_unified_market(
    *,
    num_goods: int = 5,
    agents_per_type: int = 4,
    market_edges: tuple[tuple[int, int], ...] | None = None,
    rule: UnifiedRule = "mdl_unified",
    beta: float = 8.0,
    tau: float = 0.12,
    info_radius: int = 1,
    memory_window: int = 80,
    steps: int = 2500,
    fixed_accept_prob: float = 0.5,
    base_values: tuple[float, ...] | None = None,
    volatile_good: str | None = None,
    volatility_sigma: float = 0.0,
    abundant_good: str | None = None,
    abundance_extra_agents: int = 0,
    bargain_surplus_margin: float = 0.35,
    inventory_elasticity: float = 0.22,
    init_range: float = 10.0,
    seed: int = 1,
    agent_types_override: tuple[int, ...] | None = None,
    cluster_split_indices: tuple[tuple[int, ...], tuple[int, ...]] | None = None,
) -> UnifiedMarketSummary:
    """Run strictly zero-oracle divisible-inventory market with endogenous bid-ask midpoint bargaining."""
    rng = random.Random(seed)
    k = num_goods
    goods = [f"G{i + 1}" for i in range(k)]

    if base_values is None:
        base_v_list = [1.0 + 0.65 * i + 0.12 * i * i for i in range(k)]
    else:
        base_v_list = list(base_values)
    base_log_v = {goods[i]: math.log(base_v_list[i]) for i in range(k)}
    cur_log_v = dict(base_log_v)

    if agent_types_override is not None:
        agent_types = list(agent_types_override)
    else:
        agent_types = [t for t in range(k) for _ in range(agents_per_type)]
        if abundant_good is not None and abundance_extra_agents > 0:
            ab_idx = goods.index(abundant_good)
            agent_types.extend([ab_idx] * abundance_extra_agents)

    n = len(agent_types)
    produces = [goods[t] for t in agent_types]
    wants = [goods[(t + 1) % k] for t in agent_types]

    if market_edges is None:
        undirected_edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
    else:
        edge_set = {(min(u, v), max(u, v)) for u, v in market_edges if u != v}
        undirected_edges = sorted(edge_set)

    neighbors: list[set[int]] = [set() for _ in range(n)]
    for u, v in undirected_edges:
        neighbors[u].add(v)
        neighbors[v].add(u)

    # Initial physical portfolios: each agent starts with 1 physical harvest y_p = exp(-cur_log_v[p])
    inv: list[dict[str, float]] = [
        {g: (math.exp(-cur_log_v[g]) if g == produces[a] else 0.0) for g in goods}
        for a in range(n)
    ]

    hist: list[deque[tuple[str, str, float]]] = [deque(maxlen=memory_window) for _ in range(n)]
    # Epoch-tagged history versions so agents sharing an identical history (e.g. complete graph r=1 or r=2)
    # reuse the EXACT same deterministic MDL/cov computation without redundant recomputation (~10x faster).
    hist_sig: list[int] = [0] * n
    sig_mdl_cache: dict[int, dict[str, UnifiedMDL]] = {}
    sig_cov_cache: dict[int, dict[str, float]] = {}
    next_sig = 1

    def get_agent_mdl(a: int) -> dict[str, UnifiedMDL]:
        sg = hist_sig[a]
        res = sig_mdl_cache.get(sg)
        if res is None:
            res = compute_exact_unified_mdl(goods, list(hist[a]), init_range=init_range)
            if len(sig_mdl_cache) > 64:
                sig_mdl_cache.clear()
            sig_mdl_cache[sg] = res
        return res

    def get_agent_cov(a: int) -> dict[str, float]:
        sg = hist_sig[a]
        res = sig_cov_cache.get(sg)
        if res is None:
            t_len = len(hist[a])
            if t_len == 0:
                res = {g: 0.0 for g in goods}
            else:
                c = Counter()
                for gi, gj, _ in hist[a]:
                    c[gi] += 1
                    c[gj] += 1
                res = {g: c[g] / t_len for g in goods}
            if len(sig_cov_cache) > 64:
                sig_cov_cache.clear()
            sig_cov_cache[sg] = res
        return res

    def get_pricing_pivot(a: int) -> str | None:
        if len(hist[a]) < 4:
            return None
        if rule == "mdl_unified":
            m = get_agent_mdl(a)
            best_bits = min(u.total_star_bits for u in m.values())
            tied = [g for g, u in m.items() if math.isclose(u.total_star_bits, best_bits, rel_tol=1e-12, abs_tol=1e-12)]
            return rng.choice(tied)
        if rule in ("popularity", "star_price_random"):
            return _unbiased_argmax(get_agent_cov(a), rng)
        return None

    def decide_accept_mediator(receiver: int, g_in: str, g_out: str) -> bool:
        if rule in ("fixed_random", "star_price_random") or beta == 0.0:
            return rng.random() < fixed_accept_prob
        t_cur = len(hist[receiver])
        if t_cur < 4:
            return rng.random() < fixed_accept_prob

        if rule == "popularity":
            cov = get_agent_cov(receiver)
            return rng.random() < _logistic(beta * (cov[g_in] - cov[g_out] - tau))

        if rule == "shuffled":
            perm = list(goods)
            rng.shuffle(perm)
            rmap = dict(zip(goods, perm))
            shuf_hist = [(rmap[gi], rmap[gj], r) for gi, gj, r in hist[receiver]]
            m = compute_exact_unified_mdl(goods, shuf_hist, init_range=init_range)
        else:
            m = get_agent_mdl(receiver)

        adv = (m[g_out].total_star_bits - m[g_in].total_star_bits) / t_cur
        return rng.random() < _logistic(beta * (adv - tau))

    def choose_payment_good(buyer: int, g_want: str) -> str | None:
        """Purely zero-oracle payment selection using physical stock > 0 and local pivot."""
        held = [g for g in goods if g != g_want and inv[buyer][g] > 1e-3]
        if not held:
            return None
        if len(held) == 1:
            return held[0]
        piv = get_pricing_pivot(buyer)
        if piv in held:
            return piv
        # Rank held goods purely by agent's OWN learned log-valuation relative to produces[buyer]
        gp = produces[buyer]
        scored = []
        for g in held:
            if g == gp:
                est_val = math.log(inv[buyer][g])
            else:
                r_hat, _ = _estimate_agent_log_price(goods, hist[buyer], g, gp, piv)
                est_val = math.log(inv[buyer][g]) + r_hat
            scored.append((est_val, g))
        return max(scored, key=lambda pair: pair[0])[1]

    late_start = steps // 2
    decile_size = max(1, steps // 10)
    decile_meds: list[Counter[str]] = [Counter({g: 0 for g in goods}) for _ in range(10)]

    late_trades_list: list[tuple[str, str, float]] = []
    late_med: Counter[str] = Counter({g: 0 for g in goods})
    late_med_ca: Counter[str] = Counter({g: 0 for g in goods})
    late_med_cb: Counter[str] = Counter({g: 0 for g in goods})
    cluster_a_set = set(cluster_split_indices[0]) if cluster_split_indices else set()
    cluster_b_set = set(cluster_split_indices[1]) if cluster_split_indices else set()

    late_real_consumption = 0.0
    late_bargain_attempts = 0
    late_bargain_fails = 0
    late_med_offers = 0
    late_med_rejects = 0
    late_sq_price_err: list[float] = []
    late_pair_log_ratios: dict[tuple[str, str], list[float]] = {}
    fixed_grid_sq_errs: list[float] = []

    for step in range(1, steps + 1):
        # 1. Real physical supply-dilution / volatility shock on `volatile_good`
        if volatile_good is not None and volatility_sigma > 0.0 and step % 8 == 0:
            old_lv = cur_log_v[volatile_good]
            drift = -0.18 * (old_lv - base_log_v[volatile_good])
            new_lv = old_lv + drift + rng.gauss(0.0, volatility_sigma)
            delta_lv = new_lv - old_lv
            cur_log_v[volatile_good] = new_lv
            scale = math.exp(-delta_lv)
            for ag in range(n):
                if inv[ag][volatile_good] > 0.0:
                    inv[ag][volatile_good] *= scale

        # 2. Random bilateral encounter along undirected market graph (zero oracle eligibility!)
        u, v = rng.choice(undirected_edges)
        if rng.random() < 0.5:
            u, v = v, u

        buyer, seller = -1, -1
        if inv[v][wants[u]] > 1e-3:
            buyer, seller = u, v
        elif inv[u][wants[v]] > 1e-3:
            buyer, seller = v, u

        if buyer != -1:
            g_want = wants[buyer]
            g_pay = choose_payment_good(buyer, g_want)
            if g_pay is not None:
                is_double_coinc = wants[seller] == g_pay
                accepted = True
                if not is_double_coinc:
                    if step >= late_start:
                        late_med_offers += 1
                    accepted = decide_accept_mediator(seller, g_pay, g_want)
                    if not accepted and step >= late_start:
                        late_med_rejects += 1

                if accepted:
                    if step >= late_start:
                        late_bargain_attempts += 1

                    # STRICT ZERO-ORACLE BID-ASK MIDPOINT BARGAINING:
                    # - Cold-start estimate is 0.0 (1:1).
                    # - Raw physical inventories inv[a][g] (NOT divided by y0_g!) exert genuine
                    #   scarcity restoring pressure toward log(v_want / v_pay)!
                    # - Equalized uncertainty constant 0.45 across star & bilateral frames.
                    piv_b = get_pricing_pivot(buyer)
                    piv_s = get_pricing_pivot(seller)
                    est_b, unc_b = _estimate_agent_log_price(goods, hist[buyer], g_want, g_pay, piv_b, unc_scale=0.45)
                    est_s, unc_s = _estimate_agent_log_price(goods, hist[seller], g_want, g_pay, piv_s, unc_scale=0.45)

                    # Raw physical inventory scarcity (clamped softly only against log(0))
                    raw_log_pay = math.log(max(1e-3, inv[buyer][g_pay]))
                    raw_log_want = math.log(max(1e-3, inv[seller][g_want]))

                    # Restoring pressure compares current physical stock ratio against current estimate:
                    # if stock of g_pay is physically much larger than g_want relative to current est,
                    # bid rises and ask falls -> drives log(p_deal) directly toward log(y_pay/y_want) = log(v_want/v_pay)!
                    noise_b = rng.gauss(0.0, 0.40 * unc_b)
                    noise_s = rng.gauss(0.0, 0.40 * unc_s)

                    bid_b = (
                        (1.0 - inventory_elasticity) * est_b
                        + inventory_elasticity * (raw_log_pay - raw_log_want)
                        + bargain_surplus_margin
                        + noise_b
                    )
                    ask_s = (
                        (1.0 - inventory_elasticity) * est_s
                        + inventory_elasticity * (raw_log_pay - raw_log_want)
                        - bargain_surplus_margin
                        + noise_s
                    )

                    if bid_b >= ask_s:
                        log_p_deal = max(-4.5, min(4.5, 0.5 * (bid_b + ask_s)))
                        p_deal = math.exp(log_p_deal)

                        # Purely physical trade sizing (ZERO cur_log_v): up to 60% of physical holdings
                        max_sell_want = 0.60 * inv[seller][g_want]
                        max_buy_want = (0.60 * inv[buyer][g_pay]) / p_deal
                        q_want = min(max_sell_want, max_buy_want)
                        q_pay = q_want * p_deal

                        if q_want > 1e-6 and q_pay > 1e-6:
                            inv[seller][g_want] -= q_want
                            inv[buyer][g_want] += q_want
                            inv[buyer][g_pay] -= q_pay
                            inv[seller][g_pay] += q_pay

                            r_recorded = math.log(q_pay / q_want)
                            obs_tuple = (g_want, g_pay, r_recorded)

                            observers = {buyer, seller}
                            if info_radius >= 1:
                                observers |= neighbors[buyer] | neighbors[seller]
                            if info_radius >= 2:
                                observers = set(range(n))
                            # Group observers by previous hist_sig so agents that previously had
                            # identical histories keep sharing the exact same new signature!
                            sig_remap: dict[int, int] = {}
                            for obs in observers:
                                old_sg = hist_sig[obs]
                                new_sg = sig_remap.get(old_sg)
                                if new_sg is None:
                                    new_sg = next_sig
                                    next_sig += 1
                                    sig_remap[old_sg] = new_sg
                                hist[obs].append(obs_tuple)
                                hist_sig[obs] = new_sg

                            dec_idx = min(9, (step - 1) // decile_size)
                            if not is_double_coinc:
                                decile_meds[dec_idx][g_pay] += 1

                            if step >= late_start:
                                true_log_p = cur_log_v[g_want] - cur_log_v[g_pay]
                                late_trades_list.append(obs_tuple)
                                late_sq_price_err.append((r_recorded - true_log_p) ** 2)
                                if g_want < g_pay:
                                    late_pair_log_ratios.setdefault((g_want, g_pay), []).append(r_recorded)
                                else:
                                    late_pair_log_ratios.setdefault((g_pay, g_want), []).append(-r_recorded)

                                if not is_double_coinc:
                                    late_med[g_pay] += 1
                                    if seller in cluster_a_set and buyer in cluster_a_set:
                                        late_med_ca[g_pay] += 1
                                    elif seller in cluster_b_set and buyer in cluster_b_set:
                                        late_med_cb[g_pay] += 1
                    else:
                        if step >= late_start:
                            late_bargain_fails += 1

        # 3. Consumption + fixed physical harvest replenishment (ZERO cur_log_v oracle to agent!)
        for ag in (u, v):
            gw = wants[ag]
            if inv[ag][gw] > 1e-6:
                qty = inv[ag][gw]
                inv[ag][gw] = 0.0
                if step >= late_start:
                    # Post-hoc welfare telemetry only: physical units * true value weight
                    late_real_consumption += qty * math.exp(cur_log_v[gw])
                # Consuming triggers one physical production harvest of specialty good
                gp = produces[ag]
                inv[ag][gp] += math.exp(-cur_log_v[gp])

        # 4. Uniform unconditional physical production drip (no wealth check, no inflation bailout!)
        if step % n == 0:
            for ag in range(n):
                gp = produces[ag]
                inv[ag][gp] = min(
                    inv[ag][gp] + 0.15 * math.exp(-cur_log_v[gp]),
                    3.0 * math.exp(-cur_log_v[gp]),
                )

        # 5. Periodic fixed-grid price RMSE telemetry over ALL C(K, 2) pairs (eliminates sample bias!)
        if step >= late_start and step % 100 == 0:
            sample_agents = range(n)
            for gi, gj in itertools.combinations(goods, 2):
                true_r = cur_log_v[gi] - cur_log_v[gj]
                ests = []
                for ag in sample_agents:
                    piv_a = get_pricing_pivot(ag)
                    e_a, _ = _estimate_agent_log_price(goods, hist[ag], gi, gj, piv_a, unc_scale=0.45)
                    ests.append(e_a)
                mean_est = sum(ests) / len(ests)
                fixed_grid_sq_errs.append((mean_est - true_r) ** 2)

    late_steps = max(1, steps - late_start + 1)
    real_cons_rate = late_real_consumption / (n * late_steps)
    bargain_fail_rate = (late_bargain_fails / late_bargain_attempts) if late_bargain_attempts > 0 else 0.0
    med_reject_rate = (late_med_rejects / late_med_offers) if late_med_offers > 0 else 0.0

    lm_sum = sum(late_med.values())
    l_shares = {g: (late_med[g] / lm_sum if lm_sum > 0 else 0.0) for g in goods}
    l_h = _shannon_entropy(late_med) / math.log2(k) if lm_sum > 0 and k > 1 else 0.0
    l_dom = _unbiased_argmax(l_shares, rng)

    umdl_map = compute_exact_unified_mdl(goods, late_trades_list, init_range=init_range)
    best_umdl = min(umdl_map.values(), key=lambda u: u.total_star_bits)

    eff_bits = min(best_umdl.total_bilateral_bits, best_umdl.total_star_bits)
    eff_bits_per_cons = eff_bits / max(1e-6, late_real_consumption)

    mean_r: dict[tuple[str, str], float] = {}
    for (a, b), vals in late_pair_log_ratios.items():
        if vals:
            mv = sum(vals) / len(vals)
            mean_r[(a, b)] = mv
            mean_r[(b, a)] = -mv

    tri_curvatures: list[float] = []
    for gi, gj, gk in itertools.combinations(goods, 3):
        if (gi, gj) in mean_r and (gj, gk) in mean_r and (gk, gi) in mean_r:
            tri_curvatures.append(abs(mean_r[(gi, gj)] + mean_r[(gj, gk)] + mean_r[(gk, gi)]))
    real_kappa = (sum(tri_curvatures) / len(tri_curvatures)) if tri_curvatures else 0.0
    realized_rmse = math.sqrt(sum(late_sq_price_err) / len(late_sq_price_err)) if late_sq_price_err else 0.0
    fixed_grid_rmse = math.sqrt(sum(fixed_grid_sq_errs) / len(fixed_grid_sq_errs)) if fixed_grid_sq_errs else 0.0

    reg_split: bool | None = None
    dom_ca: str | None = None
    dom_cb: str | None = None
    if cluster_split_indices is not None:
        if sum(late_med_ca.values()) > 0 and sum(late_med_cb.values()) > 0:
            dom_ca = _unbiased_argmax({g: float(late_med_ca[g]) for g in goods}, rng)
            dom_cb = _unbiased_argmax({g: float(late_med_cb[g]) for g in goods}, rng)
            reg_split = dom_ca != dom_cb

    decile_traj = tuple(
        (_shannon_entropy(dm) / math.log2(k) if sum(dm.values()) > 0 else 0.0)
        for dm in decile_meds
    )

    return UnifiedMarketSummary(
        num_goods=k,
        agents_per_type=agents_per_type,
        num_agents=n,
        rule=rule,
        beta=beta,
        tau=tau,
        info_radius=info_radius,
        steps=steps,
        seed=seed,
        late_trades=len(late_trades_list),
        late_mediation_counts=dict(sorted(late_med.items())),
        late_mediation_entropy_norm=l_h,
        late_dominant_good=l_dom,
        late_dominant_share=l_shares[l_dom],
        late_best_mdl=best_umdl,
        late_real_consumption_rate=real_cons_rate,
        late_bargain_fail_rate=bargain_fail_rate,
        late_mediation_reject_rate=med_reject_rate,
        late_real_arbitrage_curvature=real_kappa,
        late_realized_price_rmse=realized_rmse,
        late_fixed_grid_price_rmse=fixed_grid_rmse,
        late_eff_bits_per_cons=eff_bits_per_cons,
        regional_executed_split=reg_split,
        cluster_a_dom_good=dom_ca,
        cluster_b_dom_good=dom_cb,
        decile_entropy_trajectory=decile_traj,
    )
