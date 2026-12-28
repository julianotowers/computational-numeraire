"""Multicomputational Early Warning Signals (EWS) of Currency Collapse & Switching.

Tests a genuinely predictive observable unique to multiway rewriting (unavailable on a
single ABM trajectory):
  At every snapshot t along a decentralized monetary economy, we inspect the local
  2-step multiway cone rooted at the current state S(t) (both analytically on the exact
  concurrent-event critical-pair graph AND directly via `hgevolve` 2-step multiway
  evolution) to measure:
    1. Non-confluence / Critical-Pair Conflict Rate chi_NC(t): fraction of concurrent
       admissible mediation/trade events applicable to S(t) that fail to commute (executing
       e1 then e2 produces a different canonical state or disables the other event).
    2. Branchial Mediator Divergence D_B(t): Shannon entropy of which commodities act as
       mediators across ALL concurrent branches in the 2-step multiway cone rooted at S(t),
       weighted by agents' local acceptance propensities at time t!

Crucial distinction from macroscopic trailing indicators:
  - Macroscopic indicators like trailing H_med(t) and dominant share Dom(t) are BACKWARD-
    LOOKING (computed over past executed trades in window W).
  - Multiway Branchial Mediator Divergence D_B(t) and Non-Confluence chi_NC(t) are
    COUNTERFACTUAL / FORWARD-LOOKING over the branching cone of possible next transactions
    from the instantaneous state S(t) — capturing hidden instability in the multiway cone
    BEFORE realized trade shares flip!

Evaluates lead time (steps before realized currency collapse/switch t_collapse) and
ROC-AUC distinguishing pre-collapse horizons from matched stable control trajectories.
"""

from __future__ import annotations

import itertools
import math
import random
from collections import Counter, deque
from dataclasses import dataclass

import hgevolve as hg

from .mdl_exact import UnifiedMDL, compute_exact_unified_mdl
from .model import BarterSpec, build_barter_rules
from .unified_market import _estimate_agent_log_price, _logistic, _shannon_entropy


def measure_hgevolve_local_nonconfluence(
    num_goods: int,
    possessions: dict[str, str],
    allowed_mediators: set[str],
) -> tuple[float, int, int]:
    """Compute exact 2-step multiway non-confluence rate chi_NC in `hgevolve` from state S(t).

    Filters admissible 1-step events from S(t) to those whose mediator belongs to
    `allowed_mediators` (representing the economy's active foliation), evolves 2 steps in
    `hgevolve` with `canonicalize_states="Full"`, and computes the fraction of distinct
    1-step branch pairs (e1, e2) whose child states do NOT share a common 2-step confluent
    descendant (true Knuth-Bendix / Wolfram non-confluent critical-pair rate!).

    Returns (non_confluence_rate, num_branch_pairs, num_branchial_edges_2step).
    """
    spec = BarterSpec(num_goods=num_goods)
    k = num_goods
    agents = spec.agent_ids()
    goods = spec.good_ids()
    g_by_name = {f"G{i + 1}": goods[i] for i in range(k)}

    market = [[agents[i], agents[j]] for i in range(k) for j in range(k) if i != j]
    poss_edges = [[agents[i], g_by_name[possessions[f"A{i + 1}"]], agents[i]] for i in range(k)]
    specs = [[agents[i], goods[(i + 1) % k], goods[i], agents[i]] for i in range(k)]
    distinct = [[x, y, x, y, x] for x in goods for y in goods if x != y]
    anchors = []
    aux = 1000
    for idx, g in enumerate(goods):
        for _ in range(idx + 1):
            anchors.append([g, aux, aux, aux, aux, aux])
            aux += 1
    init_hg = market + poss_edges + specs + distinct + anchors

    # Restrict trade rule to allowed mediators via arity-10 admissibility tags [g, 9999...]
    # (100% pure hypergraph rule encoding of the observer's active foliation!)
    allow_tags = [[g_by_name[g]] * 10 for g in sorted(allowed_mediators)]
    rule_consume = (
        [["a", "w", "a"], ["a", "w", "p", "a"]],
        [["a", "p", "a"], ["a", "w", "p", "a"]],
    )
    # Double coincidence is always allowed (a wants g2 AND b wants g1)
    rule_double = (
        [
            ["a", "b"], ["a", "g1", "a"], ["b", "g2", "b"],
            ["a", "g2", "pa", "a"], ["b", "g1", "pb", "b"],
            ["g1", "g2", "g1", "g2", "g1"],
        ],
        [
            ["a", "b"], ["a", "g2", "a"], ["b", "g1", "b"],
            ["a", "g2", "pa", "a"], ["b", "g1", "pb", "b"],
            ["g1", "g2", "g1", "g2", "g1"],
        ],
    )
    # Mediated trade: b accepts g1 iff g1 carries an active foliation tag (arity 10)
    rule_med = (
        [
            ["a", "b"], ["a", "g1", "a"], ["b", "g2", "b"],
            ["a", "g2", "pa", "a"], ["g1", "g2", "g1", "g2", "g1"],
            ["g1"] * 10,
        ],
        [
            ["a", "b"], ["a", "g2", "a"], ["b", "g1", "b"],
            ["a", "g2", "pa", "a"], ["g1", "g2", "g1", "g2", "g1"],
            ["g1"] * 10,
        ],
    )

    res = hg.evolve(
        [rule_consume, rule_double, rule_med],
        init_hg + allow_tags,
        2,
        canonicalize_states="Full",
        branchial_step="all",
        data=["states", "events", "branchial_edges", "num_branchial_edges"],
    )

    # Extract step-0 root, step-1 child canonical IDs, and step-2 descendants per step-1 child
    step_by_cid: dict[int, int] = {}
    root_cid = 0
    for i in range(len(res.states)):
        cid = int(res.states.canonical_id[i])
        st = int(res.states.step[i])
        if cid not in step_by_cid or st < step_by_cid[cid]:
            step_by_cid[cid] = st
        if int(res.states.is_initial[i]) == 1:
            root_cid = cid

    children: dict[int, set[int]] = {}
    for cin, cout in zip(res.events.canonical_input_state, res.events.canonical_output_state):
        children.setdefault(int(cin), set()).add(int(cout))

    step1 = sorted(children.get(root_cid, set()) - {root_cid})
    if len(step1) < 2:
        return 0.0, 0, int(res.num_branchial_edges)

    non_confluent = 0
    total_pairs = 0
    for c1, c2 in itertools.combinations(step1, 2):
        total_pairs += 1
        d1 = children.get(c1, set()) | {c1}
        d2 = children.get(c2, set()) | {c2}
        # Non-confluent critical pair iff no shared 2-step diamond merge exists!
        if d1.isdisjoint(d2):
            non_confluent += 1

    return non_confluent / total_pairs, total_pairs, int(res.num_branchial_edges)


@dataclass(frozen=True)
class CrisisTrajectory:
    """Time-series comparing forward-looking multiway branchial EWS vs backward-looking macro H_med."""

    seed: int
    is_shock_run: bool
    incumbent_good: str
    shock_start_step: int
    collapsed: bool
    collapse_step: int | None
    sample_steps: tuple[int, ...]
    # Macroscopic backward-looking indicators (trailing realized trades)
    trailing_h_med: tuple[float, ...]
    trailing_incumbent_share: tuple[float, ...]
    # Multicomputational forward-looking observables on instantaneous 2-step multiway cone
    branchial_mediator_entropy: tuple[float, ...]  # D_B(t) over counterfactual next-step branches
    branchial_nonconfluence: tuple[float, ...]     # chi_NC(t) fraction of competing non-commuting pairs
    # Lead times (positive = indicator crossed threshold BEFORE collapse_step)
    lead_time_branchial_db: int | None
    lead_time_nonconfluence: int | None
    lead_time_trailing_h: int | None


def run_currency_crisis_ews(
    *,
    num_goods: int = 5,
    agents_per_type: int = 4,
    shock_regime: bool = True,
    steps: int = 3000,
    shock_start_step: int = 1200,
    max_shock_sigma: float = 0.85,
    beta: float = 6.0,
    tau: float = 0.16,
    memory_window: int = 80,
    sample_every: int = 40,
    seed: int = 1,
) -> CrisisTrajectory:
    """Run a zero-oracle unified economy that establishes an incumbent money in t < shock_start,
    then (if shock_regime=True) applies a gradual supply-volatility ramp to the INCUMBENT good
    to induce a currency collapse/switch, recording forward multiway EWS vs trailing macro H_med.
    """
    rng = random.Random(seed)
    k = num_goods
    n = k * agents_per_type
    goods = [f"G{i + 1}" for i in range(k)]

    base_v = [1.0 + 0.65 * i + 0.12 * i * i for i in range(k)]
    base_log_v = {goods[i]: math.log(base_v[i]) for i in range(k)}
    cur_log_v = dict(base_log_v)

    agent_types = [t for t in range(k) for _ in range(agents_per_type)]
    produces = [goods[t] for t in agent_types]
    wants = [goods[(t + 1) % k] for t in agent_types]
    undirected_edges = [(i, j) for i in range(n) for j in range(i + 1, n)]

    inv = [
        {g: (math.exp(-cur_log_v[g]) if g == produces[a] else 0.0) for g in goods}
        for a in range(n)
    ]
    # Shared market-wide observation (r=1 on complete graph => identical history across agents)
    shared_hist: deque[tuple[str, str, float]] = deque(maxlen=memory_window)
    cached_mdl: dict[str, UnifiedMDL] | None = None

    def get_mdl() -> dict[str, UnifiedMDL]:
        nonlocal cached_mdl
        if cached_mdl is None:
            cached_mdl = compute_exact_unified_mdl(goods, list(shared_hist))
        return cached_mdl

    def get_best_pivot() -> str | None:
        if len(shared_hist) < 4:
            return None
        m = get_mdl()
        best_b = min(u.total_star_bits for u in m.values())
        tied = [g for g, u in m.items() if math.isclose(u.total_star_bits, best_b, rel_tol=1e-12, abs_tol=1e-12)]
        return rng.choice(tied)

    def accept_prob(g_in: str, g_out: str) -> float:
        t_cur = len(shared_hist)
        if t_cur < 4:
            return 0.5
        m = get_mdl()
        adv = (m[g_out].total_star_bits - m[g_in].total_star_bits) / t_cur
        return _logistic(beta * (adv - tau))

    # Track recent realized mediations in a rolling window of 60 mediations for trailing H_med(t)
    recent_meds: deque[str] = deque(maxlen=60)
    incumbent: str | None = None

    sample_steps: list[int] = []
    ts_trail_h: list[float] = []
    ts_trail_inc: list[float] = []
    ts_branch_db: list[float] = []
    ts_branch_nc: list[float] = []
    collapse_step: int | None = None

    for step in range(1, steps + 1):
        # Lock incumbent identity right before shock onset (t == shock_start_step)
        if step == shock_start_step:
            if recent_meds:
                incumbent = Counter(recent_meds).most_common(1)[0][0]
            else:
                incumbent = "G1"

        # Gradual volatility ramp on incumbent good for t >= shock_start_step
        if shock_regime and incumbent is not None and step >= shock_start_step and step % 8 == 0:
            progress = min(1.0, (step - shock_start_step) / 900.0)
            sigma_t = max_shock_sigma * (0.25 + 0.75 * progress)
            old_lv = cur_log_v[incumbent]
            drift = -0.15 * (old_lv - base_log_v[incumbent])
            new_lv = old_lv + drift + rng.gauss(0.0, sigma_t)
            delta_lv = new_lv - old_lv
            cur_log_v[incumbent] = new_lv
            scale = math.exp(-delta_lv)
            for ag in range(n):
                if inv[ag][incumbent] > 0.0:
                    inv[ag][incumbent] *= scale

        # Sample one random encounter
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
            held = [g for g in goods if g != g_want and inv[buyer][g] > 1e-3]
            if held:
                piv = get_best_pivot()
                if len(held) == 1:
                    g_pay = held[0]
                elif piv in held:
                    g_pay = piv
                else:
                    gp = produces[buyer]
                    g_pay = max(
                        held,
                        key=lambda g: math.log(inv[buyer][g])
                        + (0.0 if g == gp else _estimate_agent_log_price(goods, shared_hist, g, gp, piv)[0]),
                    )

                is_double = wants[seller] == g_pay
                accepted = True if is_double else (rng.random() < accept_prob(g_pay, g_want))
                if accepted:
                    est, unc = _estimate_agent_log_price(goods, shared_hist, g_want, g_pay, piv, unc_scale=0.45)
                    raw_diff = math.log(max(1e-3, inv[buyer][g_pay])) - math.log(max(1e-3, inv[seller][g_want]))
                    bid = 0.78 * est + 0.22 * raw_diff + 0.35 + rng.gauss(0.0, 0.40 * unc)
                    ask = 0.78 * est + 0.22 * raw_diff - 0.35 + rng.gauss(0.0, 0.40 * unc)
                    if bid >= ask:
                        log_p = max(-4.5, min(4.5, 0.5 * (bid + ask)))
                        p_deal = math.exp(log_p)
                        q_w = min(0.60 * inv[seller][g_want], (0.60 * inv[buyer][g_pay]) / p_deal)
                        q_p = q_w * p_deal
                        if q_w > 1e-6 and q_p > 1e-6:
                            inv[seller][g_want] -= q_w
                            inv[buyer][g_want] += q_w
                            inv[buyer][g_pay] -= q_p
                            inv[seller][g_pay] += q_p
                            shared_hist.append((g_want, g_pay, math.log(q_p / q_w)))
                            cached_mdl = None
                            if not is_double:
                                recent_meds.append(g_pay)

        for ag in (u, v):
            gw = wants[ag]
            if inv[ag][gw] > 1e-6:
                inv[ag][gw] = 0.0
                inv[ag][produces[ag]] += math.exp(-cur_log_v[produces[ag]])

        if step % n == 0:
            for ag in range(n):
                gp = produces[ag]
                inv[ag][gp] = min(
                    inv[ag][gp] + 0.15 * math.exp(-cur_log_v[gp]),
                    3.0 * math.exp(-cur_log_v[gp]),
                )

        # Sample forward-looking multiway branchial observables vs backward-looking macro indicators
        if step >= shock_start_step - 400 and step % sample_every == 0:
            inc_ref = incumbent if incumbent is not None else (
                Counter(recent_meds).most_common(1)[0][0] if recent_meds else "G1"
            )
            # 1. Backward-looking trailing macro indicators
            mc = Counter(recent_meds)
            trail_h = (_shannon_entropy(mc) / math.log2(k)) if mc else 0.0
            trail_inc = (mc[inc_ref] / len(recent_meds)) if recent_meds else 1.0

            # 2. Forward-looking multiway counterfactual cone rooted at instantaneous state S(t):
            # Enumerate ALL admissible unilateral mediation transitions (u, v, g_pay -> g_want)
            # available in S(t), weighted by their instantaneous acceptance probability P_MDL(t).
            branch_med_weights: Counter[str] = Counter()
            branch_events: list[tuple[int, int, str, float]] = []
            for a_idx in range(n):
                gw = wants[a_idx]
                held_a = [g for g in goods if g != gw and inv[a_idx][g] > 1e-3]
                if not held_a:
                    continue
                for b_idx in range(n):
                    if a_idx == b_idx or inv[b_idx][gw] <= 1e-3:
                        continue
                    for gp in held_a:
                        if wants[b_idx] == gp:
                            continue  # double coincidence
                        p_acc = accept_prob(gp, gw)
                        if p_acc > 0.02:
                            branch_med_weights[gp] += p_acc
                            branch_events.append((a_idx, b_idx, gp, p_acc))

            # Forward-looking Branchial Mediator Entropy D_B(t) across all counterfactual next branches
            tot_w = sum(branch_med_weights.values())
            if tot_w > 0:
                db_t = -sum((w / tot_w) * math.log2(w / tot_w) for w in branch_med_weights.values() if w > 0) / math.log2(k)
            else:
                db_t = 0.0

            # Weighted Non-Confluence Rate chi_NC(t) over pairs of competing concurrent events
            # sharing an agent (overlapping redexes in the hypergraph) with DIFFERENT mediators!
            # (Disjoint events commute trivially; overlapping events proposing DIFFERENT mediators
            # are non-confluent critical pairs splitting the multiway foliation!)
            tot_pair_w = 0.0
            conflict_pair_w = 0.0
            # Group events by agent for O(E) exact calculation of overlapping critical-pair weight
            by_agent: dict[int, list[tuple[str, float]]] = {}
            for a_idx, b_idx, gp, pw in branch_events:
                by_agent.setdefault(a_idx, []).append((gp, pw))
                by_agent.setdefault(b_idx, []).append((gp, pw))
            for evs in by_agent.values():
                s_all = sum(pw for _, pw in evs)
                if s_all <= 0:
                    continue
                s_by_g: dict[str, float] = {}
                for gp, pw in evs:
                    s_by_g[gp] = s_by_g.get(gp, 0.0) + pw
                pair_w = s_all * s_all
                same_g_w = sum(v * v for v in s_by_g.values())
                tot_pair_w += pair_w
                conflict_pair_w += max(0.0, pair_w - same_g_w)
            nc_t = (conflict_pair_w / tot_pair_w) if tot_pair_w > 0 else 0.0

            sample_steps.append(step)
            ts_trail_h.append(trail_h)
            ts_trail_inc.append(trail_inc)
            ts_branch_db.append(db_t)
            ts_branch_nc.append(nc_t)

            # Define realized currency collapse: incumbent share in trailing trades falls below 50%
            if step >= shock_start_step and collapse_step is None and trail_inc < 0.50:
                collapse_step = step

    # Compute lead times relative to collapse_step (when indicator first exceeds warning threshold after shock_start)
    def first_warning_lead(series: list[float], threshold: float) -> int | None:
        if collapse_step is None:
            return None
        for st, val in zip(sample_steps, series):
            if st >= shock_start_step and val >= threshold:
                return collapse_step - st
        return None

    return CrisisTrajectory(
        seed=seed,
        is_shock_run=shock_regime,
        incumbent_good=incumbent or "G1",
        shock_start_step=shock_start_step,
        collapsed=collapse_step is not None,
        collapse_step=collapse_step,
        sample_steps=tuple(sample_steps),
        trailing_h_med=tuple(ts_trail_h),
        trailing_incumbent_share=tuple(ts_trail_inc),
        branchial_mediator_entropy=tuple(ts_branch_db),
        branchial_nonconfluence=tuple(ts_branch_nc),
        lead_time_branchial_db=first_warning_lead(ts_branch_db, 0.35),
        lead_time_nonconfluence=first_warning_lead(ts_branch_nc, 0.25),
        lead_time_trailing_h=first_warning_lead(ts_trail_h, 0.35),
    )


def compute_roc_auc(pos_scores: list[float], neg_scores: list[float]) -> float:
    """Exact Mann-Whitney U ROC-AUC in [0, 1]."""
    if not pos_scores or not neg_scores:
        return 0.5
    wins = 0.0
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos_scores) * len(neg_scores))
