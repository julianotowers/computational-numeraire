"""Endogenous compression-driven adaptive observers on top of hgevolve.

Supports two architectures with ZERO exogenous storage-cost advantage:
  1. `mode="global"`: a single bounded observer tracks empirical trade/MDL compression
     across the whole market.
  2. `mode="local"` (strictly decentralized): every agent A_i maintains its OWN private
     credibility vector updated ONLY from trades that A_i directly participated in
     (zero global state, zero central auctioneer).

Also records native Wolfram multicomputational observables per epoch:
  - branchial density (`branchial_edges / events`)
  - causal density (`causal_edges / events`)
  - per-epoch mediator entropy across concurrent branches
"""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass
from typing import Literal

import hgevolve as hg

from .model import BarterSpec, build_barter_rules, decode_edges, decode_state
from .observer import PivotMDL, compute_mdl_comparison


@dataclass(frozen=True)
class AdaptiveRunSummary:
    """Result of one multi-epoch adaptive bounded-observer simulation."""

    num_goods: int
    observer_mode: str
    compression_pressure: float
    seed: int
    epochs: int
    total_trades: int
    total_mediated: int
    total_consumptions: int
    mediation_counts: dict[str, int]
    mediation_shares: dict[str, float]
    mediation_entropy_norm: float
    dominant_good: str
    dominant_share: float
    trade_pair_counts: dict[tuple[str, str], int]
    bilateral_mdl_bits: float
    best_pivot: PivotMDL
    late_mediation_entropy_norm: float
    late_dominant_good: str
    late_dominant_share: float
    late_best_pivot: PivotMDL
    mean_branchial_density: float
    late_branchial_density: float
    mean_causal_density: float
    late_causal_density: float
    late_agent_consensus: float  # 1.0 = all agents agree on the same top good; lower = local divergence
    agent_top_goods: dict[str, str]
    credibility_trajectory: tuple[dict[str, float], ...]


def _shannon_entropy(counts: Counter[str]) -> float:
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    h = 0.0
    for c in counts.values():
        if c > 0:
            p = c / total
            h -= p * math.log2(p)
    return h


def _unbiased_argmax(values: dict[str, float], rng: random.Random) -> str:
    """Return key with maximum value, breaking ties uniformly at random."""
    max_val = max(values.values())
    tied = [k for k, v in values.items() if math.isclose(v, max_val, rel_tol=1e-12, abs_tol=1e-12)]
    return rng.choice(tied)


def _reconstruct_state_hypergraph(
    spec: BarterSpec,
    possessions: dict[str, str],
) -> list[list[int]]:
    """Rebuild canonical integer hypergraph for `spec` with updated agent possessions."""
    k = spec.num_goods
    agents = spec.agent_ids()
    goods = spec.good_ids()
    good_id_by_name = {f"G{i + 1}": goods[i] for i in range(k)}

    if spec.market_edges is None:
        market = [[agents[i], agents[j]] for i in range(k) for j in range(k) if i != j]
    else:
        market = [[agents[i], agents[j]] for i, j in spec.market_edges]

    poss_edges = [
        [agents[i], good_id_by_name[possessions[f"A{i + 1}"]], agents[i]]
        for i in range(k)
    ]
    specs = [[agents[i], goods[(i + 1) % k], goods[i], agents[i]] for i in range(k)]
    distinct_goods = [[x, y, x, y, x] for x in goods for y in goods if x != y]

    anchors: list[list[int]] = []
    aux = 1000
    for idx, g in enumerate(goods):
        for _ in range(idx + 1):
            anchors.append([g, aux, aux, aux, aux, aux])
            aux += 1

    return market + poss_edges + specs + distinct_goods + anchors


def run_adaptive_compression_observer(
    spec: BarterSpec,
    *,
    compression_pressure: float,
    observer_mode: Literal["global", "local"] = "global",
    epochs: int = 12,
    epoch_steps: int = 5,
    epoch_budget: int = 30,
    memory_decay: float = 0.60,
    seed: int = 1,
) -> AdaptiveRunSummary:
    """Run an endogenous, zero-exogenous-bias adaptive observer across epochs.

    Symmetry-fairness guarantees:
      - All K goods start with identical credibility 1/K and zero storage cost.
      - Per-seed random tie-breaking noise + unbiased argmax eliminate lexicographic
        or C++ vertex-order bias.
      - In `observer_mode="local"`, each agent updates and queries ONLY its own
        private memory vector from trades it personally participated in.
    """
    if observer_mode not in ("global", "local"):
        raise ValueError(f"observer_mode must be 'global' or 'local', got {observer_mode!r}")

    rng = random.Random(seed)
    k = spec.num_goods
    goods = [f"G{i + 1}" for i in range(k)]
    agents = [f"A{i + 1}" for i in range(k)]
    rules = build_barter_rules()

    current_poss = {f"A{i + 1}": f"G{i + 1}" for i in range(k)}

    global_cred = {g: 1.0 / k for g in goods}
    local_cred = {a: {g: 1.0 / k for g in goods} for a in agents}
    cred_history: list[dict[str, float]] = [dict(global_cred)]

    total_med: Counter[str] = Counter({g: 0 for g in goods})
    total_pairs: Counter[tuple[str, str]] = Counter()
    late_med: Counter[str] = Counter({g: 0 for g in goods})
    late_pairs: Counter[tuple[str, str]] = Counter()
    late_start = epochs // 2
    total_trades = 0
    total_consumes = 0

    all_branch_dens: list[float] = []
    late_branch_dens: list[float] = []
    all_causal_dens: list[float] = []
    late_causal_dens: list[float] = []

    for ep in range(epochs):
        initial_hg = _reconstruct_state_hypergraph(spec, current_poss)
        lam = float(compression_pressure)
        ep_global = dict(global_cred)
        ep_local = {a: dict(c) for a, c in local_cred.items()}
        # Independent tiny tie-break noise per good (global) or per (agent, good) (local)
        # so exact equal-cost transitions are broken uniformly at random, not by vertex order.
        tie_scale = 1e-3 if ep == 0 else 1e-5
        ep_tie_global = {g: rng.uniform(0.0, tie_scale) for g in goods}
        ep_tie_local = {a: {g: rng.uniform(0.0, tie_scale) for g in goods} for a in agents}

        def transition_cost(
            parent_edges: list[list[int]],
            child_edges: list[list[int]],
            _mode: str = observer_mode,
            _gcred: dict[str, float] = ep_global,
            _lcred: dict[str, dict[str, float]] = ep_local,
            _gtie: dict[str, float] = ep_tie_global,
            _ltie: dict[str, dict[str, float]] = ep_tie_local,
            _lam: float = lam,
        ) -> float:
            p_in, wants, produces = decode_edges(parent_edges)
            p_out, _, _ = decode_edges(child_edges)
            changed = [a for a in p_in if p_in[a] != p_out[a]]
            if len(changed) == 1:
                return 0.05
            c = 0.50
            if _mode == "global":
                for a in changed:
                    g_new = p_out[a]
                    if wants[a] != g_new:
                        c += _lam * (1.0 - _gcred[g_new]) + _gtie[g_new]
                if _lam > 0.0:
                    active_meds = {
                        g for a, g in p_out.items() if g != produces[a] and g != wants[a]
                    }
                    if len(active_meds) > 1:
                        c += 0.25 * _lam * (len(active_meds) - 1)
            else:
                # Strictly local decentralized cost: ONLY the receiving agent's own memory
                for a in changed:
                    g_new = p_out[a]
                    if wants[a] != g_new:
                        c += _lam * (1.0 - _lcred[a][g_new]) + _ltie[a][g_new]
            return c

        res = hg.evolve(
            rules,
            initial_hg,
            epoch_steps,
            canonicalize_states="None",
            branchial_step="all",
            search="BestFirst",
            search_budget=epoch_budget,
            transition_cost=transition_cost,
            random_seed=rng.randint(1, 2**31 - 1),
            data=[
                "states",
                "events",
                "num_states",
                "num_events",
                "num_causal_edges",
                "num_branchial_edges",
            ],
        )

        ev_n = max(1, int(res.num_events))
        b_dens = int(res.num_branchial_edges) / ev_n
        c_dens = int(res.num_causal_edges) / ev_n
        all_branch_dens.append(b_dens)
        all_causal_dens.append(c_dens)
        if ep >= late_start:
            late_branch_dens.append(b_dens)
            late_causal_dens.append(c_dens)

        cid_to_poss: dict[int, dict[str, str]] = {}
        wants_map: dict[str, str] = {}
        max_step = -1
        frontier_cids: list[int] = []
        for i in range(len(res.states)):
            cid = int(res.states.canonical_id[i])
            st = int(res.states.step[i])
            poss, wants, _ = decode_state(res.states.edges[i])
            cid_to_poss[cid] = poss
            wants_map = wants
            if st > max_step:
                max_step = st
                frontier_cids = [cid]
            elif st == max_step:
                frontier_cids.append(cid)

        ep_med: Counter[str] = Counter({g: 0 for g in goods})
        ep_pairs: Counter[tuple[str, str]] = Counter()
        agent_ep_seen: dict[str, Counter[str]] = {a: Counter() for a in agents}
        agent_ep_med: dict[str, Counter[str]] = {a: Counter() for a in agents}

        for ridx, cin, cout in zip(
            res.events.rule_index,
            res.events.canonical_input_state,
            res.events.canonical_output_state,
        ):
            r = int(ridx)
            if r == 0:
                total_consumes += 1
            elif r == 1:
                total_trades += 1
                p_in = cid_to_poss[int(cin)]
                p_out = cid_to_poss[int(cout)]
                changed = [a for a in p_in if p_in[a] != p_out[a]]
                if len(changed) != 2:
                    continue
                a, b = changed
                ga, gb = p_out[a], p_out[b]
                pair = (ga, gb) if ga < gb else (gb, ga)
                ep_pairs[pair] += 1
                total_pairs[pair] += 1
                if ep >= late_start:
                    late_pairs[pair] += 1

                # Both participating agents observe the two goods traded in their own encounter
                for participant in (a, b):
                    agent_ep_seen[participant][ga] += 1
                    agent_ep_seen[participant][gb] += 1

                if wants_map[a] != ga:
                    ep_med[ga] += 1
                    total_med[ga] += 1
                    agent_ep_med[a][ga] += 1
                    agent_ep_med[b][ga] += 1
                    if ep >= late_start:
                        late_med[ga] += 1
                if wants_map[b] != gb:
                    ep_med[gb] += 1
                    total_med[gb] += 1
                    agent_ep_med[a][gb] += 1
                    agent_ep_med[b][gb] += 1
                    if ep >= late_start:
                        late_med[gb] += 1

        # Update global credibility (used in global mode; tracked as reference)
        ep_med_sum = sum(ep_med.values())
        ep_pair_sum = sum(ep_pairs.values())
        if ep_med_sum > 0 and ep_pair_sum > 0:
            raw_sig = {
                g: 0.65 * (ep_med[g] / ep_med_sum)
                + 0.35 * (sum(c for p, c in ep_pairs.items() if g in p) / ep_pair_sum)
                for g in goods
            }
            s_tot = sum(raw_sig.values())
            for g in goods:
                global_cred[g] = memory_decay * global_cred[g] + (1.0 - memory_decay) * (
                    raw_sig[g] / s_tot
                )
            g_sum = sum(global_cred.values())
            global_cred = {g: global_cred[g] / g_sum for g in goods}

        # Update each agent's private local credibility strictly from its own trades
        for a in agents:
            seen_tot = sum(agent_ep_seen[a].values())
            med_tot = sum(agent_ep_med[a].values())
            if seen_tot > 0:
                a_sig: dict[str, float] = {}
                for g in goods:
                    s_part = agent_ep_seen[a][g] / seen_tot
                    m_part = (agent_ep_med[a][g] / med_tot) if med_tot > 0 else s_part
                    a_sig[g] = 0.65 * m_part + 0.35 * s_part
                a_sum = sum(a_sig.values())
                if a_sum > 0:
                    for g in goods:
                        local_cred[a][g] = memory_decay * local_cred[a][g] + (
                            1.0 - memory_decay
                        ) * (a_sig[g] / a_sum)
                    lc_sum = sum(local_cred[a].values())
                    local_cred[a] = {g: local_cred[a][g] / lc_sum for g in goods}

        if observer_mode == "global":
            cred_history.append(dict(global_cred))
        else:
            avg_local = {g: sum(local_cred[a][g] for a in agents) / k for g in goods}
            cred_history.append(avg_local)

        if frontier_cids:
            next_cid = rng.choice(frontier_cids)
            current_poss = dict(cid_to_poss[next_cid])

    med_sum = sum(total_med.values())
    med_shares = {g: (total_med[g] / med_sum if med_sum > 0 else 0.0) for g in goods}
    h_norm = _shannon_entropy(total_med) / math.log2(k) if med_sum > 0 and k > 1 else 0.0
    dom_good = _unbiased_argmax(med_shares, rng)
    bilateral_bits, pivot_map = compute_mdl_comparison(goods, total_pairs)
    best_pivot = min(pivot_map.values(), key=lambda p: p.total_bits)

    late_med_sum = sum(late_med.values())
    late_shares = {g: (late_med[g] / late_med_sum if late_med_sum > 0 else 0.0) for g in goods}
    late_h_norm = _shannon_entropy(late_med) / math.log2(k) if late_med_sum > 0 and k > 1 else 0.0
    late_dom_good = _unbiased_argmax(late_shares, rng)
    _, late_pivot_map = compute_mdl_comparison(goods, late_pairs)
    late_best_pivot = min(late_pivot_map.values(), key=lambda p: p.total_bits)

    # Measure inter-agent consensus on top monetary good
    if observer_mode == "local":
        agent_top = {a: _unbiased_argmax(local_cred[a], rng) for a in agents}
    else:
        top_g = _unbiased_argmax(global_cred, rng)
        agent_top = {a: top_g for a in agents}
    top_counts = Counter(agent_top.values())
    consensus = max(top_counts.values()) / k if k > 0 else 0.0

    return AdaptiveRunSummary(
        num_goods=k,
        observer_mode=observer_mode,
        compression_pressure=compression_pressure,
        seed=seed,
        epochs=epochs,
        total_trades=total_trades,
        total_mediated=med_sum,
        total_consumptions=total_consumes,
        mediation_counts=dict(sorted(total_med.items())),
        mediation_shares=med_shares,
        mediation_entropy_norm=h_norm,
        dominant_good=dom_good,
        dominant_share=med_shares[dom_good],
        trade_pair_counts=dict(sorted(total_pairs.items())),
        bilateral_mdl_bits=bilateral_bits,
        best_pivot=best_pivot,
        late_mediation_entropy_norm=late_h_norm,
        late_dominant_good=late_dom_good,
        late_dominant_share=late_shares[late_dom_good],
        late_best_pivot=late_best_pivot,
        mean_branchial_density=sum(all_branch_dens) / max(1, len(all_branch_dens)),
        late_branchial_density=sum(late_branch_dens) / max(1, len(late_branch_dens)),
        mean_causal_density=sum(all_causal_dens) / max(1, len(all_causal_dens)),
        late_causal_density=sum(late_causal_dens) / max(1, len(late_causal_dens)),
        late_agent_consensus=consensus,
        agent_top_goods=agent_top,
        credibility_trajectory=tuple(cred_history),
    )
