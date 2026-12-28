"""Extensions for publication rigor:
  1. Multi-agent populations (m agents per good type, total N = m * K) running on the
     exact same hgevolve rewriting rules (arity 7 anchors preserve agent identities).
  2. Non-unit exchange ratios p_ij and discrete arbitrage curvature (holonomy):
       kappa_{ijk} = |log(p_ij * p_jk * p_ki)|
     connecting emergent medium of exchange to coherent unit-of-account pricing.
"""

from __future__ import annotations

import itertools
import math
import random
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Literal, Sequence

import hgevolve as hg

from .model import build_barter_rules
from .observer import PivotMDL, compute_mdl_comparison


@dataclass(frozen=True)
class MultiAgentSpec:
    """Population with `agents_per_type` distinct agents for each of `num_goods` good types."""

    num_goods: int = 4
    agents_per_type: int = 2
    market_edges: tuple[tuple[int, int], ...] | None = None

    @property
    def num_agents(self) -> int:
        return self.num_goods * self.agents_per_type

    def agent_labels(self) -> list[str]:
        return [
            f"A{t + 1}_{c + 1}"
            for t in range(self.num_goods)
            for c in range(self.agents_per_type)
        ]

    def build_hypergraph(self, possessions: dict[str, str] | None = None) -> list[list[int]]:
        k = self.num_goods
        m = self.agents_per_type
        n = k * m
        goods = [100 + i for i in range(k)]
        good_by_name = {f"G{i + 1}": goods[i] for i in range(k)}
        agents = [i + 1 for i in range(n)]
        labels = self.agent_labels()

        if self.market_edges is None:
            market = [[agents[i], agents[j]] for i in range(n) for j in range(n) if i != j]
        else:
            market = [[agents[i], agents[j]] for i, j in self.market_edges]

        poss_edges: list[list[int]] = []
        spec_edges: list[list[int]] = []
        for idx in range(n):
            g_type = idx // m
            w_type = (g_type + 1) % k
            label = labels[idx]
            held_good = good_by_name[possessions[label]] if possessions is not None else goods[g_type]
            poss_edges.append([agents[idx], held_good, agents[idx]])
            spec_edges.append([agents[idx], goods[w_type], goods[g_type], agents[idx]])

        distinct_goods = [[x, y, x, y, x] for x in goods for y in goods if x != y]

        # Arity-6 anchors for goods G1..GK
        good_anchors: list[list[int]] = []
        aux = 1000
        for idx, g in enumerate(goods):
            for _ in range(idx + 1):
                good_anchors.append([g, aux, aux, aux, aux, aux])
                aux += 1

        # Arity-7 anchors for agents 1..N (invisible to all rules)
        agent_anchors: list[list[int]] = []
        aux_a = 5000
        for idx, a in enumerate(agents):
            for _ in range(idx + 1):
                agent_anchors.append([a, aux_a, aux_a, aux_a, aux_a, aux_a, aux_a])
                aux_a += 1

        return market + poss_edges + spec_edges + distinct_goods + good_anchors + agent_anchors


def decode_multiagent_edges(
    edge_vertices: Iterable[Sequence[int]],
    agents_per_type: int,
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Decode multi-agent hypergraph edges into (possessions, wants, produces)."""
    verts = [list(e) for e in edge_vertices]
    good_deg = Counter(e[0] for e in verts if len(e) == 6)
    good_name = {v: f"G{deg}" for v, deg in good_deg.items()}

    agent_deg = Counter(e[0] for e in verts if len(e) == 7)
    agent_name: dict[int, str] = {}
    for v, deg in agent_deg.items():
        idx = deg - 1
        t = idx // agents_per_type
        c = idx % agents_per_type
        agent_name[v] = f"A{t + 1}_{c + 1}"

    wants: dict[str, str] = {}
    produces: dict[str, str] = {}
    for e in verts:
        if len(e) == 4:
            a, w, p, _ = e
            lbl = agent_name[a]
            wants[lbl] = good_name[w]
            produces[lbl] = good_name[p]

    poss: dict[str, str] = {}
    for e in verts:
        if len(e) == 3:
            a, g, _ = e
            poss[agent_name[a]] = good_name[g]

    return poss, wants, produces


def _shannon_entropy(counts: Counter[str]) -> float:
    tot = sum(counts.values())
    if tot <= 0:
        return 0.0
    return -sum((c / tot) * math.log2(c / tot) for c in counts.values() if c > 0)


def _unbiased_argmax(values: dict[str, float], rng: random.Random) -> str:
    mv = max(values.values())
    tied = [k for k, v in values.items() if math.isclose(v, mv, rel_tol=1e-12, abs_tol=1e-12)]
    return rng.choice(tied)


@dataclass(frozen=True)
class MultiAgentSummary:
    num_goods: int
    agents_per_type: int
    num_agents: int
    observer_mode: str
    compression_pressure: float
    seed: int
    late_mediation_entropy_norm: float
    late_dominant_good: str
    late_dominant_share: float
    late_best_pivot: PivotMDL
    late_branchial_density: float
    late_causal_density: float
    late_arbitrage_curvature: float
    late_price_coherence: float


def compute_arbitrage_curvature(
    goods: list[str],
    pair_counts: Counter[tuple[str, str]],
    pivot_good: str,
    *,
    bargaining_sigma: float = 0.20,
    seed: int = 1,
) -> tuple[float, float]:
    """Compute discrete gauge/arbitrage holonomy curvature kappa across all good triangles.

    Economic price-formation model coupled to the observed multiway trade graph:
      - Fundamental log-values v_i are assigned to goods (non-unit ratios v_i / v_j != 1).
      - Direct bilateral trades off the pivot star negotiate independent noisy ratios
        log(p_ij) = log(v_i / v_j) + eta_ij with noise std scaling as sigma / sqrt(n_ij),
        or pure bargaining noise sigma if directly bargained without a common unit of account.
      - Trades mediated through the emergent numeraire g* establish posted star quotes
        log(q_i) = log(v_i / v_{g*}) + eps_i, inducing arbitrage-free cross rates
        log(p_ij^{star}) = log(q_i) - log(q_j) whose triangle holonomy is identically zero.
      - Observed effective exchange rate for pair (i, j) blends direct bilateral quotes and
        pivot-implied quotes weighted by the empirical star-coverage weight w_star:
          w_ij = (pivot_coverage_weight) for pairs routed via g*, vs direct bilateral share.

    Returns (mean_triangle_curvature, coherence_index in [0, 1] where 1 = zero arbitrage).
    """
    rng = random.Random(seed)
    # Distinct non-unit fundamental values (e.g. 1.0, 1.7, 2.9, 4.3, ...)
    log_v = {g: math.log(1.0 + 0.85 * idx + 0.15 * idx * idx) for idx, g in enumerate(goods)}

    total_trades = sum(pair_counts.values())
    if total_trades == 0 or len(goods) < 3:
        return 0.0, 1.0

    # Empirical share of trades routed through the pivot star
    star_trades = sum(c for p, c in pair_counts.items() if pivot_good in p)
    star_share = star_trades / total_trades

    # Posted star quotes relative to pivot_good (zero holonomy by construction)
    star_quote = {pivot_good: 0.0}
    for g in goods:
        if g != pivot_good:
            pair = (g, pivot_good) if g < pivot_good else (pivot_good, g)
            n_star = max(1, pair_counts.get(pair, 0))
            star_quote[g] = (log_v[g] - log_v[pivot_good]) + rng.gauss(
                0.0, bargaining_sigma / math.sqrt(n_star)
            )

    # Effective log exchange rate matrix log_p[(i, j)] = -log_p[(j, i)]
    log_p: dict[tuple[str, str], float] = {}
    for gi, gj in itertools.combinations(goods, 2):
        # Coherent cross-rate implied by the unit-of-account star
        star_implied = star_quote[gi] - star_quote[gj]
        if pivot_good in (gi, gj):
            eff = star_implied
        else:
            # Off-star pair: direct bilateral bargaining introduces uncoordinated noise
            n_dir = pair_counts.get((gi, gj), 0)
            if n_dir == 0:
                # Never traded directly outside the numeraire -> purely pivot-priced (0 holonomy)
                eff = star_implied
            else:
                direct_quote = (log_v[gi] - log_v[gj]) + rng.gauss(0.0, bargaining_sigma)
                # Weight of uncoordinated direct bargaining grows with off-star volume share
                w_direct = n_dir / (n_dir + max(1.0, star_share * total_trades / (len(goods) - 1)))
                eff = (1.0 - w_direct) * star_implied + w_direct * direct_quote
        log_p[(gi, gj)] = eff
        log_p[(gj, gi)] = -eff

    curvatures: list[float] = []
    for gi, gj, gk in itertools.combinations(goods, 3):
        holonomy = abs(log_p[(gi, gj)] + log_p[(gj, gk)] + log_p[(gk, gi)])
        curvatures.append(holonomy)

    mean_kappa = sum(curvatures) / len(curvatures)
    # Normalized coherence index: 1.0 when kappa=0 (perfect unit of account)
    coherence = math.exp(-mean_kappa / max(1e-9, bargaining_sigma))
    return mean_kappa, coherence


def run_multiagent_adaptive(
    spec: MultiAgentSpec,
    *,
    compression_pressure: float,
    observer_mode: Literal["global", "local"] = "local",
    epochs: int = 10,
    epoch_steps: int = 4,
    epoch_budget: int = 35,
    memory_decay: float = 0.60,
    seed: int = 1,
) -> MultiAgentSummary:
    """Run endogenous compression observer on a multi-agent population (N = m * K)."""
    rng = random.Random(seed)
    k = spec.num_goods
    m = spec.agents_per_type
    goods = [f"G{i + 1}" for i in range(k)]
    agents = spec.agent_labels()
    rules = build_barter_rules()

    current_poss = {
        f"A{t + 1}_{c + 1}": f"G{t + 1}" for t in range(k) for c in range(m)
    }
    global_cred = {g: 1.0 / k for g in goods}
    local_cred = {a: {g: 1.0 / k for g in goods} for a in agents}

    late_med: Counter[str] = Counter({g: 0 for g in goods})
    late_pairs: Counter[tuple[str, str]] = Counter()
    late_start = epochs // 2
    late_branch: list[float] = []
    late_causal: list[float] = []

    for ep in range(epochs):
        init_hg = spec.build_hypergraph(current_poss)
        lam = float(compression_pressure)
        ep_global = dict(global_cred)
        ep_local = {a: dict(c) for a, c in local_cred.items()}
        tie_scale = 1e-3 if ep == 0 else 1e-5
        ep_gtie = {g: rng.uniform(0.0, tie_scale) for g in goods}
        ep_ltie = {a: {g: rng.uniform(0.0, tie_scale) for g in goods} for a in agents}

        def transition_cost(
            parent_edges: list[list[int]],
            child_edges: list[list[int]],
            _mode: str = observer_mode,
            _gcred: dict[str, float] = ep_global,
            _lcred: dict[str, dict[str, float]] = ep_local,
            _gtie: dict[str, float] = ep_gtie,
            _ltie: dict[str, dict[str, float]] = ep_ltie,
            _lam: float = lam,
            _m: int = m,
        ) -> float:
            p_in, wants, produces = decode_multiagent_edges(parent_edges, _m)
            p_out, _, _ = decode_multiagent_edges(child_edges, _m)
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
                for a in changed:
                    g_new = p_out[a]
                    if wants[a] != g_new:
                        c += _lam * (1.0 - _lcred[a][g_new]) + _ltie[a][g_new]
            return c

        res = hg.evolve(
            rules,
            init_hg,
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
        if ep >= late_start:
            late_branch.append(int(res.num_branchial_edges) / ev_n)
            late_causal.append(int(res.num_causal_edges) / ev_n)

        cid_poss: dict[int, dict[str, str]] = {}
        wants_map: dict[str, str] = {}
        max_st = -1
        frontier: list[int] = []
        for i in range(len(res.states)):
            cid = int(res.states.canonical_id[i])
            st = int(res.states.step[i])
            verts = [v.tolist() for _, v in res.states.edges[i]]
            poss, wants, _ = decode_multiagent_edges(verts, m)
            cid_poss[cid] = poss
            wants_map = wants
            if st > max_st:
                max_st = st
                frontier = [cid]
            elif st == max_st:
                frontier.append(cid)

        ep_med: Counter[str] = Counter({g: 0 for g in goods})
        ep_pairs: Counter[tuple[str, str]] = Counter()
        agent_seen: dict[str, Counter[str]] = {a: Counter() for a in agents}
        agent_med: dict[str, Counter[str]] = {a: Counter() for a in agents}

        for ridx, cin, cout in zip(
            res.events.rule_index,
            res.events.canonical_input_state,
            res.events.canonical_output_state,
        ):
            if int(ridx) != 1:
                continue
            p_in = cid_poss[int(cin)]
            p_out = cid_poss[int(cout)]
            changed = [a for a in p_in if p_in[a] != p_out[a]]
            if len(changed) != 2:
                continue
            a, b = changed
            ga, gb = p_out[a], p_out[b]
            pair = (ga, gb) if ga < gb else (gb, ga)
            ep_pairs[pair] += 1
            if ep >= late_start:
                late_pairs[pair] += 1
            for part in (a, b):
                agent_seen[part][ga] += 1
                agent_seen[part][gb] += 1
            if wants_map[a] != ga:
                ep_med[ga] += 1
                agent_med[a][ga] += 1
                agent_med[b][ga] += 1
                if ep >= late_start:
                    late_med[ga] += 1
            if wants_map[b] != gb:
                ep_med[gb] += 1
                agent_med[a][gb] += 1
                agent_med[b][gb] += 1
                if ep >= late_start:
                    late_med[gb] += 1

        # Update global and local credibilities
        ep_m_sum = sum(ep_med.values())
        ep_p_sum = sum(ep_pairs.values())
        if ep_m_sum > 0 and ep_p_sum > 0:
            raw = {
                g: 0.65 * (ep_med[g] / ep_m_sum)
                + 0.35 * (sum(c for p, c in ep_pairs.items() if g in p) / ep_p_sum)
                for g in goods
            }
            s_tot = sum(raw.values())
            for g in goods:
                global_cred[g] = memory_decay * global_cred[g] + (1.0 - memory_decay) * (
                    raw[g] / s_tot
                )
            gs = sum(global_cred.values())
            global_cred = {g: global_cred[g] / gs for g in goods}

        for a in agents:
            st_tot = sum(agent_seen[a].values())
            mt_tot = sum(agent_med[a].values())
            if st_tot > 0:
                sig = {
                    g: 0.65 * ((agent_med[a][g] / mt_tot) if mt_tot > 0 else (agent_seen[a][g] / st_tot))
                    + 0.35 * (agent_seen[a][g] / st_tot)
                    for g in goods
                }
                s_sum = sum(sig.values())
                if s_sum > 0:
                    for g in goods:
                        local_cred[a][g] = memory_decay * local_cred[a][g] + (
                            1.0 - memory_decay
                        ) * (sig[g] / s_sum)
                    ls = sum(local_cred[a].values())
                    local_cred[a] = {g: local_cred[a][g] / ls for g in goods}

        if frontier:
            current_poss = dict(cid_poss[rng.choice(frontier)])

    lm_sum = sum(late_med.values())
    l_shares = {g: (late_med[g] / lm_sum if lm_sum > 0 else 0.0) for g in goods}
    l_h = _shannon_entropy(late_med) / math.log2(k) if lm_sum > 0 and k > 1 else 0.0
    l_dom = _unbiased_argmax(l_shares, rng)
    _, pivots = compute_mdl_comparison(goods, late_pairs)
    best_piv = min(pivots.values(), key=lambda p: p.total_bits)
    kappa, coh = compute_arbitrage_curvature(
        goods, late_pairs, best_piv.pivot, bargaining_sigma=0.20, seed=seed + 999
    )

    return MultiAgentSummary(
        num_goods=k,
        agents_per_type=m,
        num_agents=spec.num_agents,
        observer_mode=observer_mode,
        compression_pressure=compression_pressure,
        seed=seed,
        late_mediation_entropy_norm=l_h,
        late_dominant_good=l_dom,
        late_dominant_share=l_shares[l_dom],
        late_best_pivot=best_piv,
        late_branchial_density=sum(late_branch) / max(1, len(late_branch)),
        late_causal_density=sum(late_causal) / max(1, len(late_causal)),
        late_arbitrage_curvature=kappa,
        late_price_coherence=coh,
    )
