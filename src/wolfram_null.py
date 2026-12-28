"""Wolfram multicomputational null-model test with genuine paired replicates (no pseudoreplication).

Each replicate s draws:
  1. A distinct random initial possession state `init_s` (each agent A_i starts holding
     a random good != wants(A_i), guaranteeing non-trivial initial barter without trivial
     immediate consumption).
  2. A random candidate pivot good `g*_s` drawn uniformly from {G1..GK}.

All three regimes are evaluated on the EXACT SAME paired initial state `init_s` under
identical horizon, budget, and cost levels (c_consume=0.05, c_low=0.55, c_high=1.70):
  - `unpruned_baseline`: all mediation trades pay c_low.
  - `random_pruning_null`: each mediation transition (S_in -> S_out) pays c_low with
    probability 1/K and c_high with probability (K-1)/K via seed-keyed hash.
  - `monetary_pivot`: mediation trades using `g*_s` pay c_low (exact 1/K fraction),
    while the other K-1 goods pay c_high.

Because initial states and pivot identities vary across replicates, ALL THREE arms
exhibit genuine non-zero variance, enabling valid paired t-tests and paired sign-flip
permutation tests, plus exact arithmetic decomposition of branchial contraction.
"""

from __future__ import annotations

import hashlib
import math
import random
import statistics
from dataclasses import dataclass
from typing import Literal

import hgevolve as hg

from .model import BarterSpec, build_barter_rules, decode_edges
from .observer import analyze_evolution

NullCondition = Literal["unpruned_baseline", "random_pruning_null", "monetary_pivot"]


@dataclass(frozen=True)
class BranchialNullRun:
    condition: NullCondition
    num_goods: int
    seed: int
    pivot_good: str
    events: int
    consume_events: int
    trade_events: int
    consume_fraction: float
    branchial_density: float
    causal_density: float
    mediation_entropy_norm: float
    best_pivot_net_mdl: float


def _hash_unit_interval(seed: int, key_bytes: bytes) -> float:
    h = hashlib.blake2b(key_bytes, digest_size=8, person=f"null{seed:06d}".encode()[:16])
    val = int.from_bytes(h.digest(), "big")
    return val / float(1 << 64)


def _build_random_initial_hypergraph(spec: BarterSpec, rng: random.Random) -> list[list[int]]:
    """Build hypergraph with a random derangement of goods (exactly 1 unit of every good,
    and no agent starts holding its wanted good).

    Preserves unit supply conservation of every commodity across replicates while
    varying initial inventory allocation genuinely across the state space.
    """
    k = spec.num_goods
    agents = spec.agent_ids()
    goods = spec.good_ids()

    if spec.market_edges is None:
        market = [[agents[i], agents[j]] for i in range(k) for j in range(k) if i != j]
    else:
        market = [[agents[i], agents[j]] for i, j in spec.market_edges]

    specs = [[agents[i], goods[(i + 1) % k], goods[i], agents[i]] for i in range(k)]

    # Sample a uniform permutation of goods such that agent i does not start with goods[(i+1)%k]
    perm = list(goods)
    while True:
        rng.shuffle(perm)
        if all(perm[i] != goods[(i + 1) % k] for i in range(k)):
            break

    possessions = [[agents[i], perm[i], agents[i]] for i in range(k)]
    distinct_goods = [[x, y, x, y, x] for x in goods for y in goods if x != y]

    anchors: list[list[int]] = []
    aux = 1000
    for idx, g in enumerate(goods):
        for _ in range(idx + 1):
            anchors.append([g, aux, aux, aux, aux, aux])
            aux += 1

    return market + possessions + specs + distinct_goods + anchors


def run_branchial_null_comparison(
    num_goods: int = 4,
    *,
    steps: int = 12,
    search_budget: int = 180,
    c_low: float = 0.55,
    c_high: float = 1.70,
    consume_cost: float = 0.05,
    seeds: list[int] | None = None,
) -> dict[NullCondition, list[BranchialNullRun]]:
    """Run paired genuine replicates across unpruned, random-pruning null, and monetary pivot."""
    if seeds is None:
        seeds = list(range(1, 31))
    spec = BarterSpec(num_goods=num_goods)
    rules = build_barter_rules()
    goods_labels = [f"G{i + 1}" for i in range(num_goods)]
    p_cheap = 1.0 / num_goods

    out: dict[NullCondition, list[BranchialNullRun]] = {
        "unpruned_baseline": [],
        "random_pruning_null": [],
        "monetary_pivot": [],
    }

    for s in seeds:
        rep_rng = random.Random(7000 + s)
        init_hg = _build_random_initial_hypergraph(spec, rep_rng)
        pivot_g = rep_rng.choice(goods_labels)

        for cond in ("unpruned_baseline", "random_pruning_null", "monetary_pivot"):
            def make_cost(
                _cond: str = cond,
                _seed: int = s,
                _piv: str = pivot_g,
            ):
                def cost_fn(parent_edges: list[list[int]], child_edges: list[list[int]]) -> float:
                    p_in, wants, _ = decode_edges(parent_edges)
                    p_out, _, _ = decode_edges(child_edges)
                    changed = [a for a in p_in if p_in[a] != p_out[a]]
                    if len(changed) == 1:
                        return consume_cost
                    if _cond == "unpruned_baseline":
                        return c_low
                    med_goods = [p_out[a] for a in changed if wants[a] != p_out[a]]
                    if not med_goods:
                        return c_low
                    if _cond == "monetary_pivot":
                        return c_low if med_goods[0] == _piv else c_high
                    sig = f"{sorted(p_in.items())}->{sorted(p_out.items())}".encode()
                    u = _hash_unit_interval(_seed, sig)
                    return c_low if u < p_cheap else c_high

                return cost_fn

            res = hg.evolve(
                rules,
                init_hg,
                steps,
                canonicalize_states="None",
                branchial_step="all",
                search="BestFirst",
                search_budget=search_budget,
                transition_cost=make_cost(),
                random_seed=1000 + s,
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
            rep = analyze_evolution(res)
            ev = max(1, rep.num_events)
            best_piv = min(rep.pivot_mdl.values(), key=lambda p: p.total_bits)
            out[cond].append(
                BranchialNullRun(
                    condition=cond,
                    num_goods=num_goods,
                    seed=s,
                    pivot_good=pivot_g,
                    events=rep.num_events,
                    consume_events=rep.num_consume_events,
                    trade_events=rep.num_trade_events,
                    consume_fraction=rep.num_consume_events / ev,
                    branchial_density=rep.num_branchial_edges / ev,
                    causal_density=rep.num_causal_edges / ev,
                    mediation_entropy_norm=rep.mediation_entropy_norm,
                    best_pivot_net_mdl=best_piv.net_gain_over_null_bits,
                )
            )
    return out


def paired_t_and_perm_test(
    xs: list[float],
    ys: list[float],
    *,
    n_perm: int = 10000,
    seed: int = 12345,
) -> tuple[float, float, float]:
    """Paired two-sided t-statistic, normal-approx p-value, and exact sign-flip permutation p-value."""
    assert len(xs) == len(ys) and len(xs) >= 2
    diffs = [x - y for x, y in zip(xs, ys)]
    md = statistics.mean(diffs)
    sd = statistics.stdev(diffs)
    se = sd / math.sqrt(len(diffs))
    if se <= 1e-12:
        t_stat = 0.0
        p_norm = 1.0
    else:
        t_stat = md / se
        p_norm = math.erfc(abs(t_stat) / math.sqrt(2.0))

    # Non-parametric two-sided paired sign-flip permutation test
    rng = random.Random(seed)
    obs = abs(md)
    ge = 0
    for _ in range(n_perm):
        s_mean = sum(d if rng.random() < 0.5 else -d for d in diffs) / len(diffs)
        if abs(s_mean) >= obs - 1e-15:
            ge += 1
    p_perm = (ge + 1) / (n_perm + 1)
    return t_stat, p_norm, p_perm


def decompose_branchial_drop(
    unpruned_mean: float,
    null_mean: float,
    monetary_mean: float,
) -> dict[str, float]:
    """Exact arithmetic decomposition of branchial density contraction."""
    total_drop = unpruned_mean - monetary_mean
    pruning_drop = unpruned_mean - null_mean
    coherence_drop = null_mean - monetary_mean
    return {
        "total_drop_abs": total_drop,
        "pruning_share_of_total_drop_pct": (100.0 * pruning_drop / total_drop) if abs(total_drop) > 1e-12 else 0.0,
        "coherence_share_of_total_drop_pct": (100.0 * coherence_drop / total_drop) if abs(total_drop) > 1e-12 else 0.0,
        "monetary_rel_change_vs_null_pct": (100.0 * (monetary_mean - null_mean) / null_mean) if abs(null_mean) > 1e-12 else 0.0,
    }
