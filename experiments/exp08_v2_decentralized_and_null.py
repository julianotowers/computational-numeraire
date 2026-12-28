"""Experiment 08 (v2 Core): Truly Decentralized Ablations, Welfare Analysis, and Wolfram Null Test.

Runs the full methodologically hardened v2 battery:
  Part 1: Decentralized sequential barter (zero BestFirst, zero global planner) on K=4, N=8
          and K=6, N=6 comparing `mdl_marginal` vs `popularity` vs `shuffled` vs `fixed_random`,
          reporting H_med, NetMDL (over same-T uniform null), bits/trade, consumption rate,
          mean waiting time, and 48-seed chi-square symmetry audit.
  Part 2: Wolfram branchial null-model test in hgevolve (K=4 and K=6, 24 seeds): separates
          genuine monetary branchial condensation from selectivity-matched random pruning.
  Part 3: Decentralized information-radius sweep (r in {0, 1, 2}) on K=6, N=12 two-cluster
          modular markets (regional split gradient without BestFirst).
"""

from __future__ import annotations

import math
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.exp05_decentralized_and_branchial import chi2_uniform_df3
from src.decentralized import run_decentralized_barter
from src.topologies import two_cluster_bridge_market
from src.wolfram_null import (
    decompose_branchial_drop,
    paired_t_and_perm_test,
    run_branchial_null_comparison,
)


def mean_sem(vals: list[float]) -> tuple[float, float]:
    m = statistics.mean(vals)
    s = statistics.stdev(vals) / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
    return m, s


def main() -> None:
    print("=" * 108)
    print("EXP 08 PART 1 — TRULY DECENTRALIZED ABLATIONS & WELFARE (K=6, N=6, r=1, 20 SEEDS)")
    print("=" * 108)
    print(
        f"{'Rule':<17} | {'beta':>4} | {'H_med':>11} | {'Dom%':>10} | {'Cov%':>6} | "
        f"{'NetMDL [b]':>13} | {'b/trd':>7} | {'ConsRate':>11} | {'Wait':>6}"
    )
    print("-" * 108)
    for rule, beta, fp in (
        ("fixed_random", 0.0, 0.5),
        ("fixed_random", 0.0, 1.0),
        ("shuffled", 16.0, 0.5),
        ("popularity", 16.0, 0.5),
        ("popularity", 32.0, 0.5),
        ("mdl_marginal", 8.0, 0.5),
        ("mdl_marginal", 16.0, 0.5),
        ("mdl_marginal", 32.0, 0.5),
    ):
        runs = [
            run_decentralized_barter(
                num_goods=6, agents_per_type=1, rule=rule, beta=beta,
                info_radius=1, memory_window=100, steps=3000, fixed_accept_prob=fp, seed=s,
            )
            for s in range(1, 21)
        ]
        hm, hs = mean_sem([r.late_mediation_entropy_norm for r in runs])
        dm, ds = mean_sem([r.late_dominant_share * 100 for r in runs])
        cm = statistics.mean(r.late_best_pivot.star_coverage * 100 for r in runs)
        nm, ns = mean_sem([r.late_best_pivot.net_gain_over_null_bits for r in runs])
        bpt = statistics.mean(r.late_best_pivot.gain_bits_per_trade for r in runs)
        wm, ws = mean_sem([r.late_consumption_rate for r in runs])
        wt = statistics.mean(r.mean_wait_between_consumptions for r in runs)
        lbl = f"{rule}({fp:g})" if rule == "fixed_random" else rule
        print(
            f"{lbl:<17} | {beta:4.1f} | {hm:.3f}±{hs:.3f} | {dm:4.1f}±{ds:3.1f}% | {cm:5.1f}% | "
            f"{nm:+6.1f}±{ns:4.1f}b | {bpt:+7.3f} | {wm:.4f}±{ws:.4f} | {wt:6.1f}"
        )

    # 48-seed chi-square audit for decentralized mdl_marginal in K=4, N=8
    audit_runs = [
        run_decentralized_barter(
            num_goods=4, agents_per_type=2, rule="mdl_marginal", beta=16.0,
            info_radius=1, memory_window=80, steps=2500, seed=100 + s,
        )
        for s in range(48)
    ]
    w4 = dict(sorted(Counter(r.late_dominant_good for r in audit_runs).items()))
    chi2, pval = chi2_uniform_df3(w4, ["G1", "G2", "G3", "G4"])
    print(f"\n48-seed decentralized mdl_marginal audit (K=4, N=8, beta=16): winners={w4}, chi2={chi2:.2f}, p={pval:.3f}")

    print()
    print("=" * 108)
    print("EXP 08 PART 2 — PAIRED GENUINE-REPLICATE WOLFRAM BRANCHIAL NULL TEST (30 DERANGEMENTS, budget=180)")
    print("=" * 108)
    for k in (4, 6):
        res = run_branchial_null_comparison(num_goods=k, steps=12, search_budget=180, seeds=list(range(1, 31)))
        print(f"\n--- K = {k} ---")
        b_means = {}
        for cond in ("unpruned_baseline", "random_pruning_null", "monetary_pivot"):
            rows = res[cond]
            bm, bs = mean_sem([r.branchial_density for r in rows])
            cm, cs = mean_sem([r.causal_density for r in rows])
            fm, fs = mean_sem([r.consume_fraction * 100 for r in rows])
            nm, ns = mean_sem([r.best_pivot_net_mdl for r in rows])
            b_means[cond] = bm
            print(
                f"  {cond:<20} | Branch/Ev={bm:.4f}±{bs:.4f} | Causal/Ev={cm:.4f}±{cs:.4f} | "
                f"Consume={fm:4.1f}±{fs:3.1f}% | NetMDL={nm:+6.2f}±{ns:4.2f}b"
            )
        tb, _, pb = paired_t_and_perm_test(
            [r.branchial_density for r in res["monetary_pivot"]],
            [r.branchial_density for r in res["random_pruning_null"]],
        )
        tc, _, pc = paired_t_and_perm_test(
            [r.causal_density for r in res["monetary_pivot"]],
            [r.causal_density for r in res["random_pruning_null"]],
        )
        dec = decompose_branchial_drop(
            b_means["unpruned_baseline"], b_means["random_pruning_null"], b_means["monetary_pivot"]
        )
        print(
            f"  Paired test (mon vs null): Branch t={tb:+.2f} (p_perm={pb:.4g}), Causal t={tc:+.2f} (p_perm={pc:.4g})"
        )
        print(
            f"  Decomposition: pruning={dec['pruning_share_of_total_drop_pct']:.1f}%, "
            f"coherence={dec['coherence_share_of_total_drop_pct']:.1f}% "
            f"({dec['monetary_rel_change_vs_null_pct']:+.1f}% rel to null)"
        )

    print()
    print("=" * 108)
    print("EXP 08 PART 3 — DECENTRALIZED TWO-CLUSTER K=6, N=12 AT MATCHED beta=8.0 (r in {0, 1, 2}, 20 SEEDS)")
    print("=" * 108)
    ca = (0, 1, 2, 3, 4, 5)
    cb = (6, 7, 8, 9, 10, 11)
    edges = set(two_cluster_bridge_market(ca, cb, (4, 6)))
    edges |= {(5, 7), (7, 5), (10, 0), (0, 10), (11, 1), (1, 11)}
    edges = tuple(sorted(edges))
    for rule in ("mdl_marginal", "popularity"):
        beta = 8.0
        for radius in (0, 1, 2):
            runs = [
                run_decentralized_barter(
                    num_goods=6, agents_per_type=2, market_edges=edges,
                    rule=rule, beta=beta, info_radius=radius, memory_window=100,
                    steps=3500, seed=s, cluster_split_indices=(ca, cb),
                )
                for s in range(1, 21)
            ]
            splits = sum(1 for r in runs if r.regional_split)
            cm, cs = mean_sem([r.late_best_pivot.star_coverage * 100 for r in runs])
            print(
                f"  {rule:<13} r={radius} b={beta:4.1f} | Split={splits:2d}/20 ({splits*5:5.1f}%) | "
                f"Cov={cm:4.1f}±{cs:3.1f}% | Cons={statistics.mean(r.late_consumption_rate for r in runs):.5f}"
            )


if __name__ == "__main__":
    main()
