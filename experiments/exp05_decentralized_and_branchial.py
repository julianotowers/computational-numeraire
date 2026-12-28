"""Experiment 05: Publication-Grade Rigor —
  Part 1: 48-seed Chi-square symmetry audit (proving unbiased spontaneous symmetry breaking).
  Part 2: Global vs Strictly Local Decentralized Agents across lambda = 0..16, measuring
          native Wolfram branchial density (`branchial_edges / events`) through lambda_c.
  Part 3: Strictly Local Decentralized Agents on K=6 Two-Cluster Bridge topology
          (testing whether local memory preserves regional currencies or unifies globally).
"""

from __future__ import annotations

import math
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.adaptive import run_adaptive_compression_observer
from src.model import BarterSpec
from src.topologies import two_cluster_bridge_market


def chi2_uniform_df3(counts: dict[str, int], goods: list[str]) -> tuple[float, float]:
    """Exact chi-square statistic and p-value for 4 categories (df = 3) against uniform."""
    n = sum(counts.get(g, 0) for g in goods)
    expected = n / len(goods)
    chi2 = sum(((counts.get(g, 0) - expected) ** 2) / expected for g in goods)
    # Exact survival function for chi-square with df = 3:
    # P(X >= x) = erfc(sqrt(x/2)) + sqrt(2*x/pi) * exp(-x/2)
    p_val = math.erfc(math.sqrt(chi2 / 2.0)) + math.sqrt(2.0 * chi2 / math.pi) * math.exp(-chi2 / 2.0)
    return chi2, p_val


def main() -> None:
    spec_k4 = BarterSpec(num_goods=4)
    goods4 = ["G1", "G2", "G3", "G4"]

    print("=" * 108)
    print("EXP 05 PART 1 — 48-SEED CHI-SQUARE SYMMETRY AUDIT (K=4, lambda=8.0, ZERO EXOGENOUS BIAS)")
    print("=" * 108)
    for mode in ("global", "local"):
        t0 = time.perf_counter()
        runs = [
            run_adaptive_compression_observer(
                spec_k4,
                compression_pressure=8.0,
                observer_mode=mode,
                epochs=12,
                epoch_steps=5,
                epoch_budget=30,
                memory_decay=0.60,
                seed=100 + s,
            )
            for s in range(48)
        ]
        dt = time.perf_counter() - t0
        winners = dict(sorted(Counter(r.late_dominant_good for r in runs).items()))
        chi2, pval = chi2_uniform_df3(winners, goods4)
        mean_h = statistics.mean(r.late_mediation_entropy_norm for r in runs)
        mean_dom = statistics.mean(r.late_dominant_share for r in runs) * 100.0
        mean_mdl = statistics.mean(r.late_best_pivot.compression_gain_bits for r in runs)
        mean_cons = statistics.mean(r.late_agent_consensus for r in runs) * 100.0
        print(
            f"  mode={mode:<6} ({dt:4.2f}s) | winners={winners} | chi2={chi2:.2f} (p={pval:.3f}) | "
            f"H={mean_h:.3f} | Dom={mean_dom:5.1f}% | MDL={mean_mdl:+6.2f}b | Consensus={mean_cons:5.1f}%"
        )

    print()
    print("=" * 108)
    print("EXP 05 PART 2 — GLOBAL VS STRICTLY LOCAL AGENTS + WOLFRAM BRANCHIAL DENSITY (K=4, 16 SEEDS)")
    print("=" * 108)
    lambdas = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
    seeds = list(range(1, 17))
    for mode in ("global", "local"):
        print(f"\n--- Observer Mode: {mode.upper()} ---")
        print(
            f"{'lambda':>6} | {'Late H':>6} | {'Dom%':>6} | {'Cov%':>6} | {'MDL Gain':>9} | "
            f"{'Branch/Ev':>9} | {'Causal/Ev':>9} | {'Consensus':>9}"
        )
        print("-" * 82)
        for lam in lambdas:
            runs = [
                run_adaptive_compression_observer(
                    spec_k4,
                    compression_pressure=lam,
                    observer_mode=mode,
                    epochs=12,
                    epoch_steps=5,
                    epoch_budget=30,
                    memory_decay=0.60,
                    seed=s,
                )
                for s in seeds
            ]
            print(
                f"{lam:6.2f} | "
                f"{statistics.mean(r.late_mediation_entropy_norm for r in runs):6.3f} | "
                f"{statistics.mean(r.late_dominant_share for r in runs)*100:5.1f}% | "
                f"{statistics.mean(r.late_best_pivot.star_coverage for r in runs)*100:5.1f}% | "
                f"{statistics.mean(r.late_best_pivot.compression_gain_bits for r in runs):+8.2f}b | "
                f"{statistics.mean(r.late_branchial_density for r in runs):9.4f} | "
                f"{statistics.mean(r.late_causal_density for r in runs):9.4f} | "
                f"{statistics.mean(r.late_agent_consensus for r in runs)*100:8.1f}%"
            )

    print()
    print("=" * 108)
    print("EXP 05 PART 3 — STRICTLY LOCAL VS GLOBAL ON K=6 TWO-CLUSTER ALIGNED BRIDGES (12 SEEDS)")
    print("=" * 108)
    aligned_edges = tuple(
        sorted(set(two_cluster_bridge_market((0, 1, 2), (3, 4, 5), (2, 3))) | {(5, 0), (0, 5)})
    )
    spec_bridge = BarterSpec(num_goods=6, market_edges=aligned_edges)
    for mode in ("global", "local"):
        for lam in (0.0, 4.0, 8.0, 16.0):
            runs = [
                run_adaptive_compression_observer(
                    spec_bridge,
                    compression_pressure=lam,
                    observer_mode=mode,
                    epochs=12,
                    epoch_steps=5,
                    epoch_budget=35,
                    memory_decay=0.60,
                    seed=s,
                )
                for s in range(1, 13)
            ]
            # Check how often cluster A agents and cluster B agents converge on DIFFERENT top goods
            split_rate = 0.0
            for r in runs:
                top_a = Counter(r.agent_top_goods[a] for a in ("A1", "A2", "A3")).most_common(1)[0][0]
                top_b = Counter(r.agent_top_goods[a] for a in ("A4", "A5", "A6")).most_common(1)[0][0]
                if top_a != top_b:
                    split_rate += 1.0
            split_rate = split_rate * 100.0 / len(runs)
            print(
                f"  mode={mode:<6} lam={lam:5.1f} | "
                f"H={statistics.mean(r.late_mediation_entropy_norm for r in runs):.3f} | "
                f"Dom={statistics.mean(r.late_dominant_share for r in runs)*100:5.1f}% | "
                f"MDL={statistics.mean(r.late_best_pivot.compression_gain_bits for r in runs):+7.2f}b | "
                f"Branch/Ev={statistics.mean(r.late_branchial_density for r in runs):.4f} | "
                f"Consensus={statistics.mean(r.late_agent_consensus for r in runs)*100:5.1f}% | "
                f"RegionalSplit={split_rate:5.1f}%"
            )


if __name__ == "__main__":
    main()
