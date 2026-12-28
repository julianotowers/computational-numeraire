"""Experiment 07: Multi-Agent Populations (N = 2K) & Non-Unit Exchange Ratios / Arbitrage Curvature.

Part 1: Tests spontaneous monetary emergence in a multi-agent economy with N = 8 agents
        (K = 4 good types, m = 2 competing agents per type) under both global and strictly
        local decentralized observers.
Part 2: Measures discrete triangle arbitrage curvature (holonomy kappa_{ijk}) across the
        phase transition lambda = 0..16, showing that computational compression simultaneously
        collapses mediation entropy, collapses Wolfram branchial density, and eliminates
        triangular arbitrage (inducing a coherent unit of account).
"""

from __future__ import annotations

import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.extensions import MultiAgentSpec, run_multiagent_adaptive


def main() -> None:
    spec = MultiAgentSpec(num_goods=4, agents_per_type=2)
    lambdas = (0.0, 1.0, 2.0, 4.0, 8.0, 16.0)
    seeds = list(range(1, 13))

    print("=" * 108)
    print("EXP 07 — MULTI-AGENT POPULATION (K=4, N=8 = 2 AGENTS/TYPE) + UNIT-OF-ACCOUNT ARBITRAGE CURVATURE")
    print("=" * 108)
    for mode in ("global", "local"):
        print(f"\n--- Observer Mode: {mode.upper()} (N={spec.num_agents} agents, K={spec.num_goods} goods) ---")
        print(
            f"{'lambda':>6} | {'Time':>6} | {'Late H':>6} | {'Dom%':>6} | {'Cov%':>6} | "
            f"{'MDL Gain':>9} | {'Branch/Ev':>9} | {'Curv kappa':>10} | {'Coherence':>9} | {'Winners'}"
        )
        print("-" * 108)
        for lam in lambdas:
            t0 = time.perf_counter()
            runs = [
                run_multiagent_adaptive(
                    spec,
                    compression_pressure=lam,
                    observer_mode=mode,
                    epochs=10,
                    epoch_steps=4,
                    epoch_budget=35,
                    memory_decay=0.60,
                    seed=s,
                )
                for s in seeds
            ]
            dt = time.perf_counter() - t0
            winners = dict(sorted(Counter(r.late_dominant_good for r in runs).items()))
            print(
                f"{lam:6.2f} | {dt:5.2f}s | "
                f"{statistics.mean(r.late_mediation_entropy_norm for r in runs):6.3f} | "
                f"{statistics.mean(r.late_dominant_share for r in runs)*100:5.1f}% | "
                f"{statistics.mean(r.late_best_pivot.star_coverage for r in runs)*100:5.1f}% | "
                f"{statistics.mean(r.late_best_pivot.compression_gain_bits for r in runs):+8.2f}b | "
                f"{statistics.mean(r.late_branchial_density for r in runs):9.4f} | "
                f"{statistics.mean(r.late_arbitrage_curvature for r in runs):10.4f} | "
                f"{statistics.mean(r.late_price_coherence for r in runs):9.4f} | {winners}"
            )


if __name__ == "__main__":
    main()
