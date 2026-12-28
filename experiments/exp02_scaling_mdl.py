"""Experiment 02: Scaling K = 3..8 goods — Quadratic O(K^2) -> O(K) MDL Compression Opening.

Demonstrates quantitatively how the computational advantage of a single numeraire
grows quadratically with market diversity K:
  - Bilateral price table parameters:  C(K, 2) = K(K-1)/2   [O(K^2)]
  - Numeraire star parameters:         K - 1                 [O(K)]
  - Structural parameter savings:      C(K-1, 2) = (K-1)(K-2)/2

Runs hgevolve BestFirst under identical liquidity/storage asymmetry on G1 across
K = 3, 4, 5, 6, 7, 8 and compares empirical MDL gain against the symmetric baseline.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model import BarterSpec, evolve_bounded_observer
from src.observer import analyze_evolution, make_kiyotaki_wright_cost_fn


def main() -> None:
    print("=" * 98)
    print("EXP 02 — SCALING K = 3..8: QUADRATIC OPENING OF NUMERAIRE MDL COMPRESSION (O(K^2) -> O(K))")
    print("=" * 98)
    print(
        f"{'K':>2} | {'Pairs':>5} | {'Star':>4} | {'Saved':>5} | {'Time':>6} | "
        f"{'Trades':>6} | {'G1 Med%':>7} | {'H_med':>6} | {'G1 Cov%':>7} | "
        f"{'Bilat(b)':>8} | {'Star(b)':>8} | {'MDL Gain':>9} | {'Branch':>6}"
    )
    print("-" * 98)

    for k in (3, 4, 5, 6, 7, 8):
        spec = BarterSpec(num_goods=k)
        storage_costs = {f"G{i + 1}": (0.05 if i == 0 else 1.20) for i in range(k)}
        cost_fn = make_kiyotaki_wright_cost_fn(
            storage_costs,
            consume_cost=0.05,
            base_trade_cost=0.50,
            multi_mediator_penalty=0.5,
        )
        t0 = time.perf_counter()
        res = evolve_bounded_observer(
            spec,
            steps=14,
            transition_cost=cost_fn,
            search_budget=220,
            random_seed=42,
        )
        dt = time.perf_counter() - t0
        rep = analyze_evolution(res)
        p1 = rep.pivot_mdl["G1"]
        num_pairs = k * (k - 1) // 2
        star_params = k - 1
        saved_params = num_pairs - star_params
        print(
            f"{k:2d} | {num_pairs:5d} | {star_params:4d} | {saved_params:5d} | {dt:5.2f}s | "
            f"{rep.num_trade_events:6d} | {rep.mediation_shares['G1']*100:6.1f}% | "
            f"{rep.mediation_entropy_norm:6.3f} | {p1.star_coverage*100:6.1f}% | "
            f"{rep.bilateral_mdl_bits:8.1f} | {p1.total_bits:8.1f} | "
            f"{p1.compression_gain_bits:+8.2f}b | {rep.num_branchial_edges:6d}"
        )


if __name__ == "__main__":
    main()
