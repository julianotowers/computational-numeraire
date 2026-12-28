"""Experiment 03: Spontaneous Symmetry Breaking via Pure Computational Compression.

Zero exogenous asymmetry: all K=4 goods have identical storage costs (0), identical
market connectivity (complete K4), and symmetric rewriting rules.

Sweeps observer compression pressure lambda in {0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0}
across 12 independent random seeds and measures the steady-state regime (second half
of epochs) to test:
  1. Sharp phase transition in mediation entropy H_med(lambda).
  2. Unbiased winner diversity across seeds (G1..G4 all win across different seeds).
  3. Endogenous sign-flip of MDL compression gain from negative to positive.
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

from src.adaptive import run_adaptive_compression_observer
from src.model import BarterSpec


def main() -> None:
    spec = BarterSpec(num_goods=4)
    lambdas = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
    seeds = list(range(1, 13))

    print("=" * 106)
    print("EXP 03 — SPONTANEOUS SYMMETRY BREAKING (K=4, ZERO EXOGENOUS ASYMMETRY, 12 SEEDS/POINT, LATE EPOCHS)")
    print("=" * 106)
    print(
        f"{'lambda':>6} | {'Time':>6} | {'Late H_med':>10} | {'Late Dom%':>9} | "
        f"{'Late Cov%':>9} | {'Late MDL Gain':>13} | {'% MDL>0':>7} | {'Winners across 12 seeds'}"
    )
    print("-" * 106)

    for lam in lambdas:
        t0 = time.perf_counter()
        summaries = [
            run_adaptive_compression_observer(
                spec,
                compression_pressure=lam,
                epochs=12,
                epoch_steps=5,
                epoch_budget=30,
                memory_decay=0.60,
                seed=s,
            )
            for s in seeds
        ]
        dt = time.perf_counter() - t0
        mean_h = statistics.mean(r.late_mediation_entropy_norm for r in summaries)
        mean_dom = statistics.mean(r.late_dominant_share for r in summaries) * 100.0
        mean_cov = statistics.mean(r.late_best_pivot.star_coverage for r in summaries) * 100.0
        mean_gain = statistics.mean(r.late_best_pivot.compression_gain_bits for r in summaries)
        pct_pos = sum(1 for r in summaries if r.late_best_pivot.compression_gain_bits > 0) * 100.0 / len(summaries)
        winners = dict(sorted(Counter(r.late_dominant_good for r in summaries).items()))
        print(
            f"{lam:6.2f} | {dt:5.2f}s | {mean_h:10.4f} | {mean_dom:8.1f}% | "
            f"{mean_cov:8.1f}% | {mean_gain:+12.2f}b | {pct_pos:6.1f}% | {winners}"
        )


if __name__ == "__main__":
    main()
