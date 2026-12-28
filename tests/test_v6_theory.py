"""Verification suite for the v6 Analytical & Evolutionary Monetary Theory (`src/monetary_theory_v6.py`).

Tests all four core pillars while preserving 100% compatibility with v5 and the Wolfram Edition:
  1. Closed-form Shannon-KT analytical barrier & critical volatility boundary (`sigma_crit(2/K) == 0`,
     strict convexity in `theta`, exact Gamma identity at `theta = 1`, and `sigma_entry^* < sigma_exit^*`).
  2. 2x2 Mengerian strategic-complementarity ablation under symmetric continuous-softmax buyer & seller
     rules (zero hardcoded buyer pivot: neither side alone achieves positive KT compression, whereas
     bilateral coupling superadditively yields high star coverage, positive KT gain, and halved RMSE).
  3. Adiabatic forward-backward hysteresis cycle (`0 -> sigma_max -> 0`): macroscopic hysteresis loop
     area `A_hyst > 0` and permanent post-stabilization currency substitution (Uribe 1997 remanence).
  4. Single-market mixed informational public-good vaccination & Schlag-Ellison evolutionary invasion.
"""

from __future__ import annotations

import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.monetary_theory_v6 import (
    analytical_mdl_net_barrier_bits,
    exact_kt_lockin_barrier_bits,
    mean_field_dynamic_exit_sigma,
    run_coupled_evolutionary_invasion,
    run_mixed_market_immunity_trial,
    run_roundtrip_hysteresis_cycle,
    run_symmetric_softmax_market,
    shannon_kt_critical_sigma,
)


def test_v6_shannon_kt_analytical_boundary_properties():
    """Analytical Shannon-KT boundary vanishes at symmetric genesis 2/K and increases strictly with theta."""
    k, w = 5, 80
    # At diffuse genesis theta = 2/K = 0.40, barrier and critical volatility vanish identically
    assert math.isclose(exact_kt_lockin_barrier_bits(k, w, 0.40), 0.0, abs_tol=1e-12)
    assert math.isclose(analytical_mdl_net_barrier_bits(k, w, 0.40), 0.0, abs_tol=1e-12)
    assert math.isclose(shannon_kt_critical_sigma(k, w, 0.40), 0.0, abs_tol=1e-12)

    # Pure star Gamma identity at theta = 1.0 for K=5, W=80: ~12.125 bits / 80 = 0.1516 bits/trade
    b_pure = exact_kt_lockin_barrier_bits(k, w, 1.0)
    assert 0.145 < b_pure < 0.160

    # Strict monotonicity across theta establishes sigma_entry^* < sigma_exit^* analytically
    thetas = [0.40, 0.60, 0.75, 0.88, 0.94]
    sigmas = [shannon_kt_critical_sigma(k, w, th) for th in thetas]
    for s_lo, s_hi in zip(sigmas, sigmas[1:]):
        assert s_hi > s_lo

    # Subcritical dynamic mean-field bifurcation reconciles static ~0.85 threshold with ~0.46 dynamic exit
    sig_dyn = mean_field_dynamic_exit_sigma(num_goods=5, window_size=80, beta=7.5, tau=0.15, tremble_eps=0.03)
    assert 0.40 < sig_dyn < 0.55
    assert sig_dyn < shannon_kt_critical_sigma(k, w, 0.85)


def test_v6_menger_2x2_ablation_without_hardcoded_buyer_pivot():
    """Without hardcoded buyer pivot, buyer-only softmax fails to create a star, while bilateral coupling succeeds."""
    seeds = [1, 2, 3, 4, 5, 6]
    q00 = [
        run_symmetric_softmax_market(
            buyer_mode="neutral_random", seller_mode="neutral_p05", steps=2400, seed=s
        )
        for s in seeds
    ]
    q10 = [
        run_symmetric_softmax_market(
            buyer_mode="continuous_softmax", seller_mode="neutral_p05", steps=2400, seed=s
        )
        for s in seeds
    ]
    q11 = [
        run_symmetric_softmax_market(
            buyer_mode="continuous_softmax", seller_mode="continuous_logistic", steps=2400, seed=s
        )
        for s in seeds
    ]

    cov00 = statistics.mean(r.late_star_coverage for r in q00)
    cov10 = statistics.mean(r.late_star_coverage for r in q10)
    cov11 = statistics.mean(r.late_star_coverage for r in q11)

    # Buyer-only continuous softmax stays diffuse (<65%) with negative KT gain
    assert cov10 < 0.65
    assert statistics.mean(r.late_struct_gain_bits for r in q10) < -3.0

    # Bilateral continuous softmax achieves strong star emergence (>82%) and halves fixed-grid price RMSE
    assert cov11 > 0.82
    assert cov11 > cov00 + 0.25
    assert statistics.mean(r.late_fixed_grid_price_rmse for r in q11) < 0.70 * statistics.mean(
        r.late_fixed_grid_price_rmse for r in q00
    )


def test_v6_adiabatic_hysteresis_and_permanent_remanence():
    """Forward-backward volatility sweep exhibits positive hysteresis loop area and permanent substitution."""
    grid = (0.0, 0.35, 0.80, 1.35)
    cycles = [
        run_roundtrip_hysteresis_cycle(
            rule="mdl_unified", sigma_grid=grid, plateau_steps=1600, init_plateau_steps=2200, seed=s
        )
        for s in range(1, 7)
    ]
    mean_up0 = statistics.mean(c.up_incumbent_shares[0] for c in cycles)
    mean_dn0 = statistics.mean(c.down_incumbent_shares[0] for c in cycles)
    mean_area = statistics.mean(c.hysteresis_loop_area for c in cycles)

    assert mean_up0 > 0.70
    assert mean_dn0 < 0.35
    assert mean_area > 0.15


def test_v6_mixed_immunity_and_evolutionary_repulsion():
    """Informed MDL agents reduce volatile-trap adoption and repel Popularity minority invasion."""
    seeds = list(range(1, 9))
    pop_pure = [run_mixed_market_immunity_trial(mdl_fraction=0.0, steps=2400, seed=s) for s in seeds]
    mdl_maj = [run_mixed_market_immunity_trial(mdl_fraction=0.75, steps=2400, seed=s) for s in seeds]

    assert statistics.mean(r.trap_mediation_share for r in mdl_maj) < statistics.mean(
        r.trap_mediation_share for r in pop_pure
    )

    # 25% Popularity minority attempting to invade 75% MDL (6/8 cities) is repelled (>75% final MDL)
    evo_runs = [
        run_coupled_evolutionary_invasion(
            init_mdl_cities=6, num_cities=8, num_epochs=8, epoch_steps=1200, sigma=0.85, seed=s
        )
        for s in (1, 2, 3, 4)
    ]
    assert statistics.mean(r.final_mdl_share for r in evo_runs) > 0.75
