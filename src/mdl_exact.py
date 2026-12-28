"""Exact, strictly Kraft-valid Minimum Description Length (MDL) coding for trade graphs + prices.

Two-component code with zero redundant escape bits and explicit decomposition:
  1. Structural / topological component (`compute_exact_structural_mdl`):
     - Bilateral baseline: exact Krichevsky-Trofimov (KT) universal multinomial code over
       all M = C(K, 2) unordered pairs (satisfies Kraft equality sum 2^{-L_KT} == 1).
     - Sparse star-pivot code for g*: prefix-free pivot index log2(K), active off-star
       edge count k_ex, combinatorial subset log2(C(M-(K-1), k_ex)), and exact KT over
       the M_act = (K-1) + k_ex active pairs (strictly Kraft-valid, zero false positives).
  2. Unit-of-account price component (`compute_exact_unified_mdl`):
     - Strictly causal (prequential) EWMA tracker + exact Student-t predictive density.
     - First observation of any newly opened price channel is coded via a 2-part mixture:
         * 1-bit flag: inside bounded domain [-R_0/2, +R_0/2] -> uniform code log2(R_0/delta)
           (exact translation invariance for all shifts staying inside [-R_0/2, +R_0/2]);
         * outside [-R_0/2, +R_0/2] -> Laplace tail escape code, guaranteeing strict Kraft
           validity over the entire real line R (at quantization resolution delta).
     - Reports explicit decomposition into:
         * `struct_gain_bits`: KT graph support gain
         * `price_init_gain_bits`: cold-start channel initialization savings O(K^2)->O(K)
         * `price_track_gain_bits`: pure post-initialization prequential tracking gain
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Mapping, Sequence


def _log2_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return 0.0
    return math.log2(math.comb(n, k))


def kt_multinomial_bits(counts: Sequence[int], num_categories: int) -> float:
    """Exact Krichevsky-Trofimov (Dirichlet-1/2) codelength in bits for a multinomial sequence.

    Satisfies Kraft equality sum_{x^T} 2^{-L_KT(x^T)} == 1 for every T >= 0 and M >= 1.
    """
    m = num_categories
    t = sum(counts)
    if t == 0 or m <= 1:
        return 0.0
    ln2 = math.log(2.0)
    log_num = math.lgamma(0.5 * m)
    log_den = math.lgamma(t + 0.5 * m)
    lg_half = math.lgamma(0.5)
    log_prod = 0.0
    for c in counts:
        if c > 0:
            log_prod += math.lgamma(c + 0.5) - lg_half
    return -(log_num - log_den + log_prod) / ln2


@dataclass(frozen=True)
class StructuralMDL:
    """Exact KT structural codelength comparison for one candidate pivot good."""

    pivot: str
    star_coverage: float
    active_extra_edges: int
    bilateral_bits: float
    star_bits: float
    gain_bits: float


def compute_exact_structural_mdl(
    goods: list[str],
    pair_counts: Mapping[tuple[str, str], int],
) -> tuple[float, dict[str, StructuralMDL]]:
    """Compare exact KT bilateral vs. exact sparse-support star KT for every pivot good."""
    k = len(goods)
    m_total = k * (k - 1) // 2
    m_off_max = m_total - (k - 1)
    total_trades = sum(pair_counts.values())

    if total_trades == 0 or m_total <= 1:
        empty = {g: StructuralMDL(g, 0.0, 0, 0.0, 0.0, 0.0) for g in goods}
        return 0.0, empty

    all_counts = [c for c in pair_counts.values() if c > 0]
    bilateral_bits = kt_multinomial_bits(all_counts, m_total)

    pivot_id_bits = math.log2(k)
    k_ex_len_bits = math.log2(m_off_max + 1)

    results: dict[str, StructuralMDL] = {}
    for g in goods:
        star_c = [c for p, c in pair_counts.items() if g in p and c > 0]
        off_c = [c for p, c in pair_counts.items() if g not in p and c > 0]
        k_ex = len(off_c)
        t_star = sum(star_c)

        support_bits = pivot_id_bits + k_ex_len_bits + _log2_comb(m_off_max, k_ex)
        m_active = (k - 1) + k_ex
        data_bits = kt_multinomial_bits(star_c + off_c, m_active)
        star_total = support_bits + data_bits

        results[g] = StructuralMDL(
            pivot=g,
            star_coverage=t_star / total_trades,
            active_extra_edges=k_ex,
            bilateral_bits=bilateral_bits,
            star_bits=star_total,
            gain_bits=bilateral_bits - star_total,
        )

    return bilateral_bits, results


def _init_obs_bits(
    val: float,
    *,
    init_range: float = 10.0,
    quant_delta: float = 0.02,
) -> float:
    """Kraft-valid initialization codelength over all R, translation-invariant inside [-R_0/2, R_0/2].

    Uses a 2-component proper mixture (weights 0.5 / 0.5 => 1-bit domain flag):
      - Inside [-R_0/2, R_0/2]: uniform density 1/R_0 => 1 + log2(R_0 / delta) bits
        (constant for every log-price inside the compact box).
      - Outside [-R_0/2, R_0/2]: symmetric exponential tail with scale b=2.0 on excess
        |val| - R_0/2 => 1 + 1 + log2(2.0 / delta) + excess / (2.0 * ln 2) bits.
    """
    half = 0.5 * init_range
    if -half <= val < half:
        return 1.0 + math.log2(init_range / quant_delta)
    excess = abs(val) - half
    return 2.0 + math.log2(2.0 / quant_delta) + (excess / (2.0 * math.log(2.0)))


def _prequential_student_t_track_bits(
    residuals: Sequence[float],
    *,
    alpha0: float = 1.5,
    beta0: float = 0.01,
    quant_delta: float = 0.02,
) -> float:
    """Exact sequential (prequential) Student-t codelength for post-init prediction errors.

    Uses the exact predictive density p(e_t | e_{<t}) discretized at resolution `quant_delta`
    (Riemann approximation valid for delta << predictive scale).
    """
    if not residuals:
        return 0.0
    ln2 = math.log(2.0)
    alpha = alpha0
    beta = beta0
    total_bits = 0.0
    q_offset = -math.log2(quant_delta)

    for e in residuals:
        log_p = (
            math.lgamma(alpha + 0.5)
            - math.lgamma(alpha)
            - 0.5 * math.log(2.0 * math.pi * beta)
            - (alpha + 0.5) * math.log(1.0 + (e * e) / (2.0 * beta))
        )
        total_bits += (-log_p / ln2) + q_offset
        alpha += 0.5
        beta += 0.5 * e * e

    return total_bits


@dataclass(frozen=True)
class UnifiedMDL:
    """Joint Kraft-valid MDL score with explicit structural, init, and tracking decomposition."""

    pivot: str
    star_coverage: float
    active_extra_edges: int
    bilat_price_channels: int
    star_price_channels: int
    struct_bilateral_bits: float
    struct_star_bits: float
    struct_gain_bits: float
    price_init_bilateral_bits: float
    price_init_star_bits: float
    price_init_gain_bits: float
    price_track_bilateral_bits: float
    price_track_star_bits: float
    price_track_gain_bits: float
    price_bilateral_bits: float
    price_star_bits: float
    price_gain_bits: float
    total_bilateral_bits: float
    total_star_bits: float
    total_gain_bits: float
    gain_bits_per_trade: float


def compute_exact_unified_mdl(
    goods: list[str],
    trades: Sequence[tuple[str, str, float]],
    *,
    ewma_alpha: float = 0.30,
    init_range: float = 10.0,
    quant_delta: float = 0.02,
) -> dict[str, UnifiedMDL]:
    """Compute joint exact Kraft-valid MDL with explicit struct / init / tracking decomposition.

    Each trade is `(gi, gj, r_ij)` where `r_ij = log(q_gj / q_gi)` (log units of gj per unit of gi).
    """
    t = len(trades)
    if t == 0:
        return {
            g: UnifiedMDL(g, 0.0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            for g in goods
        }

    canon_trades: list[tuple[str, str, float]] = []
    pair_counts: Counter[tuple[str, str]] = Counter()
    bilat_est: dict[tuple[str, str], float] = {}
    bilat_init_vals: dict[tuple[str, str], float] = {}
    bilat_res: dict[tuple[str, str], list[float]] = {}

    for gi, gj, r_ij in trades:
        if gi == gj:
            continue
        if gi < gj:
            pair, r = (gi, gj), float(r_ij)
        else:
            pair, r = (gj, gi), float(-r_ij)
        canon_trades.append((pair[0], pair[1], r))
        pair_counts[pair] += 1

        if pair not in bilat_est:
            bilat_est[pair] = r
            bilat_init_vals[pair] = r
            bilat_res[pair] = []
        else:
            bilat_res[pair].append(r - bilat_est[pair])
            bilat_est[pair] = (1.0 - ewma_alpha) * bilat_est[pair] + ewma_alpha * r

    _, struct_map = compute_exact_structural_mdl(goods, pair_counts)

    n_bilat_ch = len(bilat_init_vals)
    price_init_bilat = sum(
        _init_obs_bits(v, init_range=init_range, quant_delta=quant_delta)
        for v in bilat_init_vals.values()
    )
    price_track_bilat = sum(
        _prequential_student_t_track_bits(res, quant_delta=quant_delta)
        for res in bilat_res.values()
    )
    price_bilat_total = price_init_bilat + price_track_bilat

    results: dict[str, UnifiedMDL] = {}
    for g in goods:
        q_hat: dict[str, float] = {h: 0.0 for h in goods}
        seen_star: dict[str, float] = {}
        star_res: dict[str, list[float]] = {h: [] for h in goods if h != g}
        off_res: dict[tuple[str, str], list[float]] = {}

        for a, b, r_ab in canon_trades:
            if a == g:
                q_obs = -r_ab
                if b not in seen_star:
                    q_hat[b] = q_obs
                    seen_star[b] = q_obs
                else:
                    star_res[b].append(q_obs - q_hat[b])
                    q_hat[b] = (1.0 - ewma_alpha) * q_hat[b] + ewma_alpha * q_obs
            elif b == g:
                q_obs = r_ab
                if a not in seen_star:
                    q_hat[a] = q_obs
                    seen_star[a] = q_obs
                else:
                    star_res[a].append(q_obs - q_hat[a])
                    q_hat[a] = (1.0 - ewma_alpha) * q_hat[a] + ewma_alpha * q_obs
            else:
                # Strict star unit-of-account prediction (no secret bilateral fallback!):
                # predicts r_ab from star prices q_hat[a] - q_hat[b] (0 if not yet priced via g).
                pred = q_hat[a] - q_hat[b]
                off_res.setdefault((a, b), []).append(r_ab - pred)

        n_star_ch = len(seen_star)
        price_init_star = sum(
            _init_obs_bits(v, init_range=init_range, quant_delta=quant_delta)
            for v in seen_star.values()
        )
        price_track_star = (
            sum(_prequential_student_t_track_bits(star_res[h], quant_delta=quant_delta) for h in seen_star)
            + sum(_prequential_student_t_track_bits(res, quant_delta=quant_delta) for res in off_res.values())
        )
        price_star_total = price_init_star + price_track_star

        sm = struct_map[g]
        tot_bil = sm.bilateral_bits + price_bilat_total
        tot_star = sm.star_bits + price_star_total
        tot_gain = tot_bil - tot_star

        results[g] = UnifiedMDL(
            pivot=g,
            star_coverage=sm.star_coverage,
            active_extra_edges=sm.active_extra_edges,
            bilat_price_channels=n_bilat_ch,
            star_price_channels=n_star_ch,
            struct_bilateral_bits=sm.bilateral_bits,
            struct_star_bits=sm.star_bits,
            struct_gain_bits=sm.gain_bits,
            price_init_bilateral_bits=price_init_bilat,
            price_init_star_bits=price_init_star,
            price_init_gain_bits=price_init_bilat - price_init_star,
            price_track_bilateral_bits=price_track_bilat,
            price_track_star_bits=price_track_star,
            price_track_gain_bits=price_track_bilat - price_track_star,
            price_bilateral_bits=price_bilat_total,
            price_star_bits=price_star_total,
            price_gain_bits=price_bilat_total - price_star_total,
            total_bilateral_bits=tot_bil,
            total_star_bits=tot_star,
            total_gain_bits=tot_gain,
            gain_bits_per_trade=tot_gain / len(canon_trades),
        )

    return results
