"""
EA Jordan Bridge — Run SignalWIZ_24D decision surface through Jordan Collapse

Samples the ONNX model's entire decision space, embeds each point into 24D,
runs through the Jordan-Shadow decomposition, and maps where the EA is
confident vs confused, and where its decision boundaries sit in octonion space.

Also compares against the teacher (76_8.onnx) to find where distillation broke.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import onnxruntime as ort
from voodoo.aoi_collapse import (
    Octonion, octonion_shadow_decompose, entropy_transponders, aoi_collapse
)


# ============================================================
# Load Models
# ============================================================

def load_models():
    student_path = "C:/Users/jimjj/OneDrive/Desktop/TODAY/quantum_24d/SignalWIZ_24D.onnx"
    teacher_path = "C:/Users/jimjj/OneDrive/Desktop/76_8.onnx"

    student = ort.InferenceSession(student_path)
    teacher = ort.InferenceSession(teacher_path)

    print(f"Student (24D): {student_path}")
    print(f"Teacher (76_8): {teacher_path}")
    return student, teacher


# ============================================================
# Sample Decision Surface
# ============================================================

def sample_decision_surface(student, teacher, grid_size=200):
    """
    Sample both models across the full input range.
    Features are z-scored RSI and momentum, clamped to [-3, 3] in the EA.
    """
    grid = np.linspace(-3, 3, grid_size)
    xx, yy = np.meshgrid(grid, grid)
    X = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(np.float32)

    s_out = student.run(None, {'input': X})[0].ravel()
    t_out = teacher.run(None, {'input': X})[0].ravel()

    return X, s_out, t_out, grid_size


# ============================================================
# Embed 2D -> 24D for Jordan Collapse
# ============================================================

def embed_for_collapse(feat1, feat2, model_output, disagreement):
    """
    Embed a single (feature, output) point into 24D for Jordan collapse.

    Layout (24D Leech-inspired):
      [0:2]   = raw features (RSI z-score, momentum z-score)
      [2:4]   = model output + disagreement with teacher
      [4:8]   = feature interactions (products, ratios)
      [8:16]  = decision boundary encoding (distance from thresholds)
      [16:24] = context modulation (feature magnitudes, gradients)
    """
    state = np.zeros(24, dtype=np.float64)

    # Slot 0-1: raw features
    state[0] = feat1
    state[1] = feat2

    # Slot 2-3: model output and teacher disagreement
    state[2] = model_output
    state[3] = disagreement

    # Slot 4-7: feature interactions
    state[4] = feat1 * feat2                                   # cross term
    state[5] = feat1 ** 2 - feat2 ** 2                         # quadratic separation
    state[6] = np.sqrt(feat1 ** 2 + feat2 ** 2 + 1e-12)       # radial distance
    state[7] = np.arctan2(feat2, feat1 + 1e-12) / np.pi       # angular position [-1, 1]

    # Slot 8-15: decision boundary encoding
    buy_thresh = 0.55
    sell_thresh = 0.45
    state[8] = model_output - buy_thresh                       # distance from buy boundary
    state[9] = sell_thresh - model_output                      # distance from sell boundary
    state[10] = abs(model_output - 0.5)                        # distance from dead center
    state[11] = 1.0 if model_output > buy_thresh else (-1.0 if model_output < sell_thresh else 0.0)  # signal
    state[12] = max(0, model_output - buy_thresh) ** 2         # buy confidence (quadratic)
    state[13] = max(0, sell_thresh - model_output) ** 2        # sell confidence (quadratic)
    state[14] = disagreement ** 2                              # squared disagreement
    state[15] = np.sign(disagreement) * np.sqrt(abs(disagreement) + 1e-12)  # signed sqrt disagreement

    # Slot 16-23: context modulation
    state[16] = abs(feat1)                                     # RSI magnitude
    state[17] = abs(feat2)                                     # momentum magnitude
    state[18] = max(abs(feat1), abs(feat2))                    # dominant feature
    state[19] = min(abs(feat1), abs(feat2))                    # subordinate feature
    state[20] = feat1 + feat2                                  # sum
    state[21] = feat1 - feat2                                  # difference
    state[22] = model_output * state[6]                        # output * radial distance
    state[23] = disagreement * state[7]                        # disagreement * angle

    return state


# ============================================================
# Run the Bridge
# ============================================================

def run_bridge(X, s_out, t_out, grid_size):
    """
    Embed every sampled point, run through Jordan collapse,
    collect topology data segmented by decision zone.
    """
    n = len(X)
    disagreement = s_out - t_out

    # Zones: BUY (>0.55), SELL (<0.45), HOLD (0.45-0.55)
    buy_mask = s_out > 0.55
    sell_mask = s_out < 0.45
    hold_mask = ~buy_mask & ~sell_mask

    # Also track where student and teacher disagree on direction
    t_buy = t_out > 0.55
    t_sell = t_out < 0.45
    s_buy = s_out > 0.55
    s_sell = s_out < 0.45
    agree_mask = (s_buy == t_buy) & (s_sell == t_sell)
    disagree_mask = ~agree_mask

    print(f"\n{'='*70}")
    print(f"EA JORDAN BRIDGE -- Decision Surface Analysis")
    print(f"{'='*70}")
    print(f"\nSampled {n:,} points across [-3, 3] x [-3, 3]")
    print(f"  BUY zone:  {np.sum(buy_mask):>6,} ({100*np.mean(buy_mask):5.1f}%)")
    print(f"  SELL zone: {np.sum(sell_mask):>6,} ({100*np.mean(sell_mask):5.1f}%)")
    print(f"  HOLD zone: {np.sum(hold_mask):>6,} ({100*np.mean(hold_mask):5.1f}%)")
    print(f"\nTeacher vs Student agreement:")
    print(f"  Agree on signal:    {np.sum(agree_mask):>6,} ({100*np.mean(agree_mask):5.1f}%)")
    print(f"  Disagree on signal: {np.sum(disagree_mask):>6,} ({100*np.mean(disagree_mask):5.1f}%)")
    print(f"  Mean absolute disagreement: {np.mean(np.abs(disagreement)):.4f}")
    print(f"  Max absolute disagreement:  {np.max(np.abs(disagreement)):.4f}")

    # Collapse each point
    print(f"\nRunning Jordan collapse on {n:,} decision points...")

    results = {
        'chaos': np.zeros(n),
        'intent': np.zeros(n),
        'control_norm': np.zeros(n),
        'jordan_norms': np.zeros(n),
        'commutator_norms': np.zeros(n),
        'associator_norms': np.zeros(n),
        'jordan_vecs': np.zeros((n, 8)),
        'associator_vecs': np.zeros((n, 8)),
        'associator_e1': np.zeros(n),
    }

    for i in range(n):
        state_24d = embed_for_collapse(X[i, 0], X[i, 1], s_out[i], disagreement[i])
        collapse = aoi_collapse(state_24d)

        results['chaos'][i] = collapse['normalized_chaos']
        results['intent'][i] = collapse['intent_magnitude']
        results['control_norm'][i] = collapse['control_norm']

        decomp = collapse['decomposition']
        j = decomp['jordan']
        c = decomp['commutator']
        a = decomp['associator']

        results['jordan_norms'][i] = j.norm()
        results['commutator_norms'][i] = c.norm()
        results['associator_norms'][i] = a.norm()
        results['jordan_vecs'][i] = j.v
        results['associator_vecs'][i] = a.v
        results['associator_e1'][i] = a.v[1]

    # --------------------------------------------------------
    # Analysis by Decision Zone
    # --------------------------------------------------------

    print(f"\n{'='*70}")
    print(f"TOPOLOGY BY DECISION ZONE")
    print(f"{'='*70}")

    zones = [
        ("BUY",  buy_mask),
        ("SELL", sell_mask),
        ("HOLD", hold_mask),
    ]

    for name, mask in zones:
        if np.sum(mask) == 0:
            continue
        print(f"\n-- {name} ZONE ({np.sum(mask):,} points) --")
        print(f"  Model output:   mean={np.mean(s_out[mask]):.4f}  std={np.std(s_out[mask]):.4f}")
        print(f"  Chaos:          mean={np.mean(results['chaos'][mask]):.4f}  std={np.std(results['chaos'][mask]):.4f}")
        print(f"  Intent:         mean={np.mean(results['intent'][mask]):.4f}  std={np.std(results['intent'][mask]):.4f}")
        print(f"  Control norm:   mean={np.mean(results['control_norm'][mask]):.4f}  std={np.std(results['control_norm'][mask]):.4f}")
        print(f"  Jordan norm:    mean={np.mean(results['jordan_norms'][mask]):.4f}  std={np.std(results['jordan_norms'][mask]):.4f}")
        print(f"  Commutator norm:mean={np.mean(results['commutator_norms'][mask]):.4f}  std={np.std(results['commutator_norms'][mask]):.4f}")
        print(f"  Associator norm:mean={np.mean(results['associator_norms'][mask]):.4f}  std={np.std(results['associator_norms'][mask]):.4f}")
        print(f"  Associator e1:  mean={np.mean(results['associator_e1'][mask]):.4f}  std={np.std(results['associator_e1'][mask]):.4f}")

        # J/C ratio
        jc = results['jordan_norms'][mask] / (results['commutator_norms'][mask] + 1e-12)
        print(f"  J/C ratio:      mean={np.mean(jc):.4f}  (>1 = intent-driven, <1 = direction-driven)")

        # Teacher agreement in this zone
        zone_agree = np.mean(agree_mask[mask])
        print(f"  Teacher agrees: {100*zone_agree:.1f}%")

    # --------------------------------------------------------
    # Disagreement Analysis
    # --------------------------------------------------------

    print(f"\n{'='*70}")
    print(f"DISAGREEMENT TOPOLOGY (where student != teacher)")
    print(f"{'='*70}")

    if np.sum(disagree_mask) > 0:
        print(f"\n{np.sum(disagree_mask):,} disagreement points:")
        print(f"  Chaos:          mean={np.mean(results['chaos'][disagree_mask]):.4f}  vs agree mean={np.mean(results['chaos'][agree_mask]):.4f}")
        print(f"  Intent:         mean={np.mean(results['intent'][disagree_mask]):.4f}  vs agree mean={np.mean(results['intent'][agree_mask]):.4f}")
        print(f"  Associator norm:mean={np.mean(results['associator_norms'][disagree_mask]):.4f}  vs agree mean={np.mean(results['associator_norms'][agree_mask]):.4f}")
        print(f"  Associator e1:  mean={np.mean(results['associator_e1'][disagree_mask]):.4f}  vs agree mean={np.mean(results['associator_e1'][agree_mask]):.4f}")

        # Where in feature space do disagreements cluster?
        dis_x = X[disagree_mask]
        print(f"\n  Feature space clustering of disagreements:")
        print(f"    RSI z-score:  mean={np.mean(dis_x[:,0]):.3f}  std={np.std(dis_x[:,0]):.3f}")
        print(f"    Momentum:     mean={np.mean(dis_x[:,1]):.3f}  std={np.std(dis_x[:,1]):.3f}")
        print(f"    Radial dist:  mean={np.mean(np.linalg.norm(dis_x, axis=1)):.3f}")

        # Quadrant breakdown
        q1 = np.sum((dis_x[:,0] > 0) & (dis_x[:,1] > 0))
        q2 = np.sum((dis_x[:,0] < 0) & (dis_x[:,1] > 0))
        q3 = np.sum((dis_x[:,0] < 0) & (dis_x[:,1] < 0))
        q4 = np.sum((dis_x[:,0] > 0) & (dis_x[:,1] < 0))
        total_dis = len(dis_x)
        print(f"    Q1 (+RSI,+Mom): {q1:4d} ({100*q1/total_dis:5.1f}%)")
        print(f"    Q2 (-RSI,+Mom): {q2:4d} ({100*q2/total_dis:5.1f}%)")
        print(f"    Q3 (-RSI,-Mom): {q3:4d} ({100*q3/total_dis:5.1f}%)")
        print(f"    Q4 (+RSI,-Mom): {q4:4d} ({100*q4/total_dis:5.1f}%)")

    # --------------------------------------------------------
    # Chaos Bands (where should the EA NOT trade?)
    # --------------------------------------------------------

    print(f"\n{'='*70}")
    print(f"CHAOS BANDS -- Where the EA should NOT trade")
    print(f"{'='*70}")

    chaos = results['chaos']
    bands = [
        ("Low chaos (<1.0)",    chaos < 1.0),
        ("Medium chaos (1-3)",  (chaos >= 1.0) & (chaos < 3.0)),
        ("High chaos (3-5)",    (chaos >= 3.0) & (chaos < 5.0)),
        ("Extreme chaos (>5)",  chaos >= 5.0),
    ]

    for name, bmask in bands:
        if np.sum(bmask) == 0:
            print(f"\n  {name}: 0 points")
            continue
        n_band = np.sum(bmask)
        # What does the model do in this band?
        band_buy = np.sum(buy_mask & bmask)
        band_sell = np.sum(sell_mask & bmask)
        band_hold = np.sum(hold_mask & bmask)
        band_disagree = np.sum(disagree_mask & bmask)
        print(f"\n  {name}: {n_band:,} points")
        print(f"    BUY: {band_buy}  SELL: {band_sell}  HOLD: {band_hold}")
        print(f"    Teacher disagrees: {band_disagree} ({100*band_disagree/n_band:.1f}%)")
        print(f"    Mean model output: {np.mean(s_out[bmask]):.4f}")
        print(f"    Mean |disagreement|: {np.mean(np.abs(disagreement[bmask])):.4f}")

    # --------------------------------------------------------
    # Decision Boundary Topology
    # --------------------------------------------------------

    print(f"\n{'='*70}")
    print(f"DECISION BOUNDARY TOPOLOGY")
    print(f"{'='*70}")

    # Points near the buy/sell thresholds
    near_buy = (s_out > 0.50) & (s_out < 0.60)
    near_sell = (s_out > 0.40) & (s_out < 0.50)

    for name, bmask in [("Near BUY boundary (0.50-0.60)", near_buy),
                        ("Near SELL boundary (0.40-0.50)", near_sell)]:
        if np.sum(bmask) == 0:
            continue
        print(f"\n  {name}: {np.sum(bmask):,} points")
        print(f"    Chaos:     mean={np.mean(results['chaos'][bmask]):.4f}")
        print(f"    Intent:    mean={np.mean(results['intent'][bmask]):.4f}")
        print(f"    J/C ratio: mean={np.mean(results['jordan_norms'][bmask] / (results['commutator_norms'][bmask] + 1e-12)):.4f}")
        print(f"    Teacher disagrees: {np.sum(disagree_mask & bmask)} / {np.sum(bmask)} ({100*np.mean(disagree_mask[bmask]):.1f}%)")

        # Associator component loading near boundaries
        a_vecs_boundary = results['associator_vecs'][bmask]
        a_energy = np.mean(a_vecs_boundary ** 2, axis=0)
        a_total = np.sum(a_energy) + 1e-12
        dominant = np.argsort(a_energy)[::-1][:3]
        print(f"    Dominant chaos axes: e{dominant[0]} ({100*a_energy[dominant[0]]/a_total:.1f}%), "
              f"e{dominant[1]} ({100*a_energy[dominant[1]]/a_total:.1f}%), "
              f"e{dominant[2]} ({100*a_energy[dominant[2]]/a_total:.1f}%)")

    # --------------------------------------------------------
    # The Verdict
    # --------------------------------------------------------

    print(f"\n{'='*70}")
    print(f"VERDICT")
    print(f"{'='*70}")

    # Key metrics for verdict
    hold_pct = 100 * np.mean(hold_mask)
    disagree_pct = 100 * np.mean(disagree_mask)
    mean_chaos = np.mean(results['chaos'])
    buy_chaos = np.mean(results['chaos'][buy_mask]) if np.sum(buy_mask) > 0 else 0
    sell_chaos = np.mean(results['chaos'][sell_mask]) if np.sum(sell_mask) > 0 else 0
    hold_chaos = np.mean(results['chaos'][hold_mask]) if np.sum(hold_mask) > 0 else 0

    # Is chaos higher where the model trades vs where it holds?
    trade_mask = buy_mask | sell_mask
    if np.sum(trade_mask) > 0 and np.sum(hold_mask) > 0:
        trade_chaos = np.mean(results['chaos'][trade_mask])
        hold_chaos_v = np.mean(results['chaos'][hold_mask])
        chaos_ratio = trade_chaos / (hold_chaos_v + 1e-12)
        print(f"\n  Chaos in TRADE zones: {trade_chaos:.4f}")
        print(f"  Chaos in HOLD zones:  {hold_chaos_v:.4f}")
        print(f"  Ratio: {chaos_ratio:.2f}x", end="")
        if chaos_ratio > 1.2:
            print("  << EA TRADES IN HIGH-CHAOS REGIONS (BAD)")
        elif chaos_ratio < 0.8:
            print("  << EA avoids chaos (good)")
        else:
            print("  << Similar chaos levels (neutral)")

    # Does the teacher disagree more in high-chaos regions?
    if np.sum(chaos > np.median(chaos)) > 0:
        hi_chaos_disagree = np.mean(disagree_mask[chaos > np.median(chaos)])
        lo_chaos_disagree = np.mean(disagree_mask[chaos <= np.median(chaos)])
        print(f"\n  Disagreement in high-chaos half: {100*hi_chaos_disagree:.1f}%")
        print(f"  Disagreement in low-chaos half:  {100*lo_chaos_disagree:.1f}%")

    # Intent strength in trade zones
    if np.sum(trade_mask) > 0:
        trade_intent = np.mean(results['intent'][trade_mask])
        hold_intent = np.mean(results['intent'][hold_mask]) if np.sum(hold_mask) > 0 else 0
        print(f"\n  Intent in TRADE zones: {trade_intent:.4f}")
        print(f"  Intent in HOLD zones:  {hold_intent:.4f}")
        if trade_intent < hold_intent:
            print("  << EA trades with LESS intent than it holds (PROBLEM)")
        else:
            print("  << EA trades with more intent (expected)")

    print(f"\n{'='*70}")
    print(f"END BRIDGE ANALYSIS")
    print(f"{'='*70}")


# ============================================================
# Main
# ============================================================

if __name__ == '__main__':
    student, teacher = load_models()
    X, s_out, t_out, grid_size = sample_decision_surface(student, teacher)
    run_bridge(X, s_out, t_out, grid_size)
