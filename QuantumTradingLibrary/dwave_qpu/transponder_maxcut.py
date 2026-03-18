"""
transponder_maxcut.py — Global Max-Cut optimization for 32-transponder entropy engine.

Instead of deciding each gate independently (current fault diagnosis),
this finds the GLOBALLY optimal partition of all 32 transponders into
active vs. attenuated, maximizing useful signal flow across layer boundaries.

Three components in the QUBO:
    1. Max-cut on inter-layer edges (BG->HL, HL->EVO) — maximize cross-boundary connections
    2. Entropy bias per transponder — push noisy ones toward attenuated, clean toward active
    3. Layer minimum penalties — soft constraint to keep enough transponders active per layer

Runs on SimulatedAnnealingSampler locally. Swap to DWaveSampler() for QPU.

Usage:
    from transponder_maxcut import maxcut_optimize
    result = maxcut_optimize(entropy_readings)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
_voodoo_dir = str(Path(__file__).parent.parent / 'voodoo')
if _voodoo_dir not in sys.path:
    sys.path.insert(0, _voodoo_dir)

import warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)

import numpy as np
import dimod

from transponder_gates import (
    BACKGROUND_LAYER, HIGHLIGHTED_LAYER, EVOLUTIONARY_LAYER,
    ALL_LAYERS, LAYER_MIN_ACTIVE, LAYER_ORDER,
)

# ============================================================
# Graph structure — who connects to whom
# ============================================================

# All 32 transponder names in order
_BG_NAMES = [t[0] for t in BACKGROUND_LAYER]
_HL_NAMES = [t[0] for t in HIGHLIGHTED_LAYER]
_EV_NAMES = [t[0] for t in EVOLUTIONARY_LAYER]
_ALL_NAMES = _BG_NAMES + _HL_NAMES + _EV_NAMES

# Weights per transponder
_WEIGHTS = {}
for layer in ALL_LAYERS.values():
    for bio, _, weight in layer:
        _WEIGHTS[bio] = weight

# Inter-layer edges (cyclic mapping from transponder_gates._compute_interlayer_coupling)
_EDGES = []

# Background[i] -> Highlighted[i % 17]
for i, bg in enumerate(_BG_NAMES):
    hl = _HL_NAMES[i % len(_HL_NAMES)]
    _EDGES.append((bg, hl))

# Highlighted[i] -> Evolutionary[i % 6]
for i, hl in enumerate(_HL_NAMES):
    ev = _EV_NAMES[i % len(_EV_NAMES)]
    _EDGES.append((hl, ev))

# Layer membership lookup
_LAYER_OF = {}
for bio in _BG_NAMES:
    _LAYER_OF[bio] = 'Background'
for bio in _HL_NAMES:
    _LAYER_OF[bio] = 'Highlighted'
for bio in _EV_NAMES:
    _LAYER_OF[bio] = 'Evolutionary'


# ============================================================
# QUBO builder
# ============================================================

def build_maxcut_qubo(entropy_readings, entropy_strength=2.0, layer_penalty=4.0):
    """
    Build QUBO for global transponder partition optimization.

    Binary variables: x_i = 1 (active), x_i = 0 (attenuated)

    Three terms:
        1. Max-cut edges: -x_i - x_j + 2*x_i*x_j per edge (weighted by transponder weights)
           Maximizes connections crossing the active/attenuated boundary.
        2. Entropy bias: if reading >= 0.5 (HIGH noise), bias x_i toward 0 (attenuated).
           if reading < 0.5 (LOW noise), bias x_i toward 1 (active).
        3. Layer minimum penalty: penalize if fewer than min_active transponders are active.
           Implemented as one-hot-ish soft constraints.

    Args:
        entropy_readings: dict {bio_name: float} — entropy values [0, 1]
        entropy_strength: weight of entropy bias relative to cut objective
        layer_penalty: penalty weight for violating layer minimums

    Returns:
        Q: dict QUBO matrix {(i, j): bias}
        offset: constant energy offset
    """
    Q = {}
    offset = 0.0

    def _add(i, j, val):
        if i == j:
            Q[(i, i)] = Q.get((i, i), 0.0) + val
        else:
            # Keep upper-triangular
            key = (min(i, j), max(i, j)) if i != j else (i, j)
            Q[key] = Q.get(key, 0.0) + val

    # --- 1. Max-cut on inter-layer edges ---
    # For edge (i,j): -x_i - x_j + 2*x_i*x_j
    # Weight by average weight of the two transponders (normalized)
    max_weight = max(_WEIGHTS.values())
    for u, v in _EDGES:
        w = (_WEIGHTS[u] + _WEIGHTS[v]) / (2.0 * max_weight)  # normalize to [0, 1]
        _add(u, u, -w)
        _add(v, v, -w)
        _add(u, v, 2.0 * w)

    # --- 2. Entropy bias ---
    # HIGH entropy (>= 0.5) -> want x_i = 0 -> add positive linear bias (penalize x_i = 1)
    # LOW entropy  (< 0.5)  -> want x_i = 1 -> add negative linear bias (reward x_i = 1)
    for bio in _ALL_NAMES:
        reading = entropy_readings.get(bio, 0.1)
        # Map reading to bias: 0.0 -> -1.0 (strongly active), 1.0 -> +1.0 (strongly attenuated)
        bias = (reading - 0.5) * 2.0 * entropy_strength
        _add(bio, bio, bias)

    # --- 3. Layer minimum soft penalties ---
    # For each layer, we want sum(x_i) >= min_active
    # Penalty: layer_penalty * max(0, min_active - sum(x_i))^2
    # Expanded as QUBO: penalty * (min_active^2 - 2*min_active*sum(x_i) + sum(x_i)^2)
    # sum(x_i)^2 = sum(x_i^2) + 2*sum_{i<j}(x_i*x_j) = sum(x_i) + 2*sum_{i<j}(x_i*x_j)
    for layer_name in LAYER_ORDER:
        layer_bios = [t[0] for t in ALL_LAYERS[layer_name]]
        k = LAYER_MIN_ACTIVE[layer_name]
        p = layer_penalty

        # Constant term: p * k^2
        offset += p * k * k

        # Linear terms: p * (-2k + 1) * x_i  [the +1 comes from x_i^2 = x_i for binary]
        for bio in layer_bios:
            _add(bio, bio, p * (-2 * k + 1))

        # Quadratic terms: 2p * x_i * x_j for all pairs in the layer
        for a in range(len(layer_bios)):
            for b in range(a + 1, len(layer_bios)):
                _add(layer_bios[a], layer_bios[b], 2.0 * p)

    return Q, offset


# ============================================================
# Solver
# ============================================================

def maxcut_optimize(entropy_readings, entropy_strength=2.0, layer_penalty=4.0,
                    num_reads=200, sampler=None):
    """
    Run global max-cut optimization on the transponder system.

    Args:
        entropy_readings: dict {bio_name: float}
        entropy_strength: how much entropy readings influence the partition
        layer_penalty: penalty for violating layer minimums
        num_reads: number of samples
        sampler: dimod sampler (default: SimulatedAnnealingSampler, swap for DWaveSampler)

    Returns:
        dict with:
            partition:      dict {bio_name: 'ACTIVE' or 'ATTENUATED'}
            active_count:   int — total active transponders
            cut_edges:      int — number of edges crossing the partition
            total_edges:    int — total edges in graph
            cut_ratio:      float — cut_edges / total_edges
            energy:         float — QUBO energy of best solution
            layer_status:   dict {layer_name: (active, min, ok)}
            signal_flow:    float — weighted cut ratio (0-1, higher = better flow)
            improvements:   list of transponders that changed vs. independent diagnosis
    """
    if sampler is None:
        sampler = dimod.SimulatedAnnealingSampler()

    Q, offset = build_maxcut_qubo(entropy_readings, entropy_strength, layer_penalty)

    # Convert QUBO dict to BQM for consistent interface
    bqm = dimod.BinaryQuadraticModel.from_qubo(Q, offset=offset)

    response = sampler.sample(bqm, num_reads=num_reads)
    best = response.first

    sample = best.sample
    energy = best.energy

    # Extract partition
    partition = {}
    for bio in _ALL_NAMES:
        val = sample.get(bio, 0)
        partition[bio] = 'ACTIVE' if val == 1 else 'ATTENUATED'

    active_count = sum(1 for v in partition.values() if v == 'ACTIVE')

    # Count cut edges (endpoints in different sets)
    cut_edges = 0
    for u, v in _EDGES:
        if sample.get(u, 0) != sample.get(v, 0):
            cut_edges += 1
    total_edges = len(_EDGES)
    cut_ratio = cut_edges / total_edges if total_edges > 0 else 0.0

    # Weighted signal flow: cut edges weighted by transponder importance
    max_weight = max(_WEIGHTS.values())
    weighted_cut = 0.0
    weighted_total = 0.0
    for u, v in _EDGES:
        w = (_WEIGHTS[u] + _WEIGHTS[v]) / (2.0 * max_weight)
        weighted_total += w
        if sample.get(u, 0) != sample.get(v, 0):
            weighted_cut += w
    signal_flow = weighted_cut / weighted_total if weighted_total > 0 else 0.0

    # Layer status
    layer_status = {}
    for layer_name in LAYER_ORDER:
        layer_bios = [t[0] for t in ALL_LAYERS[layer_name]]
        active = sum(1 for b in layer_bios if partition[b] == 'ACTIVE')
        mn = LAYER_MIN_ACTIVE[layer_name]
        layer_status[layer_name] = (active, mn, active >= mn)

    # Compare with independent diagnosis (what fault_diagnosis would do)
    improvements = []
    for bio in _ALL_NAMES:
        reading = entropy_readings.get(bio, 0.1)
        independent = 'ACTIVE' if reading < 0.5 else 'ATTENUATED'
        if partition[bio] != independent:
            improvements.append((bio, independent, partition[bio],
                                f'{reading:.2f} entropy'))

    return {
        'partition': partition,
        'active_count': active_count,
        'cut_edges': cut_edges,
        'total_edges': total_edges,
        'cut_ratio': cut_ratio,
        'energy': energy,
        'layer_status': layer_status,
        'signal_flow': signal_flow,
        'improvements': improvements,
    }


# ============================================================
# Pretty print
# ============================================================

def print_result(result, entropy_readings=None):
    """Print max-cut optimization result."""
    print()
    print('=' * 70)
    print('  TRANSPONDER MAX-CUT — Global Signal Flow Optimization')
    print('=' * 70)
    print(f'  Energy:       {result["energy"]:.4f}')
    print(f'  Active:       {result["active_count"]}/32 transponders')
    print(f'  Cut edges:    {result["cut_edges"]}/{result["total_edges"]}')
    print(f'  Cut ratio:    {result["cut_ratio"]:.1%}')
    print(f'  Signal flow:  {result["signal_flow"]:.1%} (weighted)')
    print()

    # Layer status
    print('  Layer Status:')
    for layer_name in LAYER_ORDER:
        active, mn, ok = result['layer_status'][layer_name]
        tag = 'PASS' if ok else 'FAIL'
        print(f'    {layer_name:14s}  active={active:2d} / min={mn:2d}  [{tag}]')
    print()

    # Partition table
    print(f'  {"Layer":14s}  {"Transponder":20s}  {"Entropy":>8s}  {"Decision":12s}')
    print('  ' + '-' * 60)
    for layer_name in LAYER_ORDER:
        for bio, industrial, weight in ALL_LAYERS[layer_name]:
            reading = entropy_readings.get(bio, 0.1) if entropy_readings else 0.0
            decision = result['partition'][bio]
            marker = ''
            # Check if max-cut disagrees with independent
            independent = 'ACTIVE' if reading < 0.5 else 'ATTENUATED'
            if decision != independent:
                marker = '  << GLOBAL OVERRIDE'
            print(f'  {layer_name:14s}  {bio:20s}  {reading:8.2f}  {decision:12s}{marker}')
        print()

    # Show improvements (where global optimization changed the decision)
    if result['improvements']:
        print(f'  Global overrides ({len(result["improvements"])} transponders):')
        for bio, was, now, reason in result['improvements']:
            print(f'    {bio:20s}  {was:12s} -> {now:12s}  ({reason})')
    else:
        print('  No global overrides — independent and global agree.')
    print()
    print('=' * 70)


# ============================================================
# __main__ — test with same scenarios as transponder_gates.py
# ============================================================

if __name__ == '__main__':

    def _make_readings(overrides=None):
        readings = {}
        for layer in ALL_LAYERS.values():
            for bio, _, _ in layer:
                readings[bio] = 0.1
        if overrides:
            readings.update(overrides)
        return readings

    # Also run independent fault diagnosis for comparison
    from transponder_gates import transponder_fault_diagnosis

    # ------------------------------------------------------------------
    # TEST 1: All clean
    # ------------------------------------------------------------------
    print('\n>>> TEST 1: All clean signals')
    readings_1 = _make_readings()
    result_1 = maxcut_optimize(readings_1)
    print_result(result_1, readings_1)

    # ------------------------------------------------------------------
    # TEST 2: 3 noisy in Highlighted
    # ------------------------------------------------------------------
    print('\n>>> TEST 2: 3 noisy in Highlighted')
    readings_2 = _make_readings({
        'Ty3_Gypsy':    0.85,
        'LINE':         0.90,
        'HERV_Synapse': 0.75,
    })
    result_2 = maxcut_optimize(readings_2)
    print_result(result_2, readings_2)

    # ------------------------------------------------------------------
    # TEST 3: Cross-layer noise (6 transponders)
    # ------------------------------------------------------------------
    print('\n>>> TEST 3: Cross-layer noise')
    readings_3 = _make_readings({
        'CR1_Jockey':       0.80,
        'ERV_Reactivation': 0.88,
        'DIRS1':            0.72,
        'RAG_Like':         0.95,
        'Crossover':        0.78,
        'DMT_Bridge':       0.91,
    })
    result_3 = maxcut_optimize(readings_3)
    print_result(result_3, readings_3)

    # ------------------------------------------------------------------
    # TEST 4: Heavy noise (18 transponders)
    # ------------------------------------------------------------------
    print('\n>>> TEST 4: Heavy noise — 18 noisy transponders')
    readings_4 = _make_readings({
        'Penelope': 0.82, 'Transib': 0.79, 'CR1_Jockey': 0.91,
        'Polinton': 0.85, 'SINE': 0.88, 'ERV_Reactivation': 0.95,
        'BEL_Pao': 0.76, 'Ty3_Gypsy': 0.83, 'LINE': 0.90,
        'VIPER_Ngaro': 0.77, 'Crypton': 0.86, 'Mutator': 0.92,
        'HERV_Synapse': 0.88, 'L1_Somatic': 0.81,
        'Crossover': 0.84, 'Extinction': 0.87, 'Confidence': 0.80,
        'DMT_Bridge': 0.93,
    })
    result_4 = maxcut_optimize(readings_4)
    print_result(result_4, readings_4)

    # ------------------------------------------------------------------
    # TEST 5: Live collapse input (random market-like data)
    # ------------------------------------------------------------------
    print('\n>>> TEST 5: Simulated live market collapse')
    from collapse_bridge import collapse_to_entropy_readings
    state = np.random.default_rng(42).standard_normal(24) * 1.5
    readings_5 = collapse_to_entropy_readings(state)
    result_5 = maxcut_optimize(readings_5)
    print_result(result_5, readings_5)

    # ------------------------------------------------------------------
    # Summary comparison
    # ------------------------------------------------------------------
    print('\n' + '=' * 70)
    print('  SUMMARY: Global overrides per test')
    print('=' * 70)
    for i, r in enumerate([result_1, result_2, result_3, result_4, result_5], 1):
        print(f'  Test {i}: {len(r["improvements"]):2d} overrides | '
              f'cut={r["cut_ratio"]:.0%} | flow={r["signal_flow"]:.0%} | '
              f'active={r["active_count"]}/32')
    print('=' * 70)
