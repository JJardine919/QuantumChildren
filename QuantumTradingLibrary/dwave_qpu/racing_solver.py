"""
racing_solver.py — Hybrid racing solver for the 32-transponder engine.

Races multiple solvers in parallel and returns the best result.
Same concept as dwave-hybrid RacingBranches.

Solvers raced:
    1. SimulatedAnnealingSampler (local, robust general-purpose)
    2. TabuSampler (local, memory-based, good on structured problems)
    3. SteepestDescentSampler (local, greedy, very fast)
    4. LeapHybridBQMSampler (D-Wave cloud, QPU + classical, best quality)
    5. DWaveSampler via EmbeddingComposite (D-Wave QPU direct, real quantum)

Solvers 4 & 5 require a configured API token:
    dwave config create --auto-token YOUR_LEAP_API_TOKEN

Usage:
    from racing_solver import racing_solve
    best_sample, best_energy, winner = racing_solve(bqm)
    # QPU-enabled:
    best_sample, best_energy, winner = racing_solve(bqm, use_qpu=True)
"""

import threading
import time
import dimod


def _run_sampler(sampler, bqm, num_reads, results, name, is_hybrid=False):
    """Run a sampler and store result in shared dict."""
    try:
        t0 = time.perf_counter()
        if is_hybrid:
            # Hybrid solver doesn't use num_reads
            response = sampler.sample(bqm, label="transponder_race")
        else:
            response = sampler.sample(bqm, num_reads=num_reads)
        elapsed = time.perf_counter() - t0
        best = response.first
        results[name] = {
            'sample': dict(best.sample),
            'energy': best.energy,
            'time_ms': round(elapsed * 1000, 2),
        }
    except Exception as ex:
        results[name] = {
            'sample': None,
            'energy': float('inf'),
            'time_ms': 0,
            'error': str(ex),
        }


def racing_solve(bqm, num_reads=200, timeout_sec=30.0, use_qpu=False):
    """
    Race solvers on a BQM. Return the best result.

    Local solvers always run. If use_qpu=True, also races:
      - LeapHybridBQMSampler (cloud hybrid — QPU + classical, best quality)
      - DWaveSampler via EmbeddingComposite (direct QPU, real quantum annealing)

    Args:
        bqm: dimod.BinaryQuadraticModel
        num_reads: samples per solver (not used by hybrid)
        timeout_sec: max wait time for all solvers
        use_qpu: include D-Wave cloud solvers in the race

    Returns:
        best_sample (dict): variable assignments
        best_energy (float): energy of best solution
        winner (str): name of the winning solver
        all_results (dict): full results from all solvers
    """
    results = {}
    threads = []

    # SA — robust general-purpose
    sa = dimod.SimulatedAnnealingSampler()
    t_sa = threading.Thread(
        target=_run_sampler,
        args=(sa, bqm, num_reads, results, 'SimulatedAnnealing'),
        daemon=True,
    )
    threads.append(t_sa)

    # Tabu — memory-based local search, good on structured problems
    try:
        from dwave.samplers import TabuSampler
        tabu = TabuSampler()
        t_tabu = threading.Thread(
            target=_run_sampler,
            args=(tabu, bqm, num_reads, results, 'Tabu'),
            daemon=True,
        )
        threads.append(t_tabu)
    except ImportError:
        pass

    # SteepestDescent — greedy, very fast
    try:
        from dwave.samplers import SteepestDescentSampler
        sd = SteepestDescentSampler()
        t_sd = threading.Thread(
            target=_run_sampler,
            args=(sd, bqm, num_reads, results, 'SteepestDescent'),
            daemon=True,
        )
        threads.append(t_sd)
    except ImportError:
        pass

    # D-Wave Cloud Solvers (QPU)
    if use_qpu:
        # Hybrid solver — QPU + classical postprocessing, best quality
        try:
            from dwave.system import LeapHybridBQMSampler
            hybrid = LeapHybridBQMSampler()
            t_hybrid = threading.Thread(
                target=_run_sampler,
                args=(hybrid, bqm, num_reads, results, 'LeapHybrid'),
                kwargs={'is_hybrid': True},
                daemon=True,
            )
            threads.append(t_hybrid)
        except Exception as ex:
            results['LeapHybrid'] = {
                'sample': None, 'energy': float('inf'),
                'time_ms': 0, 'error': f'Init failed: {ex}',
            }

        # Direct QPU — real quantum annealing
        try:
            from dwave.system import DWaveSampler, EmbeddingComposite
            qpu = EmbeddingComposite(DWaveSampler())
            t_qpu = threading.Thread(
                target=_run_sampler,
                args=(qpu, bqm, num_reads, results, 'QPU_Direct'),
                daemon=True,
            )
            threads.append(t_qpu)
        except Exception as ex:
            results['QPU_Direct'] = {
                'sample': None, 'energy': float('inf'),
                'time_ms': 0, 'error': f'Init failed: {ex}',
            }

    # Start all racers
    for t in threads:
        t.start()

    # Wait for all to finish (or timeout)
    for t in threads:
        t.join(timeout=timeout_sec)

    # Pick winner — lowest energy
    best_name = None
    best_energy = float('inf')
    best_sample = None

    for name, result in results.items():
        if result['sample'] is not None and result['energy'] < best_energy:
            best_energy = result['energy']
            best_sample = result['sample']
            best_name = name

    return best_sample, best_energy, best_name, results


# ============================================================
# Convenience: race on the transponder BQM
# ============================================================

def race_transponder_diagnosis(entropy_readings, num_reads=200, verbose=True, use_qpu=False):
    """
    Run racing solver on the transponder max-cut QUBO.

    Args:
        entropy_readings: dict {bio_name: float}
        num_reads: samples per solver
        verbose: print results
        use_qpu: include D-Wave cloud solvers in the race

    Returns:
        Same as maxcut_optimize but with racing solver
    """
    from transponder_maxcut import build_maxcut_qubo, LAYER_ORDER, ALL_LAYERS, LAYER_MIN_ACTIVE

    _ALL_NAMES = []
    for layer in ALL_LAYERS.values():
        for bio, _, _ in layer:
            _ALL_NAMES.append(bio)

    _WEIGHTS = {}
    for layer in ALL_LAYERS.values():
        for bio, _, weight in layer:
            _WEIGHTS[bio] = weight

    # Inter-layer edges
    _BG_NAMES = [t[0] for t in ALL_LAYERS['Background']]
    _HL_NAMES = [t[0] for t in ALL_LAYERS['Highlighted']]
    _EV_NAMES = [t[0] for t in ALL_LAYERS['Evolutionary']]

    _EDGES = []
    for i, bg in enumerate(_BG_NAMES):
        hl = _HL_NAMES[i % len(_HL_NAMES)]
        _EDGES.append((bg, hl))
    for i, hl in enumerate(_HL_NAMES):
        ev = _EV_NAMES[i % len(_EV_NAMES)]
        _EDGES.append((hl, ev))

    Q, offset = build_maxcut_qubo(entropy_readings)
    bqm = dimod.BinaryQuadraticModel.from_qubo(Q, offset=offset)

    best_sample, best_energy, winner, all_results = racing_solve(bqm, num_reads=num_reads, use_qpu=use_qpu)

    # Build result dict (same format as maxcut_optimize)
    partition = {}
    for bio in _ALL_NAMES:
        val = best_sample.get(bio, 0) if best_sample else 0
        partition[bio] = 'ACTIVE' if val == 1 else 'ATTENUATED'

    active_count = sum(1 for v in partition.values() if v == 'ACTIVE')

    cut_edges = 0
    for u, v in _EDGES:
        if best_sample and best_sample.get(u, 0) != best_sample.get(v, 0):
            cut_edges += 1

    max_weight = max(_WEIGHTS.values())
    weighted_cut = 0.0
    weighted_total = 0.0
    for u, v in _EDGES:
        w = (_WEIGHTS[u] + _WEIGHTS[v]) / (2.0 * max_weight)
        weighted_total += w
        if best_sample and best_sample.get(u, 0) != best_sample.get(v, 0):
            weighted_cut += w
    signal_flow = weighted_cut / weighted_total if weighted_total > 0 else 0.0

    layer_status = {}
    for layer_name in LAYER_ORDER:
        layer_bios = [t[0] for t in ALL_LAYERS[layer_name]]
        active = sum(1 for b in layer_bios if partition[b] == 'ACTIVE')
        mn = LAYER_MIN_ACTIVE[layer_name]
        layer_status[layer_name] = (active, mn, active >= mn)

    if verbose:
        print()
        print('=' * 70)
        print('  RACING SOLVER — Transponder Max-Cut')
        print('=' * 70)
        print(f'  Winner:       {winner}')
        print(f'  Energy:       {best_energy:.4f}')
        print(f'  Active:       {active_count}/32')
        print(f'  Cut ratio:    {cut_edges}/{len(_EDGES)}')
        print(f'  Signal flow:  {signal_flow:.1%}')
        print()
        print('  Race Results:')
        for name, r in all_results.items():
            tag = ' << WINNER' if name == winner else ''
            err = f'  ERROR: {r.get("error", "")}' if r.get('error') else ''
            print(f'    {name:22s}  energy={r["energy"]:>10.4f}  time={r["time_ms"]:>8.1f}ms{tag}{err}')
        print()
        print('  Layer Status:')
        for layer_name in LAYER_ORDER:
            active, mn, ok = layer_status[layer_name]
            tag = 'PASS' if ok else 'FAIL'
            print(f'    {layer_name:14s}  active={active:2d} / min={mn:2d}  [{tag}]')
        print('=' * 70)

    return {
        'partition': partition,
        'active_count': active_count,
        'cut_edges': cut_edges,
        'total_edges': len(_EDGES),
        'signal_flow': signal_flow,
        'energy': best_energy,
        'layer_status': layer_status,
        'winner': winner,
        'race_results': all_results,
    }


# ============================================================
# __main__ — test race
# ============================================================

if __name__ == '__main__':
    from transponder_gates import ALL_LAYERS
    import numpy as np

    def _make_readings(overrides=None):
        readings = {}
        for layer in ALL_LAYERS.values():
            for bio, _, _ in layer:
                readings[bio] = 0.1
        if overrides:
            readings.update(overrides)
        return readings

    print('\n>>> TEST: Racing solver on clean signals')
    r1 = race_transponder_diagnosis(_make_readings())

    print('\n>>> TEST: Racing solver on heavy noise (18 noisy)')
    heavy = {
        'Penelope': 0.82, 'Transib': 0.79, 'CR1_Jockey': 0.91,
        'Polinton': 0.85, 'SINE': 0.88, 'ERV_Reactivation': 0.95,
        'BEL_Pao': 0.76, 'Ty3_Gypsy': 0.83, 'LINE': 0.90,
        'VIPER_Ngaro': 0.77, 'Crypton': 0.86, 'Mutator': 0.92,
        'HERV_Synapse': 0.88, 'L1_Somatic': 0.81,
        'Crossover': 0.84, 'Extinction': 0.87, 'Confidence': 0.80,
        'DMT_Bridge': 0.93,
    }
    r2 = race_transponder_diagnosis(_make_readings(heavy))

    print('\n>>> TEST: Racing solver on random market-like data')
    from collapse_bridge import collapse_to_entropy_readings
    state = np.random.default_rng(42).standard_normal(24) * 1.5
    r3 = race_transponder_diagnosis(collapse_to_entropy_readings(state))
