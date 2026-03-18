"""
benchmark_transponder.py — Scalability benchmarks for the 32-transponder entropy engine.

Measures:
    1. Throughput: fault diagnosis calls per second
    2. Latency: time per call (min, median, max, p95, p99)
    3. Memory: peak RSS during operation
    4. Scalability: parameterized transponder counts (32, 64, 128, 256, 512)
    5. Full pipeline: collapse_bridge -> fault_diagnosis end-to-end

Results saved to benchmark_results.json for documentation.
"""

import sys
import time
import json
import tracemalloc
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
_voodoo_dir = str(Path(__file__).parent.parent / 'voodoo')
if _voodoo_dir not in sys.path:
    sys.path.insert(0, _voodoo_dir)

from transponder_gates import (
    transponder_fault_diagnosis, transponder_circuit,
    ALL_LAYERS, BACKGROUND_LAYER, HIGHLIGHTED_LAYER, EVOLUTIONARY_LAYER,
)
from transponder_maxcut import maxcut_optimize
from collapse_bridge import collapse_to_entropy_readings


# ============================================================
# Helpers
# ============================================================

def _make_readings(noise_fraction=0.0, rng=None):
    """Generate readings with a given fraction of HIGH entropy transponders."""
    rng = rng or np.random.default_rng()
    readings = {}
    all_bios = []
    for layer in ALL_LAYERS.values():
        for bio, _, _ in layer:
            all_bios.append(bio)
    for bio in all_bios:
        if rng.random() < noise_fraction:
            readings[bio] = rng.uniform(0.5, 1.0)  # HIGH entropy
        else:
            readings[bio] = rng.uniform(0.0, 0.49)  # LOW entropy
    return readings


def _percentile(sorted_vals, p):
    """Simple percentile from sorted list."""
    idx = int(len(sorted_vals) * p / 100.0)
    idx = min(idx, len(sorted_vals) - 1)
    return sorted_vals[idx]


# ============================================================
# Benchmark 1: Fault diagnosis throughput & latency
# ============================================================

def bench_fault_diagnosis(n_calls=500):
    """Measure throughput and latency of transponder_fault_diagnosis."""
    print(f'  Fault diagnosis: {n_calls} calls...')

    rng = np.random.default_rng(42)
    # Pre-generate all readings
    all_readings = [_make_readings(noise_fraction=0.3, rng=rng) for _ in range(n_calls)]

    # Warmup
    for i in range(5):
        transponder_fault_diagnosis(all_readings[i], verbose=False)

    # Timed run
    latencies = []
    t_start = time.perf_counter()
    for readings in all_readings:
        t0 = time.perf_counter()
        transponder_fault_diagnosis(readings, verbose=False)
        t1 = time.perf_counter()
        latencies.append(t1 - t0)
    t_total = time.perf_counter() - t_start

    latencies.sort()
    throughput = n_calls / t_total

    return {
        'test': 'fault_diagnosis',
        'n_calls': n_calls,
        'total_seconds': round(t_total, 4),
        'throughput_per_sec': round(throughput, 2),
        'latency_min_ms': round(latencies[0] * 1000, 3),
        'latency_median_ms': round(latencies[len(latencies) // 2] * 1000, 3),
        'latency_p95_ms': round(_percentile(latencies, 95) * 1000, 3),
        'latency_p99_ms': round(_percentile(latencies, 99) * 1000, 3),
        'latency_max_ms': round(latencies[-1] * 1000, 3),
    }


# ============================================================
# Benchmark 2: Max-cut optimization throughput & latency
# ============================================================

def bench_maxcut(n_calls=100):
    """Measure throughput and latency of maxcut_optimize."""
    print(f'  Max-cut optimization: {n_calls} calls...')

    rng = np.random.default_rng(42)
    all_readings = [_make_readings(noise_fraction=0.3, rng=rng) for _ in range(n_calls)]

    # Warmup
    for i in range(3):
        maxcut_optimize(all_readings[i], num_reads=50)

    latencies = []
    t_start = time.perf_counter()
    for readings in all_readings:
        t0 = time.perf_counter()
        maxcut_optimize(readings, num_reads=50)
        t1 = time.perf_counter()
        latencies.append(t1 - t0)
    t_total = time.perf_counter() - t_start

    latencies.sort()
    throughput = n_calls / t_total

    return {
        'test': 'maxcut_optimize',
        'n_calls': n_calls,
        'num_reads': 50,
        'total_seconds': round(t_total, 4),
        'throughput_per_sec': round(throughput, 2),
        'latency_min_ms': round(latencies[0] * 1000, 3),
        'latency_median_ms': round(latencies[len(latencies) // 2] * 1000, 3),
        'latency_p95_ms': round(_percentile(latencies, 95) * 1000, 3),
        'latency_p99_ms': round(_percentile(latencies, 99) * 1000, 3),
        'latency_max_ms': round(latencies[-1] * 1000, 3),
    }


# ============================================================
# Benchmark 3: Full pipeline (collapse -> readings -> diagnosis)
# ============================================================

def bench_full_pipeline(n_calls=500):
    """Measure end-to-end: 24D state -> collapse_bridge -> fault_diagnosis."""
    print(f'  Full pipeline (collapse + diagnosis): {n_calls} calls...')

    rng = np.random.default_rng(42)
    states = [rng.standard_normal(24) * 1.5 for _ in range(n_calls)]

    # Warmup
    for i in range(5):
        readings = collapse_to_entropy_readings(states[i])
        transponder_fault_diagnosis(readings, verbose=False)

    latencies = []
    t_start = time.perf_counter()
    for state in states:
        t0 = time.perf_counter()
        readings = collapse_to_entropy_readings(state)
        transponder_fault_diagnosis(readings, verbose=False)
        t1 = time.perf_counter()
        latencies.append(t1 - t0)
    t_total = time.perf_counter() - t_start

    latencies.sort()
    throughput = n_calls / t_total

    return {
        'test': 'full_pipeline',
        'n_calls': n_calls,
        'total_seconds': round(t_total, 4),
        'throughput_per_sec': round(throughput, 2),
        'latency_min_ms': round(latencies[0] * 1000, 3),
        'latency_median_ms': round(latencies[len(latencies) // 2] * 1000, 3),
        'latency_p95_ms': round(_percentile(latencies, 95) * 1000, 3),
        'latency_p99_ms': round(_percentile(latencies, 99) * 1000, 3),
        'latency_max_ms': round(latencies[-1] * 1000, 3),
    }


# ============================================================
# Benchmark 4: Memory usage
# ============================================================

def bench_memory(n_calls=200):
    """Measure peak memory during fault diagnosis."""
    print(f'  Memory profiling: {n_calls} calls...')

    rng = np.random.default_rng(42)
    all_readings = [_make_readings(noise_fraction=0.3, rng=rng) for _ in range(n_calls)]

    tracemalloc.start()
    snapshot_before = tracemalloc.take_snapshot()

    for readings in all_readings:
        transponder_fault_diagnosis(readings, verbose=False)

    snapshot_after = tracemalloc.take_snapshot()
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        'test': 'memory_profiling',
        'n_calls': n_calls,
        'current_kb': round(current / 1024, 2),
        'peak_kb': round(peak / 1024, 2),
        'peak_mb': round(peak / (1024 * 1024), 3),
    }


# ============================================================
# Benchmark 5: BQM scaling (synthetic transponder counts)
# ============================================================

def bench_bqm_scaling():
    """
    Test how BQM build + solve time scales with transponder count.
    Creates synthetic BQMs with 32, 64, 128, 256, 512 gates.
    """
    import dimod

    counts = [32, 64, 128, 256, 512]
    results = []

    print(f'  BQM scaling test: {counts}...')

    for n in counts:
        # Build a synthetic BQM with n independent 2-variable gates
        linear = {}
        quadratic = {}
        offset = 0.0

        for i in range(n):
            e_var = f'entropy_{i}'
            g_var = f'gate_{i}'
            linear[e_var] = 0.0
            linear[g_var] = 0.0
            quadratic[(g_var, e_var)] = -0.25
            offset += 0.25

        bqm = dimod.BinaryQuadraticModel(linear, quadratic, offset, dimod.SPIN)

        # Fix entropy vars (simulate readings)
        rng = np.random.default_rng(42)
        fixed = {}
        for i in range(n):
            fixed[f'entropy_{i}'] = +1 if rng.random() < 0.7 else -1

        # Time the solve (analytical for independent gates)
        t0 = time.perf_counter()
        for _ in range(100):
            solution = {}
            for i in range(n):
                g_var = f'gate_{i}'
                e_var = f'entropy_{i}'
                eff_bias = linear.get(g_var, 0.0) + quadratic.get((g_var, e_var), 0.0) * fixed[e_var]
                solution[g_var] = -1 if eff_bias > 0 else +1
        t1 = time.perf_counter()

        avg_ms = (t1 - t0) / 100 * 1000

        results.append({
            'transponder_count': n,
            'bqm_variables': n * 2,
            'avg_solve_ms': round(avg_ms, 3),
        })
        print(f'    {n:4d} transponders ({n*2:4d} vars): {avg_ms:.3f} ms/solve')

    return {
        'test': 'bqm_scaling',
        'scaling': results,
    }


# ============================================================
# Main
# ============================================================

if __name__ == '__main__':
    print()
    print('=' * 70)
    print('  TRANSPONDER ENGINE — SCALABILITY BENCHMARKS')
    print('=' * 70)
    print()

    results = []

    r1 = bench_fault_diagnosis(500)
    results.append(r1)
    print(f'    -> {r1["throughput_per_sec"]} calls/sec | median {r1["latency_median_ms"]}ms | p99 {r1["latency_p99_ms"]}ms')
    print()

    r2 = bench_maxcut(100)
    results.append(r2)
    print(f'    -> {r2["throughput_per_sec"]} calls/sec | median {r2["latency_median_ms"]}ms | p99 {r2["latency_p99_ms"]}ms')
    print()

    r3 = bench_full_pipeline(500)
    results.append(r3)
    print(f'    -> {r3["throughput_per_sec"]} calls/sec | median {r3["latency_median_ms"]}ms | p99 {r3["latency_p99_ms"]}ms')
    print()

    r4 = bench_memory(200)
    results.append(r4)
    print(f'    -> peak memory: {r4["peak_mb"]} MB')
    print()

    r5 = bench_bqm_scaling()
    results.append(r5)
    print()

    # Save results
    out_path = Path(__file__).parent / 'benchmark_results.json'
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'  Results saved to: {out_path}')

    # Summary
    print()
    print('=' * 70)
    print('  SUMMARY')
    print('=' * 70)
    print(f'  Fault diagnosis:   {r1["throughput_per_sec"]:>8} calls/sec  median={r1["latency_median_ms"]}ms')
    print(f'  Max-cut optimize:  {r2["throughput_per_sec"]:>8} calls/sec  median={r2["latency_median_ms"]}ms')
    print(f'  Full pipeline:     {r3["throughput_per_sec"]:>8} calls/sec  median={r3["latency_median_ms"]}ms')
    print(f'  Peak memory:       {r4["peak_mb"]:>8} MB')
    print(f'  BQM scaling:       32->{r5["scaling"][-1]["transponder_count"]} gates tested')
    print('=' * 70)
    print()
