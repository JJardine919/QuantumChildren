"""
Shadow Projection — 24D -> 8D Octonion Shadow Extraction
=========================================================

Extracts the latent 8D structural components from any 24D signal
using SVD decomposition. Reports effective dimensionality (Shannon entropy
of singular values) to measure signal vs. noise.

Usage:
    # As import
    from shadow_projection import shadow_project
    shadow, eff_dim, report = shadow_project(data_24d)

    # From command line
    python shadow_projection.py                    # demo with synthetic data
    python shadow_projection.py --live BTCUSD      # live MT5 market data
    python shadow_projection.py --file data.npy    # from numpy file

Copyright 2026 QuantumChildren
"""

import numpy as np
from pathlib import Path
import sys

_QTL_ROOT = Path(__file__).parent
sys.path.insert(0, str(_QTL_ROOT / 'voodoo'))


def shadow_project(data, target_dim=8):
    """
    Project high-dimensional data down to its shadow (top principal components).

    Args:
        data:       2D array (n_samples, n_features) or 1D array (single sample)
        target_dim: number of shadow dimensions (default 8 for octonion basis)

    Returns:
        shadow:    projected data (n_samples, target_dim)
        eff_dim:   effective dimensionality (Shannon entropy of singular values)
        report:    dict with full diagnostics
    """
    data = np.asarray(data, dtype=np.float64)
    if data.ndim == 1:
        data = data.reshape(1, -1)

    n_samples, n_features = data.shape
    centered = data - np.mean(data, axis=0)

    u, s, vh = np.linalg.svd(centered, full_matrices=False)

    # Shadow projection
    k = min(target_dim, len(s))
    shadow = u[:, :k] @ np.diag(s[:k])

    # Effective dimensionality
    s2 = s ** 2
    probs = s2 / (np.sum(s2) + 1e-12)
    eff_dim = float(np.exp(-np.sum(probs * np.log(probs + 1e-12))))

    # Variance explained
    total_var = np.sum(s2)
    shadow_var = np.sum(s2[:k])
    var_explained = shadow_var / (total_var + 1e-12)

    # Per-component variance
    component_var = s2[:k] / (total_var + 1e-12)

    report = {
        'input_shape': (n_samples, n_features),
        'shadow_shape': (n_samples, k),
        'effective_dim': eff_dim,
        'variance_explained': float(var_explained),
        'singular_values': s[:k],
        'component_variance': component_var,
        'noise_floor': float(np.mean(s2[k:])) if len(s2) > k else 0.0,
    }

    return shadow, eff_dim, report


def shadow_with_collapse(data, target_dim=8):
    """
    Shadow projection + aoi_collapse decomposition on the projected shadow.

    Returns shadow projection results plus collapse output for the
    mean shadow vector (padded to 24D for Leech lattice input).
    """
    from aoi_collapse import aoi_collapse, entropy_transponders

    shadow, eff_dim, report = shadow_project(data, target_dim)

    # Collapse the mean shadow vector
    mean_shadow = np.mean(shadow, axis=0)
    state_24d = np.zeros(24)
    state_24d[:len(mean_shadow)] = mean_shadow

    gated = entropy_transponders(state_24d)
    collapse = aoi_collapse(gated)

    report['collapse'] = {
        'chaos_level': collapse['chaos_level'],
        'normalized_chaos': collapse['normalized_chaos'],
        'intent_magnitude': collapse['intent_magnitude'],
        'control_vec': collapse['control_vec'].tolist(),
        'personality': collapse['personality_embedding'].tolist(),
    }

    return shadow, eff_dim, report


def print_report(report, label=""):
    """Pretty-print a shadow projection report."""
    if label:
        print(f"\n=== {label} ===")
    print(f"  Input:     {report['input_shape'][0]} samples x {report['input_shape'][1]}D")
    print(f"  Shadow:    {report['shadow_shape'][0]} samples x {report['shadow_shape'][1]}D")
    print(f"  Eff. Dim:  {report['effective_dim']:.4f}")
    print(f"  Var. Expl: {report['variance_explained']:.2%}")
    print(f"  Noise:     {report['noise_floor']:.6f}")
    print(f"  Singular:  [{', '.join(f'{v:.2f}' for v in report['singular_values'])}]")
    print(f"  Per-comp:  [{', '.join(f'{v:.2%}' for v in report['component_variance'])}]")

    if 'collapse' in report:
        c = report['collapse']
        print(f"  Chaos:     {c['normalized_chaos']:.2f}")
        print(f"  Intent:    {c['intent_magnitude']:.4f}")
        ctrl = c['control_vec']
        print(f"  Control:   [{', '.join(f'{v:.4f}' for v in ctrl)}]")


# ============================================================
# CLI
# ============================================================

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Shadow Projection — 24D -> 8D')
    parser.add_argument('--live', type=str, help='Live MT5 symbol (e.g. BTCUSD)')
    parser.add_argument('--file', type=str, help='Load from .npy file')
    parser.add_argument('--collapse', action='store_true', help='Also run aoi_collapse')
    parser.add_argument('--samples', type=int, default=1000, help='Samples for demo')
    args = parser.parse_args()

    if args.live:
        try:
            import MetaTrader5 as mt5
            if not mt5.initialize():
                print(f"MT5 init failed: {mt5.last_error()}")
                sys.exit(1)

            rates = mt5.copy_rates_from_pos(args.live, mt5.TIMEFRAME_M5, 0, args.samples)
            mt5.shutdown()

            if rates is None or len(rates) < 24:
                print("Not enough data")
                sys.exit(1)

            # Build 24D features from OHLCV
            closes = np.array([r[4] for r in rates])
            highs = np.array([r[2] for r in rates])
            lows = np.array([r[3] for r in rates])
            opens = np.array([r[1] for r in rates])
            vols = np.array([r[5] for r in rates], dtype=float)

            n = len(rates)
            data = np.zeros((n, 24))
            atr_approx = np.mean(highs - lows) + 1e-10
            for i in range(n):
                data[i, 0] = (closes[i] - opens[i]) / atr_approx
                data[i, 1] = (highs[i] - lows[i]) / atr_approx
                data[i, 2] = vols[i] / 1000.0
                data[i, 3] = closes[i] / (closes[0] + 1e-10) - 1.0
                if i > 0:
                    data[i, 4] = (closes[i] - closes[i-1]) / atr_approx
                    data[i, 5] = (highs[i] - highs[i-1]) / atr_approx
                if i > 1:
                    data[i, 6] = (closes[i] - closes[i-2]) / atr_approx
                if i > 4:
                    data[i, 7] = np.std(closes[i-5:i]) / atr_approx
                # Spread remaining dims with lagged returns
                for lag in range(min(16, i)):
                    if 8 + lag < 24:
                        data[i, 8 + lag] = (closes[i] - closes[i-lag-1]) / atr_approx

            if args.collapse:
                shadow, eff_dim, report = shadow_with_collapse(data)
            else:
                shadow, eff_dim, report = shadow_project(data)
            print_report(report, f"Live: {args.live} M5 ({n} bars)")

        except ImportError:
            print("MetaTrader5 not available")
            sys.exit(1)

    elif args.file:
        data = np.load(args.file)
        if args.collapse:
            shadow, eff_dim, report = shadow_with_collapse(data)
        else:
            shadow, eff_dim, report = shadow_project(data)
        print_report(report, f"File: {args.file}")

    else:
        # Demo with synthetic data
        print("=" * 60)
        print("  Shadow Projection — Demo")
        print("=" * 60)

        t = np.linspace(0, 10, args.samples)
        latent_8d = np.array([
            np.sin(t), np.cos(t), np.sin(2*t), np.cos(2*t),
            np.tanh(t-5), np.exp(-((t-5)**2)), np.sin(0.5*t), np.cos(1.5*t)
        ]).T

        np.random.seed(42)
        proj = np.random.normal(0, 1, (8, 24))
        signal_24d = latent_8d @ proj

        # Test at different noise levels
        for noise_level in [0.0, 0.1, 0.5, 1.0, 2.0]:
            noise = np.random.normal(0, noise_level, (args.samples, 24))
            data = signal_24d + noise

            if args.collapse:
                shadow, eff_dim, report = shadow_with_collapse(data)
            else:
                shadow, eff_dim, report = shadow_project(data)
            print_report(report, f"Noise={noise_level}")

        print()
        print("Done.")
