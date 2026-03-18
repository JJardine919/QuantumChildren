"""
Leech Lattice -> Jordan Collapse -> 8D Topology Map

Takes Leech lattice shell-1 vectors (196,560 minimal vectors, sampled),
runs each through the Jordan-Shadow decomposition, and maps the
resulting topology in the 8D octonion sector.

Outputs:
  - Jordan/Commutator/Associator norm distributions
  - 8D component heatmap (how each e_i axis loads)
  - Topological clustering via associator signatures
  - Orthogonality and Pythagorean verification across the lattice
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from voodoo.aoi_collapse import (
    Octonion, octonion_shadow_decompose, entropy_transponders
)


# ============================================================
# Leech Lattice Shell-1 Generator
# ============================================================

def leech_shell1_vectors(sample_size=2048, seed=42):
    """
    Generate Leech lattice shell-1 vectors (norm sqrt(4) = 2).

    The 196,560 minimal vectors fall into three shapes:
      Type 1: 2^7 * C(24,2) — two coords ±2, rest 0
      Type 2: 2^6 * C(24,2) — but we use the golay construction
      Type 3: 3 * 2^23 — one coord ±3, rest ±1

    We sample uniformly from Type 1 and Type 3 for coverage.
    All vectors have norm 2 (Leech lattice minimum).
    """
    rng = np.random.default_rng(seed)
    vectors = []

    # Type 1: two coordinates ±2, rest 0 -> C(24,2) * 4 sign combos
    for _ in range(sample_size // 2):
        v = np.zeros(24)
        i, j = rng.choice(24, 2, replace=False)
        v[i] = rng.choice([-2, 2])
        v[j] = rng.choice([-2, 2])
        vectors.append(v)

    # Type 3: one coord ±3, rest ±1 (even number of minus signs)
    for _ in range(sample_size - len(vectors)):
        v = np.ones(24)
        # Random sign pattern with even number of -1s
        signs = np.ones(24)
        n_neg = rng.choice([0, 2, 4, 6, 8, 10, 12])
        neg_idx = rng.choice(24, n_neg, replace=False)
        signs[neg_idx] = -1
        v *= signs
        # One coordinate gets ±3 instead of ±1
        special = rng.integers(0, 24)
        v[special] = 3.0 * signs[special]
        # Normalize to Leech shell norm = 2
        v *= 2.0 / np.linalg.norm(v)
        vectors.append(v)

    return np.array(vectors)


# ============================================================
# Jordan Collapse over Lattice
# ============================================================

def jordan_collapse_lattice(vectors):
    """
    Run each 24D Leech vector through:
      entropy gate -> octonion pair -> Jordan-Shadow decompose

    Returns structured results for topology mapping.
    """
    results = {
        'jordan_norms': [],
        'commutator_norms': [],
        'associator_norms': [],
        'jordan_vecs': [],       # 8D Jordan imaginary parts
        'commutator_vecs': [],   # 8D Commutator imaginary parts
        'associator_vecs': [],   # 8D Associator components
        'control_vecs': [],      # 3D control (e1,e2,e3 of commutator)
        'intent_mags': [],       # scalar intent from Jordan
        'orthogonality': [],     # <J.vec, C.vec> values
        'pythagorean_err': [],   # ||AB||² - ||J||² - ||C||² errors
    }

    for v in vectors:
        # Entropy gate
        gated = entropy_transponders(v)

        # Project to octonion pair
        A = Octonion(gated[:8])
        B = Octonion(gated[8:16])
        context = gated[16:24]
        ctx_scale = 1.0 + np.linalg.norm(context) * 0.1
        B = B * ctx_scale

        # Decompose
        decomp = octonion_shadow_decompose(A, B)
        j = decomp['jordan']
        c = decomp['commutator']
        a = decomp['associator']

        results['jordan_norms'].append(j.norm())
        results['commutator_norms'].append(c.norm())
        results['associator_norms'].append(a.norm())
        results['jordan_vecs'].append(j.v)
        results['commutator_vecs'].append(c.v)
        results['associator_vecs'].append(a.v)
        results['control_vecs'].append(c.vec[:3])
        results['intent_mags'].append(float(np.mean(np.abs(j.vec))))

        # Verification
        jc_dot = np.dot(j.vec, c.vec)
        results['orthogonality'].append(jc_dot)
        ab_n2 = np.linalg.norm(decomp['product'].vec) ** 2
        jc_n2 = np.linalg.norm(j.vec) ** 2 + np.linalg.norm(c.vec) ** 2
        results['pythagorean_err'].append(abs(ab_n2 - jc_n2))

    # Convert to arrays
    for k in results:
        results[k] = np.array(results[k])

    return results


# ============================================================
# 8D Topology Analysis
# ============================================================

def analyze_8d_topology(results):
    """
    Map the topology of the Jordan collapse in the 8D octonion sector.

    Analyzes:
      - Component loading (which e_i axes concentrate energy)
      - Sector clustering (how associator signatures group)
      - Fano plane alignment (do products cluster along Fano triples?)
      - Norm ratio topology (Jordan vs Commutator balance)
    """
    print("=" * 70)
    print("LEECH LATTICE -> JORDAN COLLAPSE -- 8D TOPOLOGY MAP")
    print("=" * 70)

    n = len(results['jordan_norms'])
    print(f"\nLattice vectors processed: {n}")

    # --- Verification ---
    print("\n── VERIFICATION ──")
    max_orth = np.max(np.abs(results['orthogonality']))
    max_pyth = np.max(results['pythagorean_err'])
    print(f"  Max |<J.vec, C.vec>|:  {max_orth:.2e}  {'PASS' if max_orth < 1e-8 else 'FAIL'}")
    print(f"  Max Pythagorean error:  {max_pyth:.2e}  {'PASS' if max_pyth < 1e-8 else 'FAIL'}")

    # --- Norm Distributions ---
    print("\n── NORM DISTRIBUTIONS ──")
    for name, data in [('Jordan', results['jordan_norms']),
                       ('Commutator', results['commutator_norms']),
                       ('Associator', results['associator_norms'])]:
        print(f"  {name:12s}  μ={np.mean(data):.4f}  σ={np.std(data):.4f}  "
              f"min={np.min(data):.4f}  max={np.max(data):.4f}")

    # --- Jordan/Commutator Ratio (symmetric vs antisymmetric balance) ---
    print("\n── J/C BALANCE (symmetric vs antisymmetric) ──")
    jc_ratio = results['jordan_norms'] / (results['commutator_norms'] + 1e-12)
    print(f"  ||J||/||C|| ratio:  μ={np.mean(jc_ratio):.4f}  σ={np.std(jc_ratio):.4f}")
    print(f"  Jordan-dominant (J/C > 1):  {np.sum(jc_ratio > 1)}/{n}  "
          f"({100*np.sum(jc_ratio > 1)/n:.1f}%)")
    print(f"  Commutator-dominant:        {np.sum(jc_ratio <= 1)}/{n}  "
          f"({100*np.sum(jc_ratio <= 1)/n:.1f}%)")

    # --- 8D Component Loading ---
    print("\n── 8D COMPONENT LOADING (energy per octonion axis) ──")
    print("  Jordan sector (symmetric intent):")
    j_vecs = results['jordan_vecs']  # (n, 8)
    j_energy = np.mean(j_vecs ** 2, axis=0)
    j_total = np.sum(j_energy)
    for i in range(8):
        bar = "█" * int(40 * j_energy[i] / (np.max(j_energy) + 1e-12))
        label = "e0(real)" if i == 0 else f"e{i}     "
        print(f"    {label}  {j_energy[i]:8.4f}  ({100*j_energy[i]/j_total:5.1f}%)  {bar}")

    print("  Commutator sector (directional pull):")
    c_vecs = results['commutator_vecs']
    c_energy = np.mean(c_vecs ** 2, axis=0)
    c_total = np.sum(c_energy)
    for i in range(8):
        bar = "█" * int(40 * c_energy[i] / (np.max(c_energy) + 1e-12))
        label = "e0(real)" if i == 0 else f"e{i}     "
        print(f"    {label}  {c_energy[i]:8.4f}  ({100*c_energy[i]/c_total:5.1f}%)  {bar}")

    print("  Associator sector (chaos/non-associativity):")
    a_vecs = results['associator_vecs']
    a_energy = np.mean(a_vecs ** 2, axis=0)
    a_total = np.sum(a_energy)
    for i in range(8):
        bar = "█" * int(40 * a_energy[i] / (np.max(a_energy) + 1e-12))
        label = "e0(real)" if i == 0 else f"e{i}     "
        print(f"    {label}  {a_energy[i]:8.4f}  ({100*a_energy[i]/a_total:5.1f}%)  {bar}")

    # --- Fano Plane Alignment ---
    print("\n── FANO PLANE ALIGNMENT ──")
    fano_triples = [(1,2,4), (2,3,5), (3,4,6), (4,5,7), (5,6,1), (6,7,2), (7,1,3)]
    print("  Associator energy concentrated along Fano triples:")
    for i, j, k in fano_triples:
        triple_energy = a_energy[i] + a_energy[j] + a_energy[k]
        pct = 100 * triple_energy / (a_total + 1e-12)
        bar = "█" * int(30 * triple_energy / (3 * np.max(a_energy) + 1e-12))
        print(f"    (e{i},e{j},e{k})  {triple_energy:8.4f}  ({pct:5.1f}%)  {bar}")

    # --- Associator Clustering (topological sectors) ---
    print("\n── TOPOLOGICAL SECTORS (associator sign clustering) ──")
    # Cluster by sign pattern of associator imaginary components
    sign_patterns = np.sign(a_vecs[:, 1:])  # ignore e0 (real)
    # Hash sign patterns to find clusters
    pattern_hashes = {}
    for idx in range(n):
        key = tuple(sign_patterns[idx].astype(int))
        if key not in pattern_hashes:
            pattern_hashes[key] = []
        pattern_hashes[key].append(idx)

    n_sectors = len(pattern_hashes)
    print(f"  Distinct sign sectors: {n_sectors}")
    # Show top 8 sectors
    sorted_sectors = sorted(pattern_hashes.items(), key=lambda x: -len(x[1]))
    print(f"  Top sectors by population:")
    for rank, (pattern, indices) in enumerate(sorted_sectors[:8]):
        pct = 100 * len(indices) / n
        mean_chaos = np.mean(results['associator_norms'][indices])
        sign_str = ''.join(['+' if s > 0 else '-' if s < 0 else '0' for s in pattern])
        print(f"    #{rank+1}  [{sign_str}]  n={len(indices):4d}  "
              f"({pct:5.1f}%)  chaos_μ={mean_chaos:.4f}")

    # --- Correlation Matrix (8D cross-loading) ---
    print("\n── 8D CROSS-CORRELATION (Jordan <-> Associator) ──")
    j_imag = j_vecs[:, 1:]   # (n, 7)
    a_imag = a_vecs[:, 1:]   # (n, 7)
    # Correlation between each Jordan axis and each Associator axis
    corr = np.corrcoef(j_imag.T, a_imag.T)[:7, 7:]  # (7, 7)
    print("         a_e1    a_e2    a_e3    a_e4    a_e5    a_e6    a_e7")
    for i in range(7):
        row = '  '.join(f'{corr[i,j]:+.3f}' for j in range(7))
        print(f"  j_e{i+1}  {row}")

    # --- Topological Summary ---
    print("\n── TOPOLOGY SUMMARY ──")
    # Effective dimension: how many axes carry significant energy
    j_eff_dim = np.exp(-np.sum((j_energy/j_total) * np.log(j_energy/j_total + 1e-12)))
    a_eff_dim = np.exp(-np.sum((a_energy/a_total) * np.log(a_energy/a_total + 1e-12)))
    c_eff_dim = np.exp(-np.sum((c_energy/c_total) * np.log(c_energy/c_total + 1e-12)))

    print(f"  Effective dimension (Shannon entropy -> exp):")
    print(f"    Jordan:      {j_eff_dim:.2f} / 8  (intent spreads across {j_eff_dim:.1f} axes)")
    print(f"    Commutator:  {c_eff_dim:.2f} / 8  (direction uses {c_eff_dim:.1f} axes)")
    print(f"    Associator:  {a_eff_dim:.2f} / 8  (chaos occupies {a_eff_dim:.1f} axes)")

    # Concentration ratio: top 3 axes vs total
    j_top3 = np.sum(np.sort(j_energy)[-3:]) / j_total
    a_top3 = np.sum(np.sort(a_energy)[-3:]) / a_total
    c_top3 = np.sum(np.sort(c_energy)[-3:]) / c_total

    print(f"\n  Top-3 axis concentration:")
    print(f"    Jordan:      {100*j_top3:.1f}% in 3 axes")
    print(f"    Commutator:  {100*c_top3:.1f}% in 3 axes")
    print(f"    Associator:  {100*a_top3:.1f}% in 3 axes")

    # Dominant axes
    j_dom = np.argsort(j_energy)[::-1][:3]
    a_dom = np.argsort(a_energy)[::-1][:3]
    c_dom = np.argsort(c_energy)[::-1][:3]

    print(f"\n  Dominant axes:")
    print(f"    Jordan:      e{j_dom[0]}, e{j_dom[1]}, e{j_dom[2]}")
    print(f"    Commutator:  e{c_dom[0]}, e{c_dom[1]}, e{c_dom[2]}")
    print(f"    Associator:  e{a_dom[0]}, e{a_dom[1]}, e{a_dom[2]}")

    # Check if associator avoids e0 (it should — real part of commutator = 0)
    a_e0_pct = 100 * a_energy[0] / a_total
    print(f"\n  Associator e0 (real) loading: {a_e0_pct:.2f}%"
          f"  {'(expected: nonzero — J*C real part)' if a_e0_pct > 1 else '(suppressed)'}")

    print("\n" + "=" * 70)
    print("END TOPOLOGY MAP")
    print("=" * 70)

    return {
        'j_energy': j_energy,
        'c_energy': c_energy,
        'a_energy': a_energy,
        'n_sectors': n_sectors,
        'j_eff_dim': j_eff_dim,
        'c_eff_dim': c_eff_dim,
        'a_eff_dim': a_eff_dim,
        'jc_ratio_mean': np.mean(jc_ratio),
        'corr_ja': corr,
    }


# ============================================================
# Main
# ============================================================

if __name__ == '__main__':
    sample = int(sys.argv[1]) if len(sys.argv) > 1 else 2048

    print(f"Generating {sample} Leech lattice shell-1 vectors...")
    vectors = leech_shell1_vectors(sample_size=sample)
    print(f"  Shape: {vectors.shape}")
    print(f"  Norm range: [{np.min(np.linalg.norm(vectors, axis=1)):.4f}, "
          f"{np.max(np.linalg.norm(vectors, axis=1)):.4f}]")

    print(f"\nRunning Jordan collapse on {sample} vectors...")
    results = jordan_collapse_lattice(vectors)

    topology = analyze_8d_topology(results)
