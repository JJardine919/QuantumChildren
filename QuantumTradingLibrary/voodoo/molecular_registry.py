"""
Molecular Compound Registry — Voodoo Genesis

6 compounds with molecular topology data. Each compound's physical structure
(rings, stereocenters, heteroatoms) maps to circuit parameters for the
quantum perception pipeline.

Fusion via TE bridges derives: qubits, shots, decision gates, signal channels,
and operating modes (hot/cool).
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Compound:
    name: str
    formula: str
    rings: int
    stereocenters: int
    nitrogens: int
    oxygens: int
    sulfurs: int = 0
    phosphorus: int = 0
    stability: float = 0.5      # 0.0 (unstable) to 1.0 (rock solid)
    bandwidth: float = 0.5      # 0.0 (narrow) to 1.0 (wide)
    processing_depth: float = 0.5  # 0.0 (shallow) to 1.0 (deep)
    role: str = ""
    is_peptide: bool = False    # HGH is algorithmic, not molecular


@dataclass
class FusedCircuit:
    """Circuit parameters derived from fusing all compounds."""
    qubits: int             # total rings + total nitrogens
    shots: int              # 2^(total stereocenters)
    decision_gates: int     # total stereocenters
    signal_channels: int    # count of unique heteroatom types present (N, O, S, P)
    hot_mode: dict = field(default_factory=dict)   # dual-channel, lower stability
    cool_mode: dict = field(default_factory=dict)  # single-channel, higher stability
    total_rings: int = 0
    total_nitrogens: int = 0
    total_oxygens: int = 0
    total_stereocenters: int = 0


class MolecularRegistry:
    """Registry of all 6 compounds with fusion capability."""

    def __init__(self):
        self.compounds = self._build_registry()

    def _build_registry(self) -> dict:
        return {
            'stanozolol': Compound(
                name='Stanozolol',
                formula='C21H32N2O',
                rings=5,
                stereocenters=7,
                nitrogens=2,
                oxygens=1,
                stability=0.85,
                bandwidth=0.2,
                processing_depth=0.95,
                role='Deep processing, narrow bandwidth',
            ),
            'dmt': Compound(
                name='DMT',
                formula='C12H16N2',
                rings=2,
                stereocenters=0,
                nitrogens=2,
                oxygens=0,
                stability=0.3,
                bandwidth=0.95,
                processing_depth=0.4,
                role='Fast processing, wide bandwidth',
            ),
            'psilocybin': Compound(
                name='Psilocybin',
                formula='C12H17N2O4P',
                rings=2,
                stereocenters=1,
                nitrogens=2,
                oxygens=4,
                phosphorus=1,
                stability=0.45,
                bandwidth=0.85,
                processing_depth=0.6,
                role='Phosphorylated gate, DMT variant',
            ),
            'methylene_blue': Compound(
                name='Methylene Blue',
                formula='C16H18ClN3S',
                rings=3,
                stereocenters=0,
                nitrogens=3,
                oxygens=0,
                sulfurs=1,
                stability=0.7,
                bandwidth=0.6,
                processing_depth=0.5,
                role='Redox-switching sensor (dual state)',
            ),
            'astaxanthin': Compound(
                name='Astaxanthin',
                formula='C40H52O4',
                rings=2,
                stereocenters=2,
                nitrogens=0,
                oxygens=4,
                stability=0.9,
                bandwidth=0.3,
                processing_depth=0.7,
                role='Antioxidant shield, long-range chain',
            ),
            'hgh': Compound(
                name='HGH',
                formula='peptide',
                rings=0,
                stereocenters=0,
                nitrogens=0,
                oxygens=0,
                stability=0.6,
                bandwidth=0.5,
                processing_depth=0.5,
                role='Growth/scaling (algorithmic, not molecular)',
                is_peptide=True,
            ),
        }

    def get(self, name: str) -> Optional[Compound]:
        return self.compounds.get(name.lower())

    def molecular_compounds(self) -> list:
        """Return only compounds with actual molecular topology (excludes HGH)."""
        return [c for c in self.compounds.values() if not c.is_peptide]

    def fuse_all(self) -> FusedCircuit:
        """
        Fuse all molecular compounds via TE bridges.

        Derives circuit parameters from the combined topology:
        - Qubits = total rings + total nitrogens
        - Shots = 2^(total stereocenters)
        - Decision gates = total stereocenters
        - Signal channels = count of unique heteroatom types (N, O, S, P)
        """
        mols = self.molecular_compounds()

        total_rings = sum(c.rings for c in mols)
        total_stereo = sum(c.stereocenters for c in mols)
        total_n = sum(c.nitrogens for c in mols)
        total_o = sum(c.oxygens for c in mols)
        total_s = sum(c.sulfurs for c in mols)
        total_p = sum(c.phosphorus for c in mols)

        # Count unique heteroatom types present
        heteroatom_types = 0
        if total_n > 0:
            heteroatom_types += 1
        if total_o > 0:
            heteroatom_types += 1
        if total_s > 0:
            heteroatom_types += 1
        if total_p > 0:
            heteroatom_types += 1

        qubits = total_rings + total_n
        shots = 2 ** total_stereo
        decision_gates = total_stereo
        signal_channels = heteroatom_types

        # Derive operating modes from compound stability/bandwidth
        avg_stability = sum(c.stability for c in mols) / len(mols)
        avg_bandwidth = sum(c.bandwidth for c in mols) / len(mols)

        hot_mode = {
            'channels': 2,
            'stability': avg_stability * 0.7,   # reduced stability under load
            'bandwidth': avg_bandwidth * 1.4,    # expanded bandwidth
            'label': 'hot',
        }
        cool_mode = {
            'channels': 1,
            'stability': avg_stability * 1.2,    # enhanced stability at rest
            'bandwidth': avg_bandwidth * 0.6,    # narrowed bandwidth
            'label': 'cool',
        }

        return FusedCircuit(
            qubits=qubits,
            shots=shots,
            decision_gates=decision_gates,
            signal_channels=signal_channels,
            hot_mode=hot_mode,
            cool_mode=cool_mode,
            total_rings=total_rings,
            total_nitrogens=total_n,
            total_oxygens=total_o,
            total_stereocenters=total_stereo,
        )


# ============================================================
# Standalone verification
# ============================================================

if __name__ == '__main__':
    reg = MolecularRegistry()
    circuit = reg.fuse_all()

    print("=" * 50)
    print("  Molecular Compound Registry — Fusion Report")
    print("=" * 50)
    print()

    for key, c in reg.compounds.items():
        tag = " [peptide]" if c.is_peptide else ""
        print(f"  {c.name}{tag}: rings={c.rings} stereo={c.stereocenters} "
              f"N={c.nitrogens} O={c.oxygens} S={c.sulfurs} P={c.phosphorus}")

    print()
    print("  --- Fused Circuit Parameters ---")
    print(f"  Qubits (rings+N):    {circuit.qubits}")
    print(f"  Shots (2^stereo):    {circuit.shots}")
    print(f"  Decision gates:      {circuit.decision_gates}")
    print(f"  Signal channels:     {circuit.signal_channels}")
    print(f"  Total rings:         {circuit.total_rings}")
    print(f"  Total stereocenters: {circuit.total_stereocenters}")
    print()
    print(f"  Hot mode:  {circuit.hot_mode}")
    print(f"  Cool mode: {circuit.cool_mode}")
    print("=" * 50)
