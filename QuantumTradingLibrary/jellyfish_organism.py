"""
Jellyfish Organism — Complete Bio-Architecture for Quantum Trading
=================================================================

Full organism rebuild mapping 7 jellyfish biological systems + 2 auxiliary layers
through a pseudo-logarithm mathematical framework into 24D octonion/Leech decomposition.

Biological Systems (pseudo-logarithm operators):
    1. NerveNet       Psi_1 = Graph Laplacian diffusion (backbone)
    2. Gastrovascular  Psi_2 = Convolution digestion + distribution
    3. BellMusculature Psi_3 = Oscillatory contraction/expansion (jet propulsion)
    4. Cnidocytes      Psi_4 = Sigmoid threshold gating (stinging cells)
    5. Rhopalia        Psi_5 = Fourier regime sensing (light/gravity)
    6. Mesoglea        Psi_6 = Exponential damping (structural jelly)
    7. Turritopsis     Psi_7 = Givens rotation automorphism (immortality cycle)
    8. Mitochondria    Psi_8 = ATP energy gating (trade stamina)
    9. StrengthFluid   Psi_9 = Viscosity control (signal propagation speed)

TE Integration:
    32 transponders from the entropy engine form the nerve net's edge weights.
    Background (9)   = self-loop coherence (one per biological system)
    Highlighted (17) = forward signal pathways between systems
    Evolutionary (6) = feedback loops (output -> early systems)
    6-layer TE stack  = structural reinforcement (SINE->LINE->DNA->LTR->ERV->Giant)

Pipeline:
    raw_input -> NerveNet diffusion -> Gastrovascular convolution ->
    Bell oscillation -> Cnidocyte gating -> Rhopalia FFT ->
    Mesoglea damping -> Turritopsis rotation (if stagnant) ->
    Mitochondria energy scaling -> TE bidirectional reinforcement ->
    pad to 24D -> entropy_transponders -> aoi_collapse -> decomposition

Copyright 2026 QuantumChildren
"""

import numpy as np
from pathlib import Path
import sys

# Resolve imports from QTL root
_QTL_ROOT = Path(__file__).parent
sys.path.insert(0, str(_QTL_ROOT / 'voodoo'))

from aoi_collapse import (
    aoi_collapse, Octonion, octonion_shadow_decompose, entropy_transponders
)


# ============================================================
# TE Wiring — 32 transponders as nerve net connective tissue
# ============================================================

# Background (9) — self-loop weights (internal system coherence)
BACKGROUND_TE = [
    ('Penelope',         18.42),   # NerveNet
    ('Transib',          19.93),   # Gastrovascular
    ('CR1_Jockey',       26.75),   # BellMusculature
    ('LTR_Palindrome',   31.75),   # Cnidocytes
    ('Polinton',         20.78),   # Rhopalia
    ('Maverick',         20.07),   # Mesoglea
    ('SINE',             28.75),   # Turritopsis
    ('Alu_Expansion',    28.30),   # Mitochondria
    ('ERV_Reactivation', 30.75),   # StrengthFluid
]

# Highlighted (17) — forward pathway weights
HIGHLIGHTED_TE = [
    ('BEL_Pao',        19.31),   # NerveNet -> Gastro
    ('DIRS1',          20.52),   # NerveNet -> Bell
    ('Ty3_Gypsy',      30.16),   # NerveNet -> Cnido
    ('LINE',           31.48),   # NerveNet -> Rhopalia
    ('RTE',            26.58),   # NerveNet -> Mesoglea
    ('VIPER_Ngaro',    19.61),   # NerveNet -> Turritopsis
    ('CACTA',          22.84),   # NerveNet -> Mito
    ('Crypton',        18.19),   # NerveNet -> Fluid
    ('Helitron',       24.84),   # Gastro -> Bell
    ('hobo',           20.52),   # Gastro -> Cnido
    ('I_Element',      23.39),   # Gastro -> Rhopalia
    ('Mutator',        23.52),   # Bell -> Cnido
    ('RAG_Like',       13.77),   # Bell -> Rhopalia
    ('SVA_Regulatory', 22.36),   # Cnido -> Rhopalia
    ('HERV_Synapse',   29.72),   # Cnido -> Mesoglea
    ('L1_Somatic',     31.48),   # Rhopalia -> Mesoglea
    ('L1_Neuronal',    31.48),   # Rhopalia -> Turritopsis
]

# Evolutionary (6) — feedback weights
EVOLUTIONARY_TE = [
    ('Crossover',    15.61),   # Turritopsis -> NerveNet
    ('LSTM_Pattern', 15.97),   # Mesoglea -> NerveNet
    ('Extinction',   15.61),   # Mito -> NerveNet
    ('RL_Memory',    19.93),   # Fluid -> NerveNet
    ('Confidence',   16.19),   # Turritopsis -> Gastro
    ('DMT_Bridge',   12.97),   # Mesoglea -> Bell
]

# System indices
SYS_NERVENET    = 0
SYS_GASTRO      = 1
SYS_BELL        = 2
SYS_CNIDO       = 3
SYS_RHOPALIA    = 4
SYS_MESOGLEA    = 5
SYS_TURRITOPSIS = 6
SYS_MITO        = 7
SYS_FLUID       = 8
N_SYSTEMS       = 9

SYS_NAMES = [
    'NerveNet', 'Gastrovascular', 'BellMusculature', 'Cnidocytes',
    'Rhopalia', 'Mesoglea', 'Turritopsis', 'Mitochondria', 'StrengthFluid',
]

# Forward edges for Highlighted TEs (src, dst)
_FORWARD_EDGES = [
    (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7), (0, 8),
    (1, 2), (1, 3), (1, 4),
    (2, 3), (2, 4),
    (3, 4), (3, 5),
    (4, 5), (4, 6),
]

# Feedback edges for Evolutionary TEs
_FEEDBACK_EDGES = [
    (6, 0), (5, 0), (7, 0), (8, 0), (6, 1), (5, 2),
]


def build_adjacency_matrix():
    """Build 9x9 TE-weighted adjacency matrix for the nerve net."""
    A = np.zeros((N_SYSTEMS, N_SYSTEMS))

    # Self-loops from Background TEs
    for i, (_, weight) in enumerate(BACKGROUND_TE):
        A[i, i] = weight

    # Forward edges from Highlighted TEs
    for idx, (src, dst) in enumerate(_FORWARD_EDGES):
        A[src, dst] = HIGHLIGHTED_TE[idx][1]

    # Feedback edges from Evolutionary TEs
    for idx, (src, dst) in enumerate(_FEEDBACK_EDGES):
        A[src, dst] = EVOLUTIONARY_TE[idx][1]

    return A


# ============================================================
# Biological Systems — Each implements a pseudo-logarithm operator
# ============================================================

class NerveNet:
    """
    Psi_1: Graph Laplacian diffusion.
    Decentralized signal processing — every node fires.
    L = D - A_norm, signal diffuses: x' = x - alpha * L @ x
    """

    def __init__(self, adjacency):
        self.A = adjacency
        max_w = np.max(self.A) if np.max(self.A) > 0 else 1.0
        self.A_norm = self.A / max_w
        D = np.diag(np.sum(self.A_norm, axis=1))
        self.L = D - self.A_norm
        self.diffusion_rate = 0.1

    def propagate(self, state, viscosity=1.0):
        """Diffuse signal through nerve net. Viscosity slows propagation."""
        effective_rate = self.diffusion_rate / viscosity
        return state - effective_rate * self.L @ state


class GastrovascularCavity:
    """
    Psi_2: Convolution operator.
    Digestion + circulation as ONE system.
    Gaussian kernel convolution + energy-conserving normalization.
    """

    def __init__(self, kernel_size=5):
        t = np.linspace(-2, 2, kernel_size)
        self.kernel = np.exp(-t ** 2)
        self.kernel /= np.sum(self.kernel)

    def digest(self, signal):
        """Convolve and distribute nutrients."""
        n = len(signal)
        result = np.convolve(signal, self.kernel, mode='same')
        # Energy conservation
        e_in = np.sum(np.abs(signal)) + 1e-12
        e_out = np.sum(np.abs(result)) + 1e-12
        return result * (e_in / e_out)


class BellMusculature:
    """
    Psi_3: Oscillation operator — jet propulsion.
    Contraction/expansion cycles modulate signal amplitude.
    x' = x * (1 + A * sin(omega * phase))
    """

    def __init__(self, frequency=0.5, amplitude=0.3):
        self.omega = 2 * np.pi * frequency
        self.amplitude = amplitude
        self.phase = 0.0

    def contract(self, signal, dt=1.0):
        modulation = 1.0 + self.amplitude * np.sin(self.omega * self.phase)
        self.phase += dt
        return signal * modulation

    def get_cycle_state(self):
        """Contraction (<0) or expansion (>0)."""
        return np.sin(self.omega * self.phase)


class Cnidocytes:
    """
    Psi_4: Sigmoid threshold operator — stinging cells.
    Fire-on-contact defense: sigma(alpha * (x - theta))
    """

    def __init__(self, threshold=0.0, sharpness=5.0):
        self.theta = threshold
        self.alpha = sharpness

    def sting(self, signal):
        gate = 1.0 / (1.0 + np.exp(-self.alpha * (signal - self.theta)))
        return signal * gate

    def fire_check(self, risk_value):
        """Returns True if risk threshold exceeded (cnidocyte fires)."""
        activation = 1.0 / (1.0 + np.exp(-self.alpha * (risk_value - self.theta)))
        return activation > 0.8


class Rhopalia:
    """
    Psi_5: Fourier projection — sensory organs.
    Light detection, gravity sensing, orientation.
    FFT -> keep dominant frequencies -> reconstruct (regime filter).
    """

    def __init__(self, n_components=4):
        self.n_components = n_components

    def sense(self, signal):
        n = len(signal)
        fft = np.fft.rfft(signal)
        magnitudes = np.abs(fft)
        k = min(self.n_components, len(magnitudes))
        top_idx = np.argsort(magnitudes)[-k:]
        filtered = np.zeros_like(fft)
        filtered[top_idx] = fft[top_idx]
        return np.fft.irfft(filtered, n=n)

    def regime_entropy(self, signal):
        """Shannon entropy of frequency power distribution."""
        fft = np.fft.rfft(signal)
        power = np.abs(fft) ** 2
        total = np.sum(power) + 1e-12
        probs = power / total
        probs = np.clip(probs, 1e-12, None)
        return -float(np.sum(probs * np.log2(probs)))


class Mesoglea:
    """
    Psi_6: Exponential damping — structural jelly.
    Holds shape under pressure: x' = x * exp(-lambda * |x|)
    Stress accumulates with drawdown, decays passively.
    """

    def __init__(self, damping_rate=0.1):
        self.lam = damping_rate
        self.stress_level = 0.0
        self.max_stress = 10.0

    def absorb(self, signal, drawdown=0.0):
        self.stress_level = min(self.stress_level + drawdown * 0.1, self.max_stress)
        effective = self.lam * (1.0 + self.stress_level)
        return signal * np.exp(-effective * np.abs(signal))

    def recover(self, rate=0.05):
        self.stress_level = max(0, self.stress_level - rate)


class Turritopsis:
    """
    Psi_7: Givens rotation automorphism — immortal jellyfish.
    Turritopsis dohrnii regeneration: when stagnant, rotate weight space.
    Rotation angle decreases with each generation (convergence).
    """

    def __init__(self, n_dim, cycle_threshold=5):
        self.n_dim = n_dim
        self.cycle_threshold = cycle_threshold
        self.stagnation_count = 0
        self.generation = 0
        self.rotation_angle = 0.0

    def check_regeneration(self, improved):
        if improved:
            self.stagnation_count = 0
        else:
            self.stagnation_count += 1
        return self.stagnation_count >= self.cycle_threshold

    def regenerate(self, signal):
        self.generation += 1
        self.rotation_angle += np.pi / (4 * self.generation)
        result = signal.copy()
        cos_a = np.cos(self.rotation_angle)
        sin_a = np.sin(self.rotation_angle)
        for k in range(0, len(result) - 1, 2):
            a, b = result[k], result[k + 1]
            result[k] = cos_a * a - sin_a * b
            result[k + 1] = sin_a * a + cos_a * b
        self.stagnation_count = 0
        return result


class Mitochondria:
    """
    Psi_8: ATP energy gating — trade stamina/fatigue.
    Improvement -> ATP production. Stagnation -> decay.
    Oxidative burst: emergency ATP dump for exploration.
    """

    def __init__(self, base_atp=1.0, max_atp=5.0, decay=0.95):
        self.base_atp = base_atp
        self.max_atp = max_atp
        self.decay = decay
        self.atp_pool = base_atp

    def produce(self, fitness_delta):
        if fitness_delta < 0:
            production = min(abs(fitness_delta) * 2.0, self.max_atp - self.atp_pool)
            self.atp_pool += production
        else:
            self.atp_pool *= self.decay
            self.atp_pool = max(self.atp_pool, 0.1)

    def energy_scale(self):
        return self.atp_pool / self.base_atp

    def oxidative_burst(self):
        scale = self.atp_pool
        self.atp_pool = self.base_atp * 0.5
        return scale


class StrengthFluid:
    """
    Psi_9: Cytoplasm viscosity — controls signal propagation speed.
    High volatility -> high viscosity (defensive, damped)
    Strong trend -> low viscosity (aggressive, fast signals)
    """

    def __init__(self, base_viscosity=1.0):
        self.viscosity = base_viscosity
        self.min_viscosity = 0.3
        self.max_viscosity = 5.0

    def adjust(self, volatility, trend_strength):
        target = self.viscosity + volatility * 2.0 - abs(trend_strength) * 1.5
        self.viscosity += 0.1 * (target - self.viscosity)
        self.viscosity = np.clip(self.viscosity, self.min_viscosity, self.max_viscosity)

    def get_viscosity(self):
        return self.viscosity


# ============================================================
# TE Structural Reinforcement Stack
# ============================================================

class TELayer:
    """Single Transposable Element — jumps and inserts perturbations."""

    def __init__(self, name, scale, insertion_rate=0.3):
        self.name = name
        self.scale = scale
        self.insertion_rate = insertion_rate

    def transpose(self, x, rng):
        mask = rng.random(len(x)) < self.insertion_rate
        jump = rng.standard_normal(len(x)) * self.scale
        return x + mask * jump


def build_te_stack():
    """Full 6-layer TE stack: SINE -> LINE -> DNA -> LTR -> ERV -> Giant."""
    return [
        TELayer("SINE",           scale=0.01,  insertion_rate=0.5),
        TELayer("LINE",           scale=0.05,  insertion_rate=0.4),
        TELayer("DNA_transposon", scale=0.10,  insertion_rate=0.3),
        TELayer("LTR_retro",      scale=0.25,  insertion_rate=0.25),
        TELayer("ERV",            scale=0.50,  insertion_rate=0.2),
        TELayer("Giant_TE",       scale=1.00,  insertion_rate=0.15),
    ]


def apply_te_bidirectional(x, te_stack, rng):
    """Apply TEs inner->outer AND outer->inner, average result."""
    forward = x.copy()
    for te in te_stack:
        forward = te.transpose(forward, rng)
    inverted = x.copy()
    for te in reversed(te_stack):
        inverted = te.transpose(inverted, rng)
    return (forward + inverted) / 2.0


# ============================================================
# The Organism
# ============================================================

class JellyfishOrganism:
    """
    Complete jellyfish bio-architecture.

    All biological systems communicate through the TE-weighted nerve net.
    Signal flows forward through the processing chain, with feedback loops.
    Final state collapses through aoi_collapse for 24D octonion decomposition.

    Pseudo-logarithm composition:
        Psi = Psi_9 . Psi_8 . Psi_7 . Psi_6 . Psi_5 . Psi_4 . Psi_3 . Psi_2 . Psi_1
    All operators communicate THROUGH the nerve net (Psi_1 is backbone).
    """

    def __init__(self, state_dim=24, seed=None):
        self.state_dim = state_dim
        self.rng = np.random.default_rng(seed)

        # TE-weighted nerve net adjacency
        self.adjacency = build_adjacency_matrix()

        # Biological systems
        self.nerve_net = NerveNet(self.adjacency)
        self.gastro = GastrovascularCavity(kernel_size=5)
        self.bell = BellMusculature(frequency=0.5, amplitude=0.3)
        self.cnidocytes = Cnidocytes(threshold=0.0, sharpness=5.0)
        self.rhopalia = Rhopalia(n_components=4)
        self.mesoglea = Mesoglea(damping_rate=0.1)
        self.turritopsis = Turritopsis(n_dim=state_dim, cycle_threshold=5)
        self.mito = Mitochondria()
        self.fluid = StrengthFluid()

        # TE structural reinforcement
        self.te_stack = build_te_stack()

        # State
        self.tick = 0
        self.last_fitness = None
        self.history = []

    def process(self, raw_input, drawdown=0.0, volatility=0.0, trend_strength=0.0):
        """
        Full organism processing pipeline.

        Args:
            raw_input:       Market data vector (padded/truncated to state_dim)
            drawdown:        Current drawdown level (0-1)
            volatility:      Normalized market volatility
            trend_strength:  Trend strength (-1 to 1)

        Returns:
            dict with processed signal and all system diagnostics
        """
        self.tick += 1

        # Normalize input to state_dim
        state = np.asarray(raw_input, dtype=np.float64).ravel()
        if len(state) < self.state_dim:
            state = np.pad(state, (0, self.state_dim - len(state)))
        else:
            state = state[:self.state_dim]

        # === Psi_9: Fluid viscosity (affects nerve net propagation speed) ===
        self.fluid.adjust(volatility, trend_strength)
        viscosity = self.fluid.get_viscosity()

        # === Psi_1: Nerve Net — diffuse signal across all systems ===
        chunk = max(1, self.state_dim // N_SYSTEMS)
        per_system = np.zeros(N_SYSTEMS)
        for i in range(N_SYSTEMS):
            s, e = i * chunk, min((i + 1) * chunk, self.state_dim)
            if s < self.state_dim:
                per_system[i] = np.mean(state[s:e])

        diffused = self.nerve_net.propagate(per_system, viscosity)

        # Inject diffused signals back into full state
        for i in range(N_SYSTEMS):
            s, e = i * chunk, min((i + 1) * chunk, self.state_dim)
            if s < self.state_dim:
                state[s:e] += diffused[i] * 0.1

        # === Psi_2: Gastrovascular — digest (convolution) ===
        state = self.gastro.digest(state)

        # === Psi_3: Bell Musculature — oscillation ===
        state = self.bell.contract(state)
        cycle_state = self.bell.get_cycle_state()

        # === Psi_4: Cnidocytes — threshold gating ===
        state = self.cnidocytes.sting(state)
        risk_fired = self.cnidocytes.fire_check(drawdown)

        # === Psi_5: Rhopalia — regime sensing ===
        state = self.rhopalia.sense(state)
        regime_entropy = self.rhopalia.regime_entropy(state)

        # === Psi_6: Mesoglea — shock absorption ===
        state = self.mesoglea.absorb(state, drawdown)
        self.mesoglea.recover()

        # === Psi_7: Turritopsis — regeneration check ===
        current_fitness = float(np.sum(np.abs(state)))
        improved = False
        if self.last_fitness is not None:
            improved = current_fitness < self.last_fitness
        self.last_fitness = current_fitness

        if self.turritopsis.check_regeneration(improved):
            state = self.turritopsis.regenerate(state)

        # === Psi_8: Mitochondria — energy scaling ===
        delta = 0.0
        if self.history:
            delta = current_fitness - self.history[-1].get('fitness', current_fitness)
        self.mito.produce(delta)
        energy = self.mito.energy_scale()
        state *= energy

        # === TE structural reinforcement ===
        state = apply_te_bidirectional(state, self.te_stack, self.rng)

        result = {
            'state': state,
            'tick': self.tick,
            'fitness': current_fitness,
            'cycle_state': cycle_state,
            'risk_fired': risk_fired,
            'regime_entropy': regime_entropy,
            'viscosity': viscosity,
            'atp': self.mito.atp_pool,
            'energy': energy,
            'stress': self.mesoglea.stress_level,
            'generation': self.turritopsis.generation,
            'diffused_systems': diffused,
        }
        self.history.append(result)
        return result

    def decompose(self, raw_input, drawdown=0.0, volatility=0.0, trend_strength=0.0):
        """
        Full pipeline: organism process -> entropy transponders -> aoi_collapse.

        Returns raw aoi_collapse output merged with organism diagnostics.
        """
        org = self.process(raw_input, drawdown, volatility, trend_strength)
        processed = org['state']

        # Pad/truncate to 24D for Leech lattice
        if len(processed) < 24:
            state_24d = np.pad(processed, (0, 24 - len(processed)))
        else:
            state_24d = processed[:24]

        # Entropy transponder gating
        gated = entropy_transponders(state_24d)

        # AOI collapse — 24D octonion decomposition
        collapse = aoi_collapse(gated)

        return {
            # Collapse outputs
            'personality_embedding': collapse['personality_embedding'],
            'chaos_level': collapse['chaos_level'],
            'normalized_chaos': collapse['normalized_chaos'],
            'control_vec': collapse['control_vec'],
            'control_norm': collapse['control_norm'],
            'intent_magnitude': collapse['intent_magnitude'],
            'text_prompt_base': collapse['text_prompt_base'],
            'decomposition': collapse['decomposition'],
            # Organism diagnostics
            'organism': org,
            # Trading signals (derived)
            'signal_direction': float(np.sign(collapse['control_vec'][0])),
            'signal_strength': collapse['intent_magnitude'],
            'signal_chaos': collapse['normalized_chaos'],
            'risk_gate': not org['risk_fired'],
        }

    def get_te_wiring_summary(self):
        """Report the 32-TE nerve net wiring."""
        lines = []
        lines.append("=== Nerve Net TE Wiring (32 transponders) ===")
        lines.append("")
        lines.append("Background (9) — Self-loops:")
        for i, (name, w) in enumerate(BACKGROUND_TE):
            lines.append(f"  {SYS_NAMES[i]:16s} <- {name:20s} w={w:.2f}")
        lines.append("")
        lines.append("Highlighted (17) — Forward pathways:")
        for idx, (src, dst) in enumerate(_FORWARD_EDGES):
            name, w = HIGHLIGHTED_TE[idx]
            lines.append(f"  {SYS_NAMES[src]:16s} -> {SYS_NAMES[dst]:16s}  {name:20s} w={w:.2f}")
        lines.append("")
        lines.append("Evolutionary (6) — Feedback loops:")
        for idx, (src, dst) in enumerate(_FEEDBACK_EDGES):
            name, w = EVOLUTIONARY_TE[idx]
            lines.append(f"  {SYS_NAMES[src]:16s} -> {SYS_NAMES[dst]:16s}  {name:20s} w={w:.2f}")
        return "\n".join(lines)


# ============================================================
# Standalone — Raw decomposition output
# ============================================================

if __name__ == '__main__':
    rng = np.random.default_rng(42)

    print("=" * 70)
    print("  JELLYFISH ORGANISM — Raw Decomposition Output")
    print("=" * 70)

    jf = JellyfishOrganism(state_dim=24, seed=42)

    # Print TE wiring
    print()
    print(jf.get_te_wiring_summary())
    print()

    # Print adjacency matrix
    print("=== Adjacency Matrix (9x9, TE-weighted) ===")
    A = jf.adjacency
    header = "          " + "".join(f"{SYS_NAMES[j][:6]:>8s}" for j in range(N_SYSTEMS))
    print(header)
    for i in range(N_SYSTEMS):
        row = f"  {SYS_NAMES[i][:8]:8s}" + "".join(f"{A[i,j]:8.2f}" for j in range(N_SYSTEMS))
        print(row)
    print()

    # Run decompositions at different market conditions
    conditions = [
        ("Calm market, no drawdown",    0.0, 0.1, 0.5),
        ("Volatile, moderate drawdown", 0.3, 0.8, 0.2),
        ("Trending, zero drawdown",     0.0, 0.2, 0.9),
        ("Crisis: high DD, high vol",   0.7, 0.9, -0.1),
        ("Choppy, slight DD",           0.1, 0.5, 0.0),
    ]

    for label, dd, vol, trend in conditions:
        raw = rng.standard_normal(24) * (1.0 + vol)
        result = jf.decompose(raw, drawdown=dd, volatility=vol, trend_strength=trend)

        print(f"--- {label} ---")
        print(f"  Drawdown={dd:.1f}  Volatility={vol:.1f}  Trend={trend:.1f}")
        print(f"  Chaos:     {result['chaos_level']:.6f}  (norm: {result['normalized_chaos']:.2f})")
        print(f"  Intent:    {result['intent_magnitude']:.6f}")
        print(f"  Control:   [{', '.join(f'{x:.4f}' for x in result['control_vec'])}]")
        print(f"  Direction: {'+1 BUY' if result['signal_direction'] > 0 else '-1 SELL'}")
        print(f"  Strength:  {result['signal_strength']:.4f}")
        print(f"  Risk gate: {'OPEN (safe)' if result['risk_gate'] else 'CLOSED (cnidocyte fired)'}")
        org = result['organism']
        print(f"  Viscosity: {org['viscosity']:.3f}")
        print(f"  ATP:       {org['atp']:.3f}  Energy: {org['energy']:.3f}")
        print(f"  Stress:    {org['stress']:.3f}")
        print(f"  Regime H:  {org['regime_entropy']:.3f}")
        print(f"  Bell:      {'EXPANDING' if org['cycle_state'] > 0 else 'CONTRACTING'}")
        print(f"  Gen:       {org['generation']}")
        print(f"  Prompt:    {result['text_prompt_base']}")
        print()

    # Show convergence over 20 ticks
    print("=== 20-Tick Convergence (random walk input) ===")
    jf2 = JellyfishOrganism(state_dim=24, seed=99)
    for t in range(20):
        raw = rng.standard_normal(24) * 0.5
        dd = abs(rng.standard_normal()) * 0.1
        vol = abs(rng.standard_normal()) * 0.3
        trend = rng.standard_normal() * 0.5
        r = jf2.decompose(raw, dd, vol, trend)
        print(f"  t={t:3d} chaos={r['normalized_chaos']:.2f} "
              f"intent={r['intent_magnitude']:.3f} "
              f"dir={'+' if r['signal_direction']>0 else '-'} "
              f"ATP={r['organism']['atp']:.2f} "
              f"visc={r['organism']['viscosity']:.2f} "
              f"stress={r['organism']['stress']:.2f} "
              f"gen={r['organism']['generation']}")

    print()
    print("=" * 70)
    print("  DECOMPOSITION COMPLETE")
    print("=" * 70)
