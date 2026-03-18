"""
Voodoo Genesis — Unified Trading Organism

The main class that wires everything together as ONE organism:
- Molecular compound fusion (circuit parameters from topology)
- 32 entropy transponders (the organism-maker)
- AOI collapse (the voice — intent/direction/chaos)
- Transponder fault diagnosis (D-Wave BQM path)
- Mitochondrial energy (resource allocation)
- Nemotron expert (trade decisions via Ollama)
- Market data encoding (MT5 bars -> 24D state)

Reuses existing code:
- aoi_collapse.py (collapse core, entropy transponders)
- collapse_bridge.py (24D -> 32 transponder readings)
- transponder_gates.py (BQM fault diagnosis)
- config_loader.py (trading parameters)
"""

import sys
import json
import logging
import numpy as np
import requests
from pathlib import Path

# Ensure import paths
_this_dir = Path(__file__).parent
_qtl_dir = _this_dir.parent
_dwave_dir = _qtl_dir / 'dwave'

for p in [str(_this_dir), str(_qtl_dir), str(_dwave_dir)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from aoi_collapse import aoi_collapse, entropy_transponders
from collapse_bridge import collapse_to_entropy_readings
from transponder_gates import transponder_fault_diagnosis
from molecular_registry import MolecularRegistry
from mitochondrial_energy import MitochondrialEnergy

log = logging.getLogger("VoodooGenesis")

# Ollama config
OLLAMA_URL = "http://localhost:11434/api/chat"
NEMOTRON_MODEL = "nemotron"

# Load trading config
try:
    from config_loader import (
        MAX_LOSS_DOLLARS, INITIAL_SL_DOLLARS, CONFIDENCE_THRESHOLD,
        TP_MULTIPLIER, CONFIG,
    )
except ImportError:
    MAX_LOSS_DOLLARS = 1.00
    INITIAL_SL_DOLLARS = 0.60
    CONFIDENCE_THRESHOLD = 0.50
    TP_MULTIPLIER = 3
    CONFIG = {}


class VoodooGenesis:
    """Unified trading organism — perception + decision + learning in one pipeline."""

    def __init__(self):
        self.registry = MolecularRegistry()
        self.energy = MitochondrialEnergy()
        self.rng = np.random.default_rng()
        self.state = self.rng.standard_normal(24)

        # Derive circuit params from fused molecular topology
        self.circuit_params = self.registry.fuse_all()

        # Determine operating mode from energy state
        self._operating_mode = 'cool'  # Start conservative

        # Nemotron conversation context (last N exchanges for memory)
        self._nemotron_context = []
        self._max_context = 10

        log.info("VoodooGenesis initialized. Circuit: qubits=%d shots=%d gates=%d channels=%d",
                 self.circuit_params.qubits, self.circuit_params.shots,
                 self.circuit_params.decision_gates, self.circuit_params.signal_channels)

    # ===========================================================
    # Step 4: Market Data Encoder
    # ===========================================================

    def encode_market(self, market_data: dict) -> np.ndarray:
        """
        Encode MT5 market data into 24D state vector.

        Uses z-scored features across multiple timeframe layers:
        - returns (close-to-close % change)
        - volatility ratio (current vs historical)
        - trend strength (slope of closes)
        - volume momentum (volume change rate)

        For single-symbol (BTCUSD): 4 features x 6 lookback windows = 24D
        All z-scored, unit-normed to ~3.0 (middle of collapse sensitivity range).
        """
        closes = np.asarray(market_data.get('close', []), dtype=np.float64)
        volumes = np.asarray(market_data.get('volume', []), dtype=np.float64)

        if len(closes) < 20:
            return self.rng.standard_normal(24)

        features = []
        # 6 lookback windows: 5, 10, 20, 50, 100, 200 bars
        for lookback in [5, 10, 20, 50, 100, 200]:
            lb = min(lookback, len(closes) - 1)
            window = closes[-lb:]
            vol_window = volumes[-lb:] if len(volumes) >= lb else volumes

            # Feature 1: Z-scored returns
            returns = np.diff(window) / window[:-1] if len(window) > 1 else np.array([0.0])
            ret_z = (returns[-1] - np.mean(returns)) / max(np.std(returns), 1e-10)

            # Feature 2: Volatility ratio (recent vs full window)
            if len(returns) > 4:
                recent_vol = np.std(returns[-5:])
                full_vol = np.std(returns)
                vol_ratio = recent_vol / max(full_vol, 1e-10) - 1.0
            else:
                vol_ratio = 0.0

            # Feature 3: Trend strength (linear regression slope, z-scored)
            if len(window) > 2:
                x = np.arange(len(window), dtype=np.float64)
                slope = np.polyfit(x, window, 1)[0]
                trend = slope / max(np.std(window), 1e-10)
            else:
                trend = 0.0

            # Feature 4: Volume momentum
            if len(vol_window) > 1 and np.mean(vol_window) > 0:
                vol_mom = (vol_window[-1] - np.mean(vol_window)) / max(np.std(vol_window), 1e-10)
            else:
                vol_mom = 0.0

            features.extend([ret_z, vol_ratio, trend, vol_mom])

        state = np.array(features[:24], dtype=np.float64)

        # Pad if short
        if len(state) < 24:
            state = np.pad(state, (0, 24 - len(state)))

        # Normalize to ~3.0 magnitude (collapse sensitivity sweet spot)
        norm = np.linalg.norm(state)
        if norm > 1e-10:
            state = state * (3.0 / norm)

        return state

    # ===========================================================
    # Perception Pipeline
    # ===========================================================

    def perceive(self, market_data: dict) -> dict:
        """
        Full perception pipeline: market data -> 24D -> transponders -> collapse -> outputs.

        This is where Voodoo becomes an organism — all subsystems fire as one.
        """
        # 1. Encode market data into 24D state
        state_24d = self.encode_market(market_data)

        # 2. Evolve internal state (momentum blend — 70% memory, 30% new)
        self.state = 0.7 * self.state + 0.3 * state_24d

        # 3. Run ALL 32 transponders (the organism-maker)
        gated = entropy_transponders(self.state)

        # 4. Run collapse (the voice — intent/direction/chaos)
        collapse_result = aoi_collapse(self.state)

        # 5. Run transponder fault diagnosis (D-Wave BQM path)
        readings = collapse_to_entropy_readings(self.state)
        faults, sample, bqm_energy, layer_status = transponder_fault_diagnosis(
            readings, verbose=False
        )

        # 6. Mitochondrial energy check
        energy_allocation = self.energy.allocate(
            collapse_result['chaos_level'],
            collapse_result['intent_magnitude'],
        )

        # 7. Update operating mode based on chaos
        normalized_chaos = collapse_result.get('normalized_chaos', 5.0)
        if normalized_chaos > 6.0:
            self._operating_mode = 'hot'
        elif normalized_chaos < 3.0:
            self._operating_mode = 'cool'
        # else: keep current mode (hysteresis)

        # 8. Consume energy for this perception cycle
        self.energy.consume()

        return {
            'collapse': collapse_result,
            'transponder_faults': faults,
            'fault_count': len(faults),
            'layer_status': layer_status,
            'energy': energy_allocation,
            'gated_state': gated,
            'circuit_params': self.circuit_params,
            'operating_mode': self._operating_mode,
            'state_norm': float(np.linalg.norm(self.state)),
        }

    # ===========================================================
    # Step 5: Nemotron Integration
    # ===========================================================

    def decide(self, perception: dict) -> dict:
        """
        Send perception to Nemotron for trade decision.

        Builds structured prompt with chaos/intent/control/energy/faults.
        Returns: direction, confidence, reasoning.
        """
        collapse = perception['collapse']
        energy = perception['energy']

        # Check if trading is blocked by energy
        if energy.get('trading_blocked', False):
            return {
                'direction': 'FLAT',
                'confidence': 0.0,
                'reasoning': 'Trading blocked — oxidative stress too high, Astaxanthin recovery active.',
                'execute': False,
            }

        # Build perception summary for Nemotron
        chaos = collapse.get('normalized_chaos', 5.0)
        intent = collapse.get('intent_magnitude', 0.0)
        control = collapse.get('control_vec', [0, 0, 0])
        control_norm = collapse.get('control_norm', 0.0)

        # Determine chaos band description
        if chaos < 2.0:
            chaos_desc = "very calm — high confidence signals"
        elif chaos < 5.0:
            chaos_desc = "moderate — mixed signals"
        elif chaos < 8.0:
            chaos_desc = "elevated — noisy, proceed with caution"
        else:
            chaos_desc = "extreme — market is chaotic, prefer no trade"

        # Layer health
        layer_status = perception.get('layer_status', {})
        layer_health = []
        for name, (active, minimum, passed) in layer_status.items():
            status = "OK" if passed else "DEGRADED"
            layer_health.append(f"{name}: {active}/{minimum} active [{status}]")

        # Mode from circuit
        mode = perception.get('operating_mode', 'cool')
        mode_desc = self.circuit_params.hot_mode if mode == 'hot' else self.circuit_params.cool_mode

        # Steer/throttle/brake from control vector
        steer = control[0] if len(control) > 0 else 0.0
        throttle = control[1] if len(control) > 1 else 0.0
        brake = control[2] if len(control) > 2 else 0.0

        system_prompt = (
            "You are Voodoo Genesis, a trading decision engine. "
            "You receive perception data from a 24D quantum collapse system and make BTCUSD trade decisions.\n\n"
            "RULES:\n"
            f"- Maximum stop-loss: ${MAX_LOSS_DOLLARS:.2f} (SACRED — never exceed)\n"
            f"- Minimum confidence to trade: {CONFIDENCE_THRESHOLD}\n"
            "- You can only say BUY, SELL, or FLAT (no trade)\n"
            "- Keep reasoning to 2 sentences max\n\n"
            "Respond ONLY in this JSON format:\n"
            '{"direction": "BUY|SELL|FLAT", "confidence": 0.0-1.0, "reasoning": "..."}'
        )

        user_prompt = (
            f"PERCEPTION SNAPSHOT:\n"
            f"  Chaos: {chaos:.2f}/10 — {chaos_desc}\n"
            f"  Intent magnitude: {intent:.4f}\n"
            f"  Control vector: steer={steer:.3f} throttle={throttle:.3f} brake={brake:.3f} (norm={control_norm:.3f})\n"
            f"  Transponder faults: {perception.get('fault_count', 0)}\n"
            f"  Layer health: {'; '.join(layer_health)}\n"
            f"  Energy: ATP={energy['atp_level']:.2f} stress={energy['oxidative_stress']:.2f} mode={energy['mode']}\n"
            f"  Operating mode: {mode} (stability={mode_desc.get('stability', 0):.2f}, bandwidth={mode_desc.get('bandwidth', 0):.2f})\n"
            f"  Circuit: {self.circuit_params.qubits} qubits, {self.circuit_params.shots} shots, {self.circuit_params.signal_channels} channels\n"
        )

        # Add RL memory context if available
        if self._nemotron_context:
            recent = self._nemotron_context[-5:]
            memory_lines = []
            for ctx in recent:
                memory_lines.append(
                    f"  {ctx.get('direction', '?')} conf={ctx.get('confidence', 0):.2f} "
                    f"result={'WIN' if ctx.get('pnl', 0) > 0 else 'LOSS'} "
                    f"pnl=${ctx.get('pnl', 0):.2f}"
                )
            user_prompt += "\nRECENT TRADE MEMORY:\n" + "\n".join(memory_lines) + "\n"

        user_prompt += "\nWhat is your trade decision?"

        # Call Nemotron via Ollama
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        try:
            resp = requests.post(
                OLLAMA_URL,
                json={"model": NEMOTRON_MODEL, "messages": messages, "stream": False},
                timeout=60,
            )
            resp.raise_for_status()
            reply = resp.json()["message"]["content"]

            # Parse JSON from response
            decision = self._parse_decision(reply)

        except requests.exceptions.ConnectionError:
            log.warning("Ollama not reachable at %s — returning FLAT", OLLAMA_URL)
            decision = {
                'direction': 'FLAT',
                'confidence': 0.0,
                'reasoning': 'Nemotron unreachable — Ollama not running.',
            }
        except Exception as ex:
            log.warning("Nemotron decision failed: %s", ex)
            decision = {
                'direction': 'FLAT',
                'confidence': 0.0,
                'reasoning': f'Decision error: {ex}',
            }

        # Apply energy-based confidence boost (raise threshold when tired)
        conf_boost = energy.get('confidence_boost', 0.0)
        effective_threshold = CONFIDENCE_THRESHOLD + conf_boost
        decision['effective_threshold'] = effective_threshold
        decision['execute'] = (
            decision['direction'] in ('BUY', 'SELL')
            and decision['confidence'] >= effective_threshold
        )

        return decision

    def _parse_decision(self, raw: str) -> dict:
        """Parse Nemotron's JSON response, with fallback for messy output."""
        # Try to find JSON in the response
        start = raw.find('{')
        end = raw.rfind('}')
        if start >= 0 and end > start:
            try:
                parsed = json.loads(raw[start:end + 1])
                return {
                    'direction': str(parsed.get('direction', 'FLAT')).upper(),
                    'confidence': float(parsed.get('confidence', 0.0)),
                    'reasoning': str(parsed.get('reasoning', '')),
                }
            except (json.JSONDecodeError, ValueError):
                pass

        # Fallback: look for keywords
        upper = raw.upper()
        if 'BUY' in upper:
            direction = 'BUY'
        elif 'SELL' in upper:
            direction = 'SELL'
        else:
            direction = 'FLAT'

        return {
            'direction': direction,
            'confidence': 0.3,  # Low confidence for unparseable response
            'reasoning': raw[:200],
        }

    # ===========================================================
    # RL Memory Interface
    # ===========================================================

    def record_outcome(self, direction: str, confidence: float, pnl: float):
        """Record a trade outcome into Nemotron's memory context."""
        self._nemotron_context.append({
            'direction': direction,
            'confidence': confidence,
            'pnl': pnl,
        })
        # Keep bounded
        if len(self._nemotron_context) > self._max_context:
            self._nemotron_context = self._nemotron_context[-self._max_context:]

    def status(self) -> str:
        """One-line status for logging."""
        mode = self._operating_mode
        energy_str = self.energy.status_summary()
        return f"mode={mode} {energy_str} ctx={len(self._nemotron_context)}"


# ============================================================
# Standalone smoke test
# ============================================================

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)s | %(message)s")

    print("=" * 60)
    print("  Voodoo Genesis — Smoke Test")
    print("=" * 60)

    genesis = VoodooGenesis()
    print(f"\n  Status: {genesis.status()}")

    # Synthetic market data (256 bars)
    rng = np.random.default_rng(42)
    price = 85000.0
    closes = [price]
    volumes = []
    for _ in range(255):
        price += rng.normal(0, 50)
        closes.append(price)
        volumes.append(rng.uniform(100, 5000))
    volumes.append(rng.uniform(100, 5000))

    market_data = {'close': closes, 'volume': volumes}

    # Test perception
    print("\n  [1] Running perception pipeline...")
    perception = genesis.perceive(market_data)
    c = perception['collapse']
    print(f"      Chaos: {c['normalized_chaos']:.2f}")
    print(f"      Intent: {c['intent_magnitude']:.4f}")
    print(f"      Control norm: {c['control_norm']:.3f}")
    print(f"      Faults: {perception['fault_count']}")
    print(f"      Energy: ATP={perception['energy']['atp_level']:.2f}")
    print(f"      Mode: {perception['operating_mode']}")

    # Test decision (will fail gracefully if Ollama not running)
    print("\n  [2] Running Nemotron decision...")
    decision = genesis.decide(perception)
    print(f"      Direction: {decision['direction']}")
    print(f"      Confidence: {decision['confidence']:.2f}")
    print(f"      Execute: {decision['execute']}")
    print(f"      Reasoning: {decision['reasoning'][:100]}")

    # Test RL memory
    print("\n  [3] Recording trade outcome...")
    genesis.record_outcome('BUY', 0.7, 0.50)
    genesis.energy.regenerate(0.50)
    print(f"      Status: {genesis.status()}")

    print("\n" + "=" * 60)
    print("  Smoke test complete.")
    print("=" * 60)
