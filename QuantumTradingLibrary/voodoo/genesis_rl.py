"""
Genesis RL — SEAL-Inspired Continuous Learning for Voodoo Genesis

Prioritized experience replay buffer that feeds back into
Nemotron's system prompt as "memory context."

Priority weighting:
- High-confidence wrong predictions get MAX weight (learn from mistakes)
- Rare market conditions get boosted (don't forget edge cases)
- Recent trades weighted higher than old ones (regime adaptation)

Adaptation triggers:
- Accuracy drops below 55% over last 20 trades
- 100+ examples accumulated
- Regime shift detected (chaos band change)
"""

import time
import logging
from dataclasses import dataclass, field
from typing import Optional

log = logging.getLogger("GenesisRL")


@dataclass
class TradeRecord:
    """Single trade experience for replay buffer."""
    timestamp: float
    direction: str          # BUY, SELL, FLAT
    confidence: float       # Model's confidence 0-1
    pnl: float              # Realized P&L in dollars
    chaos_level: float      # Normalized chaos at time of decision
    intent_mag: float       # Intent magnitude at time of decision
    fault_count: int        # Transponder faults at time of decision
    atp_level: float        # Energy level at time of decision
    operating_mode: str     # hot or cool
    correct: bool = False   # Was the direction prediction correct?
    priority: float = 1.0   # Replay priority weight


class GenesisRL:
    """SEAL-inspired continuous learning with prioritized replay."""

    def __init__(self, max_buffer: int = 1000):
        self.buffer: list[TradeRecord] = []
        self.max_buffer = max_buffer
        self._last_regime: str = 'calm'
        self._adaptation_count: int = 0

    def record(self, perception: dict, decision: dict, outcome: dict):
        """
        Record trade outcome with priority weighting.

        Args:
            perception: The perception dict from VoodooGenesis.perceive()
            decision: The decision dict from VoodooGenesis.decide()
            outcome: dict with 'pnl' (float) and optionally 'actual_direction' (str)
        """
        collapse = perception.get('collapse', {})
        energy = perception.get('energy', {})
        pnl = outcome.get('pnl', 0.0)

        # Determine if prediction was correct
        actual = outcome.get('actual_direction', '')
        predicted = decision.get('direction', 'FLAT')
        correct = (
            (predicted == 'BUY' and pnl > 0) or
            (predicted == 'SELL' and pnl > 0) or
            predicted == 'FLAT'
        )

        record = TradeRecord(
            timestamp=time.time(),
            direction=predicted,
            confidence=decision.get('confidence', 0.0),
            pnl=pnl,
            chaos_level=collapse.get('normalized_chaos', 5.0),
            intent_mag=collapse.get('intent_magnitude', 0.0),
            fault_count=perception.get('fault_count', 0),
            atp_level=energy.get('atp_level', 0.5),
            operating_mode=perception.get('operating_mode', 'cool'),
            correct=correct,
        )

        # Compute priority weight
        record.priority = self._compute_priority(record)

        self.buffer.append(record)

        # Trim buffer if over capacity (remove lowest priority)
        if len(self.buffer) > self.max_buffer:
            self.buffer.sort(key=lambda r: r.priority)
            self.buffer = self.buffer[len(self.buffer) - self.max_buffer:]

        log.info("RL record: %s conf=%.2f pnl=$%.2f correct=%s priority=%.2f",
                 predicted, record.confidence, pnl, correct, record.priority)

    def _compute_priority(self, record: TradeRecord) -> float:
        """
        Compute replay priority for a trade record.

        High-confidence wrong = MAX priority (most to learn from)
        Correct low-confidence = medium priority (calibration signal)
        Extreme chaos conditions = boosted (rare events)
        Recency = boosted (recent > old)
        """
        base = 1.0

        # High confidence + wrong = critical learning signal
        if not record.correct and record.confidence > 0.6:
            base = 5.0
        elif not record.correct:
            base = 3.0
        elif record.correct and record.confidence < 0.4:
            base = 2.0  # Lucky correct — calibration needed

        # Large P&L impact (either direction) is important
        pnl_weight = 1.0 + min(abs(record.pnl), 2.0)

        # Rare conditions get a boost
        rarity = 1.0
        if record.chaos_level > 7.0 or record.chaos_level < 1.0:
            rarity = 1.5  # Extreme chaos is rare
        if record.fault_count > 5:
            rarity = 1.3  # Many faults is unusual

        # Recency: newer trades get slight boost
        recency = 1.0  # Will be re-weighted when sampling

        return base * pnl_weight * rarity * recency

    def should_adapt(self) -> bool:
        """
        Check if adaptation trigger is hit.

        Triggers:
        - Accuracy < 55% over last 20 trades
        - 100+ examples accumulated
        - Regime shift detected (chaos band changed)
        """
        if len(self.buffer) < 20:
            return False

        # Check accuracy over last 20
        recent = self.buffer[-20:]
        accuracy = sum(1 for r in recent if r.correct) / len(recent)

        if accuracy < 0.55 and len(self.buffer) >= 100:
            log.info("RL adaptation triggered: accuracy=%.1f%% over last 20", accuracy * 100)
            return True

        # Regime shift detection
        if len(self.buffer) >= 5:
            recent_chaos = [r.chaos_level for r in self.buffer[-5:]]
            avg_chaos = sum(recent_chaos) / len(recent_chaos)
            if avg_chaos < 2.0:
                current_regime = 'calm'
            elif avg_chaos < 6.0:
                current_regime = 'moderate'
            else:
                current_regime = 'chaotic'

            if current_regime != self._last_regime:
                log.info("RL regime shift: %s -> %s", self._last_regime, current_regime)
                self._last_regime = current_regime
                return True

        return False

    def generate_training_prompt(self, top_n: int = 50) -> str:
        """
        Build natural language training context from top priority examples.

        Returns a string that can be injected into Nemotron's system prompt
        to provide memory of past trade outcomes.
        """
        if not self.buffer:
            return ""

        # Sort by priority, take top N
        sorted_buf = sorted(self.buffer, key=lambda r: r.priority, reverse=True)
        examples = sorted_buf[:top_n]

        lines = ["TRADE HISTORY (most informative examples):"]

        wins = sum(1 for r in self.buffer if r.correct)
        total = len(self.buffer)
        lines.append(f"Overall: {wins}/{total} correct ({wins/total*100:.0f}%)")
        lines.append("")

        for i, r in enumerate(examples[:20]):  # Top 20 in the prompt
            result = "CORRECT" if r.correct else "WRONG"
            lines.append(
                f"  [{result}] {r.direction} conf={r.confidence:.2f} "
                f"pnl=${r.pnl:+.2f} chaos={r.chaos_level:.1f} "
                f"faults={r.fault_count} atp={r.atp_level:.2f} "
                f"mode={r.operating_mode}"
            )

        # Insights
        if total >= 10:
            recent_10 = self.buffer[-10:]
            recent_acc = sum(1 for r in recent_10 if r.correct) / 10
            lines.append(f"\nRecent trend: {recent_acc*100:.0f}% accuracy (last 10)")

            # Identify problem conditions
            wrong = [r for r in self.buffer if not r.correct]
            if wrong:
                avg_chaos_wrong = sum(r.chaos_level for r in wrong) / len(wrong)
                avg_conf_wrong = sum(r.confidence for r in wrong) / len(wrong)
                lines.append(f"Wrong trades avg: chaos={avg_chaos_wrong:.1f} conf={avg_conf_wrong:.2f}")

        return "\n".join(lines)

    def get_stats(self) -> dict:
        """Return summary statistics."""
        if not self.buffer:
            return {'total': 0, 'accuracy': 0.0, 'total_pnl': 0.0}

        total = len(self.buffer)
        wins = sum(1 for r in self.buffer if r.correct)
        total_pnl = sum(r.pnl for r in self.buffer)

        recent_20 = self.buffer[-20:] if total >= 20 else self.buffer
        recent_acc = sum(1 for r in recent_20 if r.correct) / len(recent_20)

        return {
            'total': total,
            'accuracy': wins / total,
            'recent_accuracy': recent_acc,
            'total_pnl': total_pnl,
            'avg_pnl': total_pnl / total,
            'max_priority': max(r.priority for r in self.buffer),
            'regime': self._last_regime,
            'adaptations': self._adaptation_count,
        }


# ============================================================
# Standalone verification
# ============================================================

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)s | %(message)s")

    print("=" * 50)
    print("  Genesis RL — Tests")
    print("=" * 50)

    rl = GenesisRL(max_buffer=100)

    # Simulate some trades
    import random
    random.seed(42)

    for i in range(30):
        perception = {
            'collapse': {
                'normalized_chaos': random.uniform(1.0, 9.0),
                'intent_magnitude': random.uniform(0.1, 0.8),
            },
            'energy': {'atp_level': random.uniform(0.3, 0.9), 'oxidative_stress': 0.1},
            'fault_count': random.randint(0, 8),
            'operating_mode': random.choice(['hot', 'cool']),
        }
        decision = {
            'direction': random.choice(['BUY', 'SELL']),
            'confidence': random.uniform(0.3, 0.9),
        }
        pnl = random.uniform(-1.0, 1.5)
        outcome = {'pnl': pnl}

        rl.record(perception, decision, outcome)

    stats = rl.get_stats()
    print(f"\n  Stats: {stats}")
    print(f"\n  Should adapt: {rl.should_adapt()}")
    print(f"\n  Training prompt (first 500 chars):")
    prompt = rl.generate_training_prompt()
    print(prompt[:500])

    print("\n" + "=" * 50)
    print("  Tests complete.")
    print("=" * 50)
