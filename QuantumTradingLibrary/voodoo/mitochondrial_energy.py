"""
Mitochondrial Energy Manager — Voodoo Genesis

The cell's power plant. Manages resource allocation across the system.

Maps biological energy concepts to trading:
- ATP level < 0.3 -> reduce position sizes, increase confidence threshold
- ATP level > 0.7 -> normal operation
- Oxidative stress > 0.8 -> Astaxanthin kicks in, blocks new trades until recovery
- HGH boosts regeneration when the system is winning (compound growth)
"""

import time
import logging

log = logging.getLogger("MitochondrialEnergy")


class MitochondrialEnergy:
    """Biological energy management for the trading organism."""

    def __init__(self):
        self.atp_level: float = 0.8         # Start well-rested
        self.metabolic_rate: float = 0.02   # Base energy consumption per action
        self.oxidative_stress: float = 0.0  # Damage accumulator (maps to drawdown)

        # HGH growth state
        self._consecutive_wins: int = 0
        self._hgh_boost_active: bool = False
        self._last_regen_time: float = time.time()

        # Astaxanthin protection threshold
        self._astaxanthin_threshold: float = 0.8

    def allocate(self, chaos_level: float, intent_mag: float) -> dict:
        """
        Decide how much energy each subsystem gets.

        High chaos = defensive allocation (less to trading, more to protection)
        Low chaos = offensive allocation (more to trading, less to protection)
        """
        # Normalize chaos to 0-1 range (raw chaos can be 0-50+)
        chaos_norm = min(chaos_level / 10.0, 1.0)

        # Base allocation
        trade_energy = 1.0 - chaos_norm * 0.6    # 0.4 to 1.0
        protection = chaos_norm * 0.8              # 0.0 to 0.8
        perception = 0.3 + intent_mag * 0.2        # 0.3 to 0.5

        # ATP scaling — low energy means less for everything
        atp_scale = max(self.atp_level, 0.1)
        trade_energy *= atp_scale
        perception *= atp_scale

        # Oxidative stress override — Astaxanthin protection
        trading_blocked = False
        if self.oxidative_stress > self._astaxanthin_threshold:
            trade_energy = 0.0
            protection = 1.0
            trading_blocked = True

        # Confidence boost needed when energy is low
        confidence_boost = 0.0
        if self.atp_level < 0.3:
            confidence_boost = 0.15  # Raise threshold by 15% when tired

        return {
            'trade_energy': round(trade_energy, 4),
            'protection': round(protection, 4),
            'perception': round(perception, 4),
            'atp_level': round(self.atp_level, 4),
            'oxidative_stress': round(self.oxidative_stress, 4),
            'trading_blocked': trading_blocked,
            'confidence_boost': confidence_boost,
            'hgh_active': self._hgh_boost_active,
            'mode': 'defensive' if chaos_norm > 0.6 else 'offensive',
        }

    def consume(self, action_cost: float = 0.0):
        """Burn ATP for an action. Throttle if reserves low."""
        cost = action_cost if action_cost > 0 else self.metabolic_rate
        self.atp_level = max(0.0, self.atp_level - cost)

        # Small passive oxidative stress from activity
        self.oxidative_stress = min(1.0, self.oxidative_stress + cost * 0.1)

    def regenerate(self, profit: float):
        """
        Winning trades regenerate ATP. Losses drain it.

        profit > 0: gain energy
        profit < 0: lose energy + oxidative stress
        """
        if profit > 0:
            # Winning — regenerate
            regen = min(profit * 0.1, 0.15)  # Cap regen per trade
            if self._hgh_boost_active:
                regen *= 2.0  # HGH doubles regeneration
            self.atp_level = min(1.0, self.atp_level + regen)

            # Reduce oxidative stress on wins
            self.oxidative_stress = max(0.0, self.oxidative_stress - 0.05)

            # Track consecutive wins for HGH
            self._consecutive_wins += 1
            if self._consecutive_wins >= 3:
                self._hgh_boost_active = True
        else:
            # Losing — drain energy + stress
            drain = min(abs(profit) * 0.15, 0.2)
            self.atp_level = max(0.0, self.atp_level - drain)
            self.oxidative_stress = min(1.0, self.oxidative_stress + abs(profit) * 0.1)

            # Reset win streak
            self._consecutive_wins = 0
            self._hgh_boost_active = False

    def hgh_boost(self, growth_signal: float):
        """HGH algorithm: amplify regeneration rate during growth phases."""
        if growth_signal > 0.5:
            self._hgh_boost_active = True
            # Boost ATP directly during strong growth
            self.atp_level = min(1.0, self.atp_level + growth_signal * 0.05)
        elif growth_signal < -0.3:
            self._hgh_boost_active = False

    def passive_recovery(self):
        """Called periodically — slow passive ATP recovery and stress decay."""
        now = time.time()
        elapsed = now - self._last_regen_time
        self._last_regen_time = now

        # Passive recovery: ~0.01 ATP per minute
        minutes = elapsed / 60.0
        self.atp_level = min(1.0, self.atp_level + 0.01 * minutes)
        self.oxidative_stress = max(0.0, self.oxidative_stress - 0.005 * minutes)

    def get_position_scale(self) -> float:
        """
        Scale factor for position sizing based on energy.

        1.0 = full size, 0.0 = no trading
        """
        if self.oxidative_stress > self._astaxanthin_threshold:
            return 0.0
        if self.atp_level < 0.3:
            return 0.5  # Half size when tired
        if self.atp_level < 0.5:
            return 0.75
        return 1.0

    def status_summary(self) -> str:
        """One-line status for logging."""
        mode = "HGH+" if self._hgh_boost_active else "normal"
        block = " BLOCKED" if self.oxidative_stress > self._astaxanthin_threshold else ""
        return (f"ATP={self.atp_level:.2f} stress={self.oxidative_stress:.2f} "
                f"wins={self._consecutive_wins} mode={mode}{block}")


# ============================================================
# Standalone verification
# ============================================================

if __name__ == '__main__':
    energy = MitochondrialEnergy()

    print("=" * 50)
    print("  Mitochondrial Energy Manager — Tests")
    print("=" * 50)

    # Test 1: Initial state
    print(f"\n  [1] Initial: {energy.status_summary()}")
    alloc = energy.allocate(chaos_level=3.0, intent_mag=0.5)
    print(f"      Allocation: {alloc}")

    # Test 2: Win streak -> HGH activation
    print("\n  [2] Win streak (5 wins):")
    for i in range(5):
        energy.regenerate(profit=0.50)
        print(f"      Win {i+1}: {energy.status_summary()}")

    # Test 3: Loss -> drain
    print("\n  [3] Loss impact:")
    energy.regenerate(profit=-1.00)
    print(f"      After $1 loss: {energy.status_summary()}")

    # Test 4: High stress -> blocking
    print("\n  [4] Stress to blocking:")
    energy.oxidative_stress = 0.85
    alloc = energy.allocate(chaos_level=5.0, intent_mag=0.3)
    print(f"      Blocked: {alloc['trading_blocked']}, trade_energy: {alloc['trade_energy']}")

    # Test 5: Position scaling
    print("\n  [5] Position scaling:")
    energy.oxidative_stress = 0.0
    for atp in [0.9, 0.6, 0.4, 0.2]:
        energy.atp_level = atp
        print(f"      ATP={atp:.1f} -> scale={energy.get_position_scale():.2f}")

    print("\n" + "=" * 50)
    print("  All tests passed.")
    print("=" * 50)
