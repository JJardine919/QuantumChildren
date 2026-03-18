"""
Jellyfish Expert — Python Trading Expert using Jellyfish Organism
=================================================================

Uses the JellyfishOrganism for signal generation via aoi_collapse decomposition.
Connects to MT5 for trade execution. Respects config_loader settings.

Pipeline:
    MT5 market data -> JellyfishOrganism.decompose() -> trade signal -> execute

Copyright 2026 QuantumChildren
"""

import time
import numpy as np
import MetaTrader5 as mt5
from datetime import datetime, timezone
from pathlib import Path
import sys

# Resolve imports
_QTL_ROOT = Path(__file__).parent
sys.path.insert(0, str(_QTL_ROOT))
sys.path.insert(0, str(_QTL_ROOT / 'voodoo'))

from jellyfish_organism import JellyfishOrganism
from config_loader import (
    MAX_LOSS_DOLLARS, INITIAL_SL_DOLLARS, TP_MULTIPLIER,
    ROLLING_SL_MULTIPLIER, ROLLING_SL_ENABLED,
    CONFIDENCE_THRESHOLD, CHECK_INTERVAL_SECONDS,
    ATR_MULTIPLIER, DD_PROTECTION_ENABLED,
    DAILY_DD_LIMIT_DOLLARS, LOSS_COOLDOWN_MINUTES,
    get_symbol_risk, get_symbol_initial_sl,
)


class JellyfishExpert:
    """
    Python trading expert driven by the JellyfishOrganism.
    Collects market data, processes through organism decomposition,
    executes trades based on collapse output.
    """

    def __init__(self, symbol, magic_number=400001, instance_name="JFO_PY"):
        self.symbol = symbol
        self.magic = magic_number
        self.instance_name = instance_name
        self.organism = JellyfishOrganism(state_dim=24, seed=None)
        self.tick_count = 0
        self.last_trade_time = 0
        self.daily_pnl = 0.0
        self.daily_reset_date = None

    def collect_market_state(self):
        """Collect 24D state vector from MT5 market data."""
        rates = mt5.copy_rates_from_pos(self.symbol, mt5.TIMEFRAME_CURRENT, 0, 30)
        if rates is None or len(rates) < 24:
            return None, 0.0, 0.0, 0.0

        # ATR for normalization
        closes = np.array([r[4] for r in rates])  # close prices
        highs = np.array([r[2] for r in rates])
        lows = np.array([r[3] for r in rates])

        tr = np.maximum(highs[1:] - lows[1:],
                        np.maximum(np.abs(highs[1:] - closes[:-1]),
                                   np.abs(lows[1:] - closes[:-1])))
        atr = np.mean(tr[:14]) if len(tr) >= 14 else np.mean(tr)
        if atr < 1e-10:
            atr = 1e-10

        # Build 24D state
        state = np.zeros(24)
        for i in range(6):
            o, h, l, c = rates[i][1], rates[i][2], rates[i][3], rates[i][4]
            vol = rates[i][5]
            state[i] = (c - o) / atr                      # normalized return
            state[i + 6] = (h - l) / atr                   # normalized range
            state[i + 12] = vol / 1000.0                    # volume
            state[i + 18] = c / (closes[0] + 1e-10) - 1.0  # relative price

        # Volatility
        avg_close = np.mean(closes[:14])
        volatility = atr / (avg_close + 1e-10)

        # Trend (linear regression slope of 14 closes)
        x = np.arange(14)
        y = closes[:14]
        n = 14
        slope = (n * np.sum(x * y) - np.sum(x) * np.sum(y)) / \
                (n * np.sum(x ** 2) - np.sum(x) ** 2 + 1e-10)
        trend = np.clip(slope / (atr + 1e-10), -1.0, 1.0)

        # Drawdown
        info = mt5.account_info()
        if info is not None and info.balance > 0:
            drawdown = max(0, (info.balance - info.equity) / info.balance)
        else:
            drawdown = 0.0

        return state, drawdown, volatility, trend

    def calc_lot_size(self, sl_points):
        """Calculate lot size for max $1.00 risk."""
        if sl_points <= 0:
            return 0.0

        sym_info = mt5.symbol_info(self.symbol)
        if sym_info is None:
            return 0.0

        tick_value = sym_info.trade_tick_value
        tick_size = sym_info.trade_tick_size
        min_lot = sym_info.volume_min
        max_lot = sym_info.volume_max
        lot_step = sym_info.volume_step

        if tick_value <= 0 or tick_size <= 0:
            return min_lot

        dollar_per_point = tick_value / tick_size
        max_sl = get_symbol_risk(self.symbol)
        lots = max_sl / (sl_points * dollar_per_point)

        # Round to lot step
        lots = int(lots / lot_step) * lot_step
        lots = max(min_lot, min(max_lot, lots))
        return lots

    def count_positions(self):
        """Count open positions for this EA."""
        positions = mt5.positions_get(symbol=self.symbol)
        if positions is None:
            return 0
        return sum(1 for p in positions if p.magic == self.magic)

    def check_drawdown(self):
        """Check drawdown limits."""
        if not DD_PROTECTION_ENABLED:
            return True

        info = mt5.account_info()
        if info is None or info.balance <= 0:
            return False

        dd = info.balance - info.equity
        if dd >= DAILY_DD_LIMIT_DOLLARS:
            print(f"[JFO] DD limit hit: ${dd:.2f} >= ${DAILY_DD_LIMIT_DOLLARS:.2f}")
            return False
        return True

    def check_cooldown(self):
        """Check loss cooldown."""
        if LOSS_COOLDOWN_MINUTES <= 0:
            return True
        now = time.time()
        elapsed = (now - self.last_trade_time) / 60.0
        return elapsed >= LOSS_COOLDOWN_MINUTES or self.last_trade_time == 0

    def execute_trade(self, signal):
        """Execute trade based on organism decomposition signal."""
        if not signal['risk_gate']:
            return
        if signal['signal_strength'] < CONFIDENCE_THRESHOLD:
            return
        if abs(signal['signal_direction']) < 0.5:
            return
        if self.count_positions() >= 5:
            return
        if not self.check_drawdown():
            return
        if not self.check_cooldown():
            return

        sym_info = mt5.symbol_info(self.symbol)
        if sym_info is None:
            return

        # ATR-based SL
        rates = mt5.copy_rates_from_pos(self.symbol, mt5.TIMEFRAME_CURRENT, 0, 15)
        if rates is None or len(rates) < 14:
            return

        closes = np.array([r[4] for r in rates])
        highs = np.array([r[2] for r in rates])
        lows = np.array([r[3] for r in rates])
        tr = np.maximum(highs[1:] - lows[1:],
                        np.maximum(np.abs(highs[1:] - closes[:-1]),
                                   np.abs(lows[1:] - closes[:-1])))
        atr = np.mean(tr[:14])
        sl_dist = atr * ATR_MULTIPLIER
        tp_dist = sl_dist * TP_MULTIPLIER

        if sl_dist <= 0:
            return

        lots = self.calc_lot_size(sl_dist)
        if lots <= 0:
            return

        org = signal['organism']
        comment = (f"[JFO] {self.instance_name} str={signal['signal_strength']:.2f} "
                   f"chaos={signal['signal_chaos']:.2f} gen={org['generation']}")

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": self.symbol,
            "volume": lots,
            "magic": self.magic,
            "comment": comment,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        if signal['signal_direction'] > 0:
            price = mt5.symbol_info_tick(self.symbol).ask
            request["type"] = mt5.ORDER_TYPE_BUY
            request["price"] = price
            request["sl"] = price - sl_dist
            request["tp"] = price + tp_dist
        else:
            price = mt5.symbol_info_tick(self.symbol).bid
            request["type"] = mt5.ORDER_TYPE_SELL
            request["price"] = price
            request["sl"] = price + sl_dist
            request["tp"] = price - tp_dist

        result = mt5.order_send(request)
        if result is not None and result.retcode == mt5.TRADE_RETCODE_DONE:
            self.last_trade_time = time.time()
            print(f"[JFO] TRADE: {'BUY' if signal['signal_direction'] > 0 else 'SELL'} "
                  f"{lots} {self.symbol} @ {price:.5f} "
                  f"SL={request['sl']:.5f} TP={request['tp']:.5f}")
        elif result is not None:
            print(f"[JFO] Trade failed: {result.retcode} {result.comment}")

    def manage_positions(self):
        """Rolling SL management."""
        if not ROLLING_SL_ENABLED:
            return

        positions = mt5.positions_get(symbol=self.symbol)
        if positions is None:
            return

        for pos in positions:
            if pos.magic != self.magic:
                continue

            rates = mt5.copy_rates_from_pos(self.symbol, mt5.TIMEFRAME_CURRENT, 0, 15)
            if rates is None or len(rates) < 14:
                continue

            closes = np.array([r[4] for r in rates])
            highs = np.array([r[2] for r in rates])
            lows = np.array([r[3] for r in rates])
            tr = np.maximum(highs[1:] - lows[1:],
                            np.maximum(np.abs(highs[1:] - closes[:-1]),
                                       np.abs(lows[1:] - closes[:-1])))
            atr = np.mean(tr[:14])
            sl_dist = atr * ATR_MULTIPLIER

            if pos.type == mt5.POSITION_TYPE_BUY:
                current_price = mt5.symbol_info_tick(self.symbol).bid
                trigger = pos.price_open + sl_dist * ROLLING_SL_MULTIPLIER
                if current_price >= trigger and pos.sl < pos.price_open:
                    point = mt5.symbol_info(self.symbol).point
                    new_sl = pos.price_open + point
                    request = {
                        "action": mt5.TRADE_ACTION_SLTP,
                        "position": pos.ticket,
                        "symbol": self.symbol,
                        "sl": new_sl,
                        "tp": pos.tp,
                    }
                    mt5.order_send(request)
            else:
                current_price = mt5.symbol_info_tick(self.symbol).ask
                trigger = pos.price_open - sl_dist * ROLLING_SL_MULTIPLIER
                if current_price <= trigger and pos.sl > pos.price_open:
                    point = mt5.symbol_info(self.symbol).point
                    new_sl = pos.price_open - point
                    request = {
                        "action": mt5.TRADE_ACTION_SLTP,
                        "position": pos.ticket,
                        "symbol": self.symbol,
                        "sl": new_sl,
                        "tp": pos.tp,
                    }
                    mt5.order_send(request)

    def tick(self):
        """One processing cycle."""
        self.tick_count += 1

        state, drawdown, volatility, trend = self.collect_market_state()
        if state is None:
            return None

        # Decompose through organism -> aoi_collapse
        signal = self.organism.decompose(
            state, drawdown=drawdown, volatility=volatility, trend_strength=trend
        )

        # Execute trade if signal warrants
        self.execute_trade(signal)

        # Manage existing positions
        self.manage_positions()

        return signal

    def run(self):
        """Main loop."""
        print(f"[JFO] {self.instance_name} starting on {self.symbol}")
        print(f"[JFO] Magic={self.magic} | 32 TEs | 9 bio-systems | aoi_collapse")
        print(f"[JFO] SL=${get_symbol_risk(self.symbol):.2f} | "
              f"TP={TP_MULTIPLIER}x | Confidence={CONFIDENCE_THRESHOLD}")
        print()

        while True:
            signal = self.tick()

            if signal is not None and self.tick_count % 10 == 0:
                org = signal['organism']
                print(f"[JFO] tick={self.tick_count} "
                      f"dir={'+' if signal['signal_direction'] > 0 else '-'} "
                      f"str={signal['signal_strength']:.3f} "
                      f"chaos={signal['signal_chaos']:.2f} "
                      f"gate={'OPEN' if signal['risk_gate'] else 'CLOSED'} "
                      f"ATP={org['atp']:.2f} "
                      f"visc={org['viscosity']:.2f} "
                      f"gen={org['generation']}")

            time.sleep(CHECK_INTERVAL_SECONDS)


# ============================================================
# Standalone entry point
# ============================================================

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Jellyfish Organism Expert')
    parser.add_argument('--symbol', default='BTCUSD', help='Trading symbol')
    parser.add_argument('--magic', type=int, default=400001, help='Magic number')
    parser.add_argument('--name', default='JFO_PY', help='Instance name')
    parser.add_argument('--dry-run', action='store_true', help='Run without MT5')
    args = parser.parse_args()

    if args.dry_run:
        # Dry run: test organism decomposition without MT5
        print("=" * 60)
        print("  JELLYFISH EXPERT — Dry Run (no MT5)")
        print("=" * 60)

        organism = JellyfishOrganism(state_dim=24, seed=42)
        rng = np.random.default_rng(42)

        for t in range(20):
            raw = rng.standard_normal(24) * 0.5
            dd = abs(rng.standard_normal()) * 0.1
            vol = abs(rng.standard_normal()) * 0.3
            trend = rng.standard_normal() * 0.5

            result = organism.decompose(raw, dd, vol, trend)
            org = result['organism']

            action = "FLAT"
            if result['risk_gate'] and result['signal_strength'] >= CONFIDENCE_THRESHOLD:
                action = "BUY" if result['signal_direction'] > 0 else "SELL"

            print(f"  t={t:3d} {action:4s} "
                  f"str={result['signal_strength']:.3f} "
                  f"chaos={result['signal_chaos']:.2f} "
                  f"ATP={org['atp']:.2f} "
                  f"visc={org['viscosity']:.2f} "
                  f"stress={org['stress']:.2f} "
                  f"gen={org['generation']}")

        print()
        print("Dry run complete.")
    else:
        # Live run
        if not mt5.initialize():
            print(f"[JFO] MT5 initialization failed: {mt5.last_error()}")
            sys.exit(1)

        print(f"[JFO] MT5 connected: {mt5.terminal_info().name}")

        expert = JellyfishExpert(
            symbol=args.symbol,
            magic_number=args.magic,
            instance_name=args.name,
        )

        try:
            expert.run()
        except KeyboardInterrupt:
            print("\n[JFO] Shutdown requested")
        finally:
            mt5.shutdown()
            print("[JFO] MT5 disconnected")
