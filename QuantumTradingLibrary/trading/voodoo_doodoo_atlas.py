"""
Voodoo + DooDoo Partnership — FTMO Demo (account 1512752776)

Voodoo is primary: monitors positions, makes annex/harvest decisions via 24D collapse.
DooDoo is partner: broad market scan, second opinions, account health, FTMO DD tracking.

Both share the AOI collapse core. One MT5 connection. One process.

FTMO Rules (demo mirrors challenge):
  - 5% max daily drawdown
  - 10% max total drawdown
  - 10% profit target to pass
  - Min 4 trading days

Usage: python voodoo_doodoo_atlas.py
"""

import os
import time
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import MetaTrader5 as mt5

# Shared core
import sys as _sys
_base = Path(__file__).parent.parent
for _d in ['dwave', 'voodoo']:
    _p = str(_base / _d)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

from aoi_collapse import aoi_collapse
from collapse_bridge import collapse_to_entropy_readings
from transponder_gates import transponder_fault_diagnosis
from transponder_maxcut import maxcut_optimize

# ============================================================
# Load .env
# ============================================================

_env_path = Path(__file__).parent.parent / '.env'
if _env_path.exists():
    for line in _env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith('#') and '=' in line:
            k, v = line.split('=', 1)
            os.environ.setdefault(k.strip(), v.strip())

# ============================================================
# Config — FTMO Demo
# ============================================================

ACCOUNT_LOGIN = int(os.environ.get('FTMO_DEMO_LOGIN', '1512752776'))
ACCOUNT_PASSWORD = os.environ.get('FTMO_DEMO_PASSWORD', '')
ACCOUNT_SERVER = os.environ.get('FTMO_DEMO_SERVER', 'FTMO-Demo')
TERMINAL_PATH = r"C:\Program Files\FTMO Global Markets MT5 Terminal\terminal64.exe"

DOODOO_MAGIC = 151300          # DooDoo's trades on this account
POLL_INTERVAL = 30             # Seconds between checks

# FTMO limits
FTMO_DAILY_DD_PCT = 5.0        # 5% max daily drawdown
FTMO_TOTAL_DD_PCT = 10.0       # 10% max total drawdown
FTMO_PROFIT_TARGET_PCT = 10.0  # 10% profit target

# Voodoo thresholds (for monitoring any positions)
ANNEX_LOSS_THRESHOLD = -50.0
HARVEST_PROFIT_MIN = 20.0

# DooDoo thresholds
DOODOO_CONCERN_CHAOS = 7.0
DOODOO_MULTI_SYMBOL_SCAN = ['BTCUSD', 'XAUUSD', 'EURUSD', 'GBPUSD', 'US30', 'NAS100']

# ============================================================
# Logging
# ============================================================

log_path = Path(__file__).parent / 'voodoo_doodoo_atlas.log'
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(message)s',
    handlers=[
        logging.FileHandler(log_path),
        logging.StreamHandler()
    ]
)
vlog = logging.getLogger('Voodoo')
dlog = logging.getLogger('DooDoo')


# ============================================================
# FTMO drawdown tracking
# ============================================================

class FTMOTracker:
    """Track FTMO demo challenge limits."""

    def __init__(self, starting_balance: float):
        self.starting_balance = starting_balance
        self.daily_high_equity = starting_balance  # resets each day
        self.last_reset_day = datetime.now().date()

    def update(self, equity: float, balance: float):
        today = datetime.now().date()
        if today != self.last_reset_day:
            # New day — reset daily high to current balance
            self.daily_high_equity = balance
            self.last_reset_day = today
        self.daily_high_equity = max(self.daily_high_equity, equity)

    def daily_dd_pct(self, equity: float) -> float:
        dd = (self.daily_high_equity - equity) / self.starting_balance * 100
        return max(0, dd)

    def total_dd_pct(self, equity: float) -> float:
        dd = (self.starting_balance - equity) / self.starting_balance * 100
        return max(0, dd)

    def profit_pct(self, balance: float) -> float:
        return (balance - self.starting_balance) / self.starting_balance * 100

    def status(self, equity: float, balance: float) -> dict:
        self.update(equity, balance)
        daily = self.daily_dd_pct(equity)
        total = self.total_dd_pct(equity)
        profit = self.profit_pct(balance)
        return {
            'daily_dd': daily,
            'daily_dd_limit': FTMO_DAILY_DD_PCT,
            'daily_dd_room': FTMO_DAILY_DD_PCT - daily,
            'total_dd': total,
            'total_dd_limit': FTMO_TOTAL_DD_PCT,
            'total_dd_room': FTMO_TOTAL_DD_PCT - total,
            'profit': profit,
            'profit_target': FTMO_PROFIT_TARGET_PCT,
            'profit_remaining': FTMO_PROFIT_TARGET_PCT - profit,
            'safe': daily < (FTMO_DAILY_DD_PCT * 0.8) and total < (FTMO_TOTAL_DD_PCT * 0.8),
        }


# ============================================================
# MT5 helpers
# ============================================================

def get_all_positions():
    """Get all open positions."""
    positions = mt5.positions_get()
    return list(positions) if positions else []


def close_position(pos, who='Voodoo') -> bool:
    """Close a specific position."""
    tick = mt5.symbol_info_tick(pos.symbol)
    if not tick:
        vlog.error(f"No tick for {pos.symbol}")
        return False

    if pos.type == 0:
        price = tick.bid
        order_type = mt5.ORDER_TYPE_SELL
    else:
        price = tick.ask
        order_type = mt5.ORDER_TYPE_BUY

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": pos.symbol,
        "volume": pos.volume,
        "type": order_type,
        "position": pos.ticket,
        "price": price,
        "deviation": 20,
        "magic": DOODOO_MAGIC,
        "comment": f"{who} annex",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }

    result = mt5.order_send(request)
    if result and result.retcode == mt5.TRADE_RETCODE_DONE:
        vlog.info(f"CLOSED ticket={pos.ticket} {pos.symbol} P&L=${pos.profit:+.2f} (by {who})")
        return True
    else:
        code = result.retcode if result else "None"
        comment = result.comment if result else "None"
        vlog.error(f"Close FAILED ticket={pos.ticket} code={code} {comment}")
        return False


# ============================================================
# Voodoo's 24D state (single symbol, detailed)
# ============================================================

def voodoo_state_vector(symbol: str) -> np.ndarray:
    """Build 24D state from a single symbol's recent price action."""
    state = np.zeros(24)
    rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M5, 0, 100)
    if rates is None or len(rates) < 30:
        return state

    closes = np.array([r[4] for r in rates])
    highs = np.array([r[2] for r in rates])
    lows = np.array([r[3] for r in rates])
    volumes = np.array([r[5] for r in rates])
    returns = np.diff(np.log(closes))

    std_ret = np.std(returns)
    if std_ret < 1e-12:
        return state

    state[0] = returns[-1] / std_ret
    state[1] = np.std(returns[-10:]) / std_ret
    state[2] = np.std(returns[-20:]) / std_ret
    state[3] = np.mean(returns[-5:]) / std_ret
    state[4] = np.mean(returns[-20:]) / std_ret
    state[5] = (closes[-1] - np.min(closes[-20:])) / (np.max(closes[-20:]) - np.min(closes[-20:]) + 1e-12)
    state[6] = np.sum(returns[-5:] > 0) / 5.0 - 0.5
    state[7] = returns[-1] * returns[-2] / (std_ret**2 + 1e-12)

    x = np.arange(len(closes))
    slope = np.polyfit(x, closes, 1)[0]
    std_close = np.std(closes)
    state[8] = slope / (std_close + 1e-12) * len(closes)
    state[9] = slope / (std_close + 1e-12) * 20
    avg_range = np.mean(highs[-20:] - lows[-20:])
    state[10] = (highs[-1] - lows[-1]) / (avg_range + 1e-12)
    state[11] = (closes[-1] - lows[-1]) / (highs[-1] - lows[-1] + 1e-12)
    state[12] = np.max(highs[-10:]) - np.min(lows[-10:])
    state[13] = np.max(highs[-5:]) - np.min(lows[-5:])
    state[14] = state[12] / (state[13] + 1e-12) - 1.0
    state[15] = (closes[-1] - closes[-20]) / (std_close + 1e-12)

    avg_vol = np.mean(volumes)
    state[16] = np.mean(volumes[-5:]) / (avg_vol + 1e-12) - 1.0
    state[17] = np.mean(volumes[-10:]) / (avg_vol + 1e-12) - 1.0
    state[18] = volumes[-1] / (avg_vol + 1e-12) - 1.0
    gains = np.where(returns > 0, returns, 0)
    losses = np.where(returns < 0, -returns, 0)
    avg_gain = np.mean(gains[-14:])
    avg_loss = np.mean(losses[-14:])
    state[19] = (avg_gain / (avg_gain + avg_loss + 1e-12)) - 0.5
    state[20] = np.corrcoef(np.arange(20), closes[-20:])[0, 1]
    state[21] = np.corrcoef(np.arange(10), closes[-10:])[0, 1]
    state[22] = np.std(returns[-5:]) / (np.std(returns[-20:]) + 1e-12) - 1.0
    state[23] = float(np.sum(np.abs(returns[-10:]) > 2 * std_ret)) / 10.0

    return state


# ============================================================
# DooDoo's 24D state (multi-symbol, broad view)
# ============================================================

def doodoo_state_vector() -> np.ndarray:
    """DooDoo scans 6 symbols for a broader market read."""
    state = np.zeros(24)
    for i, sym in enumerate(DOODOO_MULTI_SYMBOL_SCAN[:6]):
        rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M5, 0, 100)
        if rates is None or len(rates) < 30:
            continue
        closes = np.array([r[4] for r in rates])
        volumes = np.array([r[5] for r in rates])
        returns = np.diff(np.log(closes))
        std_ret = np.std(returns)
        if std_ret < 1e-12:
            continue
        state[i * 4] = returns[-1] / std_ret
        state[i * 4 + 1] = np.std(returns[-20:]) / std_ret
        x = np.arange(len(closes))
        slope = np.polyfit(x, closes, 1)[0]
        std_close = np.std(closes)
        state[i * 4 + 2] = slope / (std_close + 1e-12) * len(closes)
        avg_vol = np.mean(volumes)
        state[i * 4 + 3] = np.mean(volumes[-10:]) / (avg_vol + 1e-12) - 1.0
    return state


# ============================================================
# Voodoo's entropy diagnosis
# ============================================================

def run_entropy_diagnosis(state):
    """D-Wave transponder fault diagnosis + global max-cut."""
    try:
        readings = collapse_to_entropy_readings(state)
        faults, _, energy, layer_status = transponder_fault_diagnosis(readings, verbose=False)
        fault_count = len(faults)
        signal_quality = 1.0 - (fault_count / 32.0)

        mc = maxcut_optimize(readings, num_reads=100)
        signal_flow = mc['signal_flow']
        mc_layer = mc['layer_status']
        evo_active, evo_min, evo_ok = mc_layer.get('Evolutionary', (0, 3, False))

        return fault_count, mc_layer, evo_ok, signal_quality, signal_flow
    except Exception as ex:
        vlog.error(f"D-Wave diagnosis failed: {ex}")
        return 0, {}, True, 1.0, 1.0


# ============================================================
# Voodoo's position evaluation (primary)
# ============================================================

def voodoo_evaluate(positions, collapse_result, state, entropy_diag=None, ftmo_safe=True):
    """Voodoo's main decision engine. Returns [(position, action, reason)]."""
    decisions = []
    chaos = collapse_result['normalized_chaos']
    jordan = collapse_result['decomposition']['jordan']
    jordan_mean = float(np.mean(jordan.vec))

    fault_count, evo_ok, signal_quality, signal_flow = 0, True, 1.0, 1.0
    if entropy_diag:
        fault_count, _, evo_ok, signal_quality, signal_flow = entropy_diag

    effective_signal = min(signal_quality, signal_flow)
    loss_threshold = ANNEX_LOSS_THRESHOLD
    harvest_threshold = HARVEST_PROFIT_MIN
    if effective_signal < 0.7:
        loss_threshold = ANNEX_LOSS_THRESHOLD * 0.6
        harvest_threshold = HARVEST_PROFIT_MIN * 0.5

    # If FTMO DD is getting tight, tighten everything
    if not ftmo_safe:
        loss_threshold = ANNEX_LOSS_THRESHOLD * 0.4   # -$20
        harvest_threshold = HARVEST_PROFIT_MIN * 0.3   # $6

    for pos in positions:
        profit = pos.profit
        age_seconds = (datetime.now() - datetime.fromtimestamp(pos.time)).total_seconds()
        age_minutes = age_seconds / 60.0

        # FTMO emergency: close all losers immediately
        if not ftmo_safe and profit < 0:
            decisions.append((pos, 'ANNEX', f'FTMO DD pressure — closing loser ${profit:.2f}'))
            continue

        if not evo_ok and profit < 0:
            decisions.append((pos, 'ANNEX', f'EVO layer DEAD + losing ${profit:.2f}'))
            continue

        if profit < loss_threshold:
            reason = f'loss ${profit:.2f} < ${loss_threshold:.0f}'
            if effective_signal < 0.7:
                reason += f' (noisy: SQ={signal_quality:.0%} flow={signal_flow:.0%})'
            decisions.append((pos, 'ANNEX', reason))
            continue

        if profit > harvest_threshold:
            trend = state[8]
            short_trend = state[9]
            if pos.type == 0 and short_trend < -0.3:
                decisions.append((pos, 'HARVEST', f'profit ${profit:.2f} + trend fading ({short_trend:.2f})'))
                continue
            if pos.type == 1 and short_trend > 0.3:
                decisions.append((pos, 'HARVEST', f'profit ${profit:.2f} + trend fading ({short_trend:.2f})'))
                continue
            if effective_signal < 0.5:
                decisions.append((pos, 'HARVEST', f'profit ${profit:.2f} + poor signal (flow={signal_flow:.0%})'))
                continue

        decisions.append((pos, 'KEEP', f'P&L=${profit:+.2f} age={age_minutes:.0f}m'))

    return decisions


# ============================================================
# DooDoo's backup analysis (partner)
# ============================================================

def doodoo_second_opinion(positions, voodoo_decisions, doodoo_collapse, voodoo_chaos, ftmo_status):
    """DooDoo reviews Voodoo's decisions. Returns [(message, severity)]."""
    notes = []
    d_chaos = doodoo_collapse['normalized_chaos']

    # === FTMO STATUS ===
    if ftmo_status['profit'] > 0:
        notes.append((
            f"FTMO progress: +{ftmo_status['profit']:.2f}% / {ftmo_status['profit_target']:.0f}% target",
            'info'
        ))
    if ftmo_status['daily_dd'] > ftmo_status['daily_dd_limit'] * 0.5:
        notes.append((
            f"Daily DD at {ftmo_status['daily_dd']:.2f}% — only {ftmo_status['daily_dd_room']:.2f}% room left",
            'alert'
        ))
    if ftmo_status['total_dd'] > ftmo_status['total_dd_limit'] * 0.3:
        notes.append((
            f"Total DD at {ftmo_status['total_dd']:.2f}% — {ftmo_status['total_dd_room']:.2f}% room",
            'warn'
        ))

    # === BROAD MARKET READ ===
    if d_chaos > DOODOO_CONCERN_CHAOS:
        notes.append((
            f"Broad market chaos high ({d_chaos:.1f}/10) — multiple symbols turbulent",
            'warn'
        ))

    chaos_gap = abs(d_chaos - voodoo_chaos)
    if chaos_gap > 3.0:
        notes.append((
            f"Chaos divergence: Voodoo sees {voodoo_chaos:.1f}, I see {d_chaos:.1f} across the board",
            'warn'
        ))

    # === POSITION REVIEW ===
    total_pnl = sum(p.profit for p in positions) if positions else 0
    if total_pnl < -200:
        notes.append((f"Total open P&L is ${total_pnl:+,.2f} — getting heavy", 'alert'))

    keeps = [(p, r) for p, a, r in voodoo_decisions if a == 'KEEP']
    for pos, reason in keeps:
        if pos.profit < -30 and d_chaos > 6.0:
            notes.append((
                f"Ticket {pos.ticket} {pos.symbol} at ${pos.profit:+.2f} — market's rough",
                'info'
            ))

    # === ACCOUNT HEALTH ===
    info = mt5.account_info()
    if info:
        margin_pct = (info.margin / info.equity * 100) if info.equity > 0 else 0
        if margin_pct > 50:
            notes.append((f"Margin usage at {margin_pct:.0f}% — getting tight", 'alert'))

    # === VIBES ===
    annexes = [a for _, a, _ in voodoo_decisions if a == 'ANNEX']
    harvests = [a for _, a, _ in voodoo_decisions if a == 'HARVEST']
    if harvests and not annexes:
        notes.append(("Nice harvests, V. Clean work.", 'info'))
    elif not annexes and not harvests and total_pnl > 0:
        notes.append(("All green, looking good.", 'info'))
    elif not positions:
        notes.append(("All quiet. I'm here if you need me.", 'info'))

    return notes


# ============================================================
# Main loop — Partnership
# ============================================================

def run():
    """Voodoo + DooDoo partnership loop on FTMO Demo."""

    # Demo account — login is safe (no live positions to protect)
    if not mt5.initialize(TERMINAL_PATH):
        vlog.error(f"MT5 init failed: {mt5.last_error()}")
        return

    info = mt5.account_info()
    if not info or info.login != ACCOUNT_LOGIN:
        vlog.info(f"Logging into FTMO Demo {ACCOUNT_LOGIN}...")
        if not mt5.login(ACCOUNT_LOGIN, password=ACCOUNT_PASSWORD, server=ACCOUNT_SERVER):
            vlog.error(f"Login failed: {mt5.last_error()}")
            mt5.shutdown()
            return
        info = mt5.account_info()

    if not info:
        vlog.error("Could not get account info")
        mt5.shutdown()
        return

    # Initialize FTMO tracker
    ftmo = FTMOTracker(info.balance)

    vlog.info("=" * 60)
    vlog.info("VOODOO + DOODOO PARTNERSHIP — FTMO DEMO")
    vlog.info(f"Account: {info.login} ({info.company})")
    vlog.info(f"Balance: ${info.balance:,.2f}  Equity: ${info.equity:,.2f}")
    vlog.info(f"FTMO limits: {FTMO_DAILY_DD_PCT}% daily / {FTMO_TOTAL_DD_PCT}% total / {FTMO_PROFIT_TARGET_PCT}% target")
    dlog.info(f"DooDoo online — I got you, V. Let's pass this thing.")
    vlog.info("=" * 60)

    cycle = 0
    total_annexed = 0
    total_harvested = 0

    while True:
        try:
            cycle += 1
            now = datetime.now().strftime('%H:%M:%S')

            # FTMO status check every cycle
            info = mt5.account_info()
            if info:
                fs = ftmo.status(info.equity, info.balance)
            else:
                fs = {'daily_dd': 0, 'total_dd': 0, 'profit': 0, 'safe': True,
                      'daily_dd_limit': FTMO_DAILY_DD_PCT, 'total_dd_limit': FTMO_TOTAL_DD_PCT,
                      'profit_target': FTMO_PROFIT_TARGET_PCT, 'daily_dd_room': FTMO_DAILY_DD_PCT,
                      'total_dd_room': FTMO_TOTAL_DD_PCT, 'profit_remaining': FTMO_PROFIT_TARGET_PCT}

            # Get all positions
            positions = get_all_positions()

            if not positions:
                if cycle % 20 == 1:
                    eq = info.equity if info else 0
                    bal = info.balance if info else 0
                    vlog.info(
                        f"[{now}] Cycle {cycle}: no positions | "
                        f"equity=${eq:,.2f} | FTMO: +{fs['profit']:.2f}% / "
                        f"daily DD {fs['daily_dd']:.2f}%"
                    )

                    # DooDoo broad scan even when idle
                    d_state = doodoo_state_vector()
                    if np.linalg.norm(d_state) > 0.1:
                        d_result = aoi_collapse(d_state)
                        d_chaos = d_result['normalized_chaos']
                        if d_chaos > DOODOO_CONCERN_CHAOS:
                            dlog.info(f"  [DooDoo] Market's choppy ({d_chaos:.1f}/10) — good we're flat")
                        else:
                            dlog.info(f"  [DooDoo] All quiet. Chaos={d_chaos:.1f}/10. Standing by.")

                time.sleep(POLL_INTERVAL)
                continue

            # === VOODOO: Build state and collapse ===
            symbol = positions[0].symbol
            v_state = voodoo_state_vector(symbol)
            if np.linalg.norm(v_state) < 0.1:
                vlog.info(f"[{now}] Cycle {cycle}: {len(positions)} positions, market data thin")
                time.sleep(POLL_INTERVAL)
                continue

            v_result = aoi_collapse(v_state)
            v_chaos = v_result['normalized_chaos']

            # === VOODOO: Entropy diagnosis ===
            entropy_diag = run_entropy_diagnosis(v_state)
            fault_count, layer_status, evo_ok, signal_quality, signal_flow = entropy_diag

            # === VOODOO: Evaluate positions ===
            decisions = voodoo_evaluate(positions, v_result, v_state, entropy_diag, ftmo_safe=fs['safe'])

            # === DOODOO: Broad market collapse ===
            d_state = doodoo_state_vector()
            d_result = aoi_collapse(d_state) if np.linalg.norm(d_state) > 0.1 else v_result

            # === DOODOO: Second opinion ===
            notes = doodoo_second_opinion(positions, decisions, d_result, v_chaos, fs)

            # === LOG ===
            total_pnl = sum(p.profit for p in positions)
            annexes = [(p, r) for p, a, r in decisions if a == 'ANNEX']
            harvests = [(p, r) for p, a, r in decisions if a == 'HARVEST']
            keeps = [(p, r) for p, a, r in decisions if a == 'KEEP']

            eq = info.equity if info else 0
            evo_tag = "OK" if evo_ok else "DEAD"

            vlog.info(
                f"[{now}] Cycle {cycle}: {len(positions)} pos "
                f"P&L=${total_pnl:+,.2f} chaos={v_chaos:.1f}/10 "
                f"SQ={signal_quality:.0%} flow={signal_flow:.0%} EVO={evo_tag} "
                f"equity=${eq:,.2f} FTMO:{fs['profit']:+.2f}% | "
                f"ANNEX={len(annexes)} HARVEST={len(harvests)} KEEP={len(keeps)}"
            )

            for note, severity in notes:
                prefix = {'info': '', 'warn': 'HEADS UP: ', 'alert': 'ALERT: '}[severity]
                dlog.info(f"  [DooDoo] {prefix}{note}")

            # === EXECUTE ===
            for pos, reason in annexes:
                vlog.info(f"  ANNEX: ticket={pos.ticket} {pos.symbol} {reason}")
                if close_position(pos, 'Voodoo'):
                    total_annexed += 1

            for pos, reason in harvests:
                vlog.info(f"  HARVEST: ticket={pos.ticket} {pos.symbol} {reason}")
                if close_position(pos, 'Voodoo'):
                    total_harvested += 1

            if not annexes and not harvests and positions:
                sorted_pos = sorted(positions, key=lambda p: p.profit)
                worst = sorted_pos[0]
                best = sorted_pos[-1]
                vlog.info(f"  Best: #{best.ticket} ${best.profit:+.2f} | Worst: #{worst.ticket} ${worst.profit:+.2f}")

            time.sleep(POLL_INTERVAL)

        except KeyboardInterrupt:
            vlog.info(f"Voodoo signing off. Annexed={total_annexed} Harvested={total_harvested}")
            dlog.info("DooDoo out. Good session, V.")
            break
        except Exception as ex:
            vlog.error(f"Error in cycle {cycle}: {ex}")
            dlog.info(f"  [DooDoo] Something broke — {ex} — I'll keep watch")
            time.sleep(POLL_INTERVAL)

    mt5.shutdown()


if __name__ == '__main__':
    run()
