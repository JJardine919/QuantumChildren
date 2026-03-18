"""
Voodoo Genesis — Live Runner for FTMO Demo

The main loop that connects VoodooGenesis to MT5:
1. Fetch 256 M5 bars for BTCUSD
2. Perceive (transponders + collapse + energy)
3. Decide (via Nemotron)
4. Execute if confident enough
5. Check closed trades, feed RL
6. Sleep until next bar

Account: FTMO Demo (safe to test, free to reset)
Symbol: BTCUSD M5
SL: $1.00 max (from MASTER_CONFIG.json via config_loader.py)

Usage: .venv312_gpu\\Scripts\\python.exe voodoo\\genesis_live.py
"""

import sys
import time
import json
import logging
import numpy as np
from pathlib import Path
from datetime import datetime

# Ensure import paths
_this_dir = Path(__file__).parent
_qtl_dir = _this_dir.parent
_dwave_dir = _qtl_dir / 'dwave'

for p in [str(_this_dir), str(_qtl_dir), str(_dwave_dir)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from genesis_core import VoodooGenesis, MAX_LOSS_DOLLARS, INITIAL_SL_DOLLARS, TP_MULTIPLIER
from genesis_rl import GenesisRL

# Logging
log_path = _this_dir / "genesis_live.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | GENESIS | %(message)s",
    handlers=[logging.FileHandler(log_path), logging.StreamHandler()],
)
log = logging.getLogger("GenesisLive")

# ============================================================
# Account Config — FTMO Demo ONLY
# ============================================================

ACCOUNT_KEY = "FTMO_DEMO"

# Load from MASTER_CONFIG
_config_path = _qtl_dir / "MASTER_CONFIG.json"
try:
    with open(_config_path) as f:
        _master = json.load(f)
except Exception:
    _master = {}

_acct = _master.get("ACCOUNTS", {}).get(ACCOUNT_KEY, {})
TRADE_ACCOUNT = _acct.get("account", 0)
TRADE_TERMINAL = _acct.get("terminal_path", "")
TRADE_MAGIC = _acct.get("magic", 151300)
TRADE_SYMBOLS = _acct.get("symbols", ["BTCUSD"])

# Trading parameters
SYMBOL = "BTCUSD"
TIMEFRAME_M5 = 5  # Will be mapped to mt5.TIMEFRAME_M5
BAR_COUNT = 256
SLEEP_SECONDS = 300  # 5 minutes = M5 bar

# Confidence threshold from config
from config_loader import CONFIDENCE_THRESHOLD


# ============================================================
# MT5 Helpers
# ============================================================

def init_mt5():
    """Initialize MT5 connection to FTMO Demo terminal."""
    import MetaTrader5 as mt5

    if not mt5.initialize(path=TRADE_TERMINAL):
        log.error("MT5 init failed: %s", mt5.last_error())
        return False

    info = mt5.account_info()
    if info is None:
        log.error("No account info — MT5 not connected")
        return False

    log.info("MT5 connected: account=%d balance=$%.2f server=%s",
             info.login, info.balance, info.server)

    if info.login != TRADE_ACCOUNT:
        log.warning("Account mismatch! Expected %d, got %d", TRADE_ACCOUNT, info.login)

    return True


def fetch_bars(symbol: str, count: int) -> dict:
    """Fetch M5 bars and return as dict with close/volume arrays."""
    import MetaTrader5 as mt5

    rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M5, 0, count)
    if rates is None or len(rates) == 0:
        log.warning("No bars returned for %s", symbol)
        return {'close': [], 'volume': []}

    closes = [float(r['close']) for r in rates]
    volumes = [float(r['tick_volume']) for r in rates]

    return {'close': closes, 'volume': volumes}


def execute_trade(decision: dict, symbol: str = SYMBOL):
    """
    Execute a trade on MT5 based on the decision.

    SL = $1.00 max (sacred). TP = SL * TP_MULTIPLIER.
    Lot size calculated from dollar risk and point value.
    """
    import MetaTrader5 as mt5

    direction = decision['direction']
    if direction not in ('BUY', 'SELL'):
        return None

    info = mt5.symbol_info(symbol)
    if info is None:
        log.error("Symbol %s not found", symbol)
        return None

    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        log.error("No tick for %s", symbol)
        return None

    point = info.point
    trade_contract_size = info.trade_contract_size

    # Calculate SL in points from dollar risk
    # For BTCUSD: 1 lot = 1 BTC, point = 0.01
    # $1.00 risk = SL_points * point_value_per_lot * lot_size
    # We'll use minimum lot and check the risk
    min_lot = info.volume_min
    step = info.volume_step

    # Point value per lot = trade_contract_size * point
    point_value = trade_contract_size * point

    # SL in points for $1.00 risk at min lot
    if point_value * min_lot > 0:
        sl_points = INITIAL_SL_DOLLARS / (point_value * min_lot)
    else:
        log.error("Cannot calculate SL — zero point value")
        return None

    # TP = SL * multiplier
    tp_points = sl_points * TP_MULTIPLIER

    if direction == 'BUY':
        price = tick.ask
        sl_price = price - sl_points * point
        tp_price = price + tp_points * point
        order_type = mt5.ORDER_TYPE_BUY
    else:
        price = tick.bid
        sl_price = price + sl_points * point
        tp_price = price - tp_points * point
        order_type = mt5.ORDER_TYPE_SELL

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": min_lot,
        "type": order_type,
        "price": price,
        "sl": round(sl_price, info.digits),
        "tp": round(tp_price, info.digits),
        "magic": TRADE_MAGIC,
        "comment": f"Genesis {direction} c={decision['confidence']:.2f}",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }

    result = mt5.order_send(request)
    if result is None:
        log.error("Order send returned None")
        return None

    if result.retcode != mt5.TRADE_RETCODE_DONE:
        log.error("Order failed: retcode=%d comment=%s", result.retcode, result.comment)
        return None

    log.info("TRADE EXECUTED: %s %s lot=%.2f @ %.2f SL=%.2f TP=%.2f ticket=%d",
             direction, symbol, min_lot, price, sl_price, tp_price, result.order)

    return {
        'ticket': result.order,
        'direction': direction,
        'price': price,
        'sl': sl_price,
        'tp': tp_price,
        'lot': min_lot,
        'confidence': decision['confidence'],
        'timestamp': time.time(),
    }


def check_closed_trades(open_tickets: dict) -> list:
    """
    Check if any tracked trades have closed.

    Returns list of closed trade dicts with P&L.
    """
    import MetaTrader5 as mt5

    closed = []
    still_open = {}

    positions = mt5.positions_get(symbol=SYMBOL)
    open_ticket_set = set()
    if positions:
        for pos in positions:
            if pos.magic == TRADE_MAGIC:
                open_ticket_set.add(pos.ticket)

    for ticket, trade_info in open_tickets.items():
        if ticket not in open_ticket_set:
            # Trade closed — get the result from history
            deals = mt5.history_deals_get(position=ticket)
            pnl = 0.0
            if deals:
                for deal in deals:
                    pnl += deal.profit + deal.commission + deal.swap

            closed.append({
                'ticket': ticket,
                'direction': trade_info['direction'],
                'confidence': trade_info['confidence'],
                'pnl': pnl,
                'perception': trade_info.get('perception', {}),
                'decision': trade_info.get('decision', {}),
            })
            log.info("TRADE CLOSED: ticket=%d %s pnl=$%.2f",
                     ticket, trade_info['direction'], pnl)
        else:
            still_open[ticket] = trade_info

    return closed, still_open


# ============================================================
# Main Loop
# ============================================================

def main():
    log.info("=" * 60)
    log.info("  VOODOO GENESIS — Live Runner")
    log.info("  Account: %s (%d)", ACCOUNT_KEY, TRADE_ACCOUNT)
    log.info("  Symbol: %s M5", SYMBOL)
    log.info("  SL: $%.2f (sacred)", MAX_LOSS_DOLLARS)
    log.info("  Confidence threshold: %.2f", CONFIDENCE_THRESHOLD)
    log.info("=" * 60)

    if not init_mt5():
        log.error("Failed to connect to MT5. Exiting.")
        return

    genesis = VoodooGenesis()
    rl = GenesisRL()
    open_tickets = {}  # ticket -> trade_info
    cycle = 0

    log.info("Genesis initialized. Entering main loop...")

    try:
        while True:
            cycle += 1
            now = datetime.utcnow().strftime("%H:%M:%S")
            log.info("--- Cycle %d [%s UTC] ---", cycle, now)

            # 1. Fetch bars
            market_data = fetch_bars(SYMBOL, BAR_COUNT)
            if not market_data['close']:
                log.warning("No market data — sleeping")
                time.sleep(60)
                continue

            # 2. Perceive
            perception = genesis.perceive(market_data)
            chaos = perception['collapse']['normalized_chaos']
            intent = perception['collapse']['intent_magnitude']
            faults = perception['fault_count']
            atp = perception['energy']['atp_level']
            mode = perception['operating_mode']
            log.info("Perception: chaos=%.2f intent=%.4f faults=%d ATP=%.2f mode=%s",
                     chaos, intent, faults, atp, mode)

            # 3. Passive energy recovery
            genesis.energy.passive_recovery()

            # 4. Decide (via Nemotron)
            decision = genesis.decide(perception)
            log.info("Decision: %s conf=%.2f execute=%s reason=%s",
                     decision['direction'], decision['confidence'],
                     decision['execute'], decision.get('reasoning', '')[:80])

            # 5. Execute if confident enough and no open position
            if decision['execute'] and not open_tickets:
                trade = execute_trade(decision, SYMBOL)
                if trade:
                    trade['perception'] = perception
                    trade['decision'] = decision
                    open_tickets[trade['ticket']] = trade
            elif open_tickets:
                log.info("Already have %d open position(s) — skipping", len(open_tickets))

            # 6. Check closed trades, feed RL
            if open_tickets:
                closed, open_tickets = check_closed_trades(open_tickets)
                for trade in closed:
                    pnl = trade['pnl']
                    rl.record(
                        trade.get('perception', {}),
                        trade.get('decision', {}),
                        {'pnl': pnl},
                    )
                    genesis.energy.regenerate(pnl)
                    genesis.record_outcome(
                        trade['direction'], trade['confidence'], pnl
                    )

            # 7. RL adaptation check
            if rl.should_adapt():
                log.info("RL adaptation triggered — generating training context")
                training_prompt = rl.generate_training_prompt()
                log.info("Training context length: %d chars", len(training_prompt))

            # 8. Log stats periodically
            if cycle % 12 == 0:  # Every hour (12 x 5min)
                stats = rl.get_stats()
                log.info("RL Stats: %s", stats)
                log.info("Genesis: %s", genesis.status())

            # 9. Sleep until next bar
            log.info("Sleeping %ds until next M5 bar...", SLEEP_SECONDS)
            time.sleep(SLEEP_SECONDS)

    except KeyboardInterrupt:
        log.info("Shutdown requested. Cleaning up...")
    finally:
        import MetaTrader5 as mt5
        mt5.shutdown()
        log.info("MT5 disconnected. Genesis terminated.")

        # Print final stats
        stats = rl.get_stats()
        if stats['total'] > 0:
            log.info("Final RL Stats: %s", stats)


if __name__ == '__main__':
    main()
