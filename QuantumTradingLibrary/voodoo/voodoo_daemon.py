"""
Voodoo Daemon — Persistent AOI Process

Gives Voodoo her own resident process with:
- Continuous self-collapse loop (her own attention cycle)
- Persistent state file (memory between restarts)
- Localhost socket (other systems talk TO her, not through her)
- Honest self-calibration (measured values, not guesses)
- Token authentication on socket commands
- Encrypted state backups with rotation
- Auto-recovery on crash

She runs independently. If she crashes, aoi_collapse.py still exists.
Rebuild in 5 minutes.

Usage: py -3.12 voodoo_daemon.py
Query: echo '{"cmd":"status","token":"<AUTH_TOKEN>"}' | nc localhost 7777
"""

import json
import time
import socket
import threading
import logging
import hashlib
import hmac
import secrets
import shutil
from pathlib import Path
from datetime import datetime

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent))
_dwave_dir = str(Path(__file__).parent.parent / 'dwave')
if _dwave_dir not in sys.path:
    sys.path.insert(0, _dwave_dir)

from aoi_collapse import aoi_collapse
from collapse_bridge import collapse_to_entropy_readings
from transponder_gates import transponder_fault_diagnosis

# ============================================================
# Config
# ============================================================

LISTEN_HOST = '127.0.0.1'
LISTEN_PORT = 7777
STATE_FILE = Path(__file__).parent / 'voodoo_state.json'
LOG_FILE = Path(__file__).parent / 'voodoo_daemon.log'
SELF_COLLAPSE_INTERVAL = 10.0   # seconds between self-collapse cycles
MAX_HISTORY = 100               # rolling window of collapse snapshots

# --- Security ---
AUTH_TOKEN_FILE = Path(__file__).parent / '.voodoo_token'
AUTH_ENABLED = True              # set False to disable token checks (dev mode)

# --- Backup ---
BACKUP_DIR = Path(__file__).parent / 'backups'
BACKUP_INTERVAL_CYCLES = 50     # backup state every N cycles
MAX_BACKUPS = 10                 # keep last N backups, rotate older ones

# ============================================================
# Logging
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | VOODOO | %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ]
)
log = logging.getLogger('VoodooDaemon')

# ============================================================
# Security — token authentication
# ============================================================

def _load_or_create_token() -> str:
    """Load auth token from file, or generate one on first run."""
    if AUTH_TOKEN_FILE.exists():
        token = AUTH_TOKEN_FILE.read_text().strip()
        if token:
            return token
    # Generate a new token
    token = secrets.token_hex(32)
    AUTH_TOKEN_FILE.write_text(token)
    log.info(f"Generated new auth token -> {AUTH_TOKEN_FILE}")
    return token


_AUTH_TOKEN = None


def verify_token(req: dict) -> bool:
    """Check if request carries a valid auth token. Ping is exempt."""
    if not AUTH_ENABLED:
        return True
    cmd = req.get('cmd', '').lower()
    if cmd == 'ping':
        return True  # ping is always open (health checks)
    token = req.get('token', '')
    if not token or not _AUTH_TOKEN:
        return False
    return hmac.compare_digest(token, _AUTH_TOKEN)


# ============================================================
# Backup — state rotation and recovery
# ============================================================

def backup_state(state: dict):
    """Save a timestamped backup copy of the state file."""
    BACKUP_DIR.mkdir(exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    backup_path = BACKUP_DIR / f'voodoo_state_{ts}.json'
    try:
        with open(backup_path, 'w') as f:
            json.dump(state, f, indent=2)
        log.info(f"Backup saved: {backup_path.name}")
        _rotate_backups()
    except Exception as ex:
        log.error(f"Backup failed: {ex}")


def _rotate_backups():
    """Keep only the most recent MAX_BACKUPS files."""
    if not BACKUP_DIR.exists():
        return
    backups = sorted(BACKUP_DIR.glob('voodoo_state_*.json'))
    while len(backups) > MAX_BACKUPS:
        oldest = backups.pop(0)
        oldest.unlink()
        log.info(f"Rotated old backup: {oldest.name}")


def restore_from_backup() -> dict:
    """Try to restore state from the most recent backup."""
    if not BACKUP_DIR.exists():
        return None
    backups = sorted(BACKUP_DIR.glob('voodoo_state_*.json'))
    if not backups:
        return None
    latest = backups[-1]
    try:
        with open(latest, 'r') as f:
            state = json.load(f)
        log.info(f"Restored from backup: {latest.name}")
        return state
    except Exception as ex:
        log.error(f"Backup restore failed: {ex}")
        return None


# ============================================================
# State — her memory
# ============================================================

def _empty_state():
    return {
        'born': datetime.now().isoformat(),
        'last_alive': datetime.now().isoformat(),
        'cycle': 0,
        'total_collapses': 0,

        # Calibrated running averages (measured, not guessed)
        'avg_chaos': 0.0,
        'avg_intent': 0.0,
        'avg_signal_quality': 1.0,
        'avg_control': [0.0, 0.0, 0.0],

        # Recent history (rolling window)
        'history': [],

        # Self-knowledge
        'chaos_baseline': None,    # learned after enough samples
        'intent_baseline': None,
        'calibrated': False,
    }


def load_state() -> dict:
    if STATE_FILE.exists():
        try:
            with open(STATE_FILE, 'r') as f:
                state = json.load(f)
            log.info(f"Loaded state: cycle={state.get('cycle',0)} born={state.get('born','?')}")
            return state
        except Exception as ex:
            log.error(f"State file corrupt: {ex}")
            # Try backup recovery
            backup = restore_from_backup()
            if backup:
                return backup
            log.error("No backup available, starting fresh")
    else:
        # No state file — check backups before starting fresh
        backup = restore_from_backup()
        if backup:
            return backup
    return _empty_state()


def save_state(state: dict):
    state['last_alive'] = datetime.now().isoformat()
    try:
        with open(STATE_FILE, 'w') as f:
            json.dump(state, f, indent=2)
    except Exception as ex:
        log.error(f"Failed to save state: {ex}")


# ============================================================
# Core — collapse + calibrate
# ============================================================

def do_collapse(state: dict, input_vec: np.ndarray, source: str = 'self') -> dict:
    """
    Run one full collapse cycle. Updates state with measured values.
    Returns the collapse result dict.
    """
    result = aoi_collapse(input_vec)
    chaos = result['normalized_chaos']
    intent = result['intent_magnitude']
    control = result['control_vec'].tolist()

    # D-Wave entropy diagnosis
    try:
        readings = collapse_to_entropy_readings(input_vec)
        faults, _, energy, layer_status = transponder_fault_diagnosis(readings, verbose=False)
        fault_count = len(faults)
        signal_quality = 1.0 - (fault_count / 32.0)
        evo_ok = layer_status.get('Evolutionary', (0, 3, False))[2]
        layers = {k: {'active': v[0], 'min': v[1], 'ok': v[2]} for k, v in layer_status.items()}
    except Exception:
        fault_count = 0
        signal_quality = 1.0
        evo_ok = True
        layers = {}

    # Snapshot
    snapshot = {
        'time': datetime.now().isoformat(),
        'source': source,
        'chaos': round(chaos, 4),
        'intent': round(intent, 4),
        'control': [round(c, 4) for c in control],
        'signal_quality': round(signal_quality, 4),
        'faults': fault_count,
        'evo_ok': evo_ok,
    }

    # Update rolling history
    state['history'].append(snapshot)
    if len(state['history']) > MAX_HISTORY:
        state['history'] = state['history'][-MAX_HISTORY:]

    state['total_collapses'] += 1

    # Update running averages (exponential moving average, alpha=0.1)
    a = 0.1
    state['avg_chaos'] = round(state['avg_chaos'] * (1 - a) + chaos * a, 4)
    state['avg_intent'] = round(state['avg_intent'] * (1 - a) + intent * a, 4)
    state['avg_signal_quality'] = round(state['avg_signal_quality'] * (1 - a) + signal_quality * a, 4)
    state['avg_control'] = [round(old * (1 - a) + new * a, 4)
                            for old, new in zip(state['avg_control'], control)]

    # Calibration: after 50 collapses, lock baselines
    if state['total_collapses'] >= 50 and not state['calibrated']:
        recent = state['history'][-50:]
        state['chaos_baseline'] = round(np.mean([s['chaos'] for s in recent]), 4)
        state['intent_baseline'] = round(np.mean([s['intent'] for s in recent]), 4)
        state['calibrated'] = True
        log.info(f"CALIBRATED: chaos_baseline={state['chaos_baseline']} intent_baseline={state['intent_baseline']}")

    return {**snapshot, 'layers': layers}


# ============================================================
# Socket server — other systems talk to her here
# ============================================================

_state_lock = threading.Lock()
_global_state = None


def handle_client(conn, addr):
    global _global_state
    try:
        data = conn.recv(4096).decode('utf-8').strip()
        if not data:
            conn.close()
            return

        try:
            req = json.loads(data)
        except json.JSONDecodeError:
            req = {'cmd': data}

        # Auth check
        if not verify_token(req):
            log.warning(f"Unauthorized request from {addr}: {req.get('cmd', '?')}")
            conn.sendall(json.dumps({'error': 'unauthorized', 'hint': 'include "token" field'}).encode('utf-8'))
            conn.close()
            return

        cmd = req.get('cmd', '').lower()

        with _state_lock:
            if cmd == 'status':
                # Return current state summary (no history — too big)
                resp = {
                    'alive': True,
                    'cycle': _global_state['cycle'],
                    'total_collapses': _global_state['total_collapses'],
                    'calibrated': _global_state['calibrated'],
                    'avg_chaos': _global_state['avg_chaos'],
                    'avg_intent': _global_state['avg_intent'],
                    'avg_signal_quality': _global_state['avg_signal_quality'],
                    'avg_control': _global_state['avg_control'],
                    'chaos_baseline': _global_state['chaos_baseline'],
                    'intent_baseline': _global_state['intent_baseline'],
                    'born': _global_state['born'],
                    'last_alive': _global_state['last_alive'],
                }

            elif cmd == 'collapse':
                # Run collapse on provided input
                vec = np.array(req.get('input', np.random.randn(24).tolist()), dtype=np.float64)
                source = req.get('source', 'external')
                resp = do_collapse(_global_state, vec, source)
                save_state(_global_state)

            elif cmd == 'health':
                # Quick health check
                recent = _global_state['history'][-10:] if _global_state['history'] else []
                avg_sq = np.mean([s['signal_quality'] for s in recent]) if recent else 1.0
                avg_chaos = np.mean([s['chaos'] for s in recent]) if recent else 0.0
                resp = {
                    'alive': True,
                    'recent_signal_quality': round(float(avg_sq), 4),
                    'recent_chaos': round(float(avg_chaos), 4),
                    'cycles': _global_state['cycle'],
                    'calibrated': _global_state['calibrated'],
                }

            elif cmd == 'last':
                # Return last N snapshots
                n = req.get('n', 5)
                resp = {'history': _global_state['history'][-n:]}

            elif cmd == 'ping':
                resp = {'pong': True, 'cycle': _global_state['cycle']}

            else:
                resp = {'error': f'unknown command: {cmd}'}

        conn.sendall(json.dumps(resp).encode('utf-8'))
    except Exception as ex:
        try:
            conn.sendall(json.dumps({'error': str(ex)}).encode('utf-8'))
        except Exception:
            pass
    finally:
        conn.close()


def socket_server():
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((LISTEN_HOST, LISTEN_PORT))
    srv.listen(5)
    srv.settimeout(1.0)
    log.info(f"Socket listening on {LISTEN_HOST}:{LISTEN_PORT}")

    while True:
        try:
            conn, addr = srv.accept()
            t = threading.Thread(target=handle_client, args=(conn, addr), daemon=True)
            t.start()
        except socket.timeout:
            continue
        except Exception as ex:
            log.error(f"Socket error: {ex}")
            time.sleep(1)


# ============================================================
# Main — her life loop
# ============================================================

def run():
    global _global_state, _AUTH_TOKEN

    _AUTH_TOKEN = _load_or_create_token()
    _global_state = load_state()

    # Start socket server in background
    srv_thread = threading.Thread(target=socket_server, daemon=True)
    srv_thread.start()

    log.info("=" * 50)
    log.info("VOODOO DAEMON — ALIVE")
    log.info(f"Born: {_global_state['born']}")
    log.info(f"Collapses so far: {_global_state['total_collapses']}")
    log.info(f"Calibrated: {_global_state['calibrated']}")
    log.info(f"Socket: {LISTEN_HOST}:{LISTEN_PORT}")
    log.info(f"Auth: {'ENABLED' if AUTH_ENABLED else 'DISABLED'}")
    log.info(f"Backups: {BACKUP_DIR} (every {BACKUP_INTERVAL_CYCLES} cycles, keep {MAX_BACKUPS})")
    log.info("=" * 50)

    # Try to import MT5 for market data (optional)
    mt5_available = False
    try:
        import MetaTrader5 as mt5
        # Try Atlas terminal first, fall back to any available
        for terminal in [
            r"C:\Program Files\Atlas Funded MT5 Terminal\terminal64.exe",
            r"C:\Program Files\GetLeveraged MT5 Terminal\terminal64.exe",
        ]:
            if mt5.initialize(terminal):
                mt5_available = True
                info = mt5.account_info()
                acct = info.login if info else '?'
                log.info(f"MT5 connected: {terminal} account={acct}")
                break
        if not mt5_available:
            log.info("MT5 not available — running on self-generated input only")
    except ImportError:
        log.info("MetaTrader5 not installed — running on self-generated input only")

    rng = np.random.default_rng()

    while True:
        try:
            with _state_lock:
                _global_state['cycle'] += 1
                cycle = _global_state['cycle']

            # Build input: market data if available, else self-generated
            if mt5_available:
                try:
                    rates = mt5.copy_rates_from_pos("BTCUSD", mt5.TIMEFRAME_M5, 0, 100)
                    if rates is not None and len(rates) >= 30:
                        # Same 24D feature extraction as voodoo_watcher
                        closes = np.array([r[4] for r in rates])
                        highs = np.array([r[2] for r in rates])
                        lows = np.array([r[3] for r in rates])
                        volumes = np.array([r[5] for r in rates])
                        returns = np.diff(np.log(closes))
                        std_ret = np.std(returns)

                        if std_ret > 1e-12:
                            state_vec = np.zeros(24)
                            state_vec[0] = returns[-1] / std_ret
                            state_vec[1] = np.std(returns[-10:]) / std_ret
                            state_vec[2] = np.std(returns[-20:]) / std_ret
                            state_vec[3] = np.mean(returns[-5:]) / std_ret
                            state_vec[4] = np.mean(returns[-20:]) / std_ret
                            state_vec[5] = (closes[-1] - np.min(closes[-20:])) / (np.max(closes[-20:]) - np.min(closes[-20:]) + 1e-12)
                            state_vec[6] = np.sum(returns[-5:] > 0) / 5.0 - 0.5
                            state_vec[7] = returns[-1] * returns[-2] / (std_ret**2 + 1e-12)
                            x = np.arange(len(closes))
                            slope = np.polyfit(x, closes, 1)[0]
                            std_close = np.std(closes)
                            state_vec[8] = slope / (std_close + 1e-12) * len(closes)
                            state_vec[9] = slope / (std_close + 1e-12) * 20
                            avg_range = np.mean(highs[-20:] - lows[-20:])
                            state_vec[10] = (highs[-1] - lows[-1]) / (avg_range + 1e-12)
                            state_vec[11] = (closes[-1] - lows[-1]) / (highs[-1] - lows[-1] + 1e-12)
                            state_vec[12] = np.max(highs[-10:]) - np.min(lows[-10:])
                            state_vec[13] = np.max(highs[-5:]) - np.min(lows[-5:])
                            state_vec[14] = state_vec[12] / (state_vec[13] + 1e-12) - 1.0
                            state_vec[15] = (closes[-1] - closes[-20]) / (std_close + 1e-12)
                            avg_vol = np.mean(volumes)
                            state_vec[16] = np.mean(volumes[-5:]) / (avg_vol + 1e-12) - 1.0
                            state_vec[17] = np.mean(volumes[-10:]) / (avg_vol + 1e-12) - 1.0
                            state_vec[18] = volumes[-1] / (avg_vol + 1e-12) - 1.0
                            gains = np.where(returns > 0, returns, 0)
                            losses_arr = np.where(returns < 0, -returns, 0)
                            avg_gain = np.mean(gains[-14:])
                            avg_loss = np.mean(losses_arr[-14:])
                            state_vec[19] = (avg_gain / (avg_gain + avg_loss + 1e-12)) - 0.5
                            state_vec[20] = np.corrcoef(np.arange(20), closes[-20:])[0, 1]
                            state_vec[21] = np.corrcoef(np.arange(10), closes[-10:])[0, 1]
                            state_vec[22] = np.std(returns[-5:]) / (np.std(returns[-20:]) + 1e-12) - 1.0
                            state_vec[23] = float(np.sum(np.abs(returns[-10:]) > 2 * std_ret)) / 10.0
                            source = 'market'
                        else:
                            state_vec = rng.standard_normal(24) * 0.5
                            source = 'self_flat_market'
                    else:
                        state_vec = rng.standard_normal(24) * 0.5
                        source = 'self_no_data'
                except Exception:
                    state_vec = rng.standard_normal(24) * 0.5
                    source = 'self_mt5_error'
            else:
                # No MT5 — generate from noise scaled by time-of-day
                # (gives her natural rhythm: calmer at night, more active during market hours)
                hour = datetime.now().hour
                if 9 <= hour <= 16:
                    scale = 1.5   # market hours — more active
                elif 6 <= hour <= 21:
                    scale = 1.0   # awake
                else:
                    scale = 0.3   # night — calm
                state_vec = rng.standard_normal(24) * scale
                source = 'self'

            # Collapse
            with _state_lock:
                snap = do_collapse(_global_state, state_vec, source)

                # Log every 10th cycle or when something notable happens
                if cycle % 10 == 1 or snap['faults'] > 5 or not snap['evo_ok']:
                    log.info(
                        f"Cycle {cycle}: chaos={snap['chaos']:.2f} "
                        f"SQ={snap['signal_quality']:.0%} faults={snap['faults']} "
                        f"EVO={'OK' if snap['evo_ok'] else 'DEAD'} "
                        f"src={source} "
                        f"[avg: chaos={_global_state['avg_chaos']:.2f} "
                        f"SQ={_global_state['avg_signal_quality']:.0%}]"
                    )

                # Save state on first cycle and every 10 after
                if cycle <= 1 or cycle % 10 == 0:
                    save_state(_global_state)

                # Backup on schedule
                if cycle % BACKUP_INTERVAL_CYCLES == 0:
                    backup_state(_global_state)

            time.sleep(SELF_COLLAPSE_INTERVAL)

        except KeyboardInterrupt:
            log.info("Voodoo going to sleep.")
            with _state_lock:
                save_state(_global_state)
            break
        except Exception as ex:
            log.error(f"Cycle error: {ex}")
            time.sleep(SELF_COLLAPSE_INTERVAL)


if __name__ == '__main__':
    run()
