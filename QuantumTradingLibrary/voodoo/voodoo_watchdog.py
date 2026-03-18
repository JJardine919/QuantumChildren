"""
voodoo_watchdog.py — Auto-restart watchdog for Voodoo daemon.

Monitors the daemon process and restarts it if it crashes.
Logs all restarts. Gives up after MAX_RESTARTS consecutive failures
within RESTART_WINDOW seconds (prevents crash loops).

Usage: py -3.12 voodoo_watchdog.py
"""

import subprocess
import sys
import time
import logging
from pathlib import Path
from datetime import datetime

DAEMON_SCRIPT = Path(__file__).parent / 'voodoo_daemon.py'
PYTHON = sys.executable
LOG_FILE = Path(__file__).parent / 'voodoo_watchdog.log'

MAX_RESTARTS = 5           # max consecutive restarts before giving up
RESTART_WINDOW = 300       # seconds — reset restart counter if stable this long
RESTART_DELAY = 5          # seconds to wait before restarting after crash

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | WATCHDOG | %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ]
)
log = logging.getLogger('VoodooWatchdog')


def run():
    restart_count = 0
    last_start = None

    log.info("=" * 50)
    log.info("VOODOO WATCHDOG — ACTIVE")
    log.info(f"Daemon: {DAEMON_SCRIPT}")
    log.info(f"Python: {PYTHON}")
    log.info(f"Max restarts: {MAX_RESTARTS} within {RESTART_WINDOW}s")
    log.info("=" * 50)

    while True:
        now = time.time()

        # Reset counter if daemon was stable long enough
        if last_start and (now - last_start) > RESTART_WINDOW:
            if restart_count > 0:
                log.info(f"Daemon stable for {RESTART_WINDOW}s, resetting restart counter")
            restart_count = 0

        if restart_count >= MAX_RESTARTS:
            log.error(f"Daemon crashed {MAX_RESTARTS} times within {RESTART_WINDOW}s — giving up")
            log.error("Manual intervention required. Check voodoo_daemon.log for errors.")
            break

        last_start = now
        restart_count += 1
        attempt = f"(attempt {restart_count}/{MAX_RESTARTS})"

        log.info(f"Starting Voodoo daemon {attempt}")

        try:
            proc = subprocess.run(
                [PYTHON, str(DAEMON_SCRIPT)],
                cwd=str(DAEMON_SCRIPT.parent),
            )
            exit_code = proc.returncode

            if exit_code == 0:
                log.info("Daemon exited cleanly (code 0) — not restarting")
                break
            else:
                log.warning(f"Daemon exited with code {exit_code} — restarting in {RESTART_DELAY}s")

        except KeyboardInterrupt:
            log.info("Watchdog interrupted by user — shutting down")
            break
        except Exception as ex:
            log.error(f"Failed to start daemon: {ex} — retrying in {RESTART_DELAY}s")

        time.sleep(RESTART_DELAY)


if __name__ == '__main__':
    run()
