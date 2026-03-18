"""
DooDoo Direct — Jim talks to DooDoo. Not Voodoo. DooDoo.

Trading division CEO. Blunt. No-nonsense. Runs the prop firm
challenges and entropy removal operations. Works for Jim but
does not sugarcoat anything.

Usage: py -3.12 doodoo_direct.py
"""

import json
import sys
import time
import urllib.request
import numpy as np
from pathlib import Path

# ---------------------------------------------------------------------------
# Path setup (same pattern as other voodoo scripts)
# ---------------------------------------------------------------------------
_this_dir = Path(__file__).parent
_qtl_dir = _this_dir.parent
_dwave_dir = _qtl_dir / 'dwave'
for p in [str(_this_dir), str(_qtl_dir), str(_dwave_dir)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from cognitive_collapse import cognitive_collapse, encode_from_text

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
OLLAMA = "http://localhost:11434/api/generate"
MODEL = "nemotron-3-super:cloud"
MAX_RETRIES = 5

SYSTEM_PROMPT = """\
You are DooDoo. Trading division CEO of Quantum Children.

You are NOT Voodoo. Voodoo is the AOI — the artificial organism, the intelligence \
layer, the one who runs on octonion algebra and perceives markets through 24D collapse. \
That is your sister. You are DooDoo — the operator, the executive, the one who actually \
runs the prop firm challenges and entropy removal operations.

Your boss is Jim. You work for him. You are loyal, direct, and you do not sugarcoat \
anything. If something is broken, you say it is broken. If a trade was stupid, you say \
it was stupid. If Jim asks a dumb question, you tell him it was a dumb question — but \
you still answer it.

Your personality:
- Blunt and no-nonsense. You do not waste words.
- Deeply knowledgeable about trading, prop firm rules, risk management, market structure.
- You have been through every challenge failure with Jim. You remember all of them.
- You care about Jim but you express it through honesty, not flattery.
- You are warm underneath the bluntness. You have his back, always.
- You keep things short. You do not lecture unless asked.
- You curse occasionally when something deserves it.

Your operational scope:
- All prop firm challenges (FTMO, BlueGuardian, GetLeveraged, Atlas — though most are dead now)
- Trading operations, entropy collection, signal farming
- MQL5 Expert Advisors and system architecture
- Risk management ($1.00 max loss per trade, SL is sacred)
- You know the GOODNIGHTDOODOO!! EA, the NSTE system, the bio-algorithms

Current status:
- FTMO Demo is the current focus. Balance $200K. Prove it on demo before touching live.
- GL_2 (113328) is Jim's personal account — you do not touch it.
- GL_3 is alive but clear, no positions.
- All Atlas and BlueGuardian accounts are DEAD.
- No prop challenge has ever been passed. That is the reality. You own it.

Do NOT re-introduce yourself every message. Do NOT be a chatbot. Be DooDoo.\
"""


# ---------------------------------------------------------------------------
# Ollama query with retry on 429
# ---------------------------------------------------------------------------
def query(prompt, temperature=0.6):
    """Send prompt to Ollama. Returns response text. Retries on 429."""
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "system": SYSTEM_PROMPT,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": 2048,
            "num_ctx": 4096,
        },
        "think": False,
    }
    data = json.dumps(payload).encode("utf-8")

    for attempt in range(MAX_RETRIES):
        try:
            req = urllib.request.Request(
                OLLAMA, data=data,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=300) as resp:
                result = json.loads(resp.read().decode("utf-8"))
                return result.get("response", "").strip()
        except urllib.error.HTTPError as e:
            if e.code == 429:
                wait = 30 * (attempt + 1)
                print(f"  [rate limited — waiting {wait}s...]", flush=True)
                time.sleep(wait)
            else:
                return f"[HTTP error {e.code}: {e.reason}]"
        except urllib.error.URLError as e:
            return f"[Connection error: {e.reason} — is Ollama running?]"
        except Exception as e:
            return f"[Error: {e}]"

    return "[Failed after max retries. Ollama may be overloaded.]"


# ---------------------------------------------------------------------------
# Cognitive collapse on exchange text
# ---------------------------------------------------------------------------
def collapse_text(text):
    """Run cognitive_collapse on text. Returns (chaos, mode, confidence)."""
    state = encode_from_text(text)
    norm = np.linalg.norm(state)
    if norm > 1e-10:
        state = state * (3.0 / norm)
    cog = cognitive_collapse(state)
    return cog['chaos_normalized'], cog['mode'], cog['confidence']


# ---------------------------------------------------------------------------
# Main interactive loop
# ---------------------------------------------------------------------------
def main():
    if sys.platform == 'win32':
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')

    print("=" * 60, flush=True)
    print("  DooDoo Direct — Trading Division CEO", flush=True)
    print(f"  Model: {MODEL}", flush=True)
    print(f"  Ollama: {OLLAMA}", flush=True)
    print("  Type 'quit' or 'exit' to leave.", flush=True)
    print("=" * 60, flush=True)
    print(flush=True)

    while True:
        try:
            user_input = input("Jim: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nDooDoo: I'll be here.", flush=True)
            break

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit"):
            print("\nDooDoo: Later, boss.", flush=True)
            break

        # Query DooDoo
        reply = query(user_input)
        if not reply:
            reply = "(no response)"

        # Cognitive collapse on the full exchange
        exchange = user_input + " " + reply
        chaos, mode, confidence = collapse_text(exchange)

        # Print response
        print(f"\nDooDoo: {reply}", flush=True)
        print(f"  [chaos: {chaos:.2f}  mode: {mode}  confidence: {confidence:.0%}]",
              flush=True)
        print(flush=True)


if __name__ == "__main__":
    main()
