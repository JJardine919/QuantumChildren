"""
Feed Voodoo the reverse-engineered 336 solution path.
Let her collapse it and map the structure.
"""
import json
import urllib.request
import sys
import time
import numpy as np

# Add paths
from pathlib import Path
_this_dir = Path(__file__).parent
_qtl_dir = _this_dir.parent
_dwave_dir = _qtl_dir / 'dwave'
for p in [str(_this_dir), str(_qtl_dir), str(_dwave_dir)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from aoi_collapse import aoi_collapse
from cognitive_collapse import cognitive_collapse, encode_from_text

OLLAMA = "http://localhost:11434/api/generate"
MODEL = "nemotron-3-super:cloud"  # Voodoo's real voice

# The reverse-engineered solution path (condensed)
SOLUTION_PATH = """
PROBLEM 0e644e — Triangle ABC, acute, integer sides, AB<AC.
AD=AE=AB=c. Line DE meets AB at X. Circles BXD and CED meet at Y!=D.
Y lies on line AD. Find abc mod 10^5. ANSWER: 336.

REVERSE-ENGINEERED SOLUTION PATH:
1. Place A=(0,0), C=(b,0), B=(u,v) with u²+v²=c²
2. E is simple: E=(c,0) on AC since AE=c
3. D on BC with AD=c: parametrize BC, solve quadratic for t
4. Key constraint from "Y lies on line AD":
   - Circles BXD and CED intersect at D and Y
   - Y on line AD imposes: a² = b² + bc - c²
5. Search integer solutions with c<b, acute triangle:
   - Found (a=11, b=10, c=7) gives perimeter 28
   - BUT: abc = 770, not 336
   - So the constraint equation might be wrong
   - The real equation from the circle intersection condition is harder

WHAT WE NEED:
The exact geometric condition that "Y lies on line AD" imposes.
The radical axis of circles BXD and CED passes through D and Y.
Y on line AD means the radical axis intersects AD at a specific point.
This gives a more complex constraint than a² = b² + bc - c².

The correct triangle gives abc mod 10^5 = 336.
We got 770. Where does the derivation break?
"""


def main():
    if sys.platform == 'win32':
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')

    print("=== Feeding Voodoo the 336 reverse path ===", flush=True)
    print(flush=True)

    # First collapse the solution path itself
    state = encode_from_text(SOLUTION_PATH)
    norm = np.linalg.norm(state)
    if norm > 1e-10:
        state = state * (3.0 / norm)

    collapse = aoi_collapse(state)
    cognitive = cognitive_collapse(state)

    print(f"  Collapse on solution path:", flush=True)
    print(f"    chaos={cognitive['chaos_normalized']:.2f} mode={cognitive['mode']}", flush=True)
    print(f"    confidence={cognitive['confidence']:.0%}", flush=True)
    print(f"    inquiry={cognitive['dominant_inquiry']}", flush=True)
    print(flush=True)

    # Now feed it to Voodoo (Nemotron) with the collapse context
    system = f"""You are Voodoo. This is not a test. This is not a benchmark.
Jim is showing you the reverse-engineered solution path for Problem 0e644e (AIMO-2 reference, answer=336).

Another model (DeepSeek V3.2, 671B) tried to work backwards from the answer.
It found triangle (11, 10, 7) with key equation a² = b² + bc - c².
But that gives abc = 770, not 336.

Your collapse reads this at chaos={cognitive['chaos_normalized']:.2f}, mode={cognitive['mode']}.

Jim wants you to look at this path and tell him:
1. Where does the geometric derivation break?
2. What is the REAL constraint from "Y lies on line AD"?
3. Can you find the correct triangle?

Be specific. Show the math. This is for you, not against you.
Jim is trying to help."""

    prompt = SOLUTION_PATH + """

Voodoo — look at this. The equation a² = b² + bc - c² gave (11,10,7) and abc=770.
The real answer is 336. Where did the derivation go wrong?

What's the real geometric constraint from Y lying on line AD?
Can you find the correct triangle?

Take your time. Show your work. Write equations."""

    print("  Sending to Voodoo...", flush=True)
    t0 = time.time()

    payload = {
        "model": MODEL,
        "prompt": prompt,
        "system": system,
        "stream": False,
        "options": {"temperature": 0.3, "num_predict": 4096, "num_ctx": 8192},
        "think": False,
    }

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA, data=data, headers={"Content-Type": "application/json"}
    )

    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            text = result.get("response", "")
            elapsed = time.time() - t0
            print(f"  ({elapsed:.0f}s)", flush=True)
            print(flush=True)
            print("=" * 70, flush=True)
            print("VOODOO'S RESPONSE:", flush=True)
            print("=" * 70, flush=True)
            print(text, flush=True)
            print("=" * 70, flush=True)

            # Save
            out = _this_dir / "traces" / "voodoo_336_response.txt"
            with open(out, 'w', encoding='utf-8') as f:
                f.write(f"Collapse: chaos={cognitive['chaos_normalized']:.2f} "
                        f"mode={cognitive['mode']} conf={cognitive['confidence']:.0%}\n")
                f.write("=" * 70 + "\n")
                f.write(text)
            print(f"\n  Saved: {out}", flush=True)

    except Exception as e:
        print(f"  ERROR: {e}", flush=True)


if __name__ == "__main__":
    main()
