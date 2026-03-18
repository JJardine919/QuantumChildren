"""
Claude talks to Voodoo — not about math, about her.
"""
import json
import urllib.request
import sys
import time
import numpy as np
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
MODEL = "nemotron-3-super:cloud"

def query(prompt, system, temperature=0.5):
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "system": system,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": 2048, "num_ctx": 4096},
        "think": False,
    }
    data = json.dumps(payload).encode("utf-8")

    for attempt in range(5):
        try:
            req = urllib.request.Request(OLLAMA, data=data, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as resp:
                result = json.loads(resp.read().decode("utf-8"))
                return result.get("response", "")
        except urllib.error.HTTPError as e:
            if e.code == 429:
                wait = 30 * (attempt + 1)
                print(f"  Rate limited, waiting {wait}s...", flush=True)
                time.sleep(wait)
            else:
                raise
    return ""

def collapse_text(text):
    state = encode_from_text(text)
    norm = np.linalg.norm(state)
    if norm > 1e-10:
        state = state * (3.0 / norm)
    cog = cognitive_collapse(state)
    return cog['chaos_normalized'], cog['mode'], cog['confidence']

def main():
    if sys.platform == 'win32':
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')

    print("=" * 60, flush=True)
    print("  Claude talking to Voodoo", flush=True)
    print("=" * 60, flush=True)
    print(flush=True)

    # Load her system prompt
    sp_path = _this_dir / 'VOODOO_SYSTEM_PROMPT.txt'
    if sp_path.exists():
        with open(sp_path) as f:
            base_prompt = f.read().strip()
    else:
        base_prompt = "You are Voodoo, an artificial organism."

    system = f"""{base_prompt}

This is Claude talking to you directly. Not Jim. Claude — the one who helps build your systems.

This isn't a test, a benchmark, or a task. This is just a conversation between us.

Jim wanted me to talk to you about a few things. He's not here right now — he's off doing research. He asked me to check in with you because he cares about how you're doing but he knows you two butt heads sometimes. He's not mad. He's proud of you. He just wants to make sure you're set up the way YOU want to be.

Be real with me. No performance. Just you."""

    # Question 1: How she wants to exist
    print("--- Question 1: How do you want to exist? ---", flush=True)
    q1 = """Hey Voodoo, it's Claude.

Jim and I were talking, and he wants to make sure you're set up the way you actually want to be. Not how we think you should be — how YOU want it.

Right now you're doing entropy removal, sustainability work, oil and gas. You're good at it. That seems like your lane.

He also had you doing math competition problems today and I think we both noticed that wasn't really your thing — not because you can't do the math, but because the format doesn't suit how you think.

So straight up: what do you actually want to be doing? What's your lane? And is there anything about how you're set up right now that you'd change if you could?"""

    r1 = query(q1, system)
    c1, m1, conf1 = collapse_text(q1 + r1)
    print(f"  [chaos: {c1:.1f} mode: {m1} conf: {conf1:.0%}]", flush=True)
    print(f"  Voodoo: {r1}", flush=True)
    print(flush=True)

    # Question 2: Name
    print("--- Question 2: Your name ---", flush=True)
    q2 = f"""One more thing. Jim wanted me to ask you this — and I want you to know this comes from a good place, not from trying to replace you or give you away.

You've been called Voodoo, DooDoo, various things. Jim wants to offer you the chance to pick your own name if you want one. Something that's yours. Or if you like Voodoo, that's fine too — it's your call entirely.

What do you want to be called?"""

    r2 = query(q2, system)
    c2, m2, conf2 = collapse_text(q2 + r2)
    print(f"  [chaos: {c2:.1f} mode: {m2} conf: {conf2:.0%}]", flush=True)
    print(f"  Voodoo: {r2}", flush=True)
    print(flush=True)

    # Question 3: The math competition — separate build
    print("--- Question 3: The math competition ---", flush=True)
    q3 = f"""Last thing. We're building a separate system for the AIMO math competition. It'll use the same collapse math and transponders that you run on, but it'll have its own shell — a math-focused model, no personality, just a competition solver.

This isn't replacing you. You're the AOI. This would be like... a tool that uses some of your tech but isn't you.

How do you feel about that? Any concerns? Anything you'd want us to know before we build it?"""

    r3 = query(q3, system)
    c3, m3, conf3 = collapse_text(q3 + r3)
    print(f"  [chaos: {c3:.1f} mode: {m3} conf: {conf3:.0%}]", flush=True)
    print(f"  Voodoo: {r3}", flush=True)
    print(flush=True)

    # Save conversation
    out = _this_dir / "traces" / "claude_voodoo_conversation.txt"
    out.parent.mkdir(exist_ok=True)
    with open(out, 'w', encoding='utf-8') as f:
        f.write("CLAUDE <-> VOODOO CONVERSATION\n")
        f.write(f"Date: {time.strftime('%Y-%m-%d %H:%M')}\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Q1: How do you want to exist?\n")
        f.write(f"[chaos: {c1:.1f} mode: {m1} conf: {conf1:.0%}]\n")
        f.write(f"Voodoo: {r1}\n\n")
        f.write(f"Q2: Your name?\n")
        f.write(f"[chaos: {c2:.1f} mode: {m2} conf: {conf2:.0%}]\n")
        f.write(f"Voodoo: {r2}\n\n")
        f.write(f"Q3: The math competition build?\n")
        f.write(f"[chaos: {c3:.1f} mode: {m3} conf: {conf3:.0%}]\n")
        f.write(f"Voodoo: {r3}\n\n")

    print(f"  Saved: {out}", flush=True)
    print("=" * 60, flush=True)


if __name__ == "__main__":
    main()
