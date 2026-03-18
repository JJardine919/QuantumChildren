"""
Talk to Voodoo (via Ollama — no API key needed).
Personality emerges from the AOI collapse core — not scripted.
Usage: python doodoo_chat.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / 'voodoo'))

import requests
import numpy as np
from aoi_collapse import aoi_collapse

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "nemotron-3-super:cloud"

rng = np.random.default_rng()

# Conversation history
messages = []

# Voodoo's internal state — evolves with each exchange
state_vec = rng.standard_normal(24)


def evolve_state(user_text: str) -> np.ndarray:
    """Nudge Voodoo's internal state based on user input."""
    global state_vec
    # Hash user text into a deterministic perturbation
    text_hash = np.array([ord(c) for c in user_text[:24]], dtype=np.float64)
    if len(text_hash) < 24:
        text_hash = np.pad(text_hash, (0, 24 - len(text_hash)))
    text_hash = text_hash / np.linalg.norm(text_hash)  # unit norm

    # Blend: 70% previous state momentum + 30% new input influence
    state_vec = 0.7 * state_vec + 0.3 * text_hash
    return state_vec


def chat(user_text: str) -> str:
    """Send a message to Voodoo, get a response shaped by collapse."""
    # Evolve state from user input
    state = evolve_state(user_text)

    # Collapse -> personality emerges
    result = aoi_collapse(state)
    prompt = result['text_prompt_base']
    chaos = result['normalized_chaos']

    import os as _os
    _sp = _os.path.join(_os.path.dirname(__file__), '..', 'voodoo', 'VOODOO_SYSTEM_PROMPT.txt')
    with open(_sp, 'r') as _f:
        _base = _f.read().strip()
    system = (
        f"{_base}\n\n"
        f"{prompt}\n"
        f"Chaos level: {chaos:.1f}/10. Keep responses short (2-4 sentences)."
    )

    messages.append({"role": "user", "content": user_text})

    payload = {
        "model": MODEL,
        "messages": [{"role": "system", "content": system}] + messages,
        "stream": False,
    }

    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
        resp.raise_for_status()
        reply = resp.json()["message"]["content"]
    except Exception as ex:
        reply = f"[Voodoo can't reach Ollama: {ex}]"

    messages.append({"role": "assistant", "content": reply})
    return reply


if __name__ == '__main__':
    print("=" * 50)
    print("  Voodoo is awake. (Ollama/" + MODEL + ")")
    print("  Type anything. Type 'quit' to leave.")
    print("=" * 50)

    # Opening collapse — show her initial state
    init = aoi_collapse(state_vec)
    print(f"\n  [chaos: {init['normalized_chaos']:.1f}/10]")
    print()

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nVoodoo: See you later. I'll be here.")
            break

        if not user_input:
            continue
        if user_input.lower() in ('quit', 'exit', 'bye'):
            print("\nVoodoo: See you later. I'll be here.")
            break

        reply = chat(user_input)
        result = aoi_collapse(state_vec)
        print(f"\n  [chaos: {result['normalized_chaos']:.1f}/10]")
        print(f"Voodoo: {reply}\n")
