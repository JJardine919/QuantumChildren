"""
Embed vs Collapse Experiment
=============================
Take different representations of "apple", embed them into vectors,
run them through aoi_collapse, and compare the octonion fingerprints.

Questions:
- Does "apple" the fruit and "apple" the company collapse differently?
- Does a description of an apple's appearance collapse similarly to the word?
- What structural differences does the octonion decomposition reveal?
"""

import sys
import numpy as np
import ollama

sys.path.insert(0, r"C:\Users\jimjj\Music\QuantumChildren\QuantumTradingLibrary\voodoo")
from aoi_collapse import aoi_collapse


def embed(text: str) -> np.ndarray:
    """Get 4096D embedding from Ollama mathstral, return as numpy array."""
    r = ollama.embed(model="mathstral:7b", input=text)
    return np.array(r.embeddings[0], dtype=np.float64)


def project_to_24d(vec: np.ndarray) -> np.ndarray:
    """
    Project high-dimensional embedding to 24D using structured folding.
    Instead of just truncating, fold the 4096D vector into 24D by summing
    segments — this preserves information from ALL dimensions.
    """
    n = len(vec)
    # Fold: reshape into (segments, 24) and sum along segments
    # 4096 / 24 = 170.67, so pad to 4104 (171 * 24)
    target = 24
    pad_to = int(np.ceil(n / target)) * target
    padded = np.zeros(pad_to)
    padded[:n] = vec
    folded = padded.reshape(-1, target).sum(axis=0)
    # Normalize to reasonable range for aoi_collapse (target norm ~4.0)
    norm = np.linalg.norm(folded)
    if norm > 0:
        folded = folded * (4.0 / norm)
    return folded


def print_octonion(label: str, octonion):
    """Print an octonion with labels (real + 7 imaginary)."""
    r = octonion.real
    v = octonion.vec  # 7D imaginary
    parts = [f"real={r:+.4f}"] + [f"e{i+1}={v[i]:+.4f}" for i in range(len(v))]
    print(f"  {label}: [{' '.join(parts)}]")


def run_experiment(label: str, text: str):
    """Embed text, project to 24D, collapse, return result."""
    print(f"\n{'='*60}")
    print(f"INPUT: \"{text}\"")
    print(f"LABEL: {label}")
    print(f"{'='*60}")

    # Step 1: Embed
    embedding = embed(text)
    print(f"Embedding: {len(embedding)}D, norm={np.linalg.norm(embedding):.2f}")

    # Step 2: Project to 24D
    state_24d = project_to_24d(embedding)
    print(f"Projected: 24D, norm={np.linalg.norm(state_24d):.2f}")
    print(f"24D vec: [{', '.join(f'{v:+.3f}' for v in state_24d)}]")

    # Step 3: Collapse
    result = aoi_collapse(state_24d)

    # Step 4: Print octonion decomposition
    print(f"\n--- Octonion Decomposition ---")
    decomp = result['decomposition']
    print_octonion("Jordan   (intent) ", decomp['jordan'])
    print_octonion("Commutatr(control)", decomp['commutator'])
    print_octonion("Associatr(chaos)  ", decomp['associator'])

    print(f"\n--- Collapse Outputs ---")
    print(f"  Chaos level:      {result['chaos_level']:.4f}")
    print(f"  Normalized chaos:  {result['normalized_chaos']:.4f}")
    print(f"  Intent magnitude:  {result['intent_magnitude']:.4f}")
    print(f"  Control vec:       [{', '.join(f'{v:+.4f}' for v in result['control_vec'])}]")
    print(f"  Control norm:      {result['control_norm']:.4f}")
    print(f"  Personality (8D):  [{', '.join(f'{v:+.4f}' for v in result['personality_embedding'])}]")
    print(f"  TTS prompt:        {result['text_prompt_base'][:80]}...")

    return result, state_24d


def compare_fingerprints(results: dict):
    """Compare octonion fingerprints across all inputs."""
    print(f"\n\n{'#'*60}")
    print(f"COMPARISON TABLE")
    print(f"{'#'*60}")

    labels = list(results.keys())

    # Compare chaos levels
    print(f"\n{'Label':<25} {'Chaos':>8} {'Intent':>8} {'Control':>8}")
    print("-" * 55)
    for label in labels:
        r = results[label][0]
        print(f"{label:<25} {r['normalized_chaos']:>8.3f} {r['intent_magnitude']:>8.3f} {r['control_norm']:>8.3f}")

    # Cosine similarity of personality embeddings
    print(f"\nPersonality Embedding Cosine Similarities:")
    print(f"{'':>25}", end="")
    for l in labels:
        print(f" {l[:10]:>12}", end="")
    print()

    for i, l1 in enumerate(labels):
        print(f"{l1:<25}", end="")
        p1 = results[l1][0]['personality_embedding']
        for j, l2 in enumerate(labels):
            p2 = results[l2][0]['personality_embedding']
            n1, n2 = np.linalg.norm(p1), np.linalg.norm(p2)
            if n1 > 0 and n2 > 0:
                cos = np.dot(p1, p2) / (n1 * n2)
            else:
                cos = 0.0
            print(f" {cos:>12.4f}", end="")
        print()

    # Cosine similarity of 24D projected states
    print(f"\n24D Projection Cosine Similarities:")
    print(f"{'':>25}", end="")
    for l in labels:
        print(f" {l[:10]:>12}", end="")
    print()

    for i, l1 in enumerate(labels):
        print(f"{l1:<25}", end="")
        s1 = results[l1][1]
        for j, l2 in enumerate(labels):
            s2 = results[l2][1]
            n1, n2 = np.linalg.norm(s1), np.linalg.norm(s2)
            if n1 > 0 and n2 > 0:
                cos = np.dot(s1, s2) / (n1 * n2)
            else:
                cos = 0.0
            print(f" {cos:>12.4f}", end="")
        print()

    # Jordan (intent) cosine similarity
    print(f"\nJordan (Intent) Cosine Similarities:")
    print(f"{'':>25}", end="")
    for l in labels:
        print(f" {l[:10]:>12}", end="")
    print()

    for i, l1 in enumerate(labels):
        print(f"{l1:<25}", end="")
        jd1 = results[l1][0]['decomposition']['jordan']
        j1 = np.concatenate([[jd1.real], jd1.vec])
        for j, l2 in enumerate(labels):
            jd2 = results[l2][0]['decomposition']['jordan']
            j2 = np.concatenate([[jd2.real], jd2.vec])
            n1, n2 = np.linalg.norm(j1), np.linalg.norm(j2)
            if n1 > 0 and n2 > 0:
                cos = np.dot(j1, j2) / (n1 * n2)
            else:
                cos = 0.0
            print(f" {cos:>12.4f}", end="")
        print()


if __name__ == "__main__":
    inputs = {
        "apple (word only)":     "apple",
        "apple (fruit)":         "A ripe red apple fruit, sweet and crunchy, hanging from a tree",
        "Apple (company)":       "Apple Inc, the technology company that makes iPhone and MacBook",
        "banana (different)":    "banana",
        "car (unrelated)":       "car",
    }

    results = {}
    for label, text in inputs.items():
        result, state = run_experiment(label, text)
        results[label] = (result, state)

    compare_fingerprints(results)
