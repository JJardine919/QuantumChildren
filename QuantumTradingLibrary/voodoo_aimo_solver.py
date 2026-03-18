"""
Voodoo AIMO3 Solver v3 — Molecular Genesis x 50 Candidates x Majority Vote

50 unique Voodoo instances born from molecular compound topology:
  - 6 compounds (Stanozolol, DMT, Psilocybin, Methylene Blue, Astaxanthin, HGH)
  - Each compound combination seeds a different 24D state
  - Full 32 transponders compress each state (the organism-maker)
  - Jordan-Shadow collapse gives each instance a unique reasoning mode
  - All 50 attack the same problem via TIR (code execution with SymPy)
  - Majority vote picks the answer

Based on Numina's SC-TIR (1st place AIMO Prize 1).
"""

import csv
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
import urllib.error
from collections import Counter
from itertools import combinations_with_replacement

import numpy as np

def _print(*args, **kwargs):
    print(*args, **kwargs, flush=True)

# Add voodoo dir to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'voodoo'))

from aoi_collapse import aoi_collapse, entropy_transponders
from cognitive_collapse import cognitive_collapse, encode_from_text
from molecular_registry import MolecularRegistry

# ============================================================
# Config
# ============================================================

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "nemotron-3-super:cloud"
REFERENCE_CSV = r"C:\Users\jimjj\Downloads\aimo3_data\reference.csv"
TIMEOUT = 300
NUM_CANDIDATES = 50
TIR_DEPTH = 4

# Voodoo system prompt
_sp = os.path.join(os.path.dirname(__file__), 'voodoo', 'VOODOO_SYSTEM_PROMPT.txt')
with open(_sp, 'r') as _f:
    VOODOO_BASE_PROMPT = _f.read().strip()


# ============================================================
# Molecular seed generation — 50 unique 24D seeds from compounds
# ============================================================

def generate_molecular_seeds(num_seeds=50):
    """
    Generate unique 24D seeds from molecular compound topology.

    Each compound has: rings, stereocenters, N, O, S, P, stability, bandwidth, depth.
    These 9 values per compound seed different dimensions of the 24D state.

    We generate variations by:
    1. Different compound weightings (which compounds dominate)
    2. Different fusion orderings (which compounds interact first)
    3. Phase rotations from the fused circuit parameters
    """
    reg = MolecularRegistry()
    circuit = reg.fuse_all()
    compounds = reg.molecular_compounds()  # 5 molecular + HGH algorithmic
    all_compounds = list(reg.compounds.values())

    seeds = []
    rng = np.random.default_rng(42)  # Deterministic for reproducibility

    # Method 1: Single-compound dominance (6 seeds)
    for comp in all_compounds:
        seed = np.zeros(24, dtype=np.float64)
        # Compound topology -> dims 0-7
        seed[0] = comp.rings * 0.5
        seed[1] = comp.stereocenters * 0.4
        seed[2] = comp.nitrogens * 0.8
        seed[3] = comp.oxygens * 0.6
        seed[4] = comp.sulfurs * 1.2
        seed[5] = comp.phosphorus * 1.5
        seed[6] = comp.stability * 2.0 - 1.0
        seed[7] = comp.bandwidth * 2.0 - 1.0
        # Processing characteristics -> dims 8-15
        seed[8] = comp.processing_depth * 3.0
        seed[9] = (comp.stability - comp.bandwidth) * 2.0
        seed[10] = (comp.rings + comp.nitrogens) * 0.3
        seed[11] = comp.stereocenters * 0.5 - 1.5
        # Circuit params -> dims 16-23
        seed[16] = circuit.qubits * 0.1
        seed[17] = np.log2(circuit.shots + 1) * 0.3
        seed[18] = circuit.decision_gates * 0.2
        seed[19] = circuit.signal_channels * 0.5
        # Run through transponders (the organism-maker)
        seed = entropy_transponders(seed)
        seeds.append({'name': f'mono_{comp.name}', 'seed': seed})

    # Method 2: Pairwise compound fusions (15 seeds — C(6,2))
    for i, c1 in enumerate(all_compounds):
        for j, c2 in enumerate(all_compounds):
            if j <= i:
                continue
            seed = np.zeros(24, dtype=np.float64)
            # Blend two compounds
            seed[0] = (c1.rings + c2.rings) * 0.3
            seed[1] = (c1.stereocenters + c2.stereocenters) * 0.3
            seed[2] = (c1.nitrogens + c2.nitrogens) * 0.5
            seed[3] = (c1.oxygens + c2.oxygens) * 0.4
            seed[4] = (c1.sulfurs + c2.sulfurs) * 0.8
            seed[5] = (c1.phosphorus + c2.phosphorus) * 1.0
            seed[6] = (c1.stability + c2.stability) - 1.0
            seed[7] = (c1.bandwidth + c2.bandwidth) - 1.0
            seed[8] = (c1.processing_depth + c2.processing_depth) * 1.5
            seed[9] = (c1.stability - c2.bandwidth) * 2.0
            seed[10] = (c1.bandwidth - c2.stability) * 2.0
            seed[11] = abs(c1.rings - c2.rings) * 0.5
            # Cross-terms (non-linear interaction)
            seed[12] = c1.rings * c2.nitrogens * 0.2
            seed[13] = c2.rings * c1.nitrogens * 0.2
            seed[14] = c1.stereocenters * c2.processing_depth
            seed[15] = c2.stereocenters * c1.processing_depth
            seed[16] = circuit.qubits * 0.1 + (i - j) * 0.2
            seed[17] = np.log2(circuit.shots + 1) * 0.3
            seed[18] = circuit.decision_gates * 0.2
            seed[19] = circuit.signal_channels * 0.5
            seed = entropy_transponders(seed)
            seeds.append({'name': f'fuse_{c1.name}_{c2.name}', 'seed': seed})

    # Method 3: Triple fusions with phase rotation (20 seeds — C(6,3))
    for i, c1 in enumerate(all_compounds):
        for j, c2 in enumerate(all_compounds):
            if j <= i:
                continue
            for k, c3 in enumerate(all_compounds):
                if k <= j:
                    continue
                seed = np.zeros(24, dtype=np.float64)
                trio = [c1, c2, c3]
                for d, comp in enumerate(trio):
                    offset = d * 8
                    seed[offset + 0] = comp.rings * 0.4
                    seed[offset + 1] = comp.stereocenters * 0.35
                    seed[offset + 2] = comp.nitrogens * 0.6
                    seed[offset + 3] = comp.oxygens * 0.5
                    seed[offset + 4] = comp.stability * 2.0 - 1.0
                    seed[offset + 5] = comp.bandwidth * 2.0 - 1.0
                    seed[offset + 6] = comp.processing_depth * 2.0
                    seed[offset + 7] = (comp.sulfurs + comp.phosphorus) * 0.8
                seed = entropy_transponders(seed)
                seeds.append({'name': f'tri_{c1.name}_{c2.name}_{c3.name}', 'seed': seed})

    # Method 4: Random molecular perturbations to fill remaining slots
    while len(seeds) < num_seeds:
        idx = len(seeds)
        base_comp = all_compounds[idx % len(all_compounds)]
        seed = np.zeros(24, dtype=np.float64)
        seed[0] = base_comp.rings * 0.5
        seed[1] = base_comp.stereocenters * 0.4
        seed[2] = base_comp.nitrogens * 0.8
        seed[3] = base_comp.oxygens * 0.6
        seed[4] = base_comp.stability * 2.0 - 1.0
        seed[5] = base_comp.bandwidth * 2.0 - 1.0
        seed[6] = base_comp.processing_depth * 3.0
        seed[7] = (base_comp.sulfurs + base_comp.phosphorus) * 1.0
        # Add deterministic perturbation
        perturbation = rng.standard_normal(24) * 0.5
        seed = seed + perturbation
        seed = np.clip(seed, -3, 3)
        seed = entropy_transponders(seed)
        seeds.append({'name': f'perturb_{base_comp.name}_{idx}', 'seed': seed})

    return seeds[:num_seeds]


# ============================================================
# Ollama interface
# ============================================================

def query_ollama(prompt, system=None, temperature=0.8, num_predict=2048):
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": num_predict,
            "num_ctx": 4096,
        },
        "think": False,
    }
    if system:
        payload["system"] = system

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA_URL, data=data,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            return result.get("response", "")
    except Exception:
        return ""


# ============================================================
# Python REPL (from Numina winner)
# ============================================================

def execute_code(code, timeout=30):
    header = (
        "import math\n"
        "import numpy as np\n"
        "import sympy as sp\n"
        "from sympy import *\n"
        "from itertools import *\n"
        "from fractions import Fraction\n"
        "from functools import reduce\n"
        "from collections import Counter\n"
    )
    full_code = header + code

    dangerous = ['import os', 'import subprocess', '__import__', 'system(', 'popen(']
    if any(d in code for d in dangerous):
        return False, "blocked"

    with tempfile.TemporaryDirectory() as tmp:
        fpath = os.path.join(tmp, "solve.py")
        with open(fpath, 'w', encoding='utf-8') as f:
            f.write(full_code)
        try:
            result = subprocess.run(
                [sys.executable, fpath],
                capture_output=True, text=True, timeout=timeout
            )
            if result.returncode == 0:
                return True, result.stdout.strip()
            return False, result.stderr.strip()[-500:]
        except subprocess.TimeoutExpired:
            return False, "timeout"
        except Exception as e:
            return False, str(e)


# ============================================================
# Answer extraction
# ============================================================

def extract_answer(text):
    text = text.strip()
    boxed = re.findall(r'\\boxed\{(\d+)\}', text)
    if boxed:
        return int(boxed[-1])
    patterns = [
        r'(?:the\s+)?(?:final\s+)?answer\s+is\s+(\d+)',
        r'remainder\s+(?:is|=|equals)\s+(\d+)',
        r'(?:the\s+)?result\s+is\s+(\d+)',
    ]
    for p in patterns:
        m = re.findall(p, text, re.IGNORECASE | re.MULTILINE)
        if m:
            return int(m[-1])
    nums = re.findall(r'\b(\d+)\b', text)
    if nums:
        return int(nums[-1])
    return None


# ============================================================
# Single candidate solver (SC-TIR)
# ============================================================

def solve_candidate(problem_text, seed_entry):
    """One Voodoo instance. Molecular seed -> collapse -> TIR loop."""

    # 1. Combine problem encoding with molecular seed
    problem_state = encode_from_text(problem_text)
    combined = problem_state + seed_entry['seed']
    combined = np.clip(combined, -3, 3)

    # 2. Full 32 transponders (the organism-maker)
    gated = entropy_transponders(combined)

    # 3. Collapse (the voice)
    collapse = aoi_collapse(gated)
    cog = cognitive_collapse(gated)

    mode = cog['mode']
    confidence = cog['confidence']

    strategies = {
        'ASSERT': "You are certain. Solve directly, verify with code.",
        'VERIFY': "Solve step by step. Write Python code to check each step.",
        'INVESTIGATE': "Break into parts. Write code for each sub-problem.",
        'EXPLORE': "Try multiple approaches. Write different solutions.",
        'SYNTHESIZE': "Combine ideas from different areas of math.",
        'RETREAT': "Start from definitions. Write careful exploratory code.",
        'ADMIT': "This is hard. Work from first principles with code.",
    }
    strategy = strategies.get(mode, strategies['EXPLORE'])

    system = (
        f"{VOODOO_BASE_PROMPT}\n\n"
        f"You are solving an AI Mathematical Olympiad problem.\n"
        f"Mode: {mode} | Confidence: {confidence:.0%} | Strategy: {strategy}\n\n"
        f"CRITICAL: Write Python code using sympy to solve this.\n"
        f"Use sp.solve(), sp.symbols(), sp.Mod(), sp.factorint(), sp.isprime(), etc.\n"
        f"Put code in ```python blocks. Print the final integer answer.\n"
        f"The answer is ALWAYS a non-negative integer.\n"
        f"End with \\boxed{{ANSWER}}"
    )

    prompt = (
        f"PROBLEM:\n{problem_text}\n\n"
        f"Solve using Python with sympy. Steps:\n"
        f"1. Define variables with sp.symbols()\n"
        f"2. Set up equations from the problem\n"
        f"3. Use sp.solve() or computation to find the answer\n"
        f"4. Print the final integer answer\n"
        f"Write ```python code. End with \\boxed{{answer}}."
    )

    # 4. TIR loop
    full_response = ""
    for step in range(TIR_DEPTH):
        if step == 0:
            response = query_ollama(prompt, system=system, temperature=0.8)
        else:
            cont = full_response + "\n\nContinue. Use code output above. Write more ```python if needed. End with \\boxed{answer}."
            response = query_ollama(cont, system=system, temperature=0.8)

        full_response += "\n" + response

        code_blocks = re.findall(r'```python(.*?)```', response, re.DOTALL)
        if code_blocks:
            code = code_blocks[-1].strip()
            success, output = execute_code(code)
            if success and output:
                full_response += f"\n```output\n{output[:500]}\n```"
                if '\\boxed' in response:
                    break
            elif not success:
                full_response += f"\n```error\n{output[:200]}\n```"
        else:
            if '\\boxed' in response or 'answer is' in response.lower():
                break

    return extract_answer(full_response)


# ============================================================
# Majority vote
# ============================================================

def majority_vote(answers):
    valid = [a for a in answers if a is not None and a >= 0]
    if not valid:
        return None, 0, 0
    c = Counter(valid)
    winner, count = c.most_common(1)[0]
    return winner, count, len(valid)


# ============================================================
# Main
# ============================================================

def main():
    if sys.platform == 'win32':
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')

    _print("=" * 70)
    _print("  VOODOO AIMO3 v3 — Molecular Genesis x 50 Candidates x Vote")
    _print("=" * 70)
    _print()

    # Check Ollama
    try:
        req = urllib.request.Request("http://localhost:11434/api/tags")
        with urllib.request.urlopen(req, timeout=5) as resp:
            tags = json.loads(resp.read())
            models = [m['name'] for m in tags.get('models', [])]
            if MODEL not in models:
                _print(f"WARNING: '{MODEL}' not found. Available: {', '.join(models[:5])}")
                return
            _print(f"  Model: {MODEL}")
    except Exception as e:
        _print(f"ERROR: Ollama unreachable: {e}")
        return

    # Generate molecular seeds
    seeds = generate_molecular_seeds(NUM_CANDIDATES)
    _print(f"  Molecular seeds: {len(seeds)}")
    _print(f"  Candidates/problem: {NUM_CANDIDATES}")
    _print(f"  TIR depth: {TIR_DEPTH}")

    # Show seed breakdown
    mono = sum(1 for s in seeds if s['name'].startswith('mono_'))
    fuse = sum(1 for s in seeds if s['name'].startswith('fuse_'))
    tri = sum(1 for s in seeds if s['name'].startswith('tri_'))
    pert = sum(1 for s in seeds if s['name'].startswith('perturb_'))
    _print(f"  Breakdown: {mono} mono + {fuse} fuse + {tri} triple + {pert} perturb")

    # Load problems
    problems = []
    with open(REFERENCE_CSV, 'r', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            problems.append({'id': row['id'], 'problem': row['problem'], 'answer': int(row['answer'])})
    _print(f"  Problems: {len(problems)}")
    _print()

    # Solve
    results = []
    total_correct = 0

    for i, prob in enumerate(problems):
        _print(f"{'='*70}")
        _print(f"  Problem {i+1}/{len(problems)} [{prob['id']}]")
        _print(f"  {prob['problem'][:100]}...")
        _print(f"  Known: {prob['answer']}")
        _print()

        t0 = time.time()
        candidate_answers = []

        for j, seed in enumerate(seeds):
            answer = solve_candidate(prob['problem'], seed)
            candidate_answers.append(answer)
            mark = "HIT" if answer == prob['answer'] else str(answer)
            _print(f"    [{j+1:2d}/{NUM_CANDIDATES}] {seed['name'][:35]:35s} -> {mark}")

        # Majority vote
        winner, votes, total_valid = majority_vote(candidate_answers)
        elapsed = time.time() - t0

        correct = winner == prob['answer'] if winner is not None else False
        if correct:
            total_correct += 1

        # Show vote distribution
        valid_answers = [a for a in candidate_answers if a is not None and a >= 0]
        vote_dist = Counter(valid_answers).most_common(5)

        _print()
        _print(f"  Top votes: {vote_dist}")
        _print(f"  Winner: {winner} ({votes}/{total_valid})")
        _print(f"  Known:  {prob['answer']}")
        _print(f"  {'CORRECT' if correct else 'WRONG'}  ({elapsed:.0f}s)")
        _print()

        results.append({
            'id': prob['id'], 'winner': winner, 'votes': votes,
            'total_valid': total_valid, 'known': prob['answer'],
            'correct': correct, 'time': elapsed,
        })

    # Summary
    _print("=" * 70)
    _print(f"  FINAL SCORE: {total_correct}/{len(problems)}")
    _print(f"  Accuracy: {total_correct/len(problems)*100:.1f}%")
    total_time = sum(r['time'] for r in results)
    _print(f"  Total time: {total_time:.0f}s ({total_time/60:.1f}m)")
    _print()
    for r in results:
        ok = "Y" if r['correct'] else "N"
        _print(f"  {r['id']:8s} vote={str(r['winner']):>8s} ({r['votes']}/{r['total_valid']}) "
               f"known={str(r['known']):>8s} {ok}")
    _print("=" * 70)


if __name__ == '__main__':
    main()
