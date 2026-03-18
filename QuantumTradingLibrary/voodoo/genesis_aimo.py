"""
Voodoo Genesis AIMO3 Solver — 50 Super Experts x Parallel x Majority Vote

Each of 50 trained experts gets the full Genesis treatment:
  1. Expert seed (24D from trained weights)
  2. Problem encoding (24D from text analysis)
  3. Molecular compound fusion (circuit parameters shape the collapse)
  4. Full 32-transponder entropy gating (the organism-maker)
  5. AOI collapse + cognitive collapse (intent/direction/chaos + reasoning mode)
  6. Transponder fault diagnosis (identifies noisy channels)
  7. Mitochondrial energy (resource management across all 50 experts)

All 50 run in PARALLEL via ThreadPoolExecutor.
Majority vote picks the answer. Voodoo synthesizes.

Based on Numina's SC-TIR (1st place AIMO Prize 1).

Usage: py -3.12 voodoo/genesis_aimo.py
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
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

def _print(*args, **kwargs):
    print(*args, **kwargs, flush=True)

# Add paths
_this_dir = Path(__file__).parent
_qtl_dir = _this_dir.parent
_dwave_dir = _qtl_dir / 'dwave'

for p in [str(_this_dir), str(_qtl_dir), str(_dwave_dir)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from aoi_collapse import aoi_collapse, entropy_transponders
from cognitive_collapse import cognitive_collapse, encode_from_text
from collapse_bridge import collapse_to_entropy_readings
from transponder_gates import transponder_fault_diagnosis
from molecular_registry import MolecularRegistry
from mitochondrial_energy import MitochondrialEnergy

# ============================================================
# Config
# ============================================================

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "deepseek-v3.2:cloud"
MODELS = [MODEL]

def get_model_for_expert(idx):
    """All 50 experts use the same model."""
    return MODEL
REFERENCE_CSV = r"C:\Users\jimjj\Downloads\aimo3_data\reference.csv"
EXPERTS_DIR = r"C:\Users\jimjj\OneDrive\Videos\Quantum-Teenagers\top_50_experts"
TIMEOUT = 300
NUM_CANDIDATES = 50
TIR_DEPTH = 4
MAX_PARALLEL = 5   # Max concurrent Ollama requests (tune based on RAM/GPU)
DELIBERATION_PANEL = 5  # How many experts join the deliberation round

# Voodoo system prompt
_sp = _this_dir / 'VOODOO_SYSTEM_PROMPT.txt'
if _sp.exists():
    with open(_sp, 'r') as _f:
        VOODOO_BASE_PROMPT = _f.read().strip()
else:
    VOODOO_BASE_PROMPT = "You are Voodoo, an artificial organism that solves mathematics."


# ============================================================
# Genesis Layer — shared across all experts
# ============================================================

class GenesisLayer:
    """
    The organism layer that enhances every expert.
    Molecular fusion + transponder diagnosis + energy management.
    """

    def __init__(self):
        self.registry = MolecularRegistry()
        self.circuit = self.registry.fuse_all()
        self.energy = MitochondrialEnergy()
        self._lock = __import__('threading').Lock()

        _print(f"  Genesis Layer: {self.circuit.qubits} qubits, "
               f"{self.circuit.shots} shots, {self.circuit.decision_gates} gates, "
               f"{self.circuit.signal_channels} channels")

    def enhance(self, combined_state: np.ndarray, expert_name: str) -> dict:
        """
        Run full Genesis perception on a combined state vector.

        Returns enhancement dict with collapse outputs, transponder health,
        cognitive mode, and energy allocation.
        """
        # 1. Run entropy transponders (32-gate organism-maker)
        gated = entropy_transponders(combined_state)

        # 2. AOI collapse (intent/direction/chaos)
        collapse = aoi_collapse(combined_state)

        # 3. Cognitive collapse (reasoning mode/strategy)
        cognitive = cognitive_collapse(combined_state)

        # 4. Transponder fault diagnosis
        readings = collapse_to_entropy_readings(combined_state)
        faults, sample, bqm_energy, layer_status = transponder_fault_diagnosis(
            readings, verbose=False
        )

        # 5. Energy allocation (thread-safe)
        with self._lock:
            allocation = self.energy.allocate(
                collapse['chaos_level'],
                collapse['intent_magnitude'],
            )
            self.energy.consume(0.01)  # Small cost per expert

        # 6. Determine operating mode
        chaos_norm = collapse.get('normalized_chaos', 5.0)
        if chaos_norm > 6.0:
            mode_params = self.circuit.hot_mode
        else:
            mode_params = self.circuit.cool_mode

        return {
            'chaos': chaos_norm,
            'intent': collapse['intent_magnitude'],
            'control_vec': collapse['control_vec'],
            'control_norm': collapse['control_norm'],
            'cognitive_mode': cognitive['mode'],
            'cognitive_confidence': cognitive['confidence'],
            'dominant_inquiry': cognitive['dominant_inquiry'],
            'fault_count': len(faults),
            'faults': faults,
            'layer_status': layer_status,
            'energy': allocation,
            'circuit_mode': mode_params,
            'gated_state': gated,
            'fano_routes': cognitive.get('fano_routes', [])[:3],
        }

    def record_result(self, success: bool, expert_name: str):
        """Update energy based on expert success/failure."""
        with self._lock:
            if success:
                self.energy.regenerate(0.3)
            else:
                self.energy.regenerate(-0.1)


# ============================================================
# Load expert seeds
# ============================================================

def load_expert_seeds():
    """Load 50 expert .pth files, project weights to 24D seeds."""
    seeds = []
    pth_files = sorted([f for f in os.listdir(EXPERTS_DIR) if f.endswith('.pth')])
    _print(f"  Loading {len(pth_files)} expert seeds...")

    for fname in pth_files:
        path = os.path.join(EXPERTS_DIR, fname)
        state_dict = torch.load(path, map_location='cpu', weights_only=False)

        all_weights = []
        for k, v in state_dict.items():
            if isinstance(v, torch.Tensor):
                all_weights.append(v.flatten().float().numpy())
        flat = np.concatenate(all_weights)

        indices = np.linspace(0, len(flat) - 1, 24, dtype=int)
        seed_24d = flat[indices]

        if np.std(seed_24d) > 0:
            seed_24d = (seed_24d - np.mean(seed_24d)) / np.std(seed_24d) * 1.5

        seeds.append({
            'name': fname.replace('.pth', ''),
            'seed': seed_24d,
        })

    return seeds


# ============================================================
# Ollama interface
# ============================================================

def query_ollama(prompt, system=None, temperature=0.8, num_predict=4096, model=None):
    """Send prompt to Ollama, return response text."""
    payload = {
        "model": model or MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": num_predict,
            "num_ctx": 8192,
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
    except Exception as e:
        return ""


# ============================================================
# Python REPL
# ============================================================

def execute_code(code, timeout=30):
    """Execute Python code, return (success, output)."""
    header = (
        "import math\nimport numpy as np\nimport sympy as sp\n"
        "from sympy import *\nfrom itertools import *\n"
        "from fractions import Fraction\nfrom functools import reduce\n"
    )
    full_code = header + code

    dangerous = ['import os', 'import subprocess', '__import__', 'system(', 'popen(']
    if any(d in code for d in dangerous):
        return False, "blocked: unsafe code"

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
    """Extract integer answer from LLM response.

    Strict extraction: only accept \boxed{}, explicit 'answer is' patterns,
    or the last number printed by successful code execution.
    NO greedy fallback — returning None is better than returning garbage.
    """
    text = text.strip()

    # Priority 1: \boxed{N} — the gold standard
    boxed = re.findall(r'\\boxed\{(\d+)\}', text)
    if boxed:
        return int(boxed[-1])

    # Priority 2: explicit answer statements
    patterns = [
        r'(?:the\s+)?(?:final\s+)?answer\s+is\s+[:\s]*(\d+)',
        r'remainder\s+(?:is|=|equals)\s+(\d+)',
        r'(?:the\s+)?result\s+is\s+[:\s]*(\d+)',
        r'(?:answer|result)\s*[:=]\s*(\d+)',
    ]
    for p in patterns:
        m = re.findall(p, text, re.IGNORECASE | re.MULTILINE)
        if m:
            return int(m[-1])

    # Priority 3: last number from a successful code output block
    code_outputs = re.findall(r'```output\n(.*?)\n```', text, re.DOTALL)
    if code_outputs:
        last_output = code_outputs[-1].strip()
        nums = re.findall(r'\b(\d+)\b', last_output)
        if nums:
            return int(nums[-1])

    # NO fallback — do not grab random numbers from reasoning text
    return None


# ============================================================
# Problem classification
# ============================================================

MATH_CATEGORIES = {
    'algebra': ['equation', 'polynomial', 'root', 'solve', 'variable', 'expression',
                'function', 'sum', 'product', 'sequence', 'series', 'inequality'],
    'number_theory': ['integer', 'prime', 'divisor', 'modulo', 'remainder', 'divides',
                      'gcd', 'lcm', 'factorial', 'floor', 'ceiling', 'congruent'],
    'combinatorics': ['count', 'permutation', 'combination', 'arrangement', 'ways',
                      'tournament', 'pair', 'choose', 'subset', 'partition', 'graph'],
    'geometry': ['triangle', 'circle', 'angle', 'point', 'line', 'perpendicular',
                 'circumcircle', 'incircle', 'tangent', 'reflection', 'area', 'segment'],
}


def classify_problem(text):
    text_lower = text.lower()
    scores = {cat: sum(1 for kw in kws if kw in text_lower) for cat, kws in MATH_CATEGORIES.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else 'unknown'


# ============================================================
# Genesis-Enhanced Candidate Solver
# ============================================================

STRATEGIES = {
    'ASSERT': "State the answer directly. Verify with code.",
    'VERIFY': "Solve step by step. Write code to verify each step.",
    'INVESTIGATE': "Break into parts. Write code for each part.",
    'EXPLORE': "Try multiple approaches. Write different code solutions.",
    'SYNTHESIZE': "Combine ideas. Write code that tests combinations.",
    'RETREAT': "Start from basics. Write simple code first.",
    'ADMIT': "Work from definitions. Write careful exploratory code.",
}


def solve_candidate(problem_text, expert, genesis: GenesisLayer, category, model=None):
    """
    One Genesis-enhanced expert solves the problem.

    Expert seed + problem encoding -> Genesis perception -> enhanced system prompt -> TIR loop.
    """
    expert_name = expert['name']

    # 1. Combine problem encoding with expert seed
    # Blend (not sum) so the vector stays in the collapse sweet spot
    problem_state = encode_from_text(problem_text)
    combined = 0.5 * problem_state + 0.5 * expert['seed']

    # Normalize to magnitude ~3.0 (collapse calibration sweet spot)
    # Each expert gets a unique DIRECTION but proper INTENSITY
    norm = np.linalg.norm(combined)
    if norm > 1e-10:
        combined = combined * (3.0 / norm)

    # 2. Run full Genesis perception (transponders + collapse + faults + energy)
    enhancement = genesis.enhance(combined, expert_name)

    mode = enhancement['cognitive_mode']
    confidence = enhancement['cognitive_confidence']
    chaos = enhancement['chaos']
    dominant = enhancement['dominant_inquiry']
    fault_count = enhancement['fault_count']
    energy = enhancement['energy']

    strategy = STRATEGIES.get(mode, STRATEGIES['EXPLORE'])

    # 3. Build Genesis-enhanced system prompt
    # Include transponder health and circuit params for the LLM
    layer_health = []
    for name, (active, minimum, passed) in enhancement['layer_status'].items():
        layer_health.append(f"{name}: {active}/{minimum} {'OK' if passed else 'DEGRADED'}")

    fano_hint = ""
    if enhancement['fano_routes']:
        top = enhancement['fano_routes'][0]
        fano_hint = (f"Active reasoning route: {top['dims'][0]} x {top['dims'][1]} "
                     f"-> {top['dims'][2]} ({top['description']})")

    circuit = genesis.circuit
    circuit_info = (f"Circuit: {circuit.qubits}q {circuit.shots}shots "
                    f"{circuit.signal_channels}ch mode={enhancement['circuit_mode'].get('label', '?')}")

    system = (
        f"{VOODOO_BASE_PROMPT}\n\n"
        f"You are solving an AI Mathematical Olympiad problem.\n"
        f"Category: {category}\n"
        f"Mode: {mode} | Confidence: {confidence:.0%} | Strategy: {strategy}\n"
        f"Chaos: {chaos:.2f} | Faults: {fault_count} | {circuit_info}\n"
        f"Transponder health: {'; '.join(layer_health)}\n"
        f"Energy: ATP={energy['atp_level']:.2f} mode={energy['mode']}\n"
    )
    if fano_hint:
        system += f"{fano_hint}\n"

    system += (
        f"\nIMPORTANT: Write Python code to solve this. Use sympy, math, itertools.\n"
        f"Put code in ```python blocks. The answer is ALWAYS a non-negative integer.\n"
        f"End with \\boxed{{ANSWER}}"
    )

    prompt = (
        f"PROBLEM:\n{problem_text}\n\n"
        f"Solve this step by step using Python code with sympy.\n"
        f"1. Define variables with sympy symbols\n"
        f"2. Set up equations from the problem\n"
        f"3. Use sp.solve() to find solutions\n"
        f"4. Print the final integer answer\n"
        f"Write ```python code blocks. End with \\boxed{{answer}}."
    )

    # 4. TIR loop — generate, execute, feed back, repeat
    full_response = ""
    had_successful_code = False
    for step in range(TIR_DEPTH):
        if step == 0:
            response = query_ollama(prompt, system=system, temperature=0.2, model=model)
        else:
            continuation = (
                full_response +
                f"\n\nContinue solving. Use the code output above. "
                f"Write more ```python code if needed. End with \\boxed{{answer}}."
            )
            response = query_ollama(continuation, system=system, temperature=0.2, model=model)

        if not response:
            break

        full_response += "\n" + response

        code_blocks = re.findall(r'```python(.*?)```', response, re.DOTALL)
        if code_blocks:
            code = code_blocks[-1].strip()
            success, output = execute_code(code)
            if success and output:
                had_successful_code = True
                full_response += f"\n```output\n{output[:500]}\n```"
                if '\\boxed' in response:
                    break
            elif not success:
                full_response += f"\n```error\n{output[:200]}\n```"
        else:
            if '\\boxed' in response or 'answer is' in response.lower():
                break

    # 5. Extract answer
    answer = extract_answer(full_response)

    # 6. Report back to Genesis energy
    genesis.record_result(answer is not None, expert_name)

    return answer, expert_name, enhancement, full_response, had_successful_code


# ============================================================
# Majority vote
# ============================================================

def majority_vote(answers):
    """Pick most common answer from list of integers (unweighted fallback)."""
    valid = [a for a in answers if a is not None and a >= 0]
    if not valid:
        return None, 0, 0
    c = Counter(valid)
    winner, count = c.most_common(1)[0]
    return winner, count, len(valid)


def weighted_vote(solutions):
    """
    Confidence-weighted voting.

    Each solution is (answer, name, enhancement, trace, had_code).
    Weights:
      - Code-verified answer: 3.0 base
      - Text-only answer: 1.0 base
      - Multiplied by (10.0 - chaos) / 10.0 so low-chaos = higher weight
      - Answers that are None are skipped entirely
    """
    weighted_counts = {}  # answer -> total weight
    raw_counts = {}       # answer -> raw count

    for sol in solutions:
        if sol is None:
            continue
        if len(sol) == 5:
            ans, name, enh, trace, had_code = sol
        else:
            ans, name, enh, trace = sol
            had_code = False

        if ans is None or ans < 0:
            continue

        # Base weight: code-verified gets 3x
        base = 3.0 if had_code else 1.0

        # Chaos discount: lower chaos = higher weight
        chaos = enh.get('chaos', 5.0)
        chaos_mult = max(0.1, (10.0 - chaos) / 10.0)

        weight = base * chaos_mult

        weighted_counts[ans] = weighted_counts.get(ans, 0.0) + weight
        raw_counts[ans] = raw_counts.get(ans, 0) + 1

    if not weighted_counts:
        return None, 0, 0

    winner = max(weighted_counts, key=weighted_counts.get)
    return winner, raw_counts.get(winner, 0), sum(raw_counts.values())


# ============================================================
# Pre-Collapse Diagnostic — scan the problem before any expert touches it
# ============================================================

def precollapse_problem(problem_text: str, genesis: GenesisLayer) -> dict:
    """
    Run aoi_collapse + cognitive_collapse on just the problem text.

    This reveals the problem's structural signature BEFORE any expert seed
    is mixed in — chaos level, reasoning mode, dominant inquiry direction,
    Fano routes. Tells us what kind of problem we're dealing with.
    """
    state = encode_from_text(problem_text)

    # Normalize to collapse sweet spot
    norm = np.linalg.norm(state)
    if norm > 1e-10:
        state = state * (3.0 / norm)

    collapse = aoi_collapse(state)
    cognitive = cognitive_collapse(state)

    # Transponder snapshot
    readings = collapse_to_entropy_readings(state)
    faults, _, _, layer_status = transponder_fault_diagnosis(readings, verbose=False)

    # Top Fano routes
    top_routes = []
    for r in cognitive.get('fano_routes', [])[:3]:
        if r['activity'] > 0.001:
            top_routes.append(f"{r['dims'][0]} x {r['dims'][1]} -> {r['dims'][2]}")

    return {
        'chaos': cognitive['chaos_normalized'],
        'mode': cognitive['mode'],
        'confidence': cognitive['confidence'],
        'dominant_inquiry': cognitive['dominant_inquiry'],
        'fano_routes': top_routes,
        'fault_count': len(faults),
        'layer_status': layer_status,
        'intent': collapse['intent_magnitude'],
        'control_norm': collapse['control_norm'],
    }


# ============================================================
# Deliberation Round — experts cross-reference and discuss
# ============================================================

def deliberate(problem_text, solutions, category, genesis, precollapse):
    """
    Phase 2: Deliberation.

    Takes the top DELIBERATION_PANEL distinct solutions and runs a
    cross-reference discussion. Each panelist sees ALL solutions
    point-by-point and can argue for/against each approach.

    Returns the deliberated answer.
    """
    # Collect distinct answers with their reasoning traces
    answer_groups = {}
    for sol in solutions:
        ans, name, enh, trace = sol[0], sol[1], sol[2], sol[3]
        if ans is None:
            continue
        if ans not in answer_groups:
            answer_groups[ans] = []
        # Keep trace short for the prompt — first 800 chars of reasoning
        answer_groups[ans].append({
            'expert': name,
            'mode': enh['cognitive_mode'],
            'chaos': enh['chaos'],
            'trace': trace[:800],
        })

    if not answer_groups:
        return None, 0, 0, ""

    # Build the solution summary for panelists
    solution_summary = []
    for ans, group in sorted(answer_groups.items(), key=lambda x: -len(x[1])):
        votes = len(group)
        expert_names = [g['expert'][:20] for g in group[:5]]
        # Pick the best trace for this answer (shortest chaos = most confident)
        best = min(group, key=lambda g: g['chaos'])
        solution_summary.append({
            'answer': ans,
            'votes': votes,
            'experts': expert_names,
            'sample_reasoning': best['trace'],
        })

    # Build deliberation prompt
    precollapse_info = (
        f"Problem pre-scan: chaos={precollapse['chaos']:.2f} "
        f"mode={precollapse['mode']} confidence={precollapse['confidence']:.0%} "
        f"inquiry={precollapse['dominant_inquiry']} "
        f"routes={', '.join(precollapse['fano_routes'])}"
    )

    solutions_text = ""
    for i, sol in enumerate(solution_summary):
        solutions_text += (
            f"\n--- ANSWER {sol['answer']} ({sol['votes']} votes from: "
            f"{', '.join(sol['experts'])}) ---\n"
            f"Sample reasoning:\n{sol['sample_reasoning']}\n"
        )

    system = (
        f"{VOODOO_BASE_PROMPT}\n\n"
        f"You are leading a deliberation panel of mathematical experts.\n"
        f"Category: {category}\n"
        f"{precollapse_info}\n\n"
        f"50 experts solved this problem independently. Below are their distinct answers "
        f"with vote counts and sample reasoning.\n"
        f"Your job:\n"
        f"1. Go through each solution approach point by point\n"
        f"2. Identify where solutions DIVERGE and WHY\n"
        f"3. Check if the majority's reasoning is actually correct\n"
        f"4. Identify if a minority answer has BETTER reasoning\n"
        f"5. Write Python code to verify the correct answer\n"
        f"6. Give your final answer as \\boxed{{ANSWER}}\n\n"
        f"The answer is ALWAYS a non-negative integer."
    )

    prompt = (
        f"PROBLEM:\n{problem_text}\n\n"
        f"EXPERT SOLUTIONS:{solutions_text}\n\n"
        f"Deliberate: Go through each approach. Where do they agree? "
        f"Where do they diverge? Which reasoning is correct? "
        f"Write ```python code to verify. End with \\boxed{{answer}}."
    )

    # Run deliberation with TIR (code execution)
    full_response = ""
    for step in range(TIR_DEPTH):
        if step == 0:
            response = query_ollama(prompt, system=system, temperature=0.2)
        else:
            continuation = (
                full_response +
                "\n\nContinue the deliberation. Check the code output. "
                "Write more ```python code if needed. End with \\boxed{answer}."
            )
            response = query_ollama(continuation, system=system, temperature=0.2)

        if not response:
            break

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

    # Extract deliberated answer
    delib_answer = extract_answer(full_response)

    # Count original votes for comparison
    orig_winner, orig_votes, orig_total = majority_vote(
        [s[0] for s in solutions]
    )

    return delib_answer, orig_winner, orig_votes, full_response


# ============================================================
# Phase 3: Post-Mortem — reverse-engineer mistakes
# ============================================================

def postmortem(problem_text, correct_answer, solutions, category):
    """
    Phase 3: One collective post-mortem. All wrong experts review together.

    Shows all distinct wrong answers with sample reasoning, gives them the
    correct answer, and has them reverse-engineer where they went wrong
    as a group in a single pass.
    """
    # Collect all wrong answers with traces
    wrong_groups = {}
    for sol in solutions:
        ans, name, enh, trace = sol[0], sol[1], sol[2], sol[3]
        if ans == correct_answer or ans is None:
            continue
        if ans not in wrong_groups:
            wrong_groups[ans] = []
        wrong_groups[ans].append({
            'expert': name,
            'trace': trace[:600],
            'chaos': enh['chaos'],
        })

    if not wrong_groups:
        return ""

    # Build one combined summary of all wrong approaches
    total_wrong = sum(len(g) for g in wrong_groups.values())
    wrong_summary = ""
    for ans, group in sorted(wrong_groups.items(), key=lambda x: -len(x[1])):
        best = min(group, key=lambda g: g['chaos'])
        wrong_summary += (
            f"\n--- WRONG ANSWER: {ans} ({len(group)} experts) ---\n"
            f"Sample reasoning ({best['expert'][:25]}):\n"
            f"{best['trace']}\n"
        )

    system = (
        f"{VOODOO_BASE_PROMPT}\n\n"
        f"You are running a collective POST-MORTEM.\n"
        f"Category: {category}\n\n"
        f"The CORRECT answer is {correct_answer}.\n"
        f"{total_wrong} experts got it wrong across {len(wrong_groups)} distinct wrong answers.\n\n"
        f"Your job — one pass, all together:\n"
        f"1. Look at each wrong approach\n"
        f"2. Work BACKWARDS from the correct answer ({correct_answer})\n"
        f"3. For each wrong answer, find the EXACT STEP where it diverged\n"
        f"4. Write ```python code that proves {correct_answer} is correct\n"
        f"5. One summary: what went wrong and what to do differently\n"
    )

    prompt = (
        f"PROBLEM:\n{problem_text}\n\n"
        f"CORRECT ANSWER: {correct_answer}\n\n"
        f"WRONG APPROACHES:{wrong_summary}\n\n"
        f"Reverse-engineer all of these together. Where did each go wrong? "
        f"Write ```python code proving {correct_answer}. One collective lesson."
    )

    full_response = ""
    for step in range(TIR_DEPTH):
        if step == 0:
            response = query_ollama(prompt, system=system, temperature=0.2)
        else:
            continuation = (
                full_response +
                f"\n\nContinue. Verify with ```python code that {correct_answer} is correct."
            )
            response = query_ollama(continuation, system=system, temperature=0.2)

        if not response:
            break

        full_response += "\n" + response

        code_blocks = re.findall(r'```python(.*?)```', response, re.DOTALL)
        if code_blocks:
            success, output = execute_code(code_blocks[-1].strip())
            if success and output:
                full_response += f"\n```output\n{output[:500]}\n```"
                if '\\boxed' in response:
                    break
            elif not success:
                full_response += f"\n```error\n{output[:200]}\n```"
        else:
            if '\\boxed' in response or 'answer is' in response.lower():
                break

    return full_response[:3000] if full_response else "No analysis generated"


# ============================================================
# Main
# ============================================================

def main():
    global MODEL

    if sys.platform == 'win32':
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')

    _print("=" * 70)
    _print("  VOODOO GENESIS AIMO3 — 50 Super Experts x Parallel x Majority Vote")
    _print("=" * 70)
    _print()

    # Check Ollama
    try:
        req = urllib.request.Request("http://localhost:11434/api/tags")
        with urllib.request.urlopen(req, timeout=5) as resp:
            tags = json.loads(resp.read())
            available = [m['name'] for m in tags.get('models', [])]
            _print(f"  Available models: {', '.join(available[:10])}")

            if MODEL not in available:
                matches = [a for a in available if MODEL.lower() in a.lower()]
                if matches:
                    _print(f"  {MODEL} -> matched to {matches[0]}")
                    MODEL = matches[0]
                else:
                    _print(f"  WARNING: Model '{MODEL}' not found!")
                    return

            _print(f"  Model: {MODEL} (all 50 experts)")
    except Exception as e:
        _print(f"ERROR: Ollama not reachable: {e}")
        return

    # Initialize Genesis Layer
    _print()
    _print("  Initializing Genesis Layer...")
    genesis = GenesisLayer()

    # Load experts
    experts = load_expert_seeds()
    _print(f"  Experts: {len(experts)}")
    _print(f"  Candidates per problem: {NUM_CANDIDATES}")
    _print(f"  TIR depth: {TIR_DEPTH}")
    _print(f"  Parallel workers: {MAX_PARALLEL}")

    # Load problems
    problems = []
    with open(REFERENCE_CSV, 'r', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            problems.append({
                'id': row['id'],
                'problem': row['problem'],
                'answer': int(row['answer']),
            })
    _print(f"  Problems: {len(problems)}")
    _print()

    # Solve
    results = []
    total_correct = 0

    for i, prob in enumerate(problems):
        _print(f"{'=' * 70}")
        _print(f"  Problem {i+1}/{len(problems)} [{prob['id']}]")
        _print(f"  {prob['problem'][:100]}...")
        _print(f"  Known: {prob['answer']}")
        _print()

        t0 = time.time()
        category = classify_problem(prob['problem'])
        _print(f"  Category: {category}")
        _print(f"  Energy: {genesis.energy.status_summary()}")

        # ========== PHASE 0: Pre-Collapse Diagnostic ==========
        _print("  --- Phase 0: Pre-Collapse Diagnostic ---")
        precollapse = precollapse_problem(prob['problem'], genesis)
        _print(f"  Problem signature: chaos={precollapse['chaos']:.2f} mode={precollapse['mode']} "
               f"conf={precollapse['confidence']:.0%} inquiry={precollapse['dominant_inquiry']}")
        _print(f"  Fano routes: {', '.join(precollapse['fano_routes']) if precollapse['fano_routes'] else 'none'}")
        _print(f"  Transponder faults: {precollapse['fault_count']}")
        _print()

        # ========== PHASE 1: Solo Solve (parallel) ==========
        _print(f"  --- Phase 1: Solo Solve ({NUM_CANDIDATES} experts, max {MAX_PARALLEL} parallel) ---")
        all_solutions = [None] * min(NUM_CANDIDATES, len(experts))

        def _solve_one(idx):
            expert = experts[idx]
            model = get_model_for_expert(idx)
            answer, name, enhancement, trace, had_code = solve_candidate(
                prob['problem'], expert, genesis, category, model=model
            )
            return idx, answer, name, enhancement, trace, model, had_code

        with ThreadPoolExecutor(max_workers=MAX_PARALLEL) as pool:
            futures = {
                pool.submit(_solve_one, j): j
                for j in range(min(NUM_CANDIDATES, len(experts)))
            }

            completed = 0
            for future in as_completed(futures):
                idx, answer, name, enhancement, trace, mdl, had_code = future.result()
                all_solutions[idx] = (answer, name, enhancement, trace, had_code)
                completed += 1

                code_tag = "C" if had_code else "T"
                status = "OK" if answer == prob['answer'] else f"{answer}"
                mode = enhancement['cognitive_mode']
                chaos = enhancement['chaos']
                faults = enhancement['fault_count']
                mdl_short = mdl.split(":")[0][:12]
                _print(f"    [{completed:2d}/{NUM_CANDIDATES}] {name[:25]:25s} "
                       f"[{mdl_short:12s}] -> {str(status):>8s}  mode={mode:12s} "
                       f"chaos={chaos:.1f} faults={faults} [{code_tag}]")

        # Phase 1 weighted vote (code-verified answers get 3x weight)
        p1_winner, p1_votes, p1_total = weighted_vote(all_solutions)
        _print()
        _print(f"  Phase 1 weighted vote: {p1_winner} ({p1_votes}/{p1_total} valid)")

        # ========== PHASE 2: Deliberation ==========
        valid_solutions = [s for s in all_solutions if s is not None and s[0] is not None]
        distinct_answers = len(set(s[0] for s in valid_solutions))

        if distinct_answers > 1 and valid_solutions:
            _print()
            _print(f"  --- Phase 2: Deliberation ({distinct_answers} distinct answers) ---")
            delib_answer, orig_winner, orig_votes, delib_trace = deliberate(
                prob['problem'], valid_solutions, category, genesis, precollapse
            )
            _print(f"  Deliberation answer: {delib_answer}")
            _print(f"  Original majority: {orig_winner} ({orig_votes} votes)")

            # Use deliberation answer if it exists, otherwise fall back to majority
            if delib_answer is not None:
                winner = delib_answer
                _print(f"  Using: DELIBERATION answer ({winner})")
            else:
                winner = p1_winner
                _print(f"  Deliberation failed — using: MAJORITY answer ({winner})")
        else:
            winner = p1_winner
            if distinct_answers <= 1 and valid_solutions:
                _print(f"  Phase 2: SKIPPED — unanimous ({winner})")
            else:
                _print(f"  Phase 2: SKIPPED — no valid solutions")

        elapsed = time.time() - t0

        correct = winner == prob['answer'] if winner is not None else False
        if correct:
            total_correct += 1

        _print()
        tag = 'CORRECT' if correct else 'WRONG'
        _print(f"  FINAL: {winner} | Known: {prob['answer']} | {tag}  ({elapsed:.0f}s)")
        _print(f"  Energy: {genesis.energy.status_summary()}")

        # ========== PHASE 3: Post-Mortem (collective reverse-engineer) ==========
        wrong_solutions = [s for s in all_solutions if s is not None and s[0] is not None and s[0] != prob['answer']]
        if wrong_solutions:
            wrong_distinct = len(set(s[0] for s in wrong_solutions))
            _print()
            _print(f"  --- Phase 3: Post-Mortem ({len(wrong_solutions)} wrong, {wrong_distinct} distinct wrong answers) ---")
            analysis = postmortem(
                prob['problem'], prob['answer'], valid_solutions, category
            )
            # Print first 500 chars of the collective analysis
            preview = analysis[:500].replace('\n', '\n    ')
            _print(f"    {preview}...")
        else:
            analysis = ""
            _print("  Phase 3: SKIPPED — all correct or no valid answers")
        _print()

        # ========== Save trace file for WRONG problems only ==========
        if not correct:
            traces_dir = _this_dir / 'traces'
            traces_dir.mkdir(exist_ok=True)
            trace_path = traces_dir / f"wrong_{prob['id']}_{prob['answer']}.txt"
            with open(trace_path, 'w', encoding='utf-8') as tf:
                tf.write(f"PROBLEM: {prob['id']}\n")
                tf.write(f"CORRECT ANSWER: {prob['answer']}\n")
                tf.write(f"OUR ANSWER: {winner}\n")
                tf.write(f"CATEGORY: {category}\n")
                tf.write(f"PRE-COLLAPSE: chaos={precollapse['chaos']:.2f} "
                         f"mode={precollapse['mode']}\n")
                tf.write("=" * 70 + "\n\n")

                # One sample wrong expert's full work
                sample = min(wrong_solutions, key=lambda s: s[2]['chaos'])
                tf.write(f"SAMPLE EXPERT: {sample[1]} (answered {sample[0]})\n")
                tf.write(f"  mode={sample[2]['cognitive_mode']} "
                         f"chaos={sample[2]['chaos']:.2f} "
                         f"faults={sample[2]['fault_count']}\n")
                tf.write("-" * 70 + "\n")
                tf.write(sample[3])  # Full trace
                tf.write("\n\n" + "=" * 70 + "\n\n")

                # Post-mortem analysis
                tf.write("POST-MORTEM (collective reverse-engineer):\n")
                tf.write("-" * 70 + "\n")
                tf.write(analysis if analysis else "No post-mortem generated")
                tf.write("\n")

            _print(f"  Trace saved: {trace_path}")

        phase1_answers = [s[0] if s else None for s in all_solutions]
        results.append({
            'id': prob['id'],
            'category': category,
            'winner': winner,
            'p1_winner': p1_winner,
            'p1_votes': p1_votes,
            'total_valid': p1_total,
            'known': prob['answer'],
            'correct': correct,
            'time': elapsed,
            'all_answers': phase1_answers,
            'distinct_answers': distinct_answers,
            'precollapse': precollapse,
        })

    # Summary
    _print("=" * 70)
    _print(f"  FINAL SCORE: {total_correct}/{len(problems)}")
    _print(f"  Accuracy: {total_correct/len(problems)*100:.1f}%")
    total_time = sum(r['time'] for r in results)
    _print(f"  Total time: {total_time:.0f}s ({total_time/60:.1f}m)")
    _print()
    _print(f"  {'ID':8s} {'Cat':14s} {'P1 Vote':>8s} {'Final':>8s} {'Known':>8s} {'OK':>4s} {'Distinct':>8s}")
    _print(f"  {'-'*8} {'-'*14} {'-'*8} {'-'*8} {'-'*8} {'-'*4} {'-'*8}")
    for r in results:
        ok = "Y" if r['correct'] else "N"
        _print(f"  {r['id']:8s} {r['category']:14s} {str(r.get('p1_winner','')):>8s} "
               f"{str(r['winner']):>8s} {str(r['known']):>8s} {ok:>4s} "
               f"{r.get('distinct_answers', '?'):>8}")
    _print("=" * 70)

    # Expert accuracy
    _print()
    _print(f"  MODEL: {MODEL}")
    expert_correct = 0
    expert_total = 0
    for r in results:
        answers = r.get('all_answers', [])
        known = r['known']
        for a in answers:
            if a is not None:
                expert_total += 1
                if a == known:
                    expert_correct += 1
    pct = (expert_correct / expert_total * 100) if expert_total > 0 else 0
    _print(f"  Expert accuracy: {expert_correct}/{expert_total} ({pct:.1f}%)")
    _print("=" * 70)

    # Save results
    out_path = _qtl_dir / 'genesis_aimo_results.json'
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    _print(f"\n  Results saved to: {out_path}")


if __name__ == '__main__':
    main()
