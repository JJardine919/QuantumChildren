"""
AIMO3 Collapse-Routed Code Execution Solver
=============================================
Voodoo routes by structure. LLM translates to code. Python computes the answer.

Pipeline:
  1. Embed problem → collapse → get structural fingerprint
  2. Route to nearest reference solutions (8.83x clustering edge)
  3. LLM translates problem into executable Python/SymPy code
  4. Execute the code in sandbox → get numeric answer
  5. If code fails, retry with error feedback
  6. Multiple attempts → majority vote on computed answers

The LLM's only job: translate math to code. Python does the math.
"""
import sys
import os
import re
import csv
import json
import time
import traceback
import numpy as np
import requests
from collections import Counter
from io import StringIO
from sentence_transformers import SentenceTransformer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "voodoo"))
from aoi_collapse import aoi_collapse

# ============================================================
# Configuration
# ============================================================

MODEL_NAME = "deepseek-v3.2:cloud"          # code translation only
EMBED_MODEL = "all-MiniLM-L6-v2"           # sentence-transformers, no Ollama
OLLAMA_URL = "http://localhost:11434/api/chat"
NUM_ATTEMPTS = 5
TEMPERATURE = 0.3
MAX_TOKENS = 8000                           # less tokens needed — just code
TOP_K = 2
MAX_SOLUTION_CHARS = 2000
CODE_TIMEOUT = 30                           # seconds per code execution

# ============================================================
# Reference problems
# ============================================================

PROBLEMS = [
    {"id": "0e644e", "answer": 336, "category": "geometry",
     "short": "Triangle ABC, circles, minimal perimeter"},
    {"id": "26de63", "answer": 32951, "category": "number_theory",
     "short": "Double sum, floor function, 2^k divisibility"},
    {"id": "424e18", "answer": 21818, "category": "combinatorics",
     "short": "Tournament 2^20 runners, scoring orderings"},
    {"id": "42d360", "answer": 32193, "category": "number_theory",
     "short": "Base-b digit sum game, max moves"},
    {"id": "641659", "answer": 57447, "category": "geometry",
     "short": "Triangle, incircle, circumcircle, Fibonacci"},
    {"id": "86e8e5", "answer": 8687, "category": "number_theory",
     "short": "n-Norwegian divisors, floor, coprime p/q"},
    {"id": "92ba6a", "answer": 50, "category": "algebra",
     "short": "Alice Bob sweets and ages, word problem"},
    {"id": "9c1c5f", "answer": 580, "category": "algebra",
     "short": "Functional equation f(m)+f(n)=f(m+n+mn)"},
    {"id": "a295e9", "answer": 520, "category": "combinatorics",
     "short": "500x500 square, k rectangles, distinct perimeters"},
    {"id": "dd7f5e", "answer": 160, "category": "algebra",
     "short": "Shifty functions, shift operator, convolution"},
]

KNOWN_ANSWERS = {p["id"]: p["answer"] for p in PROBLEMS}

CHAOS_BANDS = [
    (2.0, "calm and structured"),
    (5.0, "moderately complex"),
    (8.0, "highly complex"),
    (float('inf'), "extremely chaotic"),
]


# ============================================================
# Core functions (same as collapse_solver)
# ============================================================

# Load embedding model once at module level
_EMBED_MODEL = None
def _get_embed_model():
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        print(f"Loading embedding model: {EMBED_MODEL}...", flush=True)
        _EMBED_MODEL = SentenceTransformer(EMBED_MODEL)
        print(f"  Loaded. Dim: {_EMBED_MODEL.get_sentence_embedding_dimension()}", flush=True)
    return _EMBED_MODEL

def embed(text):
    model = _get_embed_model()
    emb = model.encode(text, convert_to_numpy=True)
    return emb.astype(np.float64)

def project_to_24d(vec):
    target = 24
    pad_to = int(np.ceil(len(vec) / target)) * target
    padded = np.zeros(pad_to)
    padded[:len(vec)] = vec
    folded = padded.reshape(-1, target).sum(axis=0)
    norm = np.linalg.norm(folded)
    if norm > 0:
        folded = folded * (4.0 / norm)
    return folded

def cosine_sim(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))

def chaos_description(chaos_level):
    normalized = min(chaos_level / 5.0, 10.0)
    for threshold, desc in CHAOS_BANDS:
        if normalized < threshold:
            return desc
    return CHAOS_BANDS[-1][1]


# ============================================================
# Reference cache
# ============================================================

def build_reference_cache(full_problems=None):
    print("Building reference fingerprint cache...", flush=True)
    cache = []
    for prob in PROBLEMS:
        pid = prob["id"]
        full_text = prob.get("problem", prob["short"])
        if full_problems:
            for fp in full_problems:
                if fp["id"] == pid:
                    full_text = fp["problem"]
                    break

        emb = embed(full_text)
        proj = project_to_24d(emb)
        collapse = aoi_collapse(proj)

        sol_path = os.path.join(os.path.dirname(__file__),
                                "aimo3_solutions", f"ref_{pid}_ans{prob['answer']}.txt")
        solution_text = ""
        if os.path.exists(sol_path):
            with open(sol_path, "r", encoding="utf-8") as f:
                content = f.read()
            marker = "VOODOO'S SOLUTION:"
            idx = content.find(marker)
            if idx >= 0:
                solution_text = content[idx + len(marker):].strip()

        cache.append({
            "id": pid, "answer": prob["answer"], "category": prob["category"],
            "short": prob["short"], "problem_text": full_text,
            "collapse": collapse, "fingerprint": collapse["personality_embedding"],
            "solution_text": solution_text,
        })
        print(f"  Cached {pid} [{prob['category']}]", flush=True)

    print(f"Cache built: {len(cache)} problems\n", flush=True)
    return cache


def find_nearest(fingerprint, cache, exclude_id=None, top_k=TOP_K):
    scored = []
    for ref in cache:
        if ref["id"] == exclude_id:
            continue
        sim = cosine_sim(fingerprint, ref["fingerprint"])
        scored.append((sim, ref))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:top_k]


# ============================================================
# Safe code execution
# ============================================================

def execute_code(code_str, timeout=CODE_TIMEOUT):
    """
    Execute Python code in a restricted environment.
    Returns (success, output_or_error).
    """
    # Allowed imports for math computation
    allowed_globals = {"__builtins__": {}}

    # Pre-import safe modules
    import math
    import itertools
    import functools
    try:
        import sympy
        has_sympy = True
    except ImportError:
        has_sympy = False

    safe_modules = {
        "math": math,
        "itertools": itertools,
        "functools": functools,
        "range": range,
        "len": len,
        "int": int,
        "float": float,
        "str": str,
        "list": list,
        "dict": dict,
        "tuple": tuple,
        "set": set,
        "sum": sum,
        "min": min,
        "max": max,
        "abs": abs,
        "pow": pow,
        "round": round,
        "sorted": sorted,
        "enumerate": enumerate,
        "zip": zip,
        "map": map,
        "filter": filter,
        "any": any,
        "all": all,
        "print": print,
        "True": True,
        "False": False,
        "None": None,
    }
    if has_sympy:
        safe_modules["sympy"] = sympy

    allowed_globals.update(safe_modules)

    # Capture stdout
    old_stdout = sys.stdout
    sys.stdout = captured = StringIO()

    try:
        import signal

        # Windows doesn't support SIGALRM, use threading timeout
        import threading

        result = {"success": False, "output": "", "error": ""}

        def run_code():
            try:
                exec(code_str, allowed_globals)
                result["success"] = True
                result["output"] = captured.getvalue()
            except Exception as e:
                result["error"] = f"{type(e).__name__}: {e}"

        thread = threading.Thread(target=run_code)
        thread.start()
        thread.join(timeout=timeout)

        if thread.is_alive():
            return False, f"TIMEOUT: Code execution exceeded {timeout}s"

        if result["success"]:
            return True, result["output"]
        else:
            return False, result["error"]

    except Exception as e:
        return False, f"Execution error: {e}"
    finally:
        sys.stdout = old_stdout


def extract_answer_from_output(output):
    """Extract integer answer from code execution output."""
    if not output or not output.strip():
        return None

    lines = output.strip().split("\n")

    # Look for ANSWER: pattern
    for line in reversed(lines):
        match = re.search(r'ANSWER\s*:\s*(\d+)', line, re.IGNORECASE)
        if match:
            val = int(match.group(1))
            return val % 100000 if val > 99999 else val

    # Look for last printed number
    for line in reversed(lines):
        line = line.strip()
        # Pure number line
        if re.match(r'^\d+$', line):
            val = int(line)
            return val % 100000 if val > 99999 else val

    # Any number in the last few lines
    for line in reversed(lines[-5:]):
        nums = re.findall(r'\b(\d+)\b', line)
        if nums:
            val = int(nums[-1])
            if 0 <= val <= 99999:
                return val

    return None


# ============================================================
# Code generation prompt
# ============================================================

def build_code_prompt(problem_text, nearest_refs, query_collapse):
    """Ask the LLM to translate the problem into executable Python code."""

    chaos = query_collapse["chaos_level"]
    chaos_desc = chaos_description(chaos)
    intent = query_collapse["intent_magnitude"]

    ref_categories = [ref["category"] for _, ref in nearest_refs]
    likely_category = max(set(ref_categories), key=ref_categories.count)

    # Brief category hint only — no solution text (causes explanations instead of code)
    ref_hints = ", ".join(f"{ref['short']}" for _, ref in nearest_refs)

    system = f"""Write ONLY executable Python code. No markdown. No explanations. No backticks.
Use sympy for algebra/number theory. Use itertools for combinatorics.
End with: print(f"ANSWER: {{result}}")
Problem type: {likely_category.upper().replace('_', ' ')}
Similar problems: {ref_hints}"""

    user = f"""{problem_text}

Python code to solve this. print(f"ANSWER: {{result}}") at end."""

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def build_retry_prompt(problem_text, code, error, messages):
    """Build a retry prompt when code execution fails."""
    messages.append({"role": "assistant", "content": f"```python\n{code}\n```"})
    messages.append({
        "role": "user",
        "content": f"That code failed with error:\n{error}\n\nFix the code. Write ONLY the corrected Python code. End with print(f\"ANSWER: {{result}}\")"
    })
    return messages


# ============================================================
# Extract code from LLM response
# ============================================================

def extract_code(response_text):
    """Extract Python code from LLM response."""
    if not response_text:
        return None

    text = response_text.strip()

    # Try to find code block with backticks
    code_blocks = re.findall(r'```(?:python)?\s*\n(.*?)```', text, re.DOTALL)
    if code_blocks:
        return code_blocks[-1].strip()

    # DeepSeek often writes raw code without backticks.
    # Check if the response IS code by looking for code patterns.
    lines = text.split("\n")
    code_lines = []
    for line in lines:
        stripped = line.strip()
        # Skip empty lines between code
        if not stripped and code_lines:
            code_lines.append(line)
            continue
        # Code-like lines
        if (stripped.startswith(("import ", "from ", "def ", "class ", "#", "for ", "while ",
                                 "if ", "elif ", "else:", "try:", "except", "with ",
                                 "result", "answer", "print(", "n =", "x =", "N =",
                                 "M =", "k =", "p =", "q =", "return "))
            or re.match(r'^[a-zA-Z_]\w*\s*=', stripped)
            or re.match(r'^[a-zA-Z_]\w*\s*\(', stripped)
            or re.match(r'^[a-zA-Z_]\w*\s*\+=', stripped)
            or stripped.startswith(("    ", "\t"))):
            code_lines.append(line)

    if code_lines:
        return "\n".join(code_lines)

    # Last resort: if there's any print statement, grab everything
    if "print(" in text:
        return text

    return None


# ============================================================
# Solver
# ============================================================

def solve_with_compute(problem_text, cache, exclude_id=None):
    """
    Collapse-route → LLM translates to code → Python computes.
    Returns (predicted_answer, routing_info).
    """
    # Collapse routing
    emb = embed(problem_text)
    proj = project_to_24d(emb)
    collapse = aoi_collapse(proj)
    fingerprint = collapse["personality_embedding"]
    nearest = find_nearest(fingerprint, cache, exclude_id=exclude_id, top_k=TOP_K)

    print(f"  Routing:", flush=True)
    print(f"    Chaos: {collapse['chaos_level']:.3f} ({chaos_description(collapse['chaos_level'])})", flush=True)
    for sim, ref in nearest:
        print(f"    Match: {ref['id']} [{ref['category']}] sim={sim:.3f}", flush=True)

    # Build initial prompt
    messages = build_code_prompt(problem_text, nearest, collapse)

    answers = []
    codes_tried = []

    for attempt in range(NUM_ATTEMPTS):
        try:
            temp = TEMPERATURE + (attempt * 0.1)
            payload = {
                "model": MODEL_NAME,
                "messages": messages if attempt == 0 else build_code_prompt(problem_text, nearest, collapse),
                "stream": False,
                "options": {
                    "temperature": min(temp, 1.0),
                    "num_predict": MAX_TOKENS,
                },
            }
            resp = requests.post(OLLAMA_URL, json=payload, timeout=600)
            resp.raise_for_status()
            reply = resp.json()["message"]["content"]

            # Extract code
            code = extract_code(reply)
            if not code:
                print(f"    Attempt {attempt+1}/{NUM_ATTEMPTS}: no code extracted", flush=True)
                continue

            codes_tried.append(code)

            # Execute code
            success, output = execute_code(code)

            if success:
                answer = extract_answer_from_output(output)
                if answer is not None:
                    answers.append(answer)
                    print(f"    Attempt {attempt+1}/{NUM_ATTEMPTS}: COMPUTED {answer}", flush=True)
                else:
                    print(f"    Attempt {attempt+1}/{NUM_ATTEMPTS}: code ran but no answer in output", flush=True)
                    print(f"      Output: {output[:200]}", flush=True)
            else:
                print(f"    Attempt {attempt+1}/{NUM_ATTEMPTS}: code FAILED: {output[:150]}", flush=True)

                # Retry with error feedback (only on first failure per attempt)
                retry_msgs = build_retry_prompt(problem_text, code, output,
                    list(build_code_prompt(problem_text, nearest, collapse)))
                try:
                    retry_payload = {
                        "model": MODEL_NAME,
                        "messages": retry_msgs,
                        "stream": False,
                        "options": {"temperature": min(temp + 0.1, 1.0), "num_predict": MAX_TOKENS},
                    }
                    retry_resp = requests.post(OLLAMA_URL, json=retry_payload, timeout=600)
                    retry_resp.raise_for_status()
                    retry_reply = retry_resp.json()["message"]["content"]
                    retry_code = extract_code(retry_reply)
                    if retry_code:
                        success2, output2 = execute_code(retry_code)
                        if success2:
                            answer2 = extract_answer_from_output(output2)
                            if answer2 is not None:
                                answers.append(answer2)
                                print(f"      Retry: COMPUTED {answer2}", flush=True)
                            else:
                                print(f"      Retry: ran but no answer", flush=True)
                        else:
                            print(f"      Retry: still failed: {output2[:100]}", flush=True)
                except Exception as e:
                    print(f"      Retry error: {e}", flush=True)

        except Exception as e:
            print(f"    Attempt {attempt+1}/{NUM_ATTEMPTS}: ERROR - {e}", flush=True)

    if not answers:
        predicted = 0
    else:
        counter = Counter(answers)
        predicted, count = counter.most_common(1)[0]
        print(f"    Majority vote: {predicted} (appeared {count}/{len(answers)} times)", flush=True)

    routing_info = {
        "chaos": collapse["chaos_level"],
        "intent": collapse["intent_magnitude"],
        "control_norm": collapse["control_norm"],
        "nearest": [(sim, ref["id"], ref["category"]) for sim, ref in nearest],
        "all_answers": answers,
        "num_codes_tried": len(codes_tried),
    }

    return predicted, routing_info


# ============================================================
# Test harness
# ============================================================

def main():
    ref_path = "C:/Users/jimjj/Downloads/aimo3_data/reference.csv"
    full_problems = []
    if os.path.exists(ref_path):
        with open(ref_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                full_problems.append({"id": row["id"], "problem": row["problem"]})
        print(f"Loaded {len(full_problems)} full problem texts\n", flush=True)

    cache = build_reference_cache(full_problems)

    print("=" * 70, flush=True)
    print("VOODOO — COLLAPSE-ROUTED CODE EXECUTION SOLVER", flush=True)
    print(f"Model (translator): {MODEL_NAME}", flush=True)
    print(f"Compute engine: Python + SymPy", flush=True)
    print(f"Routing: associator fingerprint (8.83x edge)", flush=True)
    print(f"Attempts: {NUM_ATTEMPTS} | Retries on failure: YES", flush=True)
    print("=" * 70, flush=True)

    correct = 0
    total = 0
    results = []
    start_all = time.time()

    for prob_info in cache:
        total += 1
        pid = prob_info["id"]
        known = prob_info["answer"]

        print(f"\n{'#'*70}", flush=True)
        print(f"PROBLEM {total}/10: {pid} [{prob_info['category']}] (known: {known})", flush=True)
        print(f"{'#'*70}", flush=True)

        start = time.time()
        predicted, routing = solve_with_compute(
            prob_info["problem_text"], cache, exclude_id=pid
        )
        elapsed = time.time() - start
        is_correct = predicted == known

        if is_correct:
            correct += 1

        status = "CORRECT" if is_correct else "WRONG"
        print(f"\n  >>> {pid}: Predicted={predicted} | Correct={known} | {status} | {elapsed:.0f}s", flush=True)

        results.append({
            "id": pid,
            "category": prob_info["category"],
            "predicted": predicted,
            "correct": known,
            "status": status,
            "time_s": round(elapsed),
            "routing": routing,
        })

    elapsed_all = time.time() - start_all

    print(f"\n{'='*70}", flush=True)
    print(f"FINAL SCORE: {correct}/{total} ({100*correct/total:.0f}%)", flush=True)
    print(f"Total time: {elapsed_all/60:.1f} minutes", flush=True)
    print(f"{'='*70}", flush=True)

    print(f"\nComparison:", flush=True)
    print(f"  Baseline (Nemotron, no routing):     2/10", flush=True)
    print(f"  DeepSeek v3.2 (with training):       2/10", flush=True)
    print(f"  Collapse-routed (LLM reasoning):     2/10", flush=True)
    print(f"  Collapse-routed CODE EXECUTION:      {correct}/{total}", flush=True)

    print(f"\nPer-problem:", flush=True)
    for r in results:
        nearest_str = ", ".join(f"{rid}[{cat}]" for _, rid, cat in r["routing"]["nearest"])
        print(f"  [{r['category']:15s}] {r['id']}: pred={r['predicted']:>6d} correct={r['correct']:>6d} "
              f"{r['status']:>7s} | codes={r['routing']['num_codes_tried']} | routed: {nearest_str}", flush=True)

    # Save
    outfile = "aimo3_collapse_compute_results.json"
    with open(outfile, "w") as f:
        def convert(obj):
            if isinstance(obj, (np.integer,)): return int(obj)
            if isinstance(obj, (np.floating,)): return float(obj)
            if isinstance(obj, np.ndarray): return obj.tolist()
            return obj
        json.dump({
            "score": f"{correct}/{total}",
            "time_minutes": round(elapsed_all / 60, 1),
            "model": MODEL_NAME,
            "compute": "python+sympy",
            "routing": "associator_fingerprint",
            "results": results,
        }, f, indent=2, default=convert)
    print(f"\nResults saved to {outfile}", flush=True)


if __name__ == "__main__":
    main()
