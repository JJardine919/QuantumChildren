"""
AIMO3 Shell — Interactive math problem solver
Streams responses live so you can see the model thinking.
Supports TIR (executes Python code blocks and feeds results back).

Usage:
  python aimo3_shell.py                    # interactive menu
  python aimo3_shell.py --problem 92ba6a   # solve specific problem
  python aimo3_shell.py --all              # solve all 10
"""

import os
import re
import csv
import sys
import json
import time
import subprocess
import tempfile
import argparse
import requests

# ============================================================
# Config
# ============================================================

OLLAMA_URL = "http://localhost:11434/api/chat"

# Available models — edit this to switch
MODELS = {
    "1": ("deepseek-8b", "hf.co/unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF:Q4_K_XL"),
    "2": ("openmath-14b", "hf.co/bartowski/nvidia_OpenMath-Nemotron-14B-Kaggle-GGUF"),
    "3": ("deepseek-v3.2", "deepseek-v3.2:cloud"),
}

MAX_TOKENS = 16384
TEMPERATURE = 0.3

# ============================================================
# Problems
# ============================================================

PROBLEMS = {
    "0e644e": {"answer": 336, "category": "geometry"},
    "26de63": {"answer": 32951, "category": "number_theory"},
    "424e18": {"answer": 21818, "category": "combinatorics"},
    "42d360": {"answer": 32193, "category": "number_theory"},
    "641659": {"answer": 57447, "category": "geometry"},
    "86e8e5": {"answer": 8687, "category": "number_theory"},
    "92ba6a": {"answer": 50, "category": "algebra"},
    "9c1c5f": {"answer": 580, "category": "algebra"},
    "a295e9": {"answer": 520, "category": "combinatorics"},
    "dd7f5e": {"answer": 160, "category": "algebra"},
}


def load_problem_texts():
    """Load full problem texts from CSV."""
    ref_path = "C:/Users/jimjj/Downloads/aimo3_data/reference.csv"
    texts = {}
    if os.path.exists(ref_path):
        with open(ref_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                texts[row["id"]] = row["problem"]
    return texts


SYSTEM_PROMPT = """You are an expert mathematician solving International Mathematical Olympiad problems.

RULES:
- Solve step by step with rigorous mathematical reasoning
- The answer is ALWAYS a non-negative integer between 0 and 99999
- You can write Python code in ```python blocks to verify calculations
- Double-check all arithmetic
- On the VERY LAST LINE write ONLY: ANSWER: <integer>

STRATEGIES:
- For number theory: use modular arithmetic, CRT, Euler's theorem
- For combinatorics: use generating functions, PIE, recursion
- For geometry: use coordinates, trigonometry, or analytic methods
- For algebra: use substitution, factoring, polynomial manipulation
- WRITE PYTHON CODE to verify intermediate results and final answers
- Always verify your answer is in range [0, 99999]"""


# ============================================================
# Python sandbox for TIR
# ============================================================

def execute_python(code, timeout=30):
    """Execute Python code in a subprocess."""
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True, timeout=timeout,
            cwd=tempfile.gettempdir(),
        )
        output = result.stdout.strip()
        if result.returncode != 0 and result.stderr:
            lines = result.stderr.strip().split("\n")
            output += "\nError: " + "\n".join(lines[-3:])
        return output if output else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: timed out (30s)"
    except Exception as e:
        return f"Error: {e}"


# ============================================================
# Streaming query with TIR
# ============================================================

def stream_solve(model_name, problem_text, tir=True):
    """
    Stream the model's response token by token.
    If TIR is enabled and code blocks appear, execute them and continue.
    Returns the full response text.
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Solve this problem:\n\n{problem_text}"},
    ]

    full_response = ""
    tir_rounds = 0
    max_tir = 3

    while True:
        # Stream the response
        payload = {
            "model": model_name,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": TEMPERATURE,
                "num_predict": MAX_TOKENS,
            },
        }

        try:
            resp = requests.post(OLLAMA_URL, json=payload, stream=True, timeout=None)
            resp.raise_for_status()
        except requests.ConnectionError:
            print("\n[ERROR] Can't connect to Ollama. Is it running?")
            return full_response
        except Exception as e:
            print(f"\n[ERROR] {e}")
            return full_response

        chunk_text = ""
        for line in resp.iter_lines():
            if not line:
                continue
            try:
                data = json.loads(line)
                token = data.get("message", {}).get("content", "")
                if token:
                    chunk_text += token
                    full_response += token
                    print(token, end="", flush=True)

                if data.get("done"):
                    break
            except json.JSONDecodeError:
                continue

        print()  # newline after stream ends

        # Check for Python code blocks (TIR)
        if not tir or tir_rounds >= max_tir:
            break

        code_blocks = re.findall(r'```python\s*\n(.*?)```', chunk_text, re.DOTALL)
        if not code_blocks:
            break

        # Execute last code block
        code = code_blocks[-1]
        tir_rounds += 1
        print(f"\n--- [TIR round {tir_rounds}] Executing Python ---")
        output = execute_python(code)
        print(f">>> {output}")
        print("--- [continuing] ---\n")

        # Feed back to model
        messages.append({"role": "assistant", "content": chunk_text})
        messages.append({
            "role": "user",
            "content": f"Python result:\n```\n{output}\n```\nUse this to verify/correct. End with ANSWER: <integer>",
        })

    return full_response


# ============================================================
# Answer extraction
# ============================================================

def extract_answer(text):
    """Extract integer answer from response."""
    if not text:
        return None

    # Strip thinking tags
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)

    # ANSWER: <number>
    for line in reversed(text.split("\n")):
        m = re.search(r'ANSWER\s*:\s*(\d+)', line, re.IGNORECASE)
        if m:
            val = int(m.group(1))
            return val % 100000 if val > 99999 else val

    # \boxed{<number>}
    boxed = re.findall(r'\\boxed\{(\d+)\}', text)
    if boxed:
        val = int(boxed[-1])
        return val % 100000 if val > 99999 else val

    # "the answer is <number>"
    ans = re.findall(r'(?:the\s+)?(?:answer|remainder|result)\s+is\s+(\d+)', text, re.IGNORECASE)
    if ans:
        val = int(ans[-1])
        return val % 100000 if val > 99999 else val

    return None


# ============================================================
# Interactive shell
# ============================================================

def pick_model():
    """Let user pick a model."""
    print("\nAvailable models:")
    for key, (name, _) in MODELS.items():
        print(f"  [{key}] {name}")
    choice = input("\nPick model [1]: ").strip() or "1"
    if choice in MODELS:
        name, model_id = MODELS[choice]
        print(f"Using: {name}")
        return model_id
    print(f"Invalid choice, using default")
    return MODELS["1"][1]


def pick_problem(texts):
    """Let user pick a problem."""
    print("\nProblems:")
    sorted_ids = sorted(PROBLEMS.keys())
    for i, pid in enumerate(sorted_ids):
        info = PROBLEMS[pid]
        has_text = "OK" if pid in texts else "NO TEXT"
        print(f"  [{i+1:2d}] {pid} [{info['category']:15s}] answer={info['answer']:>6d}  ({has_text})")

    print(f"  [ a] All problems")
    print(f"  [ q] Quit")

    choice = input("\nPick problem: ").strip().lower()
    if choice == "q":
        return None
    if choice == "a":
        return "all"

    try:
        idx = int(choice) - 1
        if 0 <= idx < len(sorted_ids):
            return sorted_ids[idx]
    except ValueError:
        # Maybe they typed the problem ID directly
        if choice in PROBLEMS:
            return choice

    print("Invalid choice")
    return "retry"


def solve_one(model_id, pid, problem_text):
    """Solve one problem and report result."""
    info = PROBLEMS[pid]
    print(f"\n{'='*60}")
    print(f"Problem: {pid} [{info['category']}]")
    print(f"Known answer: {info['answer']}")
    print(f"{'='*60}")
    print(f"\nProblem text: {problem_text[:200]}...")
    print(f"\n{'—'*60}")
    print("Model thinking:\n")

    start = time.time()
    response = stream_solve(model_id, problem_text, tir=True)
    elapsed = time.time() - start

    predicted = extract_answer(response)
    correct = predicted == info["answer"]

    print(f"\n{'—'*60}")
    print(f"Predicted: {predicted}")
    print(f"Correct:   {info['answer']}")
    print(f"Result:    {'CORRECT' if correct else 'WRONG'}")
    print(f"Time:      {elapsed:.0f}s")
    print(f"{'='*60}")

    return predicted, correct, elapsed


def interactive(texts):
    """Interactive shell loop."""
    model_id = pick_model()

    while True:
        choice = pick_problem(texts)

        if choice is None:
            print("Bye.")
            break
        if choice == "retry":
            continue

        if choice == "all":
            correct_count = 0
            total = 0
            results = []
            for pid in sorted(PROBLEMS.keys()):
                if pid not in texts:
                    print(f"Skipping {pid} — no problem text")
                    continue
                predicted, correct, elapsed = solve_one(model_id, pid, texts[pid])
                total += 1
                if correct:
                    correct_count += 1
                results.append((pid, predicted, PROBLEMS[pid]["answer"], correct, elapsed))

            print(f"\n{'='*60}")
            print(f"FINAL SCORE: {correct_count}/{total}")
            print(f"{'='*60}")
            for pid, pred, ans, ok, t in results:
                status = "OK" if ok else "WRONG"
                print(f"  {pid} [{PROBLEMS[pid]['category']:15s}] pred={pred} ans={ans} {status:>5s} {t:.0f}s")

            # Save results
            outfile = f"aimo3_shell_results.json"
            with open(outfile, "w") as f:
                json.dump({
                    "score": f"{correct_count}/{total}",
                    "model": model_id,
                    "results": [
                        {"id": pid, "predicted": pred, "correct": ans, "status": "CORRECT" if ok else "WRONG", "time_s": round(t)}
                        for pid, pred, ans, ok, t in results
                    ]
                }, f, indent=2)
            print(f"Saved: {outfile}")
        else:
            if choice not in texts:
                print(f"No problem text for {choice}")
                continue
            solve_one(model_id, choice, texts[choice])

        print()


# ============================================================
# CLI
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AIMO3 Shell")
    parser.add_argument("--problem", help="Solve a specific problem by ID")
    parser.add_argument("--all", action="store_true", help="Solve all problems")
    parser.add_argument("--model", default="1", help="Model choice (1=deepseek-8b, 2=openmath-14b, 3=deepseek-v3.2)")
    args = parser.parse_args()

    texts = load_problem_texts()
    if not texts:
        print("ERROR: No problem texts found. Place reference.csv at C:/Users/jimjj/Downloads/aimo3_data/reference.csv")
        sys.exit(1)

    print(f"Loaded {len(texts)} problems")

    if args.problem or args.all:
        # CLI mode
        model_id = MODELS.get(args.model, MODELS["1"])[1]
        print(f"Model: {model_id}")

        if args.problem:
            if args.problem in texts:
                solve_one(model_id, args.problem, texts[args.problem])
            else:
                print(f"Problem {args.problem} not found")
        elif args.all:
            # Same as interactive "all" but non-interactive
            for pid in sorted(PROBLEMS.keys()):
                if pid in texts:
                    solve_one(model_id, pid, texts[pid])
    else:
        interactive(texts)
