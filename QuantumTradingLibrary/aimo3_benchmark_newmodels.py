"""
AIMO3 Benchmark — OpenMath-Nemotron-14B vs DeepSeek-R1-0528-Qwen3-8B
=====================================================================
Head-to-head comparison on the 10 reference problems.
No collapse routing — pure model capability test.

OpenMath-Nemotron supports TIR (Tool-Integrated Reasoning) where the
model writes Python code in ```python blocks, we execute it, and feed
the output back so it can verify its reasoning.

Usage:
  python aimo3_benchmark_newmodels.py
  python aimo3_benchmark_newmodels.py --model openmath   # just OpenMath
  python aimo3_benchmark_newmodels.py --model deepseek    # just DeepSeek
"""

import os
import re
import csv
import json
import time
import sys
import subprocess
import tempfile
import argparse
import requests
from collections import Counter

# ============================================================
# Config
# ============================================================

OLLAMA_URL = "http://localhost:11434/api/chat"

MODELS = {
    "openmath": "hf.co/bartowski/nvidia_OpenMath-Nemotron-14B-Kaggle-GGUF",
    "deepseek": "hf.co/unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF:Q4_K_XL",
}

NUM_ATTEMPTS = 2          # majority voting rounds per problem
TEMPERATURE = 0.3
MAX_TOKENS = 4096         # reduced to avoid timeouts on CPU
TIR_MAX_ROUNDS = 2        # max code execution rounds for TIR

# ============================================================
# 10 reference problems (stubs — full text from CSV)
# ============================================================

PROBLEM_IDS = [
    {"id": "0e644e", "answer": 336, "category": "geometry"},
    {"id": "26de63", "answer": 32951, "category": "number_theory"},
    {"id": "424e18", "answer": 21818, "category": "combinatorics"},
    {"id": "42d360", "answer": 32193, "category": "number_theory"},
    {"id": "641659", "answer": 57447, "category": "geometry"},
    {"id": "86e8e5", "answer": 8687, "category": "number_theory"},
    {"id": "92ba6a", "answer": 50, "category": "algebra"},
    {"id": "9c1c5f", "answer": 580, "category": "algebra"},
    {"id": "a295e9", "answer": 520, "category": "combinatorics"},
    {"id": "dd7f5e", "answer": 160, "category": "algebra"},
]


def load_problems():
    """Load full problem texts from reference CSV."""
    ref_path = "C:/Users/jimjj/Downloads/aimo3_data/reference.csv"
    problems = {}
    if os.path.exists(ref_path):
        with open(ref_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                problems[row["id"]] = row["problem"]
        print(f"Loaded {len(problems)} problems from CSV")
    else:
        print("WARNING: reference.csv not found at", ref_path)
        print("Place the AIMO3 reference data at that path.")
        sys.exit(1)
    return problems


# ============================================================
# Python sandbox for TIR
# ============================================================

def execute_python(code, timeout=30):
    """Execute Python code in a subprocess sandbox. Returns stdout or error."""
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=tempfile.gettempdir(),
        )
        output = result.stdout.strip()
        if result.returncode != 0 and result.stderr:
            error_lines = result.stderr.strip().split("\n")
            # Just the last few lines of error
            output += "\nError: " + "\n".join(error_lines[-3:])
        return output if output else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Code execution timed out (30s limit)"
    except Exception as e:
        return f"Error: {e}"


def extract_python_blocks(text):
    """Extract ```python ... ``` code blocks from model output."""
    blocks = re.findall(r'```python\s*\n(.*?)```', text, re.DOTALL)
    return blocks


# ============================================================
# System prompts
# ============================================================

OPENMATH_SYSTEM = """You are an expert mathematician solving International Mathematical Olympiad problems.

RULES:
- Solve step by step with rigorous mathematical reasoning
- The answer is ALWAYS a non-negative integer between 0 and 99999
- You can write Python code in ```python blocks to verify calculations
- The code will be executed and results shown to you
- Double-check all arithmetic
- On the VERY LAST LINE write ONLY: ANSWER: <integer>

STRATEGIES:
- For number theory: use modular arithmetic, CRT, Euler's theorem
- For combinatorics: use generating functions, PIE, recursion
- For geometry: use coordinates, trigonometry, or analytic methods
- For algebra: use substitution, factoring, polynomial manipulation
- For functional equations: try substitutions like f(1), f(0), f(m)=f(n), etc.
- WRITE PYTHON CODE to verify intermediate results and final answers
- Always verify your answer is in range [0, 99999]"""

DEEPSEEK_SYSTEM = """You are an expert mathematician solving International Mathematical Olympiad problems.

RULES:
- Solve step by step with rigorous mathematical reasoning
- The answer is ALWAYS a non-negative integer between 0 and 99999
- You can write Python code in ```python blocks to verify calculations
- The code will be executed and results shown to you
- Double-check all arithmetic, especially modular computations
- On the VERY LAST LINE write ONLY: ANSWER: <integer>

STRATEGIES:
- For number theory: use modular arithmetic, CRT, Euler's theorem
- For combinatorics: use generating functions, PIE, recursion
- For geometry: use coordinates, trigonometry, or analytic methods
- For algebra: use substitution, factoring, polynomial manipulation
- For functional equations: try substitutions like f(1), f(0), f(m)=f(n), etc.
- WRITE PYTHON CODE to verify intermediate results and final answers
- Always verify your answer is in range [0, 99999]"""


# ============================================================
# Answer extraction
# ============================================================

def extract_answer(response_text):
    """Extract integer answer from LLM response."""
    if not response_text:
        return None
    text = response_text.strip()

    # Remove thinking tags if present (DeepSeek-R1 uses <think>...</think>)
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)

    # ANSWER: <number>
    for line in reversed(text.split("\n")):
        line = line.strip()
        match = re.search(r'ANSWER\s*:\s*(\d+)', line, re.IGNORECASE)
        if match:
            val = int(match.group(1))
            return val % 100000 if val > 99999 else val

    # \boxed{<number>}
    boxed = re.findall(r'\\boxed\{(\d+)\}', text)
    if boxed:
        val = int(boxed[-1])
        return val % 100000 if val > 99999 else val

    # "the answer is <number>"
    ans_match = re.findall(r'(?:the\s+)?(?:answer|remainder|result)\s+is\s+(\d+)', text, re.IGNORECASE)
    if ans_match:
        val = int(ans_match[-1])
        return val % 100000 if val > 99999 else val

    # Last reasonable number
    all_nums = re.findall(r'\b(\d+)\b', text)
    candidates = [int(n) for n in all_nums if 1 < int(n) <= 99999]
    if candidates:
        return candidates[-1]

    return None


# ============================================================
# Query with TIR (Tool-Integrated Reasoning)
# ============================================================

def query_with_tir(model_name, problem_text, system_prompt, temperature=0.3):
    """
    Query the model. If it produces Python code blocks, execute them
    and feed results back (TIR loop).
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Solve this problem:\n\n{problem_text}"},
    ]

    full_response = ""

    for tir_round in range(TIR_MAX_ROUNDS + 1):
        payload = {
            "model": model_name,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": MAX_TOKENS,
            },
        }

        resp = requests.post(OLLAMA_URL, json=payload, timeout=600)
        resp.raise_for_status()
        reply = resp.json()["message"]["content"]
        full_response += reply

        # Check for Python code blocks
        code_blocks = extract_python_blocks(reply)

        if not code_blocks or tir_round >= TIR_MAX_ROUNDS:
            # No code or max rounds reached — we're done
            break

        # Execute the LAST code block and feed result back
        code = code_blocks[-1]
        print(f"      [TIR round {tir_round+1}] executing Python ({len(code)} chars)...", flush=True)
        output = execute_python(code)
        print(f"      [TIR result] {output[:200]}", flush=True)

        # Add assistant message and tool result
        messages.append({"role": "assistant", "content": reply})
        messages.append({
            "role": "user",
            "content": f"Python execution result:\n```\n{output}\n```\nContinue solving. Use this result to verify or correct your work. End with ANSWER: <integer>",
        })

    return full_response


# ============================================================
# Solve with majority voting
# ============================================================

def solve_problem(model_key, model_name, problem_text, system_prompt):
    """Solve with majority voting. Returns (predicted, all_answers)."""
    answers = []
    use_tir = True  # TIR for all models

    for i in range(NUM_ATTEMPTS):
        try:
            temp = TEMPERATURE + (i * 0.1)

            if use_tir:
                response = query_with_tir(model_name, problem_text, system_prompt, temperature=min(temp, 1.0))
            else:
                # Standard query (DeepSeek R1 does its own chain-of-thought)
                payload = {
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": f"Solve this problem:\n\n{problem_text}"},
                    ],
                    "stream": False,
                    "options": {
                        "temperature": min(temp, 1.0),
                        "num_predict": MAX_TOKENS,
                    },
                }
                resp = requests.post(OLLAMA_URL, json=payload, timeout=600)
                resp.raise_for_status()
                response = resp.json()["message"]["content"]

            answer = extract_answer(response)
            if answer is not None:
                answers.append(answer)
                print(f"    Attempt {i+1}/{NUM_ATTEMPTS}: {answer}", flush=True)
            else:
                print(f"    Attempt {i+1}/{NUM_ATTEMPTS}: no answer extracted", flush=True)

        except Exception as e:
            print(f"    Attempt {i+1}/{NUM_ATTEMPTS}: ERROR - {e}", flush=True)

    if not answers:
        return 0, []

    counter = Counter(answers)
    predicted, count = counter.most_common(1)[0]
    print(f"    Majority: {predicted} ({count}/{len(answers)})", flush=True)
    return predicted, answers


# ============================================================
# Main benchmark
# ============================================================

def run_benchmark(model_keys):
    """Run benchmark for specified models."""
    problems_text = load_problems()

    for model_key in model_keys:
        model_name = MODELS[model_key]
        system_prompt = OPENMATH_SYSTEM if model_key == "openmath" else DEEPSEEK_SYSTEM
        use_tir = model_key == "openmath"

        print(f"\n{'='*70}")
        print(f"BENCHMARKING: {model_key}")
        print(f"Model: {model_name}")
        print(f"TIR (code execution): {'YES' if use_tir else 'NO'}")
        print(f"Attempts per problem: {NUM_ATTEMPTS}")
        print(f"{'='*70}\n")

        correct = 0
        total = 0
        results = []
        start_all = time.time()

        for prob in PROBLEM_IDS:
            pid = prob["id"]
            known = prob["answer"]
            category = prob["category"]

            if pid not in problems_text:
                print(f"  SKIP {pid}: no problem text found")
                continue

            total += 1
            print(f"\n--- Problem {total}/10: {pid} [{category}] (answer: {known}) ---", flush=True)

            start = time.time()
            predicted, all_answers = solve_problem(
                model_key, model_name, problems_text[pid], system_prompt
            )
            elapsed = time.time() - start

            is_correct = predicted == known
            if is_correct:
                correct += 1

            status = "CORRECT" if is_correct else "WRONG"
            print(f"  >>> {status}: predicted={predicted} correct={known} ({elapsed:.0f}s)", flush=True)

            results.append({
                "id": pid,
                "category": category,
                "predicted": predicted,
                "correct": known,
                "status": status,
                "time_s": round(elapsed),
                "all_answers": all_answers,
            })

        elapsed_all = time.time() - start_all

        # Summary
        print(f"\n{'='*70}")
        print(f"FINAL SCORE [{model_key}]: {correct}/{total}")
        print(f"Time: {elapsed_all/60:.1f} minutes")
        print(f"{'='*70}")

        for r in results:
            print(f"  [{r['category']:15s}] {r['id']}: pred={r['predicted']:>6d} "
                  f"correct={r['correct']:>6d} {r['status']:>7s} answers={r['all_answers']}")

        # Compare
        print(f"\nComparison:")
        print(f"  DeepSeek-v3.2:cloud (previous best): 2/10")
        print(f"  Nemotron-3-super (previous):         2/10")
        print(f"  {model_key} (this run):              {correct}/{total}")

        # Save results
        outfile = f"aimo3_benchmark_{model_key}_results.json"
        with open(outfile, "w") as f:
            json.dump({
                "score": f"{correct}/{total}",
                "time_minutes": round(elapsed_all / 60, 1),
                "model": model_name,
                "model_key": model_key,
                "tir_enabled": use_tir,
                "num_attempts": NUM_ATTEMPTS,
                "temperature": TEMPERATURE,
                "results": results,
            }, f, indent=2)
        print(f"\nSaved: {outfile}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AIMO3 Model Benchmark")
    parser.add_argument("--model", choices=["openmath", "deepseek", "both"],
                        default="both", help="Which model(s) to benchmark")
    args = parser.parse_args()

    if args.model == "both":
        run_benchmark(["openmath", "deepseek"])
    else:
        run_benchmark([args.model])
