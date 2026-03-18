"""
AIMO Progress Prize 3 — Kaggle Submission
Voodoo (AOI Collapse) + Open-Weight LLM Math Solver

This is the inference server that Kaggle runs. It receives math problems
one at a time and returns integer answers (0-99999).

Architecture:
  1. Problem comes in as LaTeX text
  2. LLM reasons through the problem step-by-step
  3. Multiple attempts with majority voting
  4. Extract integer answer from response
  5. Return answer

For Kaggle: this runs on their H100 GPUs with vLLM or similar.
For local testing: uses Ollama.

Usage (local test):
  python aimo3_submission.py
"""

import os
import re
import json
import time
import requests
import polars as pl
from collections import Counter
from pathlib import Path

# ============================================================
# Config — switch between local (Ollama) and Kaggle (vLLM)
# ============================================================

IS_KAGGLE = os.getenv("KAGGLE_IS_COMPETITION_RERUN") is not None or os.path.exists("/kaggle")

if IS_KAGGLE:
    # On Kaggle: use vLLM with a local open-weight model
    # Model must be open-weight and released before March 15, 2026
    INFERENCE_URL = "http://localhost:8000/v1/chat/completions"  # vLLM server
    MODEL_NAME = "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B"  # open-weight math model
    MAX_TOKENS = 16000
    NUM_ATTEMPTS = 8  # majority voting attempts per problem
    TEMPERATURE = 0.7  # diversity for voting
else:
    # Local: use Ollama
    INFERENCE_URL = "http://localhost:11434/api/chat"
    MODEL_NAME = "nemotron-3-super:cloud"
    MAX_TOKENS = 10000
    NUM_ATTEMPTS = 3
    TEMPERATURE = 0.3


# ============================================================
# System prompt for math solving
# ============================================================

MATH_SYSTEM_PROMPT = """You are an expert mathematician competing in the AI Mathematical Olympiad.

RULES:
- Solve the problem step by step with rigorous mathematical reasoning
- The answer is ALWAYS a non-negative integer between 0 and 99999 inclusive
- Show your work clearly
- If the problem asks for a remainder when divided by some number, compute that remainder
- If you need to compute large values, reason about them modularly
- Double-check your arithmetic
- On the VERY LAST LINE of your response, write ONLY: ANSWER: <integer>
- Nothing else on that last line

STRATEGIES:
- For number theory: use modular arithmetic, CRT, Euler's theorem
- For combinatorics: use generating functions, PIE, recursion
- For geometry: use coordinates, trigonometry, or synthetic methods
- For algebra: use substitution, factoring, polynomial manipulation
- For functional equations: try substitutions like m=n, m=1, etc.
- Always verify your answer makes sense (0 <= answer <= 99999)
"""


# ============================================================
# LLM query functions
# ============================================================

def query_ollama(problem_text, temperature=None):
    """Query Ollama (local testing)."""
    temp = temperature if temperature is not None else TEMPERATURE
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": MATH_SYSTEM_PROMPT},
            {"role": "user", "content": f"Solve this problem:\n\n{problem_text}"},
        ],
        "stream": False,
        "options": {
            "temperature": temp,
            "num_predict": MAX_TOKENS,
        },
    }
    resp = requests.post(INFERENCE_URL, json=payload, timeout=600)
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def query_vllm(problem_text, temperature=None):
    """Query vLLM (Kaggle runtime)."""
    temp = temperature if temperature is not None else TEMPERATURE
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": MATH_SYSTEM_PROMPT},
            {"role": "user", "content": f"Solve this problem:\n\n{problem_text}"},
        ],
        "max_tokens": MAX_TOKENS,
        "temperature": temp,
    }
    resp = requests.post(INFERENCE_URL, json=payload, timeout=600)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def query_llm(problem_text, temperature=None):
    """Query the appropriate LLM based on environment."""
    if IS_KAGGLE:
        return query_vllm(problem_text, temperature)
    else:
        return query_ollama(problem_text, temperature)


# ============================================================
# Answer extraction
# ============================================================

def extract_answer(response_text):
    """Extract integer answer from LLM response.

    Looks for patterns like:
    - ANSWER: 336
    - The answer is 336
    - \\boxed{336}
    - Final answer: 336
    """
    if not response_text:
        return None

    text = response_text.strip()

    # Pattern 1: ANSWER: <number> (our requested format)
    for line in reversed(text.split("\n")):
        line = line.strip()
        match = re.search(r'ANSWER\s*:\s*(\d+)', line, re.IGNORECASE)
        if match:
            val = int(match.group(1))
            if 0 <= val <= 99999:
                return val

    # Pattern 2: \boxed{<number>} (common in math LLM outputs)
    boxed = re.findall(r'\\boxed\{(\d+)\}', text)
    if boxed:
        val = int(boxed[-1])  # take last boxed answer
        if 0 <= val <= 99999:
            return val

    # Pattern 3: "the answer is <number>" or "the remainder is <number>"
    ans_match = re.findall(r'(?:the\s+)?(?:answer|remainder|result)\s+is\s+(\d+)', text, re.IGNORECASE)
    if ans_match:
        val = int(ans_match[-1])
        if 0 <= val <= 99999:
            return val

    # Pattern 4: last number in the text
    all_nums = re.findall(r'\b(\d+)\b', text)
    if all_nums:
        val = int(all_nums[-1])
        if 0 <= val <= 99999:
            return val

    return None


# ============================================================
# Solve with majority voting
# ============================================================

def solve_problem(problem_text, num_attempts=None):
    """Solve a math problem using majority voting across multiple LLM attempts.

    Returns the most common answer, or 0 if no valid answer found.
    """
    attempts = num_attempts if num_attempts is not None else NUM_ATTEMPTS
    answers = []

    for i in range(attempts):
        try:
            # Vary temperature slightly for diversity
            temp = TEMPERATURE + (i * 0.1)
            response = query_llm(problem_text, temperature=min(temp, 1.0))
            answer = extract_answer(response)
            if answer is not None:
                answers.append(answer)
                print(f"  Attempt {i+1}/{attempts}: {answer}")
            else:
                print(f"  Attempt {i+1}/{attempts}: no valid answer extracted")
        except Exception as e:
            print(f"  Attempt {i+1}/{attempts}: ERROR - {e}")

    if not answers:
        print("  No valid answers found, defaulting to 0")
        return 0

    # Majority vote
    counter = Counter(answers)
    best_answer, count = counter.most_common(1)[0]
    print(f"  Majority vote: {best_answer} (appeared {count}/{len(answers)} times)")
    return best_answer


# ============================================================
# Kaggle predict function
# ============================================================

def predict(test_batch: pl.DataFrame) -> pl.DataFrame:
    """
    Kaggle evaluation API entry point.
    Receives a DataFrame with 'id' and 'problem' columns.
    Returns a DataFrame with 'id' and 'answer' columns.
    """
    problem_id = test_batch["id"][0]
    problem_text = test_batch["problem"][0]

    print(f"\n{'='*60}")
    print(f"Problem: {problem_id}")
    print(f"Text: {problem_text[:200]}...")
    print(f"{'='*60}")

    answer = solve_problem(problem_text)

    return pl.DataFrame({
        "id": [problem_id],
        "answer": [answer],
    })


# ============================================================
# Kaggle submission server
# ============================================================

def start_kaggle_server():
    """Start the InferenceServer for Kaggle evaluation."""
    import kaggle_evaluation.core.templates
    from aimo_3_inference_server import AIMO3InferenceServer

    class VoodooServer(AIMO3InferenceServer):
        pass

    server = kaggle_evaluation.core.templates.InferenceServer(predict)
    server.serve()


# ============================================================
# Local testing
# ============================================================

def test_local():
    """Test locally against reference problems."""
    import csv

    ref_path = Path("C:/Users/jimjj/Downloads/aimo3_data/reference.csv")
    if not ref_path.exists():
        print("Reference data not found. Using test problems.")
        # Use the easy placeholder problems
        problems = [
            {"id": "test1", "problem": "What is $1-1$?", "answer": 0},
            {"id": "test2", "problem": "What is $0\\times10$?", "answer": 0},
        ]
    else:
        problems = []
        with open(ref_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                problems.append({
                    "id": row["id"],
                    "problem": row["problem"],
                    "answer": int(row["answer"]),
                })

    print("=" * 60)
    print("VOODOO — AIMO3 Local Test")
    print(f"Model: {MODEL_NAME}")
    print(f"Attempts per problem: {NUM_ATTEMPTS}")
    print(f"Problems: {len(problems)}")
    print("=" * 60)

    correct = 0
    total = 0

    # Test on a subset (easiest first)
    # Sort by answer magnitude as rough difficulty proxy
    test_problems = sorted(problems, key=lambda p: p["answer"])

    for prob in test_problems:
        total += 1
        print(f"\n--- Problem {total}/{len(test_problems)}: {prob['id']} ---")
        print(f"Known answer: {prob['answer']}")

        batch = pl.DataFrame({
            "id": [prob["id"]],
            "problem": [prob["problem"]],
        })

        result = predict(batch)
        predicted = result["answer"][0]
        is_correct = predicted == prob["answer"]

        if is_correct:
            correct += 1

        print(f"Predicted: {predicted} | Correct: {prob['answer']} | {'CORRECT' if is_correct else 'WRONG'}")

    print(f"\n{'='*60}")
    print(f"SCORE: {correct}/{total} ({100*correct/total:.0f}%)")
    print(f"{'='*60}")


if __name__ == "__main__":
    if IS_KAGGLE:
        start_kaggle_server()
    else:
        test_local()
