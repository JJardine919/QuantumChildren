"""
AIMO3 Model Benchmark — 4 models, 5 problems, 3 attempts each.
Tests which model performs best on IMO-level math with backward training context.

Models:
  1. deepseek-v3.2:cloud  (Jim's pick)
  2. nemotron-3-super:cloud (Voodoo)
  3. deepseek-r1:latest (reasoning model)
  4. mathstral:7b (math-specific)
"""
import csv
import json
import time
import re
import sys
import requests
from collections import Counter

OLLAMA_URL = "http://localhost:11434/api/chat"
MAX_TOKENS = 12000
NUM_ATTEMPTS = 3
TEMPERATURE = 0.5

MODELS = [
    "deepseek-v3.2:cloud",
    "nemotron-3-super:cloud",
    "deepseek-r1:latest",
    "mathstral:7b",
]

# 5 problems: mix of categories and difficulty
BENCHMARK_IDS = ["92ba6a", "9c1c5f", "a295e9", "26de63", "42d360"]

KNOWN_ANSWERS = {
    "92ba6a": 50,
    "9c1c5f": 580,
    "a295e9": 520,
    "26de63": 32951,
    "42d360": 32193,
}

CATEGORIES = {
    "92ba6a": "algebra",
    "9c1c5f": "functional_eq",
    "a295e9": "combinatorics",
    "26de63": "number_theory",
    "42d360": "number_theory",
}

# Condensed backward training knowledge
TECHNIQUE_HINTS = {
    "92ba6a": "Diophantine equations. Factor constraint as (x-6)(y+4)=1. Test factor pairs of target product.",
    "9c1c5f": "Functional equation f(m)+f(n)=f(m+n+mn). Substitute g(n+1)=f(n) to get multiplicative -> additive. Count via prime factorization constraints.",
    "a295e9": "Rectangle packing with distinct perimeters. Use 1xw strips for minimal area. Find max k where total area fits in 250000.",
    "26de63": "Divisor function sigma_1024. Use LTE lemma for 2-adic valuation. Compute 2^20 mod 5^7.",
    "42d360": "Digit sum in arbitrary bases. Choose base b=2 for max steps. Count maximum reduction steps to reach 1.",
}

SYSTEM_PROMPT = """You are an expert mathematician competing in the AI Mathematical Olympiad.

CRITICAL RULES:
- The answer is ALWAYS a non-negative integer between 0 and 99999 inclusive
- Show complete step-by-step mathematical reasoning
- If a problem asks for a remainder mod 10^5 or mod 99991, compute that remainder
- Double-check ALL arithmetic, especially modular computations
- On the VERY LAST LINE write ONLY: ANSWER: <integer>
- Nothing else on that last line

STRATEGIES:
- NUMBER THEORY: modular arithmetic, CRT, Euler's theorem, LTE lemma, divisor functions, p-adic valuations
- ALGEBRA: Factor Diophantine equations, substitution for functional equations, prime factorization counting
- COMBINATORICS: Bijections, generating functions, rectangle packing, area constraints
- GEOMETRY: Coordinate geometry, cyclic quadrilaterals, Fibonacci/golden ratio limits

Think deeply. Show all work. End with ANSWER: <integer>."""


def extract_answer(response_text):
    if not response_text:
        return None
    text = response_text.strip()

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

    # "the answer/remainder is <number>"
    ans_match = re.findall(r'(?:the\s+)?(?:answer|remainder|result)\s+is\s+(\d+)', text, re.IGNORECASE)
    if ans_match:
        val = int(ans_match[-1])
        return val % 100000 if val > 99999 else val

    # Last number > 1
    all_nums = re.findall(r'\b(\d+)\b', text)
    candidates = [int(n) for n in all_nums if 0 <= int(n) <= 99999 and int(n) > 1]
    if candidates:
        return candidates[-1]

    if all_nums:
        val = int(all_nums[-1])
        if 0 <= val <= 99999:
            return val
    return None


def solve_one(model, problem_text, problem_id):
    """Run NUM_ATTEMPTS on one problem with one model. Return majority answer."""
    answers = []
    for i in range(NUM_ATTEMPTS):
        try:
            temp = TEMPERATURE + (i * 0.1)
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Solve this problem step by step:\n\n{problem_text}"},
                ],
                "stream": False,
                "options": {
                    "temperature": min(temp, 1.0),
                    "num_predict": MAX_TOKENS,
                },
            }
            resp = requests.post(OLLAMA_URL, json=payload, timeout=900)
            resp.raise_for_status()
            reply = resp.json()["message"]["content"]
            answer = extract_answer(reply)
            if answer is not None:
                answers.append(answer)
                print(f"      Attempt {i+1}/{NUM_ATTEMPTS}: {answer}", flush=True)
            else:
                print(f"      Attempt {i+1}/{NUM_ATTEMPTS}: no answer extracted", flush=True)
        except Exception as e:
            print(f"      Attempt {i+1}/{NUM_ATTEMPTS}: ERROR - {e}", flush=True)

    if not answers:
        return 0, []

    counter = Counter(answers)
    best, count = counter.most_common(1)[0]
    return best, answers


def main():
    ref_path = "C:/Users/jimjj/Downloads/aimo3_data/reference.csv"
    all_problems = {}
    with open(ref_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            all_problems[row["id"]] = row["problem"]

    problems = [(pid, all_problems[pid]) for pid in BENCHMARK_IDS if pid in all_problems]

    print("=" * 70, flush=True)
    print("AIMO3 MODEL BENCHMARK", flush=True)
    print(f"Models: {len(MODELS)}", flush=True)
    print(f"Problems: {len(problems)} ({', '.join(BENCHMARK_IDS)})", flush=True)
    print(f"Attempts per problem: {NUM_ATTEMPTS}", flush=True)
    print(f"Total calls: {len(MODELS) * len(problems) * NUM_ATTEMPTS}", flush=True)
    print("=" * 70, flush=True)

    all_results = {}
    model_scores = {}

    for mi, model in enumerate(MODELS):
        print(f"\n{'#'*70}", flush=True)
        print(f"MODEL {mi+1}/{len(MODELS)}: {model}", flush=True)
        print(f"{'#'*70}", flush=True)

        correct = 0
        total = 0
        model_results = []
        model_start = time.time()

        for pid, ptext in problems:
            total += 1
            known = KNOWN_ANSWERS[pid]
            cat = CATEGORIES[pid]
            print(f"\n  [{cat}] Problem {pid} (answer: {known})", flush=True)

            start = time.time()
            predicted, raw_answers = solve_one(model, ptext, pid)
            elapsed = time.time() - start
            is_correct = predicted == known

            if is_correct:
                correct += 1

            status = "CORRECT" if is_correct else "WRONG"
            print(f"    >> {status}: predicted={predicted} correct={known} ({elapsed:.0f}s)", flush=True)

            model_results.append({
                "id": pid,
                "category": cat,
                "predicted": predicted,
                "correct": known,
                "status": status,
                "time_s": round(elapsed),
                "all_answers": raw_answers,
            })

        model_elapsed = time.time() - model_start
        score = f"{correct}/{total}"
        model_scores[model] = {"correct": correct, "total": total, "time_min": round(model_elapsed / 60, 1)}

        print(f"\n  {model} SCORE: {score} ({100*correct/total:.0f}%) in {model_elapsed/60:.1f} min", flush=True)
        all_results[model] = model_results

    # Final comparison
    print(f"\n{'='*70}", flush=True)
    print("FINAL BENCHMARK RESULTS", flush=True)
    print(f"{'='*70}", flush=True)

    print(f"\n{'Model':<30s} {'Score':>8s} {'Pct':>6s} {'Time':>8s}", flush=True)
    print("-" * 55, flush=True)

    ranked = sorted(model_scores.items(), key=lambda x: x[1]["correct"], reverse=True)
    for model, sc in ranked:
        pct = f"{100*sc['correct']/sc['total']:.0f}%"
        t = f"{sc['time_min']}m"
        score = f"{sc['correct']}/{sc['total']}"
        print(f"  {model:<28s} {score:>8s} {pct:>6s} {t:>8s}", flush=True)

    # Per-problem breakdown
    print(f"\nPer-problem breakdown:", flush=True)
    print(f"  {'Problem':<10s}", end="", flush=True)
    for model in MODELS:
        short = model.split(":")[0][:12]
        print(f" {short:>14s}", end="", flush=True)
    print(f" {'Known':>8s}", flush=True)

    for pid, _ in problems:
        known = KNOWN_ANSWERS[pid]
        print(f"  {pid:<10s}", end="", flush=True)
        for model in MODELS:
            for r in all_results[model]:
                if r["id"] == pid:
                    marker = "Y" if r["status"] == "CORRECT" else "N"
                    print(f" {r['predicted']:>6d} ({marker})", end="", flush=True)
        print(f" {known:>8d}", flush=True)

    # Save
    outfile = "aimo3_benchmark_results.json"
    with open(outfile, "w") as f:
        json.dump({
            "models": MODELS,
            "problems": BENCHMARK_IDS,
            "scores": model_scores,
            "details": all_results,
        }, f, indent=2)
    print(f"\nResults saved to {outfile}", flush=True)


if __name__ == "__main__":
    main()
