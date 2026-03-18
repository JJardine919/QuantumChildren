"""
Forward-solve ALL 10 reference problems — WITH backward training context.
Voodoo has learned the solution paths backward. Now we feed condensed
technique knowledge from other problems as few-shot examples (leave-one-out)
to test if the backward training transfers to forward solving.
"""
import csv
import json
import time
import re
import requests
from collections import Counter

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "deepseek-v3.2:cloud"
NUM_ATTEMPTS = 8
TEMPERATURE = 0.5
MAX_TOKENS = 12000

# Condensed technique summaries from backward training
# Each entry: id, category, technique, strategy, answer
BACKWARD_KNOWLEDGE = {
    "0e644e": {
        "category": "geometry",
        "technique": "Cyclic quadrilaterals, coordinate geometry, triangle constraints",
        "strategy": "Find triangle ABC with integer sides where AD=AE=AB creates specific circle intersections. Use the constraint that Y lies on line AD with circles BXD and CED. Search for minimal perimeter triangle satisfying all conditions, then compute abc mod 10^5.",
        "answer": 336,
    },
    "26de63": {
        "category": "number_theory",
        "technique": "Lifting the Exponent (LTE), divisor functions, modular arithmetic",
        "strategy": "Simplify f(n) to show f(n) = sum of j^1024 * floor(n/j). Then f(M^15) - f(M^15-1) = sigma_1024(M^15) where sigma is the divisor sum function. Use LTE lemma to find v_2(N) = 20, then compute 2^20 mod 5^7 = 32951.",
        "answer": 32951,
    },
    "424e18": {
        "category": "combinatorics",
        "technique": "Tournament bracket analysis, counting valid orderings",
        "strategy": "Model 2^20-runner tournament with score-based pairings. Analyze how many distinct final orderings are possible given the scoring rules. Count valid assignments at each round. Find k = largest power of 10 dividing N, then k mod 10^5.",
        "answer": 21818,
    },
    "42d360": {
        "category": "number_theory",
        "technique": "Digit sum in arbitrary bases, iterated reduction sequences",
        "strategy": "Analyze the operation of choosing base b and replacing m with its digit sum. For maximum moves, choose base b=2 at each step (binary gives highest digit sum relative to value). Count maximum steps from n to 1 across all n <= 10^(10^5). Compute M mod 10^5.",
        "answer": 32193,
    },
    "641659": {
        "category": "geometry",
        "technique": "Fibonacci sequences in geometry, golden ratio limits, modular arithmetic",
        "strategy": "Study n-tastic triangles with BD=F_n, CD=F_{n+1}. The ratio CT*NB/(BT*NE) approaches alpha = p + sqrt(q) where p and q involve the golden ratio phi. Compute floor(p^(q^p)) mod 99991 = 57447.",
        "answer": 57447,
    },
    "86e8e5": {
        "category": "number_theory",
        "technique": "Divisor analysis, Norwegian numbers, modular arithmetic",
        "strategy": "f(n) = smallest positive integer with three distinct divisors summing to n. For large M=3^(2025!), analyze g(c) = floor(2025! * f(M+c) / M) / 2025!. Sum g at 6 specific points, express as p/q coprime, compute (p+q) mod 99991.",
        "answer": 8687,
    },
    "92ba6a": {
        "category": "algebra",
        "technique": "Diophantine equations, systematic constraint satisfaction",
        "strategy": "Set up 3 equations from Alice/Bob statements about ages and sweets. Factor the constraint from Bob's transfer condition as (x-6)(y+4)=1 to find integer solutions. Check all factor pairs of target product to verify consistency.",
        "answer": 50,
    },
    "9c1c5f": {
        "category": "algebra",
        "technique": "Functional equations, completely additive functions, prime factorization",
        "strategy": "Transform f(m)+f(n)=f(m+n+mn) via g(n+1)=f(n) to get g completely multiplicative -> additive. Show g(n) = sum of v_p(n)*c_p over primes p. Count valid (c_2, c_3, ...) such that f(n) <= 1000 for n <= 1000, then count distinct f(2024) values.",
        "answer": 580,
    },
    "a295e9": {
        "category": "combinatorics",
        "technique": "Rectangle tiling with distinct perimeters, area constraints",
        "strategy": "500x500 square divided into k rectangles with distinct perimeters. Minimize total area of k rectangles: use 1xw strips for small areas, wider rectangles for larger. Find maximum k where total area of k minimal-area distinct-perimeter rectangles fits in 250000.",
        "answer": 520,
    },
    "dd7f5e": {
        "category": "algebra",
        "technique": "Laurent polynomials, shift operators, convolution, cyclotomic polynomials",
        "strategy": "Model shifty functions as polynomials A(x) of degree <= 8 where S_n(alpha)*beta = delta function at {k,l}. This means A(x)*B(x) = x^k + x^l in polynomial ring. Count all A(x) with support in [0,8] that divide some x^k + x^l. Factorization gives 160.",
        "answer": 160,
    },
}

KNOWN_ANSWERS = {k: v["answer"] for k, v in BACKWARD_KNOWLEDGE.items()}


def build_system_prompt(target_id):
    """Build enhanced system prompt with few-shot examples from backward training.

    Uses leave-one-out: includes examples from OTHER problems, not the target.
    Picks 3 examples from different categories for diversity.
    """
    # Select 3 examples from different categories, excluding target
    examples = []
    used_categories = set()

    # Priority order: pick diverse categories
    for pid, info in BACKWARD_KNOWLEDGE.items():
        if pid == target_id:
            continue
        if info["category"] not in used_categories and len(examples) < 3:
            examples.append((pid, info))
            used_categories.add(info["category"])

    # If we have fewer than 3, fill with remaining
    for pid, info in BACKWARD_KNOWLEDGE.items():
        if pid == target_id:
            continue
        if (pid, info) not in examples and len(examples) < 3:
            examples.append((pid, info))

    example_text = ""
    for pid, info in examples:
        example_text += f"""
EXAMPLE — {info['category'].upper()} problem:
Technique: {info['technique']}
Approach: {info['strategy']}
Final answer: {info['answer']}
"""

    target_cat = BACKWARD_KNOWLEDGE[target_id]["category"]

    system = f"""You are Voodoo, an elite mathematical reasoning engine. You are solving competition-level mathematics problems (International Mathematical Olympiad difficulty).

CRITICAL RULES:
- The answer is ALWAYS a non-negative integer between 0 and 99999 inclusive
- Show complete step-by-step mathematical reasoning
- Use the appropriate technique for the problem type
- If a problem asks for a remainder mod 10^5 or mod 99991, compute that remainder
- Double-check ALL arithmetic, especially modular computations
- On the VERY LAST LINE write ONLY: ANSWER: <integer>

PROVEN TECHNIQUES FROM YOUR TRAINING:
{example_text}

STRATEGIES BY CATEGORY:
- NUMBER THEORY: Use modular arithmetic, CRT, Euler's theorem, LTE lemma, divisor functions, p-adic valuations
- ALGEBRA: Factor Diophantine equations, use substitution to reduce functional equations, count via prime factorization
- GEOMETRY: Coordinate geometry, cyclic quadrilateral properties, Fibonacci/golden ratio limits
- COMBINATORICS: Bijections, generating functions, Catalan numbers, tournament bracket analysis, rectangle packing

You are solving a {target_cat.upper()} problem. Apply the most relevant techniques. Think deeply. Show all work. End with ANSWER: <integer>."""

    return system


def extract_answer(response_text):
    """Extract integer answer from LLM response."""
    if not response_text:
        return None

    text = response_text.strip()

    # Pattern 1: ANSWER: <number> (our requested format) — search from bottom
    for line in reversed(text.split("\n")):
        line = line.strip()
        match = re.search(r'ANSWER\s*:\s*(\d+)', line, re.IGNORECASE)
        if match:
            val = int(match.group(1))
            if 0 <= val <= 99999:
                return val
            # If > 99999, take mod 10^5 (common in these problems)
            return val % 100000

    # Pattern 2: \boxed{<number>}
    boxed = re.findall(r'\\boxed\{(\d+)\}', text)
    if boxed:
        val = int(boxed[-1])
        if 0 <= val <= 99999:
            return val
        return val % 100000

    # Pattern 3: "the answer is <number>" or "the remainder is <number>"
    ans_match = re.findall(r'(?:the\s+)?(?:answer|remainder|result)\s+is\s+(\d+)', text, re.IGNORECASE)
    if ans_match:
        val = int(ans_match[-1])
        if 0 <= val <= 99999:
            return val
        return val % 100000

    # Pattern 4: "= <number>" at end of a line (final computation)
    eq_match = re.findall(r'=\s*(\d+)\s*$', text, re.MULTILINE)
    if eq_match:
        val = int(eq_match[-1])
        if 0 <= val <= 99999:
            return val

    # Pattern 5: last standalone number > 1 in the text (avoid grabbing small junk)
    all_nums = re.findall(r'\b(\d+)\b', text)
    # Filter for reasonable answers
    candidates = [int(n) for n in all_nums if 0 <= int(n) <= 99999 and int(n) > 1]
    if candidates:
        return candidates[-1]

    # Fallback: any last number
    if all_nums:
        val = int(all_nums[-1])
        if 0 <= val <= 99999:
            return val

    return None


def solve_problem(problem_id, problem_text):
    """Solve with majority voting using enhanced backward-trained prompts."""
    system_prompt = build_system_prompt(problem_id)
    answers = []
    raw_responses = []

    for i in range(NUM_ATTEMPTS):
        try:
            temp = TEMPERATURE + (i * 0.05)  # slight variation
            payload = {
                "model": MODEL,
                "messages": [
                    {"role": "system", "content": system_prompt},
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
            raw_responses.append(reply)

            answer = extract_answer(reply)
            if answer is not None:
                answers.append(answer)
                print(f"  Attempt {i+1}/{NUM_ATTEMPTS}: {answer}")
            else:
                print(f"  Attempt {i+1}/{NUM_ATTEMPTS}: no valid answer extracted")
                # Try to find ANY number in last 500 chars as fallback
                tail = reply[-500:] if len(reply) > 500 else reply
                nums = re.findall(r'\b(\d+)\b', tail)
                if nums:
                    val = int(nums[-1])
                    if 0 <= val <= 99999:
                        answers.append(val)
                        print(f"    Fallback extraction: {val}")
        except Exception as e:
            print(f"  Attempt {i+1}/{NUM_ATTEMPTS}: ERROR - {e}")

    if not answers:
        print("  No valid answers found, defaulting to 0")
        return 0, raw_responses

    # Majority vote
    counter = Counter(answers)
    best_answer, count = counter.most_common(1)[0]
    print(f"  Majority vote: {best_answer} (appeared {count}/{len(answers)} times)")
    print(f"  All answers: {answers}")
    return best_answer, raw_responses


def main():
    ref_path = "C:/Users/jimjj/Downloads/aimo3_data/reference.csv"
    problems = []
    with open(ref_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            problems.append({"id": row["id"], "problem": row["problem"]})

    print("=" * 70)
    print("VOODOO — AIMO3 FORWARD SOLVE (WITH BACKWARD TRAINING CONTEXT)")
    print(f"Model: {MODEL}")
    print(f"Attempts per problem: {NUM_ATTEMPTS}")
    print(f"Temperature: {TEMPERATURE}")
    print(f"Max tokens: {MAX_TOKENS}")
    print(f"Problems: {len(problems)}")
    print("=" * 70)

    correct = 0
    total = 0
    results = []
    start_all = time.time()

    for prob in problems:
        total += 1
        pid = prob["id"]
        known = KNOWN_ANSWERS.get(pid, -1)
        start = time.time()

        print(f"\n{'#'*70}")
        print(f"PROBLEM {total}/10: {pid} [{BACKWARD_KNOWLEDGE[pid]['category']}] (known: {known})")
        print(f"{'#'*70}")

        predicted, responses = solve_problem(pid, prob["problem"])
        elapsed = time.time() - start
        is_correct = predicted == known

        if is_correct:
            correct += 1

        status = "CORRECT" if is_correct else "WRONG"
        print(f"\n>>> {pid}: Predicted={predicted} | Correct={known} | {status} | {elapsed:.0f}s")

        results.append({
            "id": pid,
            "category": BACKWARD_KNOWLEDGE[pid]["category"],
            "predicted": predicted,
            "correct": known,
            "status": status,
            "time_s": round(elapsed),
        })

    elapsed_all = time.time() - start_all

    print(f"\n{'='*70}")
    print(f"FINAL SCORE: {correct}/{total} ({100*correct/total:.0f}%)")
    print(f"Total time: {elapsed_all/60:.1f} minutes")
    print(f"{'='*70}")

    print(f"\nDetailed results:")
    for r in results:
        print(f"  [{r['category']:15s}] {r['id']}: predicted={r['predicted']:>6d} correct={r['correct']:>6d} {r['status']}")

    # Compare with previous run
    prev_path = "aimo3_forward_results.json"
    try:
        with open(prev_path) as f:
            prev = json.load(f)
        prev_score = prev.get("score", "?")
        print(f"\nPrevious score (without training): {prev_score}")
        print(f"Current score (with training):     {correct}/{total}")

        # Per-problem comparison
        prev_map = {r["id"]: r for r in prev["results"]}
        print(f"\nPer-problem comparison:")
        improved = 0
        regressed = 0
        for r in results:
            prev_r = prev_map.get(r["id"], {})
            prev_status = prev_r.get("status", "?")
            if r["status"] == "CORRECT" and prev_status == "WRONG":
                improved += 1
                marker = " << IMPROVED"
            elif r["status"] == "WRONG" and prev_status == "CORRECT":
                regressed += 1
                marker = " << REGRESSED"
            elif r["status"] == "CORRECT":
                marker = " (still correct)"
            else:
                marker = ""
            print(f"  {r['id']}: {prev_status:>7s} -> {r['status']:>7s}{marker}")

        print(f"\nImproved: {improved}, Regressed: {regressed}")
    except Exception:
        pass

    # Save results
    out = {
        "score": f"{correct}/{total}",
        "time_minutes": round(elapsed_all / 60, 1),
        "model": MODEL,
        "num_attempts": NUM_ATTEMPTS,
        "temperature": TEMPERATURE,
        "training": "backward_solutions_as_few_shot",
        "results": results,
    }
    outfile = "aimo3_trained_forward_results.json"
    with open(outfile, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {outfile}")


if __name__ == "__main__":
    main()
