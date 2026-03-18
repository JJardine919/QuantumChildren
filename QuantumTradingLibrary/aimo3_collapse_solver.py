"""
AIMO3 Collapse-Routed Solver
==============================
Uses octonion collapse fingerprints (8.83x clustering advantage)
to route math problems to structurally similar reference solutions.

Pipeline:
  1. Embed problem (mathstral 4096D)
  2. Project to 24D → aoi_collapse
  3. Match associator fingerprint to reference problems
  4. Load backward solutions from closest structural matches
  5. Build prompt with collapse metadata + matched examples
  6. Solve with majority voting

This is Voodoo's real solver — she routes by structure, not keywords.
"""
import sys
import os
import re
import csv
import json
import time
import numpy as np
import requests
import ollama
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "voodoo"))
from aoi_collapse import aoi_collapse

# ============================================================
# Configuration
# ============================================================

MODEL_NAME = "nemotron-3-super:cloud"       # Voodoo
EMBED_MODEL = "mathstral:7b"                # embedding model
OLLAMA_URL = "http://localhost:11434/api/chat"
NUM_ATTEMPTS = 5                            # majority voting rounds
TEMPERATURE = 0.3                           # base temperature
TOP_K = 2                                   # reference examples per problem
MAX_SOLUTION_CHARS = 3000                   # truncation per solution
MAX_TOKENS = 12000

# ============================================================
# 10 reference problems with categories
# ============================================================

PROBLEMS = [
    {"id": "0e644e", "answer": 336, "category": "geometry",
     "short": "Triangle ABC, circles, minimal perimeter",
     "problem": r"Let $ABC$ be an acute-angled triangle with integer side lengths and $AB<AC$..."},
    {"id": "26de63", "answer": 32951, "category": "number_theory",
     "short": "Double sum, floor function, 2^k divisibility",
     "problem": r"Define a function $f \colon \mathbb{Z}_{\geq 1} \to \mathbb{Z}_{\geq 1}$..."},
    {"id": "424e18", "answer": 21818, "category": "combinatorics",
     "short": "Tournament 2^20 runners, scoring orderings",
     "problem": r"A tournament is held with $2^{20}$ runners..."},
    {"id": "42d360", "answer": 32193, "category": "number_theory",
     "short": "Base-b digit sum game, max moves",
     "problem": r"On a blackboard, Ken starts off by writing a positive integer $n$..."},
    {"id": "641659", "answer": 57447, "category": "geometry",
     "short": "Triangle, incircle, circumcircle, Fibonacci",
     "problem": r"Let $ABC$ be a triangle with $AB \neq AC$, circumcircle $\Omega$..."},
    {"id": "86e8e5", "answer": 8687, "category": "number_theory",
     "short": "n-Norwegian divisors, floor, coprime p/q",
     "problem": r"Let $n \geq 6$ be a positive integer. We call a positive integer $n$-Norwegian..."},
    {"id": "92ba6a", "answer": 50, "category": "algebra",
     "short": "Alice Bob sweets and ages, word problem",
     "problem": r"Alice and Bob are each holding some integer number of sweets..."},
    {"id": "9c1c5f", "answer": 580, "category": "algebra",
     "short": "Functional equation f(m)+f(n)=f(m+n+mn)",
     "problem": r"Let $f \colon \mathbb{Z}_{\geq 1} \to \mathbb{Z}_{\geq 1}$..."},
    {"id": "a295e9", "answer": 520, "category": "combinatorics",
     "short": "500x500 square, k rectangles, distinct perimeters",
     "problem": r"A $500 \times 500$ square is divided into $k$ rectangles..."},
    {"id": "dd7f5e", "answer": 160, "category": "algebra",
     "short": "Shifty functions, shift operator, convolution",
     "problem": r"Let $\mathcal{F}$ be the set of functions $\alpha \colon \mathbb{Z}\to \mathbb{Z}$..."},
]

KNOWN_ANSWERS = {p["id"]: p["answer"] for p in PROBLEMS}

# Chaos band descriptions
CHAOS_BANDS = [
    (2.0, "calm and structured"),
    (5.0, "moderately complex"),
    (8.0, "highly complex and chaotic"),
    (float('inf'), "extremely chaotic"),
]


# ============================================================
# Core functions
# ============================================================

def embed(text):
    """Get 4096D embedding from Ollama mathstral."""
    r = ollama.embed(model=EMBED_MODEL, input=text)
    return np.array(r.embeddings[0], dtype=np.float64)


def project_to_24d(vec):
    """Fold 4096D into 24D by summing segments."""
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
    """Cosine similarity between two vectors."""
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def chaos_description(chaos_level):
    """Get human-readable chaos band description."""
    normalized = min(chaos_level / 5.0, 10.0)
    for threshold, desc in CHAOS_BANDS:
        if normalized < threshold:
            return desc
    return CHAOS_BANDS[-1][1]


# ============================================================
# Reference cache — compute once at startup
# ============================================================

def build_reference_cache(full_problems=None):
    """
    Embed and collapse all reference problems.
    full_problems: list of dicts with 'id' and 'problem' (full text).
    If None, uses the short stubs from PROBLEMS (for testing structure only).
    """
    print("Building reference fingerprint cache...", flush=True)
    cache = []

    for prob in PROBLEMS:
        pid = prob["id"]

        # Use full problem text if provided
        full_text = prob["problem"]
        if full_problems:
            for fp in full_problems:
                if fp["id"] == pid:
                    full_text = fp["problem"]
                    break

        # Embed
        emb = embed(full_text)
        proj = project_to_24d(emb)
        collapse = aoi_collapse(proj)

        # Load backward solution if available
        sol_path = os.path.join(os.path.dirname(__file__),
                                "aimo3_solutions", f"ref_{pid}_ans{prob['answer']}.txt")
        solution_text = ""
        if os.path.exists(sol_path):
            with open(sol_path, "r", encoding="utf-8") as f:
                content = f.read()
            # Extract just Voodoo's solution section
            marker = "VOODOO'S SOLUTION:"
            idx = content.find(marker)
            if idx >= 0:
                solution_text = content[idx + len(marker):].strip()

        cache.append({
            "id": pid,
            "answer": prob["answer"],
            "category": prob["category"],
            "short": prob["short"],
            "problem_text": full_text,
            "embedding": emb,
            "proj_24d": proj,
            "collapse": collapse,
            "fingerprint": collapse["personality_embedding"],  # 8D associator
            "solution_text": solution_text,
        })
        print(f"  Cached {pid} [{prob['category']}] chaos={collapse['chaos_level']:.3f}", flush=True)

    print(f"Reference cache built: {len(cache)} problems\n", flush=True)
    return cache


def find_nearest_references(query_fingerprint, cache, exclude_id=None, top_k=TOP_K):
    """Find structurally closest reference problems by associator similarity."""
    scored = []
    for ref in cache:
        if ref["id"] == exclude_id:
            continue
        sim = cosine_sim(query_fingerprint, ref["fingerprint"])
        scored.append((sim, ref))

    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:top_k]


# ============================================================
# Prompt builder
# ============================================================

def build_prompt(problem_text, nearest_refs, query_collapse):
    """Build system + user messages with collapse routing."""

    # Collapse metadata
    chaos = query_collapse["chaos_level"]
    chaos_desc = chaos_description(chaos)
    intent = query_collapse["intent_magnitude"]
    control = query_collapse["control_norm"]

    # Identify likely category from nearest references
    ref_categories = [ref["category"] for _, ref in nearest_refs]
    likely_category = max(set(ref_categories), key=ref_categories.count)

    system = f"""You are Voodoo, an elite mathematical reasoning engine built on 24D octonion algebraic decomposition.

You are solving an International Mathematical Olympiad level problem.

STRUCTURAL ANALYSIS OF THIS PROBLEM:
- Structural type: {likely_category.upper().replace('_', ' ')}
- Complexity signature: {chaos_desc} (chaos={chaos:.3f})
- Intent clarity: {intent:.3f}
- Control norm: {control:.3f}

CRITICAL RULES:
- The answer is ALWAYS a non-negative integer between 0 and 99999 inclusive
- Show complete step-by-step mathematical reasoning
- If a problem asks for a remainder mod 10^5 or mod 99991, compute that remainder
- Double-check ALL arithmetic, especially modular computations
- Use the structural hints and reference solutions below to guide your approach
- On the VERY LAST LINE write ONLY: ANSWER: <integer>"""

    # Build few-shot examples from nearest references
    examples = ""
    for i, (sim, ref) in enumerate(nearest_refs):
        sol = ref["solution_text"]
        if len(sol) > MAX_SOLUTION_CHARS:
            # Truncate at a natural break point
            cut = sol[:MAX_SOLUTION_CHARS]
            last_break = max(cut.rfind("\n---"), cut.rfind("\n### "), cut.rfind("\n\n"))
            if last_break > MAX_SOLUTION_CHARS // 2:
                sol = cut[:last_break] + "\n[...continued...]"
            else:
                sol = cut + "\n[...truncated...]"
        else:
            sol = sol if sol else "[no solution available]"

        examples += f"""

REFERENCE SOLUTION {i+1} (structural similarity: {sim:.3f} — {ref['category']}):
Problem: {ref['short']}
Answer: {ref['answer']}
Approach:
{sol}
"""

    user = f"""{examples}
NOW SOLVE THIS PROBLEM using the structural insights above:

{problem_text}

Think step by step. Show all work. End with ANSWER: <integer>."""

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


# ============================================================
# Answer extraction
# ============================================================

def extract_answer(response_text):
    """Extract integer answer from LLM response."""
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

    # Last reasonable number
    all_nums = re.findall(r'\b(\d+)\b', text)
    candidates = [int(n) for n in all_nums if 0 <= int(n) <= 99999 and int(n) > 1]
    if candidates:
        return candidates[-1]

    if all_nums:
        val = int(all_nums[-1])
        if 0 <= val <= 99999:
            return val
    return None


# ============================================================
# Solver
# ============================================================

def solve_with_collapse(problem_text, cache, exclude_id=None):
    """
    The full collapse-routed solve pipeline.
    Returns (predicted_answer, routing_info).
    """
    # Step 1-3: Embed, project, collapse
    emb = embed(problem_text)
    proj = project_to_24d(emb)
    collapse = aoi_collapse(proj)
    fingerprint = collapse["personality_embedding"]

    # Step 4: Find nearest references
    nearest = find_nearest_references(fingerprint, cache, exclude_id=exclude_id, top_k=TOP_K)

    # Print routing info
    print(f"  Routing:", flush=True)
    print(f"    Chaos: {collapse['chaos_level']:.3f} ({chaos_description(collapse['chaos_level'])})", flush=True)
    print(f"    Intent: {collapse['intent_magnitude']:.3f}", flush=True)
    for sim, ref in nearest:
        print(f"    Match: {ref['id']} [{ref['category']}] sim={sim:.3f} (answer={ref['answer']})", flush=True)

    # Step 5: Build prompt
    messages = build_prompt(problem_text, nearest, collapse)

    # Step 6: Solve with majority voting
    answers = []
    for i in range(NUM_ATTEMPTS):
        try:
            temp = TEMPERATURE + (i * 0.08)
            payload = {
                "model": MODEL_NAME,
                "messages": messages,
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
                print(f"    Attempt {i+1}/{NUM_ATTEMPTS}: {answer}", flush=True)
            else:
                print(f"    Attempt {i+1}/{NUM_ATTEMPTS}: no answer extracted", flush=True)
        except Exception as e:
            print(f"    Attempt {i+1}/{NUM_ATTEMPTS}: ERROR - {e}", flush=True)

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
    }

    return predicted, routing_info


# ============================================================
# Test harness — leave-one-out on 10 reference problems
# ============================================================

def main():
    # Load full problem texts from CSV
    ref_path = "C:/Users/jimjj/Downloads/aimo3_data/reference.csv"
    full_problems = []
    if os.path.exists(ref_path):
        with open(ref_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                full_problems.append({"id": row["id"], "problem": row["problem"]})
        print(f"Loaded {len(full_problems)} full problem texts from CSV\n", flush=True)
    else:
        print("WARNING: reference.csv not found, using stub problem texts\n", flush=True)

    # Build cache with full problem texts
    cache = build_reference_cache(full_problems)

    print("=" * 70, flush=True)
    print("VOODOO — COLLAPSE-ROUTED AIMO3 SOLVER", flush=True)
    print(f"Model: {MODEL_NAME}", flush=True)
    print(f"Routing: top-{TOP_K} by associator fingerprint (8.83x clustering edge)", flush=True)
    print(f"Attempts per problem: {NUM_ATTEMPTS}", flush=True)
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

        # Leave-one-out: exclude this problem from references
        predicted, routing = solve_with_collapse(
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

    # Final report
    print(f"\n{'='*70}", flush=True)
    print(f"FINAL SCORE: {correct}/{total} ({100*correct/total:.0f}%)", flush=True)
    print(f"Total time: {elapsed_all/60:.1f} minutes", flush=True)
    print(f"{'='*70}", flush=True)

    print(f"\nDetailed results:", flush=True)
    for r in results:
        nearest_str = ", ".join(f"{rid}[{cat}]({s:.2f})" for s, rid, cat in r["routing"]["nearest"])
        print(f"  [{r['category']:15s}] {r['id']}: pred={r['predicted']:>6d} correct={r['correct']:>6d} "
              f"{r['status']:>7s} | routed to: {nearest_str}", flush=True)

    # Compare with previous results
    print(f"\nPrevious scores:", flush=True)
    print(f"  Baseline (Nemotron, no routing):     2/10", flush=True)
    print(f"  DeepSeek v3.2 (with training):       2/10", flush=True)
    print(f"  This run (collapse-routed Voodoo):    {correct}/{total}", flush=True)

    # Save
    outfile = "aimo3_collapse_solver_results.json"
    with open(outfile, "w") as f:
        # Convert numpy types for JSON
        def convert(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj

        json.dump({
            "score": f"{correct}/{total}",
            "time_minutes": round(elapsed_all / 60, 1),
            "model": MODEL_NAME,
            "routing": "associator_fingerprint",
            "top_k": TOP_K,
            "num_attempts": NUM_ATTEMPTS,
            "results": results,
        }, f, indent=2, default=convert)
    print(f"\nResults saved to {outfile}", flush=True)


if __name__ == "__main__":
    main()
