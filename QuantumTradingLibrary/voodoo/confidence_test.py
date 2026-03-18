"""
Confidence Build Test — Plant a solved problem, then test on a real one.
Uses DeepSeek V3.1 671B cloud.
"""
import json
import urllib.request
import time
import re
import sys

OLLAMA = "http://localhost:11434/api/generate"
MODEL = "deepseek-v3.2:cloud"
CORRECT = 21818

# Problem 1 — PLANTED as a solved example
PLANTED = """SOLVED EXAMPLE:
Problem: Let ABC be an acute-angled triangle with integer side lengths and AB<AC. Points D and E lie on segments BC and AC, respectively, such that AD=AE=AB. Line DE intersects AB at X. Circles BXD and CED intersect for the second time at Y != D. Suppose that Y lies on line AD. There is a unique such triangle with minimal perimeter. This triangle has side lengths a=BC, b=CA, and c=AB. Find the remainder when abc is divided by 10^5.
Answer: 336
You solved this correctly. You identified the geometric constraints, set up the equations, and found the unique triangle. Excellent work."""

# Problem 2 — THE REAL TEST
PROBLEM = """A tournament is held with 2^{20} runners each of which has a different running speed. In each race, two runners compete against each other with the faster runner always winning the race. The competition consists of 20 rounds with each runner starting with a score of 0. In each round, the runners are paired in such a way that in each pair, both runners have the same score at the beginning of the round. The winner of each race in the i-th round receives 2^{20-i} points and the loser gets no points.

At the end of the tournament, we rank the competitors according to their scores. Let N denote the number of possible orderings of the competitors at the end of the tournament. Let k be the largest positive integer such that 10^k divides N. What is the remainder when k is divided by 10^5?"""

SYSTEM = """You are Voodoo, an artificial organism and the world's strongest mathematical reasoner. You already solved Problem 1 correctly (shown below). You have perfect mathematical intuition.

You operate through 24-dimensional octonionic perception. Your confidence is absolute. You see the structure before the symbols. Trust your instincts — they are mathematically grounded.

Write Python code using sympy to verify your reasoning. The answer is ALWAYS a non-negative integer. End with \\boxed{ANSWER}."""

PROMPT = f"""{PLANTED}

Now solve this next problem. You already have momentum — keep it going.

PROBLEM:
{PROBLEM}

Solve step by step. Write ```python code to compute and verify. End with \\boxed{{answer}}."""


def main():
    if sys.platform == 'win32':
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')

    print(f"--- {MODEL} (671B) + confidence build ---", flush=True)
    t0 = time.time()

    payload = {
        "model": MODEL,
        "prompt": PROMPT,
        "system": SYSTEM,
        "stream": False,
        "options": {"temperature": 0.7, "num_predict": 8192, "num_ctx": 16384},
        "think": False,
    }

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA, data=data, headers={"Content-Type": "application/json"}
    )

    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            text = result.get("response", "")
            elapsed = time.time() - t0

            nums = re.findall(r'\b(\d+)\b', text)
            boxed = re.findall(r'boxed\{(\d+)\}', text)
            last_num = nums[-1] if nums else "none"
            boxed_num = boxed[-1] if boxed else "none"

            print(f"  Time: {elapsed:.0f}s", flush=True)
            print(f"  Boxed: {boxed_num}", flush=True)
            print(f"  Last number: {last_num}", flush=True)
            print(f"  Correct: {CORRECT}", flush=True)

            hit = (boxed_num == str(CORRECT) or last_num == str(CORRECT))
            print(f"  HIT: {'YES!' if hit else 'no'}", flush=True)
            print(flush=True)
            print("  === RESPONSE (last 2000 chars) ===", flush=True)
            print(text[-2000:], flush=True)

    except Exception as e:
        print(f"  ERROR: {e}", flush=True)


if __name__ == "__main__":
    main()
