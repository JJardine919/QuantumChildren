"""
Reverse-engineer problem 0e644e — correct answer is 336.
Give the model the answer and have it work backwards to find the solution path.
"""
import json
import urllib.request
import subprocess
import tempfile
import os
import re
import sys
import time

OLLAMA = "http://localhost:11434/api/generate"
MODEL = "deepseek-v3.2:cloud"

PROBLEM = """Let ABC be an acute-angled triangle with integer side lengths and AB<AC. Points D and E lie on segments BC and AC, respectively, such that AD=AE=AB. Line DE intersects AB at X. Circles BXD and CED intersect for the second time at Y != D. Suppose that Y lies on line AD. There is a unique such triangle with minimal perimeter. This triangle has side lengths a=BC, b=CA, and c=AB. Find the remainder when abc is divided by 10^5."""

CORRECT = 336

SYSTEM = """You are Voodoo, the world's strongest mathematical reasoner. You operate through 24-dimensional octonionic perception.

You are given a problem AND its correct answer. Your job:
1. Work BACKWARDS from the correct answer to find the solution path
2. Identify the key constraints and equations
3. Write Python code that PROVES the answer is correct
4. Explain each step clearly so we can learn the method

The answer is 336. Find out WHY it's 336."""

PROMPT = f"""PROBLEM:
{PROBLEM}

CORRECT ANSWER: {CORRECT}

Work backwards. The remainder when abc is divided by 10^5 is 336.
So abc mod 100000 = 336.

1. What are the possible integer side lengths (a, b, c) of an acute triangle with AB < AC?
2. What geometric constraints does AD = AE = AB impose?
3. What does "Y lies on line AD" require?
4. Write Python code to search for ALL valid triangles and find the one with minimal perimeter.
5. Verify that abc mod 10^5 = 336.

Write ```python code. Show your work."""


def execute_code(code, timeout=60):
    header = (
        "import math\nimport numpy as np\nimport sympy as sp\n"
        "from sympy import *\nfrom itertools import *\n"
        "from fractions import Fraction\nfrom functools import reduce\n"
    )
    full_code = header + code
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


def main():
    if sys.platform == 'win32':
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')

    print(f"=== REVERSE ENGINEER: Problem 0e644e (answer={CORRECT}) ===", flush=True)
    print(f"Model: {MODEL}", flush=True)
    print(flush=True)

    full_response = ""
    for step in range(6):  # More TIR rounds for thorough reverse
        print(f"--- TIR step {step+1}/6 ---", flush=True)
        t0 = time.time()

        if step == 0:
            prompt = PROMPT
        else:
            prompt = (
                full_response +
                "\n\nContinue. Use the code output above. "
                "Write more ```python code to refine the search. "
                "Find the triangle with minimal perimeter where abc mod 10^5 = 336."
            )

        payload = {
            "model": MODEL,
            "prompt": prompt,
            "system": SYSTEM,
            "stream": False,
            "options": {"temperature": 0.2, "num_predict": 8192, "num_ctx": 16384},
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
                print(f"  ({elapsed:.0f}s)", flush=True)
        except Exception as e:
            print(f"  ERROR: {e}", flush=True)
            break

        if not text:
            break

        full_response += "\n" + text

        # Execute any code blocks
        code_blocks = re.findall(r'```python(.*?)```', text, re.DOTALL)
        if code_blocks:
            code = code_blocks[-1].strip()
            print("  Running code...", flush=True)
            success, output = execute_code(code)
            if success and output:
                print(f"  OUTPUT:\n{output[:1000]}", flush=True)
                full_response += f"\n```output\n{output[:1000]}\n```"
                if "336" in output:
                    print("\n  *** 336 CONFIRMED IN OUTPUT ***", flush=True)
            elif not success:
                print(f"  ERROR:\n{output[:500]}", flush=True)
                full_response += f"\n```error\n{output[:300]}\n```"
        else:
            if '\\boxed' in text or 'answer is' in text.lower():
                break

        print(flush=True)

    # Save full trace
    trace_path = os.path.join(os.path.dirname(__file__), "traces", "reverse_0e644e_336.txt")
    os.makedirs(os.path.dirname(trace_path), exist_ok=True)
    with open(trace_path, 'w', encoding='utf-8') as f:
        f.write(f"REVERSE ENGINEER: Problem 0e644e\n")
        f.write(f"CORRECT ANSWER: {CORRECT}\n")
        f.write(f"MODEL: {MODEL}\n")
        f.write("=" * 70 + "\n\n")
        f.write(full_response)

    print(f"\n  Full trace saved: {trace_path}", flush=True)
    print("=== DONE ===", flush=True)


if __name__ == "__main__":
    main()
