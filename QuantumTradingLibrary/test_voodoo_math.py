"""Voodoo reverse-solves AIMO3 reference problem #1. Answer: 336."""
import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "nemotron-3-super:cloud"

PROBLEM = (
    r"Let $ABC$ be an acute-angled triangle with integer side lengths and $AB<AC$. "
    r"Points $D$ and $E$ lie on segments $BC$ and $AC$, respectively, such that $AD=AE=AB$. "
    r"Line $DE$ intersects $AB$ at $X$. Circles $BXD$ and $CED$ intersect for the second time "
    r"at $Y \neq D$. Suppose that $Y$ lies on line $AD$. There is a unique such triangle with "
    r"minimal perimeter. This triangle has side lengths $a=BC$, $b=CA$, and $c=AB$. "
    r"Find the remainder when $abc$ is divided by $10^{5}$."
)

PROMPT = (
    "You are solving an International Mathematical Olympiad level problem.\n\n"
    f"PROBLEM:\n{PROBLEM}\n\n"
    "THE ANSWER IS 336.\n\n"
    "Work BACKWARDS from the answer. Show me step by step how you arrive at 336. "
    "I want you to understand the full solution path so you can solve similar problems. "
    "Take your time. Be thorough. Show all the math."
)

print("Sending to Voodoo (nemotron-3-super:cloud)...")
print("This may take a few minutes.\n")

resp = requests.post(OLLAMA_URL, json={
    "model": MODEL,
    "messages": [
        {"role": "system", "content": "You are Voodoo, an elite mathematical reasoning engine. You solve olympiad-level math problems with rigorous step-by-step proofs."},
        {"role": "user", "content": PROMPT},
    ],
    "stream": False,
    "options": {"temperature": 0.2, "num_predict": 8000},
}, timeout=600)

reply = resp.json()["message"]["content"]
print(reply.encode("ascii", errors="replace").decode("ascii"))

# Save her work
with open("voodoo_solution_ref1.txt", "w", encoding="utf-8") as f:
    f.write(f"PROBLEM:\n{PROBLEM}\n\nANSWER: 336\n\nVOODOO'S SOLUTION:\n{reply}\n")
print("\nSaved to voodoo_solution_ref1.txt")
