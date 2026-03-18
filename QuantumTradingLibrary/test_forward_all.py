"""Forward-solve ALL 10 reference problems — no answers given. Full majority voting."""
import csv
import polars as pl
import sys
import time
sys.path.insert(0, ".")

# Override config for max effort
import aimo3_submission
aimo3_submission.NUM_ATTEMPTS = 5
aimo3_submission.TEMPERATURE = 0.3
aimo3_submission.MAX_TOKENS = 12000

from aimo3_submission import predict

KNOWN_ANSWERS = {
    "0e644e": 336,
    "26de63": 32951,
    "424e18": 21818,
    "42d360": 32193,
    "641659": 57447,
    "86e8e5": 8687,
    "92ba6a": 50,
    "9c1c5f": 580,
    "a295e9": 520,
    "dd7f5e": 160,
}

ref_path = "C:/Users/jimjj/Downloads/aimo3_data/reference.csv"
problems = []
with open(ref_path, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        problems.append({"id": row["id"], "problem": row["problem"]})

print("=" * 60)
print("VOODOO — AIMO3 FORWARD SOLVE (NO ANSWERS GIVEN)")
print(f"Model: {aimo3_submission.MODEL_NAME}")
print(f"Attempts per problem: {aimo3_submission.NUM_ATTEMPTS}")
print(f"Max tokens: {aimo3_submission.MAX_TOKENS}")
print(f"Problems: {len(problems)}")
print("=" * 60)

correct = 0
total = 0
results = []
start_all = time.time()

for prob in problems:
    total += 1
    pid = prob["id"]
    known = KNOWN_ANSWERS.get(pid, -1)
    start = time.time()

    print(f"\n{'#'*60}")
    print(f"PROBLEM {total}/10: {pid} (known answer: {known})")
    print(f"{'#'*60}")

    batch = pl.DataFrame({"id": [pid], "problem": [prob["problem"]]})
    result = predict(batch)
    predicted = result["answer"][0]
    elapsed = time.time() - start
    is_correct = predicted == known

    if is_correct:
        correct += 1

    status = "CORRECT" if is_correct else "WRONG"
    print(f"\n>>> {pid}: Predicted={predicted} | Correct={known} | {status} | {elapsed:.0f}s")
    results.append({"id": pid, "predicted": predicted, "correct": known, "status": status, "time_s": round(elapsed)})

elapsed_all = time.time() - start_all

print(f"\n{'='*60}")
print(f"FINAL SCORE: {correct}/{total} ({100*correct/total:.0f}%)")
print(f"Total time: {elapsed_all/60:.1f} minutes")
print(f"{'='*60}")
print(f"\nDetailed results:")
for r in results:
    print(f"  {r['id']}: predicted={r['predicted']} correct={r['correct']} {r['status']} ({r['time_s']}s)")

# Save results
with open("aimo3_forward_results.json", "w") as f:
    import json
    json.dump({"score": f"{correct}/{total}", "time_minutes": round(elapsed_all/60, 1), "results": results}, f, indent=2)
print("\nResults saved to aimo3_forward_results.json")
