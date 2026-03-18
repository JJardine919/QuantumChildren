"""Quick forward-solve test: can Voodoo solve the easy problem WITHOUT being given the answer?"""
import polars as pl
import sys
sys.path.insert(0, ".")
from aimo3_submission import predict

# Alice & Bob sweets problem — answer is 50
batch = pl.DataFrame({
    "id": ["92ba6a"],
    "problem": [
        "Alice and Bob are each holding some integer number of sweets. "
        "Alice says to Bob: 'If we each added the number of sweets we're holding "
        "to our (positive integer) age, my answer would be double yours. "
        "If we took the product, then my answer would be four times yours.' "
        "Bob replies: 'Why don't you give me five of your sweets because then "
        "both our sum and product would be equal.' "
        "What is the product of Alice and Bob's ages?"
    ],
})

result = predict(batch)
predicted = result["answer"][0]
correct = predicted == 50
print(f"\nFINAL: Predicted={predicted} | Correct answer=50 | {'CORRECT' if correct else 'WRONG'}")
