"""
AIMO3 Collapse Clustering Test
================================
Do octonion collapse fingerprints cluster math problems by topic/structure
BETTER than raw embeddings alone?

Test:
1. Embed all 10 reference problems (4096D via mathstral)
2. Project to 24D, run through aoi_collapse
3. Compare clustering at each level:
   - Raw 4096D embedding cosine similarity
   - 24D projected cosine similarity
   - 8D personality (associator) cosine similarity
   - Jordan (intent) cosine similarity
4. Manually label each problem's category and see which representation
   groups same-category problems closest together.
"""

import sys
import json
import numpy as np
import ollama

sys.path.insert(0, r"C:\Users\jimjj\Music\QuantumChildren\QuantumTradingLibrary\voodoo")
from aoi_collapse import aoi_collapse


# ============================================================
# The 10 AIMO3 reference problems with manual category labels
# ============================================================

PROBLEMS = [
    {
        "id": "0e644e",
        "answer": 336,
        "category": "geometry",
        "short": "Triangle ABC, circles, minimal perimeter",
        "problem": r"Let $ABC$ be an acute-angled triangle with integer side lengths and $AB<AC$. Points $D$ and $E$ lie on segments $BC$ and $AC$, respectively, such that $AD=AE=AB$. Line $DE$ intersects $AB$ at $X$. Circles $BXD$ and $CED$ intersect for the second time at $Y \neq D$. Suppose that $Y$ lies on line $AD$. There is a unique such triangle with minimal perimeter. This triangle has side lengths $a=BC$, $b=CA$, and $c=AB$. Find the remainder when $abc$ is divided by $10^{5}$.",
    },
    {
        "id": "26de63",
        "answer": 32951,
        "category": "number_theory",
        "short": "Double sum, floor function, 2^k divisibility",
        "problem": r"Define a function $f \colon \mathbb{Z}_{\geq 1} \to \mathbb{Z}_{\geq 1}$ by $f(n) = \sum_{i = 1}^n \sum_{j = 1}^n j^{1024} \left\lfloor\frac1j + \frac{n-i}{n}\right\rfloor.$ Let $M=2 \cdot 3 \cdot 5 \cdot 7 \cdot 11 \cdot 13$ and let $N = f{\left(M^{15}\right)} - f{\left(M^{15}-1\right)}$. Let $k$ be the largest non-negative integer such that $2^k$ divides $N$. What is the remainder when $2^k$ is divided by $5^7$?",
    },
    {
        "id": "424e18",
        "answer": 21818,
        "category": "combinatorics",
        "short": "Tournament 2^20 runners, scoring orderings",
        "problem": r"A tournament is held with $2^{20}$ runners each of which has a different running speed. In each race, two runners compete against each other with the faster runner always winning the race. The competition consists of $20$ rounds with each runner starting with a score of $0$. In each round, the runners are paired in such a way that in each pair, both runners have the same score at the beginning of the round. The winner of each race in the $i^{\text{th}}$ round receives $2^{20-i}$ points and the loser gets no points. At the end of the tournament, we rank the competitors according to their scores. Let $N$ denote the number of possible orderings of the competitors at the end of the tournament. Let $k$ be the largest positive integer such that $10^k$ divides $N$. What is the remainder when $k$ is divided by $10^{5}$?",
    },
    {
        "id": "42d360",
        "answer": 32193,
        "category": "number_theory",
        "short": "Base-b digit sum game, max moves",
        "problem": r"On a blackboard, Ken starts off by writing a positive integer $n$ and then applies the following move until he first reaches $1$. Given that the number on the board is $m$, he chooses a base $b$, where $2 \leq b \leq m$, and considers the unique base-$b$ representation of $m$, $m = \sum_{k = 0}^\infty a_k \cdot b^k$ where $a_k$ are non-negative integers and $0 \leq a_k < b$ for each $k$. Ken then erases $m$ on the blackboard and replaces it with $\sum\limits_{k = 0}^\infty a_k$. Across all choices of $1 \leq n \leq 10^{10^5}$, the largest possible number of moves Ken could make is $M$. What is the remainder when $M$ is divided by $10^{5}$?",
    },
    {
        "id": "641659",
        "answer": 57447,
        "category": "geometry",
        "short": "Triangle, incircle, circumcircle, Fibonacci",
        "problem": r"Let $ABC$ be a triangle with $AB \neq AC$, circumcircle $\Omega$, and incircle $\omega$. Let the contact points of $\omega$ with $BC$, $CA$, and $AB$ be $D$, $E$, and $F$, respectively. Let the circumcircle of $AFE$ meet $\Omega$ at $K$ and let the reflection of $K$ in $EF$ be $K'$. Let $N$ denote the foot of the perpendicular from $D$ to $EF$. The circle tangent to line $BN$ and passing through $B$ and $K$ intersects $BC$ again at $T \neq B$. Let sequence $(F_n)_{n \geq 0}$ be defined by $F_0 = 0$, $F_1 = 1$ and for $n \geq 2$, $F_n = F_{n-1} + F_{n-2}$. Call $ABC$ $n$-tastic if $BD = F_n$, $CD = F_{n+1}$, and $KNK'B$ is cyclic. Across all $n$-tastic triangles, let $a_n$ denote the maximum possible value of $\frac{CT \cdot NB}{BT \cdot NE}$. Let $\alpha$ denote the smallest real number such that for all sufficiently large $n$, $a_{2n} < \alpha$. Given that $\alpha = p + \sqrt{q}$ for rationals $p$ and $q$, what is the remainder when $\left\lfloor p^{q^p} \right\rfloor$ is divided by $99991$?",
    },
    {
        "id": "86e8e5",
        "answer": 8687,
        "category": "number_theory",
        "short": "n-Norwegian divisors, floor, coprime p/q",
        "problem": r"Let $n \geq 6$ be a positive integer. We call a positive integer $n$-Norwegian if it has three distinct positive divisors whose sum is equal to $n$. Let $f(n)$ denote the smallest $n$-Norwegian positive integer. Let $M=3^{2025!}$ and for a non-negative integer $c$ define $g(c)=\frac{1}{2025!}\left\lfloor \frac{2025! f(M+c)}{M}\right\rfloor.$ We can write $g(0)+g(4M)+g(1848374)+g(10162574)+g(265710644)+g(44636594)=\frac{p}{q}$ where $p$ and $q$ are coprime positive integers. What is the remainder when $p+q$ is divided by $99991$?",
    },
    {
        "id": "92ba6a",
        "answer": 50,
        "category": "algebra",
        "short": "Alice Bob sweets and ages, word problem",
        "problem": r"Alice and Bob are each holding some integer number of sweets. Alice says to Bob: 'If we each added the number of sweets we're holding to our (positive integer) age, my answer would be double yours. If we took the product, then my answer would be four times yours.' Bob replies: 'Why don't you give me five of your sweets because then both our sum and product would be equal.' What is the product of Alice and Bob's ages?",
    },
    {
        "id": "9c1c5f",
        "answer": 580,
        "category": "algebra",
        "short": "Functional equation f(m)+f(n)=f(m+n+mn)",
        "problem": r"Let $f \colon \mathbb{Z}_{\geq 1} \to \mathbb{Z}_{\geq 1}$ be a function such that for all positive integers $m$ and $n$, $f(m) + f(n) = f(m + n + mn).$ Across all functions $f$ such that $f(n) \leq 1000$ for all $n \leq 1000$, how many different values can $f(2024)$ take?",
    },
    {
        "id": "a295e9",
        "answer": 520,
        "category": "combinatorics",
        "short": "500x500 square, k rectangles, distinct perimeters",
        "problem": r"A $500 \times 500$ square is divided into $k$ rectangles, each having integer side lengths. Given that no two of these rectangles have the same perimeter, the largest possible value of $k$ is $\mathcal{K}$. What is the remainder when $k$ is divided by $10^{5}$?",
    },
    {
        "id": "dd7f5e",
        "answer": 160,
        "category": "algebra",
        "short": "Shifty functions, shift operator, convolution",
        "problem": r"Let $\mathcal{F}$ be the set of functions $\alpha \colon \mathbb{Z}\to \mathbb{Z}$ for which there are only finitely many $n \in \mathbb{Z}$ such that $\alpha(n) \neq 0$. For two functions $\alpha$ and $\beta$ in $\mathcal{F}$, define their product $\alpha\star\beta$ to be $\sum\limits_{n\in\mathbb{Z}} \alpha(n)\cdot \beta(n)$. Also, for $n\in\mathbb{Z}$, define a shift operator $S_n \colon \mathcal{F}\to \mathcal{F}$ by $S_n(\alpha)(t)=\alpha(t+n)$ for all $t \in \mathbb{Z}$. A function $\alpha \in \mathcal{F}$ is called shifty if $\alpha(m)=0$ for all integers $m<0$ and $m>8$ and There exists $\beta \in \mathcal{F}$ and integers $k \neq l$ such that for all $n \in \mathbb{Z}$, $S_n(\alpha)\star\beta = 1$ if $n \in \{k,l\}$, $0$ if $n \not\in \{k,l\}$. How many shifty functions are there in $\mathcal{F}$?",
    },
]

# Categories for color coding
CATEGORY_MAP = {
    "geometry": "GEO",
    "number_theory": "NT",
    "combinatorics": "COMB",
    "algebra": "ALG",
}


def embed(text: str) -> np.ndarray:
    """Get 4096D embedding from Ollama mathstral."""
    r = ollama.embed(model="mathstral:7b", input=text)
    return np.array(r.embeddings[0], dtype=np.float64)


def project_to_24d(vec: np.ndarray) -> np.ndarray:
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


def get_full_octonion_vec(octonion):
    """Get full 8D vector from Octonion object (real + 7 imaginary)."""
    return np.concatenate([[octonion.real], octonion.vec])


def print_similarity_matrix(labels, categories, sim_matrix, title):
    """Print a similarity matrix with category labels."""
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")

    # Header
    print(f"{'':>12}", end="")
    for i, lab in enumerate(labels):
        print(f" {lab[:6]:>8}", end="")
    print()

    print(f"{'':>12}", end="")
    for cat in categories:
        print(f" {CATEGORY_MAP[cat]:>8}", end="")
    print()
    print("-" * (12 + 9 * len(labels)))

    for i in range(len(labels)):
        cat_tag = CATEGORY_MAP[categories[i]]
        print(f"{labels[i][:6]:>6} {cat_tag:>4} |", end="")
        for j in range(len(labels)):
            val = sim_matrix[i][j]
            # Highlight same-category pairs
            marker = "*" if categories[i] == categories[j] and i != j else " "
            print(f" {val:>6.3f}{marker}", end="")
        print()

    print()
    print("  * = same category pair (should be HIGH for good clustering)")


def evaluate_clustering(categories, sim_matrix, title):
    """
    Quantify clustering quality:
    Average same-category similarity vs average different-category similarity.
    Higher ratio = better clustering.
    """
    same_cat_sims = []
    diff_cat_sims = []

    for i in range(len(categories)):
        for j in range(i + 1, len(categories)):
            if categories[i] == categories[j]:
                same_cat_sims.append(sim_matrix[i][j])
            else:
                diff_cat_sims.append(sim_matrix[i][j])

    avg_same = np.mean(same_cat_sims) if same_cat_sims else 0
    avg_diff = np.mean(diff_cat_sims) if diff_cat_sims else 0
    separation = avg_same - avg_diff

    print(f"  {title}:")
    print(f"    Avg SAME-category similarity:  {avg_same:.4f}  (n={len(same_cat_sims)} pairs)")
    print(f"    Avg DIFF-category similarity:  {avg_diff:.4f}  (n={len(diff_cat_sims)} pairs)")
    print(f"    Separation (same - diff):      {separation:+.4f}")
    print(f"    Ratio (same/diff):             {avg_same/avg_diff:.3f}x" if avg_diff != 0 else "    Ratio: inf")

    return {
        "avg_same": avg_same,
        "avg_diff": avg_diff,
        "separation": separation,
        "ratio": avg_same / avg_diff if avg_diff != 0 else float('inf'),
        "same_pairs": same_cat_sims,
        "diff_pairs": diff_cat_sims,
    }


if __name__ == "__main__":
    print("=" * 70)
    print("  AIMO3 COLLAPSE CLUSTERING TEST")
    print("  Does octonion collapse cluster math problems by topic?")
    print("=" * 70)

    n = len(PROBLEMS)
    labels = [p["id"] for p in PROBLEMS]
    categories = [p["category"] for p in PROBLEMS]
    shorts = [p["short"] for p in PROBLEMS]

    # Print problem overview
    print(f"\n  {n} problems, 4 categories:")
    for i, p in enumerate(PROBLEMS):
        print(f"    {p['id']}  [{CATEGORY_MAP[p['category']]:>4}]  {p['short']}")

    # ============================================================
    # Step 1: Embed all problems
    # ============================================================
    print(f"\n  Embedding {n} problems via mathstral:7b (4096D)...")

    embeddings_4096 = []
    projections_24d = []
    collapse_results = []

    for i, p in enumerate(PROBLEMS):
        print(f"    [{i+1}/{n}] {p['id']} ({CATEGORY_MAP[p['category']]})...", end="", flush=True)
        emb = embed(p["problem"])
        proj = project_to_24d(emb)
        result = aoi_collapse(proj)

        embeddings_4096.append(emb)
        projections_24d.append(proj)
        collapse_results.append(result)
        print(f" chaos={result['normalized_chaos']:.2f}, intent={result['intent_magnitude']:.2f}")

    # ============================================================
    # Step 2: Build similarity matrices at each level
    # ============================================================

    # Level 1: Raw 4096D embedding
    sim_4096 = [[cosine_sim(embeddings_4096[i], embeddings_4096[j])
                 for j in range(n)] for i in range(n)]

    # Level 2: 24D projection
    sim_24d = [[cosine_sim(projections_24d[i], projections_24d[j])
                for j in range(n)] for i in range(n)]

    # Level 3: Personality embedding (8D associator)
    personalities = [r['personality_embedding'] for r in collapse_results]
    sim_personality = [[cosine_sim(personalities[i], personalities[j])
                        for j in range(n)] for i in range(n)]

    # Level 4: Jordan intent (8D)
    jordans = [get_full_octonion_vec(r['decomposition']['jordan']) for r in collapse_results]
    sim_jordan = [[cosine_sim(jordans[i], jordans[j])
                   for j in range(n)] for i in range(n)]

    # Level 5: Commutator control (8D)
    commutators = [get_full_octonion_vec(r['decomposition']['commutator']) for r in collapse_results]
    sim_commutator = [[cosine_sim(commutators[i], commutators[j])
                       for j in range(n)] for i in range(n)]

    # ============================================================
    # Step 3: Print matrices
    # ============================================================

    print_similarity_matrix(labels, categories, sim_4096, "RAW EMBEDDING (4096D)")
    print_similarity_matrix(labels, categories, sim_24d, "24D PROJECTION")
    print_similarity_matrix(labels, categories, sim_personality, "PERSONALITY (8D Associator)")
    print_similarity_matrix(labels, categories, sim_jordan, "JORDAN INTENT (8D)")
    print_similarity_matrix(labels, categories, sim_commutator, "COMMUTATOR CONTROL (8D)")

    # ============================================================
    # Step 4: Quantify clustering quality
    # ============================================================

    print(f"\n{'#'*70}")
    print(f"  CLUSTERING QUALITY SCORES")
    print(f"  Higher separation = better topic clustering")
    print(f"{'#'*70}\n")

    results = {}
    for name, sim in [
        ("Raw 4096D Embedding", sim_4096),
        ("24D Projection", sim_24d),
        ("Personality (Associator)", sim_personality),
        ("Jordan Intent", sim_jordan),
        ("Commutator Control", sim_commutator),
    ]:
        results[name] = evaluate_clustering(categories, sim, name)
        print()

    # ============================================================
    # Step 5: Verdict
    # ============================================================

    print(f"\n{'#'*70}")
    print(f"  VERDICT")
    print(f"{'#'*70}")

    best = max(results.items(), key=lambda x: x[1]['separation'])
    worst = min(results.items(), key=lambda x: x[1]['separation'])

    print(f"\n  Best clustering:   {best[0]}  (separation = {best[1]['separation']:+.4f})")
    print(f"  Worst clustering:  {worst[0]}  (separation = {worst[1]['separation']:+.4f})")

    collapse_sep = results.get("Personality (Associator)", {}).get("separation", 0)
    embed_sep = results.get("Raw 4096D Embedding", {}).get("separation", 0)

    if collapse_sep > embed_sep:
        print(f"\n  >>> COLLAPSE WINS: Personality clusters {collapse_sep - embed_sep:.4f} better than raw embedding")
        print(f"  >>> The octonion decomposition IS finding meaningful structure.")
    else:
        diff = embed_sep - collapse_sep
        print(f"\n  >>> EMBEDDING WINS: Raw embedding clusters {diff:.4f} better than collapse")
        print(f"  >>> But check Jordan/Commutator — they may capture different structure.")

    # Check if ANY collapse-derived metric beats embedding
    for name in ["Personality (Associator)", "Jordan Intent", "Commutator Control"]:
        if results[name]["separation"] > embed_sep:
            print(f"  >>> {name} BEATS raw embedding! ({results[name]['separation']:+.4f} vs {embed_sep:+.4f})")
