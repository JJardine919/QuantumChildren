# Research — Quantum Children

Findings that matter. Stuff we can't afford to lose.

## embed_collapse/ (2026-03-15)

**Discovery:** Octonion collapse clusters semantic content by structural type
8.8x better than raw ML embeddings alone.

- `embed_vs_collapse.py` — Embeds words via Ollama, collapses through aoi_collapse, compares fingerprints
- `aimo_collapse_cluster.py` — Tests whether collapse groups AIMO3 math problems by category better than embeddings

**Key result:** The personality embedding (associator) separates same-category
math problems from different-category ones with 8.83x ratio vs 1.06x for raw 4096D embeddings.

**Depends on:** `voodoo/aoi_collapse.py` (imports from QuantumTradingLibrary/voodoo/)
