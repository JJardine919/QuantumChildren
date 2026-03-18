# D-Wave Integration — Project Context

## IMPORTANT: Folder Rename
Renamed from `dwave/` to `dwave_qpu/` on 2026-03-13.
Reason: `dwave/` shadowed the installed `dwave-ocean-sdk` namespace package,
blocking imports of `dwave.system`, `dwave.samplers` etc.

## What's Built
- `transponder_gates.py` — BQM penalty model for 32-transponder entropy engine. All 4 tests pass.
- `collapse_bridge.py` — Maps aoi_collapse 24D output to 32 transponder entropy readings.
- `penalty_tuner.py` — Penalty tuning + energy gap analysis.
- `racing_solver.py` — Multi-solver racing (SA, Tabu, SteepestDescent, LeapHybrid, QPU Direct).
- `transponder_maxcut.py` — Max-cut QUBO formulation for transponder optimization.
- `demo_local.py` — Circuit fault diagnosis demo adapted for local SimulatedAnnealingSampler.
- `circuit_fault_diagnosis/` — D-Wave's original example (reference implementation).

## Status
1. ~~`collapse_to_entropy_readings()`~~ DONE — `collapse_bridge.py`
2. ~~Penalty tuning for SA/QPU~~ DONE — `penalty_tuner.py:tune_penalties()`
3. ~~Energy gap tracking~~ DONE — `penalty_tuner.py:analyze_energy_gap()`
4. ~~QPU solver wiring~~ DONE — `racing_solver.py` (use_qpu=True)
5. **WAITING**: D-Wave API token (LaunchPad/business application pending, ~10 days from 2026-03-13)

## QPU Activation (when token arrives)
```bash
dwave config create --auto-token YOUR_TOKEN
cd dwave_qpu
python racing_solver.py  # will auto-detect QPU and race it
```

## Key Concepts
- BQM (Binary Quadratic Model) — chosen model type for transponder optimization
- ENTROPY_GATE: 2 Ising spins per transponder (entropy_state, gate_active)
- Valid: LOW+active, HIGH+attenuated. Fault: HIGH+active, LOW+attenuated.
- Super-logarithm target: 34.031437
- 3 layers: Background (9), Highlighted (17), Evolutionary (6)

## D-Wave Ocean SDK
- Version: 9.3.0
- Venv: `.venv_ocean` (in parent QuantumTradingLibrary dir)
- Local solvers: SA, Tabu, SteepestDescent (all working)
- Cloud solvers: LeapHybridBQMSampler, DWaveSampler+EmbeddingComposite (wired, needs token)
