# BMN MTC Demo Solver

This is a CUDA/C++ demo of a GPU-accelerated Beggar My Neighbor reverse solver built around the "Modular Trick-Coupling" idea.

What it demonstrates:

- Bit-packed player fragments using two `uint64_t` lanes per player with `3` bits per card.
- Reverse trick expansion where one state fans out to many legal predecessor trick modules.
- GPU-side entropy pruning against the fixed `36S / 4J / 4Q / 4K / 4A` inventory.
- Warp-level early rejection with `__ballot_sync`.
- Player-swap canonical hashing and a GPU hash table for potential loop detection.
- A host-side DFS-DtB search loop with the score `depth - |P1_cards - P2_cards|`.
- A small GPU power-iteration pass over a module coupling matrix as a demo "eigen-deck" probe.

Important scope note:

This is a demo solver, not a proof-grade full BMN exhaustor. The packed decks represent the materialized front fragment of each reservoir plus exact per-player card totals. Captured piles are allowed to fall back into the unknown tail, which keeps reverse expansion tractable while still letting the solver validate each predecessor locally.

## Build

```powershell
cmake -S . -B build
cmake --build build --config Release
```

## Run

```powershell
.\build\Release\bmn_mtc_demo.exe --max-expansions 256 --max-module-depth 3 --max-module-cards 12
```

Useful switches:

- `--print-modules` dumps the generated trick module library.
- `--child-limit N` caps DFS branching after GPU expansion.
- `--hash-slots N` resizes the GPU visited table.
- `--eigen-iters N` changes the power-iteration count.
- `--no-eigen` skips the steady-state demo.

## Implementation Notes

- The reverse engine builds predecessor states by prepending a candidate trick module, then immediately replays that module forward to prove it lands back on the successor fragment.
- Shared-memory card limits keep the hot count filter off global memory.
- Player-swap canonicalization halves the effective deduplication footprint before hashing.
- The steady-state pass works on a heuristic module coupling matrix, not a full exact deck transition matrix.