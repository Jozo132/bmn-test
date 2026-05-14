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
- `--combination-scan N` runs a GPU trajectory sweep across `N` deterministic module-coupled combinations instead of the DFS demo.
- `--cycle-search-depth N` runs a heuristic closed-cycle beam search over module transitions instead of the sink-prefix scan.
- `--cycle-beam-width N` controls how many partial cycle candidates survive each beam step.
- `--cycle-branch-factor N` controls how many coupling neighbors each module expands to in cycle search.
- `--cycle-top-k N` changes how many closed cycle candidates are reported.
- `--cycle-swing-limit N` limits how far a cycle candidate may drift from balance before pruning.
- `--exact-top-k N` changes how many candidates each exact-reservoir pass retains and tests.
- `--exact-state-cap N` sets the exhaustive exact-state ceiling for each exact-reservoir pass.
- `--exact-max-piece-cards N` raises or lowers the per-player reservoir footprint allowed for exact enumeration.
- `--exact-target-piece-cards N` adds a dedicated exact tier pass for matching `N/N` primitive-cycle reservoirs gathered across all inventory-valid closures, not just the default reported top list.
- `--exact-target-full-balanced-deck` switches the targeted pass from `N/N` reservoir footprints to concrete synthesized `26/26` balanced decks. `--exact-target-piece-cards 26` is treated as the same request.
- `--pickup-order play|reverse` changes how a winner places a captured pile on the bottom of their deck across exact replay, reverse predecessor search, and combination scans.
- `--pickup-regression-demo` runs a deterministic exhausted-winner regression check and exits nonzero if play-order and reverse-order handling stop diverging or stop round-tripping cleanly.
- `--trajectory-cap N` limits tricks traced per scanned combination.
- `--scan-retries N` tries up to `N` module choices per step before declaring a dead end.
- `--scan-batch-size N` controls how many combinations are evaluated per GPU batch.
- `--scan-top-k N` changes how many longest trajectories are reported.
- `--scan-seed N` changes the deterministic combination family used by the scanner.
- Scan reports now include a module trace only for the best combination, plus a frontier diagnosis for that best result.
- Reports now start with a plain-language summary for non-technical readers.
- Cycle reports now include one synthesized 26/26 deck sketch for the best validated primitive cycle.

Example cycle-piece search:

```powershell
.\build\Release\bmn_mtc_demo.exe --max-module-depth 3 --max-module-cards 12 --cycle-search-depth 128 --cycle-beam-width 512 --cycle-branch-factor 24 --cycle-top-k 10 --cycle-swing-limit 26 --no-eigen
```

Example cycle-piece search under reverse pickup order:

```powershell
.\build\Release\bmn_mtc_demo.exe --max-module-depth 3 --max-module-cards 12 --cycle-search-depth 128 --cycle-beam-width 512 --cycle-branch-factor 24 --cycle-top-k 10 --cycle-swing-limit 26 --pickup-order reverse --no-eigen
```

Example targeted exact pass for the `8/8` reservoir tier:

```powershell
.\build\Release\bmn_mtc_demo.exe --max-module-depth 3 --max-module-cards 12 --cycle-search-depth 128 --cycle-beam-width 512 --cycle-branch-factor 24 --cycle-top-k 10 --cycle-swing-limit 26 --exact-top-k 4 --exact-target-piece-cards 8 --exact-max-piece-cards 8 --exact-state-cap 1000000 --no-eigen
```

Example targeted pass for concrete balanced `26/26` decks:

```powershell
.\build\Release\bmn_mtc_demo.exe --max-module-depth 3 --max-module-cards 12 --cycle-search-depth 128 --cycle-beam-width 512 --cycle-branch-factor 24 --cycle-top-k 10 --cycle-swing-limit 26 --exact-top-k 5 --exact-target-full-balanced-deck --no-eigen
```

Automated wide full-deck exploratory run:

```powershell
.\scripts\run_full_deck_probe.ps1
```

This performs the current default workflow in one shot:

- builds `Release`
- runs `pickup_order_regression`
- runs the standard wide `--exact-target-full-balanced-deck` probe
- stores each run in its own timestamped bundle under `automation-runs/`

Each bundle contains:

- `full.log`
- `summary.log`
- `delta.log`
- `metadata.txt`
- `probe-args.txt`

`delta.log` compares the new bundle against the previous bundle with the same run label, so iterative prune passes show what actually changed.

The same workflow is also exposed as a build target:

```powershell
cmake --build build --config Release --target run_full_deck_probe
```

Useful script switches:

- `-SkipBuild` reuses the current binary.
- `-SkipTests` skips `ctest`.
- `-RunLabel name` changes the bundle prefix while keeping the timestamped archive layout.
- `-ProbeArgs ...` overrides the default probe arguments.

Example pickup-order regression demo:

```powershell
.\build\Release\bmn_mtc_demo.exe --pickup-regression-demo
```

Example million-combination sweep:

```powershell
.\build\Release\bmn_mtc_demo.exe --max-module-depth 3 --max-module-cards 12 --combination-scan 1000000 --trajectory-cap 64 --scan-retries 8 --scan-top-k 10 --no-eigen
```

## Implementation Notes

- The reverse engine builds predecessor states by prepending a candidate trick module, then immediately replays that module forward to prove it lands back on the successor fragment.
- Shared-memory card limits keep the hot count filter off global memory.
- Player-swap canonicalization halves the effective deduplication footprint before hashing.
- The steady-state pass works on a heuristic module coupling matrix, not a full exact deck transition matrix.
- The combination scan mode uses deterministic seed-guided module coupling. A repeated canonical state under one seed is reported as an infinite trajectory for that sampled combination family.
- The cycle search mode now collapses closed candidates to their primitive repeating period and validates the per-period card footprint against the 52-card inventory. That removes trivial repeated supercycles from the top list and keeps only cycle pieces that can fit inside a realizable deck fragment.
- The cycle search mode is the first step toward post-prefix search: it looks for closed module sequences with zero net card swing and matching leader handoff, so repeating a validated primitive cycle can project beyond 10k tricks even though the sink-prefix search is structurally capped around the 16 face cards.