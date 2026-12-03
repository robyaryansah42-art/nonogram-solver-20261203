# nonogram-solver-20261203

[![make.fun](https://img.shields.io/badge/make.fun-bounty-blue)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Node](https://img.shields.io/badge/node-22-brightgreen)](https://nodejs.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A nonogram solver for the [make.fun bounty "Build the best nonogram solver, 2 December 2026"](https://make.fun/bounty/nonogram-solver-01-run-20261202) (`nonogram-solver-01-run-20261202`).

## How it works

`main.ts` (Node 22, no dependencies, Node built-ins only) reads each puzzle
from `/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt`
(`#` filled, `.` empty, one line per row).

1. **Exact line solving** — for every row and column, a forward/backward
   dynamic program counts all placements consistent with the known cells
   (capped), and forces every cell that is the same in all of them.
   Propagation runs to a fixed point over dirty lines only (incremental:
   a search node re-analyses only the lines a branch touched).
2. **Exact backtracking search** — when propagation stalls, it branches on
   the line with the fewest placements (whole-line placement branching when
   there are ≤ 32 placements, otherwise the most uncertain cell), most
   probable value first, with deterministic seeded restarts so one bad
   early subtree cannot trap the run.
3. **Block-slide local search** — if the exact search is exhausted, the
   grid is built row-exact (best of a column-probability init and a
   leftmost init) and improved by sliding single blocks one cell at a
   time, scored by the min Hamming distance of each affected column to
   a valid placement (min-cost line DP).
4. If nothing solves a puzzle, it still writes a valid-format grid
   (propagation's forced cells, the rest by row probability), so the
   entry stays "passed".

Everything is work-budgeted (node / line-analysis / step caps) — the
program never reads the wall clock and uses no randomness except a
fixed-seed deterministic PRNG, so two runs produce byte-identical output.

## Local check

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

On the kit's practice set it solves 4 of 10 puzzles (the four smallest,
15–30 a side) in about 7 seconds total, score 400,000; the house
baseline (line-guess) scores 200,000 on the same set.
