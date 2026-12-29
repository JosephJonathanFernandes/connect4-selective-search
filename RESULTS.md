# Connect Four Selective Search Experiment — Final Report

## 1. Research Question & Scope
At equal time per move on a CPU-only laptop, does re-searching only close root moves more deeply (`selective`) beat uniform iterative deepening (`uniform`)?
- This studies a known family of ideas (selective search / lazy evaluation); **no novelty is claimed**.
- **Scope**: All experiments use **14–16 ply midgame positions** (labelled by Pascal Pons' Connect Four solver `c4solver.exe`, AGPL-3.0, run as a separate external process). Results apply to midgame play, not openings.

---

## 2. Method
- **Engine**: C++17 64-bit bitboard (`x86_64-w64-mingw32`, GCC 16.2.0, `-O2 -static`), negamax with alpha-beta pruning, iterative deepening, centre-first move ordering (`3, 2, 4, 1, 5, 0, 6`), and separate transposition tables per agent cleared before each position/game.
- **Evaluator**: Optimized 69-window 4-in-a-row scoring (`eval_cheap`, `621.24 ns/call`).
- **Agents**:
  1. `uniform`: Standard time-bounded iterative deepening.
  2. `selective`: Base iterative deepening up to `0.5 * budget_ms`, root window widened to `[best_score - M - 1, best_score + 1]` to find all moves within margin $M$, then re-searching those moves to `d + k` (only if `> 1` move is within $M$). Re-searched moves are ranked only by their `d + k` scores; incomplete re-searches fall back to the base depth $d$ result.
  3. `random-control`: Same as `selective`, but deepens the same number of randomly chosen root moves (repeated with seeds `101, 202, 303`).
- **Pre-registered protocol**:
  - Primary budget: `5.0 ms/move` (secondary: `2.0 ms`, `10.0 ms`).
  - Primary comparison: `selective` vs. `uniform` at `5.0 ms` on `test.jsonl` (`1,000` non-trivial positions, paired McNemar test).
  - Tuned on `tune.jsonl` (`500` positions) over $M \in \{5, 10, 20, 40\}$, $k \in \{1, 2, 3\}$; frozen at **`M = 10, k = 1`**.

---

## 3. Primary Result (`5.0 ms/move`, `test.jsonl` `n=1000`)
- **Optimal-outcome rate**: `selective` **`92.4%`** (`924/1000`) vs. `uniform` **`92.0%`** (`920/1000`)
  - Difference: **`+0.4%`** (`95% CI: [-0.52%, +1.32%]`)
  - Paired McNemar: `selective_only=13`, `uniform_only=9`, **$p = 0.5224$** (not significant)
- **Search stats**:
  - `uniform`: `avg_depth=10.69`, `avg_nodes=36,253`, `avg_ms=4.85`, `overruns=3`
  - `selective`: `avg_depth=9.71`, `avg_nodes=30,722`, `avg_ms=4.10`, `overruns=1`

---

## 4. Secondary Results (`2.0 ms`, `10.0 ms`, Matches, Random-Control)
- **Head-to-head matches** (`80` draw-rated 14–16 ply openings × 2 colour-swapped games = `160` games/budget, paired CIs; note: `selective` used less time and ~1 ply less depth due to its own 50% base-budget cap and early return when only 1 move was within $M$, which handicapped it in matches):
  - `5.0 ms`: `selective` **`43.75%`** (`95% CI: [38.07%, 49.43%]`) vs. `uniform`
  - `2.0 ms`: `selective` **`46.88%`** (`95% CI: [41.62%, 52.13%]`) vs. `uniform`
  - `10.0 ms`: `selective` **`43.13%`** (`95% CI: [38.51%, 47.74%]`) vs. `uniform`
- **`2.0 ms/move` (`test.jsonl`)**: `selective` `91.7%` vs. `uniform` `92.5%`, `diff=-0.8%` (`95% CI: [-1.76%, +0.16%]`), McNemar $p = 0.1530$; `uniform` `avg_depth=9.73`, `avg_ms=1.97`; `selective` `avg_depth=8.75`, `avg_ms=1.66`.
- **`10.0 ms/move` (`test.jsonl`)**: `selective` `91.5%` vs. `uniform` `91.7%`, `diff=-0.2%` (`95% CI: [-1.24%, +0.84%]`), McNemar $p = 0.8501$; `uniform` `avg_depth=12.79`, `avg_ms=9.38`; `selective` `avg_depth=11.77`, `avg_ms=8.07`.
- **`random-control` (`test.jsonl`)** *(invalid for testing whether closeness matters, because it can drop the base best move when sampling)*:
  - `5.0 ms`: `89.3%` (`seed=101`), `88.4%` (`seed=202`), `88.3%` (`seed=303`)
  - `2.0 ms`: `88.3%` (`101`), `88.6%` (`202`), `88.3%` (`303`)
  - `10.0 ms`: `88.1%` (`101`), `88.3%` (`202`), `88.0%` (`303`)

---

## 5. Earlier Negative Results: Small MLP vs. Hand-Written Window Scoring
We initially tested a small MLP (`84 -> 128 (ReLU) -> 64 (ReLU) -> 1 (tanh)`, `13,113.3 ns/call`, `21.11x` slower than `eval_cheap`) on `val2.jsonl` (`467` non-trivial positions; note: `val2` was used twice, once for each model below):
1. **Child-position MSE** (`137,832` child examples):
   - Depth 1: Cheap `84.37%` vs. Slow `80.30%` (McNemar $p = 0.0676$)
   - Depth 3: Cheap `87.15%` vs. Slow `87.79%` (McNemar $p = 0.7874$)
   - Depth 5: Cheap `89.51%` vs. Slow `86.30%` (McNemar $p = 0.04995$)
2. **Pairwise ranking loss** (`211,186` child pairs):
   - Depth 1: Cheap `84.37%` vs. Slow `80.09%` (McNemar $p = 0.0293$)
   - Depth 3: Cheap `87.15%` vs. Slow `83.51%` (McNemar $p = 0.0647$)
   - Depth 5: Cheap `89.51%` vs. Slow `82.23%` (McNemar $p = 0.00012$)

---

## 6. Diagonal Bug Found & Verified
During Stage 2 validation, a trailing backslash in `// Diagonal \` in `src/board.hpp` commented out `m = pos & (pos >> (H1 + 1));`, breaking `\`-diagonal win detection in C++.
- Fixed and verified against an independent naive 6×7 array-based win checker on `1,000,000` random positions, explicit `/` and `\` diagonal tests, and `perft` depths 1–9 (`39,394,572` at depth 9).
- Dataset generation (`generate_and_label.py`) used Python's `check_win`, so all datasets were unaffected.

---

## 7. Limitations (From Code Inspection of `src/agents.hpp`)
1. **Unequal time usage (`4.10 ms` vs. `4.85 ms` at `5 ms`)**: `run_selective` caps base iterative deepening at `0.5 * budget_ms` (`2.5 ms`), reaching ~1 ply less than `uniform` (`9.71` vs. `10.69`). When only 1 move is within $M$ (`29.8%` of `tune.jsonl`), it returns immediately without using the remaining ~50% of the budget.
2. **Low re-search completion rate (`15.0%` on `tune.jsonl`)**: Although re-search triggered on `70.2%` of tuning positions, deepening multiple candidates by `+1` ply with a full `[-INF_SCORE, INF_SCORE]` window exceeded the remaining `~2.5 ms` in `55.2%` of positions, causing fallback to the base depth $d$ result.
3. **`random-control` can drop the original best move**: `std::shuffle(legal.begin(), legal.end(), rng)` does not guarantee `res.best_move` is included in `candidates`, and `deep_best_move` is selected only from `candidates`.

---

## 8. Conclusion
This implementation showed **no significant improvement in optimal-move rate** (`92.4%` vs. `92.0%`, $p = 0.5224$ at `5 ms`) and **scored below `uniform` in matches at `5 ms` (`43.75%`) and `10 ms` (`43.13%`)**. This does not claim that selective search in general fails.

---

## 9. Future Work (To Be Tested on Freshly Generated Test Positions and Openings)
1. **Fix `selective` budget allocation**: Run base iterative deepening to ~75–80% of the budget (or deepen only when time remains after a full base iteration) and use aspiration/PVS windows during re-search so re-searches complete more often without leaving unused budget.
2. **Fix `random-control`**: Always include `res.best_move` in the random sample so `random-control` tests closeness rather than dropping the best move.
3. **Evaluate on fresh splits**: Generate new, untouched `test` and `match_openings` sets before testing any of these fixes.

---

## 10. Follow-Up Experiment (v2) — Fresh Splits (`test_v2.jsonl`, `match_openings_v2.jsonl`)
Fixes applied before running on fresh splits (`M=10, k=1` kept frozen):
1. `base_budget` increased from `0.5 * budget_ms` to `0.75 * budget_ms` so `selective` uses nearly the full time budget.
2. `random-control` fixed to always include `res.best_move` in `candidates`.

### Primary Result (`5.0 ms/move`, `test_v2.jsonl` `n=1000`)
- **Optimal-outcome rate**: `selective` **`89.0%`** (`890/1000`) vs. `uniform` **`88.6%`** (`886/1000`)
  - Difference: **`+0.4%`** (`95% CI: [-0.28%, +1.08%]`), McNemar (`8` vs `4`) **$p = 0.3865$** (not significant)
- **Search stats**: `uniform` `avg_depth=11.25`, `avg_ms=4.76`, `overruns=0`; `selective` `avg_depth=10.80`, `avg_ms=4.59`, `overruns=0`
- **`random-control`**: `89.0%` (`101`), `89.1%` (`202`), `88.9%` (`303`) — indistinguishable from `selective`
- **Match score** (`160` games): **`50.00%`** (`95% CI: [44.99%, 55.01%]`)

### Secondary Results (`2.0 ms`, `10.0 ms`)
- **`2.0 ms/move`**: `selective` `88.3%` vs. `uniform` `89.3%`, `diff=-1.0%` (`95% CI: [-2.00%, -0.00%]`), McNemar $p = 0.0776$; match `48.13%` (`95% CI: [44.25%, 52.00%]`); `random-control` `88.6%` (`101`), `88.2%` (`202`), `89.4%` (`303`).
- **`10.0 ms/move`**: `selective` `89.4%` vs. `uniform` `89.9%`, `diff=-0.5%` (`95% CI: [-1.26%, +0.26%]`), McNemar $p = 0.3017$; match `47.50%` (`95% CI: [43.45%, 51.55%]`); `random-control` `89.1%` (`101`), `89.0%` (`202`), `89.0%` (`303`).
