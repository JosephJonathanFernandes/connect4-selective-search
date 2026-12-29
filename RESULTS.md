# Connect Four Selective Search Experiment — Results

## 1. Negative Result: Small MLP vs. Hand-Written Window Scoring
We trained a small MLP (`84 -> 128 (ReLU) -> 64 (ReLU) -> 1 (tanh)`) on 14–16 ply midgame positions labelled by Pascal Pons' Connect Four solver (`c4solver.exe`, AGPL-3.0).

- **Cost per call**:
  - Optimized cheap evaluator (`eval_cheap`): `621.24 ns/call`
  - Slow MLP (`SlowEvaluator`): `13,113.3 ns/call` (`21.11x` slower)
- **Move-level gate** on `val2.jsonl` (`467` non-trivial positions; note: `val2` was used twice, once for each model below, so it is no longer untouched):
  - **Attempt 1 — Child-position MSE** (`137,832` child examples, `2` excluded for matching `val`/`tune`/`test`/`match_openings`):
    - Depth 1: Cheap `84.37%` (`394/467`) vs. Slow `80.30%` (`375/467`), McNemar $\chi^2 = 3.34$, $p = 0.0676$
    - Depth 3: Cheap `87.15%` (`407/467`) vs. Slow `87.79%` (`410/467`), McNemar $\chi^2 = 0.07$, $p = 0.7874$
    - Depth 5: Cheap `89.51%` (`418/467`) vs. Slow `86.30%` (`403/467`), McNemar $\chi^2 = 3.84$, $p = 0.04995$
  - **Attempt 2 — Pairwise ranking loss** (`211,186` child pairs):
    - Depth 1: Cheap `84.37%` (`394/467`) vs. Slow `80.09%` (`374/467`), McNemar $\chi^2 = 4.75$, $p = 0.0293$
    - Depth 3: Cheap `87.15%` (`407/467`) vs. Slow `83.51%` (`390/467`), McNemar $\chi^2 = 3.41$, $p = 0.0647$
    - Depth 5: Cheap `89.51%` (`418/467`) vs. Slow `82.23%` (`384/467`), McNemar $\chi^2 = 14.72$, $p = 0.00012$

Neither network beat the hand-written window-scoring evaluator at equal depth. We therefore pivot to **selective deepening** using the optimized cheap evaluator.

---

## 2. Selective Deepening Protocol (Pre-Registered Before Tuning)
- **Primary time budget**: `5 ms` per move (secondary: `2 ms`, `10 ms`).
- **Primary comparison**: `selective` vs. `uniform` at `5 ms`.
- **Tuning grid** (on `tune.jsonl`, `500` positions, at `5 ms`):
  - $M \in \{5, 10, 20, 40\}$
  - $k \in \{1, 2, 3\}$
- **Tuning metric**: Optimal-outcome move rate.
- **Tie-break**: Higher exact-score optimal rate, then smaller $M$, then smaller $k$.
- **Rules**:
  - Single-threaded execution; agent order alternated per position/game.
  - Separate transposition tables per agent, cleared before each position (or each game in matches).
  - Root window widened only as far as margin $M$ needs (`best_score - M - 1`).
  - If only one move is within $M$, play it without re-searching.
  - If re-search is incomplete when time expires, fall back to the last completed depth $d$ result.
  - In matches, the two colour-swapped games from one opening are counted as a single paired observation when computing 95% CIs.

---

## 3. Selective Diagnostics on `tune.jsonl` (`M=10, k=1`, `5.0 ms/move`, `n=500`)
- Re-search triggered: `351 / 500` (`70.2%`)
- Re-search completed: `75 / 500` (`15.0%`)
- Move changed: `14 / 500` (`2.8%`)
- Outcome impact: `helped=3`, `hurt=1`, `neutral=10`
- Overruns (`> 5.75 ms`): `0`

---

## 4. Final Evaluation (`test.jsonl`, `n=1000`; `match_openings.jsonl`, `80` paired openings = `160` games/budget)

### Primary Result: `5.0 ms/move` (`selective` vs. `uniform`)
- **Optimal-outcome rate**: `selective` **`92.4%`** (`924/1000`) vs. `uniform` **`92.0%`** (`920/1000`)
  - Difference: **`+0.4%`** (`95% CI: [-0.52%, +1.32%]`)
  - Paired McNemar: `selective_only=13`, `uniform_only=9`, **$p = 0.5224$** (not significant)
- **Match score** (`selective` vs. `uniform`, `160` games): **`43.75%`** (`95% CI: [38.07%, 49.43%]`)
- **Search stats**:
  - `uniform`: `avg_depth=10.69`, `avg_nodes=36,253`, `avg_ms=4.85`, `overruns=3`
  - `selective`: `avg_depth=9.71`, `avg_nodes=30,722`, `avg_ms=4.10`, `overruns=1`
- **Random-control**: `89.3%` (`seed=101`), `88.4%` (`seed=202`), `88.3%` (`seed=303`)

### Secondary Results: `2.0 ms/move` and `10.0 ms/move`
- **`2.0 ms/move`**:
  - Optimal-outcome rate: `selective` `91.7%` vs. `uniform` `92.5%`, `diff=-0.8%` (`95% CI: [-1.76%, +0.16%]`), McNemar $p = 0.1530$
  - Match score: `46.88%` (`95% CI: [41.62%, 52.13%]`)
  - `uniform`: `avg_depth=9.73`, `avg_nodes=17,885`, `avg_ms=1.97`, `overruns=1`
  - `selective`: `avg_depth=8.75`, `avg_nodes=14,524`, `avg_ms=1.66`, `overruns=2`
  - Random-control: `88.3%` (`101`), `88.6%` (`202`), `88.3%` (`303`)
- **`10.0 ms/move`**:
  - Optimal-outcome rate: `selective` `91.5%` vs. `uniform` `91.7%`, `diff=-0.2%` (`95% CI: [-1.24%, +0.84%]`), McNemar $p = 0.8501$
  - Match score: `43.13%` (`95% CI: [38.51%, 47.74%]`)
  - `uniform`: `avg_depth=12.79`, `avg_nodes=133,540`, `avg_ms=9.38`, `overruns=1`
  - `selective`: `avg_depth=11.77`, `avg_nodes=116,951`, `avg_ms=8.07`, `overruns=0`
  - Random-control: `88.1%` (`101`), `88.3%` (`202`), `88.0%` (`303`)
