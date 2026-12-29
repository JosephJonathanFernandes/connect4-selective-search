#pragma once

#include "board.hpp"
#include "eval_cheap.hpp"
#include "search.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <random>
#include <vector>

namespace c4 {

struct TimeBudget {
    std::chrono::steady_clock::time_point deadline;
    bool expired = false;
    uint64_t check_counter = 0;

    explicit TimeBudget(double ms)
        : deadline(std::chrono::steady_clock::now() +
                   std::chrono::microseconds(static_cast<int64_t>(ms * 1000.0))) {}

    inline bool is_expired() {
        if (expired) return true;
        if ((++check_counter & 1023ULL) == 0) {
            if (std::chrono::steady_clock::now() >= deadline) {
                expired = true;
            }
        }
        return expired;
    }

    inline bool hard_expired() {
        if (std::chrono::steady_clock::now() >= deadline) {
            expired = true;
        }
        return expired;
    }
};

// Time-bounded alpha-beta
inline int alphabeta_timed(const Board& b, int depth, int alpha, int beta,
                           TranspositionTable* tt, SearchStats& stats, TimeBudget& budget) {
    if (budget.is_expired()) return 0;
    ++stats.nodes;
    if (b.is_draw()) return 0;

    for (int col : MOVE_ORDER) {
        if (b.can_play(col) && b.is_winning_move(col)) {
            return WIN_SCORE - b.moves_played();
        }
    }

    if (depth == 0) {
        ++stats.eval_calls;
        return eval_cheap(b);
    }

    int orig_alpha = alpha;
    int tt_move = -1;
    if (tt) {
        TTEntry entry;
        if (tt->probe(b.key(), entry)) {
            tt_move = entry.best_move;
            if (entry.depth >= depth) {
                if (entry.flag == TTFlag::EXACT) return entry.score;
                if (entry.flag == TTFlag::LOWER && entry.score > alpha) alpha = entry.score;
                else if (entry.flag == TTFlag::UPPER && entry.score < beta) beta = entry.score;
                if (alpha >= beta) return entry.score;
            }
        }
    }

    int best_score = -INF_SCORE;
    int best_move = -1;

    auto try_move = [&](int col) -> bool {
        Board next = b;
        next.play(col);
        int val = -alphabeta_timed(next, depth - 1, -beta, -alpha, tt, stats, budget);
        if (budget.expired) return true;
        if (val > best_score) {
            best_score = val;
            best_move = col;
        }
        if (val > alpha) alpha = val;
        return alpha >= beta;
    };

    if (tt_move >= 0 && b.can_play(tt_move)) {
        if (try_move(tt_move)) {
            if (!budget.expired && tt) tt->store(b.key(), best_score, depth, TTFlag::LOWER, best_move);
            return best_score;
        }
    }

    for (int col : MOVE_ORDER) {
        if (col == tt_move || !b.can_play(col)) continue;
        if (try_move(col)) break;
    }

    if (!budget.expired && tt) {
        TTFlag flag = TTFlag::EXACT;
        if (best_score <= orig_alpha) flag = TTFlag::UPPER;
        else if (best_score >= beta) flag = TTFlag::LOWER;
        tt->store(b.key(), best_score, depth, flag, best_move);
    }
    return best_score;
}

struct AgentResult {
    int best_move = -1;
    int score = 0;
    int completed_depth = 0;
    uint64_t nodes = 0;
    double elapsed_ms = 0.0;
    bool overrun = false;
};

// 1. Uniform iterative deepening
inline AgentResult run_uniform(const Board& b, double budget_ms, TranspositionTable& tt) {
    auto t0 = std::chrono::steady_clock::now();
    TimeBudget budget(budget_ms);
    SearchStats stats;
    AgentResult res;

    // Immediate win check
    for (int col : MOVE_ORDER) {
        if (b.can_play(col) && b.is_winning_move(col)) {
            res.best_move = col;
            res.score = WIN_SCORE - b.moves_played();
            res.completed_depth = 1;
            res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return res;
        }
    }

    int max_d = WIDTH * HEIGHT - b.moves_played();
    for (int d = 1; d <= max_d; ++d) {
        int best_move = -1;
        int best_score = -INF_SCORE;
        int alpha = -INF_SCORE;
        int beta = INF_SCORE;

        for (int col : MOVE_ORDER) {
            if (!b.can_play(col)) continue;
            Board next = b;
            next.play(col);
            int val = -alphabeta_timed(next, d - 1, -beta, -alpha, &tt, stats, budget);
            if (budget.hard_expired()) break;
            if (val > best_score) {
                best_score = val;
                best_move = col;
            }
            if (val > alpha) alpha = val;
        }
        if (budget.expired) break;
        res.best_move = best_move;
        res.score = best_score;
        res.completed_depth = d;
    }

    res.nodes = stats.nodes;
    res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    res.overrun = (res.elapsed_ms > budget_ms * 1.15);
    return res;
}

// 2. Selective deepening (and 3. random-control when use_random=true)
inline AgentResult run_selective(const Board& b, double budget_ms, TranspositionTable& tt,
                                 int margin_M, int extra_k, bool use_random = false, uint64_t seed = 42) {
    auto t0 = std::chrono::steady_clock::now();
    TimeBudget budget(budget_ms);
    SearchStats stats;
    AgentResult res;

    for (int col : MOVE_ORDER) {
        if (b.can_play(col) && b.is_winning_move(col)) {
            res.best_move = col;
            res.score = WIN_SCORE - b.moves_played();
            res.completed_depth = 1;
            res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return res;
        }
    }

    // Run base ID up to 75% of budget so we reach nearly the same depth as uniform
    // and still have time for selective deepening.
    TimeBudget base_budget(budget_ms * 0.75);
    int max_d = WIDTH * HEIGHT - b.moves_played();
    std::vector<std::pair<int, int>> last_root_scores; // (col, score)

    for (int d = 1; d <= max_d; ++d) {
        int best_move = -1;
        int best_score = -INF_SCORE;
        std::vector<std::pair<int, int>> root_scores;

        // First pass: standard alpha-beta to find best_score
        int alpha = -INF_SCORE;
        int beta = INF_SCORE;
        for (int col : MOVE_ORDER) {
            if (!b.can_play(col)) continue;
            Board next = b;
            next.play(col);
            int val = -alphabeta_timed(next, d - 1, -beta, -alpha, &tt, stats, base_budget);
            if (base_budget.hard_expired() || budget.hard_expired()) break;
            root_scores.push_back({col, val});
            if (val > best_score) {
                best_score = val;
                best_move = col;
            }
            if (val > alpha) alpha = val;
        }
        if (base_budget.expired || budget.expired) break;
        res.best_move = best_move;
        res.score = best_score;
        res.completed_depth = d;
        last_root_scores = root_scores;
    }

    if (res.completed_depth == 0 || budget.hard_expired()) {
        res.nodes = stats.nodes;
        res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        res.overrun = (res.elapsed_ms > budget_ms * 1.15);
        return res;
    }

    // Widen root window only as far as margin M needs: [best_score - M - 1, best_score + 1]
    // Re-score root moves at completed_depth with this narrowed window if they failed low.
    int d = res.completed_depth;
    int threshold = res.score - margin_M;
    std::vector<int> candidates;
    for (auto& kv : last_root_scores) {
        int col = kv.first;
        int val = kv.second;
        if (val >= threshold) {
            candidates.push_back(col);
        } else {
            // Re-search with window [threshold - 1, res.score + 1]
            Board next = b;
            next.play(col);
            int w_val = -alphabeta_timed(next, d - 1, -(res.score + 1), -(threshold - 1), &tt, stats, budget);
            if (budget.hard_expired()) break;
            if (w_val >= threshold) {
                candidates.push_back(col);
            }
        }
    }

    // If only one move is within M, play it without re-searching.
    if (candidates.size() <= 1 || budget.hard_expired()) {
        res.nodes = stats.nodes;
        res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        res.overrun = (res.elapsed_ms > budget_ms * 1.15);
        return res;
    }

    if (use_random) {
        std::vector<int> others;
        for (int col : MOVE_ORDER) {
            if (b.can_play(col) && col != res.best_move) others.push_back(col);
        }
        std::mt19937_64 rng(seed);
        std::shuffle(others.begin(), others.end(), rng);
        std::vector<int> rnd_cands = {res.best_move};
        for (int c : others) {
            if (rnd_cands.size() >= candidates.size()) break;
            rnd_cands.push_back(c);
        }
        candidates = rnd_cands;
    }

    // Deepen candidates to depth d + extra_k; rank ONLY using depth d + extra_k scores.
    int target_d = std::min(max_d, d + extra_k);
    int deep_best_move = -1;
    int deep_best_score = -INF_SCORE;
    bool completed_all = true;

    for (int col : candidates) {
        Board next = b;
        next.play(col);
        int val = -alphabeta_timed(next, target_d - 1, -INF_SCORE, INF_SCORE, &tt, stats, budget);
        if (budget.hard_expired()) {
            completed_all = false;
            break;
        }
        if (val > deep_best_score) {
            deep_best_score = val;
            deep_best_move = col;
        }
    }

    if (completed_all && deep_best_move >= 0) {
        res.best_move = deep_best_move;
        res.score = deep_best_score;
        res.completed_depth = target_d;
    }

    res.nodes = stats.nodes;
    res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    res.overrun = (res.elapsed_ms > budget_ms * 1.15);
    return res;
}

} // namespace c4
