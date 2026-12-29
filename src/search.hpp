#pragma once

#include "board.hpp"
#include <cstdint>
#include <functional>
#include <vector>

namespace c4 {

constexpr int INF_SCORE = 1000000;
constexpr int WIN_SCORE = 100000;

using EvaluatorFn = std::function<int(const Board&)>;

enum class TTFlag : uint8_t {
    EXACT = 0,
    LOWER = 1,
    UPPER = 2
};

struct TTEntry {
    uint64_t key = 0;
    int32_t score = 0;
    int16_t depth = -1;
    TTFlag flag = TTFlag::EXACT;
    int8_t best_move = -1;
};

class TranspositionTable {
public:
    explicit TranspositionTable(size_t size_pow2 = 1 << 20)
        : table_(size_pow2), mask_(size_pow2 - 1) {}

    void clear() {
        for (auto& e : table_) e = TTEntry{};
    }

    bool probe(uint64_t key, TTEntry& out) const {
        const TTEntry& e = table_[key & mask_];
        if (e.depth >= 0 && e.key == key) {
            out = e;
            return true;
        }
        return false;
    }

    void store(uint64_t key, int score, int depth, TTFlag flag, int best_move) {
        TTEntry& e = table_[key & mask_];
        if (e.depth <= depth || e.key == key) {
            e.key = key;
            e.score = score;
            e.depth = static_cast<int16_t>(depth);
            e.flag = flag;
            e.best_move = static_cast<int8_t>(best_move);
        }
    }

private:
    std::vector<TTEntry> table_;
    size_t mask_;
};

struct SearchStats {
    uint64_t nodes = 0;
    uint64_t eval_calls = 0;
};

struct SearchResult {
    int best_move = -1;
    int score = 0;
    int completed_depth = 0;
    SearchStats stats;
};

// Plain negamax (no alpha-beta, no TT) for fixed-depth verification.
int plain_minimax(const Board& b, int depth, const EvaluatorFn& eval, SearchStats& stats) {
    ++stats.nodes;
    if (b.is_draw()) return 0;

    for (int col : MOVE_ORDER) {
        if (b.can_play(col) && b.is_winning_move(col)) {
            return WIN_SCORE - b.moves_played();
        }
    }

    if (depth == 0) {
        ++stats.eval_calls;
        return eval(b);
    }

    int best = -INF_SCORE;
    for (int col : MOVE_ORDER) {
        if (!b.can_play(col)) continue;
        Board next = b;
        next.play(col);
        int val = -plain_minimax(next, depth - 1, eval, stats);
        if (val > best) best = val;
    }
    return best;
}

// Negamax with alpha-beta pruning and optional transposition table.
int alphabeta(const Board& b, int depth, int alpha, int beta,
              const EvaluatorFn& eval, TranspositionTable* tt, SearchStats& stats) {
    ++stats.nodes;
    if (b.is_draw()) return 0;

    for (int col : MOVE_ORDER) {
        if (b.can_play(col) && b.is_winning_move(col)) {
            return WIN_SCORE - b.moves_played();
        }
    }

    if (depth == 0) {
        ++stats.eval_calls;
        return eval(b);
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
        int val = -alphabeta(next, depth - 1, -beta, -alpha, eval, tt, stats);
        if (val > best_score) {
            best_score = val;
            best_move = col;
        }
        if (val > alpha) alpha = val;
        return alpha >= beta;
    };

    if (tt_move >= 0 && b.can_play(tt_move)) {
        if (try_move(tt_move)) {
            if (tt) tt->store(b.key(), best_score, depth, TTFlag::LOWER, best_move);
            return best_score;
        }
    }

    for (int col : MOVE_ORDER) {
        if (col == tt_move || !b.can_play(col)) continue;
        if (try_move(col)) break;
    }

    if (tt) {
        TTFlag flag = TTFlag::EXACT;
        if (best_score <= orig_alpha) flag = TTFlag::UPPER;
        else if (best_score >= beta) flag = TTFlag::LOWER;
        tt->store(b.key(), best_score, depth, flag, best_move);
    }
    return best_score;
}

// Iterative deepening at root.
SearchResult iterative_deepening(const Board& b, int max_depth,
                                 const EvaluatorFn& eval, TranspositionTable* tt) {
    SearchResult res;
    for (int d = 1; d <= max_depth; ++d) {
        int best_move = -1;
        int best_score = -INF_SCORE;
        int alpha = -INF_SCORE;
        int beta = INF_SCORE;

        for (int col : MOVE_ORDER) {
            if (!b.can_play(col)) continue;
            if (b.is_winning_move(col)) {
                res.best_move = col;
                res.score = WIN_SCORE - b.moves_played();
                res.completed_depth = d;
                return res;
            }
            Board next = b;
            next.play(col);
            int val = -alphabeta(next, d - 1, -beta, -alpha, eval, tt, res.stats);
            if (val > best_score) {
                best_score = val;
                best_move = col;
            }
            if (val > alpha) alpha = val;
        }
        res.best_move = best_move;
        res.score = best_score;
        res.completed_depth = d;
    }
    return res;
}

} // namespace c4
