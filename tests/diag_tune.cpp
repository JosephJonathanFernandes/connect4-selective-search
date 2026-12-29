#include "../src/agents.hpp"
#include "../src/board.hpp"

#include <array>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace c4;

struct TuneSample {
    Board board;
    std::array<int, WIDTH> solver_scores{};
};

int score_to_outcome(int s) {
    if (s > 0) return 1;
    if (s < 0) return -1;
    return 0;
}

std::vector<TuneSample> load_tune(const std::string& path) {
    std::vector<TuneSample> out;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto q1 = line.find("\"seq\": \"") + 8;
        auto q2 = line.find('"', q1);
        std::string seq = line.substr(q1, q2 - q1);
        auto s1 = line.find("\"scores\": [") + 11;
        auto s2 = line.find(']', s1);
        std::string scores_str = line.substr(s1, s2 - s1);
        for (char& ch : scores_str) if (ch == ',') ch = ' ';
        std::istringstream iss(scores_str);
        std::array<int, WIDTH> scores{};
        for (int c = 0; c < WIDTH; ++c) iss >> scores[c];
        Board b;
        b.play_sequence(seq);
        out.push_back({b, scores});
    }
    return out;
}

int main() {
    auto tune = load_tune("connect4-lazy-eval/data/splits/tune.jsonl");
    const double BUDGET_MS = 5.0;
    const int M = 10, k = 1;
    TranspositionTable tt(1 << 18);

    int triggered = 0, completed = 0, changed = 0, helped = 0, hurt = 0, neutral = 0;
    int overruns = 0;

    for (size_t i = 0; i < tune.size(); ++i) {
        const auto& s = tune[i];
        tt.clear();
        auto t0 = std::chrono::steady_clock::now();
        TimeBudget budget(BUDGET_MS);
        TimeBudget base_budget(BUDGET_MS * 0.5);
        SearchStats stats;

        int max_d = WIDTH * HEIGHT - s.board.moves_played();
        int base_move = -1, base_score = -INF_SCORE, base_d = 0;
        std::vector<std::pair<int, int>> last_root_scores;

        for (int d = 1; d <= max_d; ++d) {
            int bm = -1, bs = -INF_SCORE, alpha = -INF_SCORE, beta = INF_SCORE;
            std::vector<std::pair<int, int>> rs;
            for (int col : MOVE_ORDER) {
                if (!s.board.can_play(col)) continue;
                Board next = s.board;
                next.play(col);
                int val = -alphabeta_timed(next, d - 1, -beta, -alpha, &tt, stats, base_budget);
                if (base_budget.hard_expired() || budget.hard_expired()) break;
                rs.push_back({col, val});
                if (val > bs) { bs = val; bm = col; }
                if (val > alpha) alpha = val;
            }
            if (base_budget.expired || budget.expired) break;
            base_move = bm; base_score = bs; base_d = d; last_root_scores = rs;
        }

        int threshold = base_score - M;
        std::vector<int> candidates;
        for (auto& kv : last_root_scores) {
            if (kv.second >= threshold) {
                candidates.push_back(kv.first);
            } else {
                Board next = s.board;
                next.play(kv.first);
                int w_val = -alphabeta_timed(next, base_d - 1, -(base_score + 1), -(threshold - 1), &tt, stats, budget);
                if (budget.hard_expired()) break;
                if (w_val >= threshold) candidates.push_back(kv.first);
            }
        }

        if (candidates.size() > 1 && !budget.hard_expired()) {
            ++triggered;
            int target_d = std::min(max_d, base_d + k);
            int dm = -1, ds = -INF_SCORE;
            bool ok = true;
            for (int col : candidates) {
                Board next = s.board;
                next.play(col);
                int val = -alphabeta_timed(next, target_d - 1, -INF_SCORE, INF_SCORE, &tt, stats, budget);
                if (budget.hard_expired()) { ok = false; break; }
                if (val > ds) { ds = val; dm = col; }
            }
            if (ok && dm >= 0) {
                ++completed;
                if (dm != base_move) {
                    ++changed;
                    int o_base = score_to_outcome(s.solver_scores[base_move]);
                    int o_deep = score_to_outcome(s.solver_scores[dm]);
                    if (o_deep > o_base) ++helped;
                    else if (o_deep < o_base) ++hurt;
                    else ++neutral;
                }
            }
        }

        double elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (elapsed > BUDGET_MS * 1.15) {
            ++overruns;
            std::cout << "Overrun at pos " << i << ": " << elapsed << " ms\n";
        }
    }

    std::cout << "\nSelective diagnostics on tune.jsonl (M=10, k=1, 5.0 ms, n=" << tune.size() << "):\n";
    std::cout << "  Re-search triggered: " << triggered << " (" << (100.0 * triggered / tune.size()) << "%)\n";
    std::cout << "  Re-search completed: " << completed << " (" << (100.0 * completed / tune.size()) << "%)\n";
    std::cout << "  Move changed:        " << changed << " (" << (100.0 * changed / tune.size()) << "%)\n";
    std::cout << "  Outcome impact:      helped=" << helped << ", hurt=" << hurt << ", neutral=" << neutral << "\n";
    std::cout << "  Overruns (>5.75 ms): " << overruns << "\n";
    return 0;
}
