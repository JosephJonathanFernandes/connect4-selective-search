#include "../src/board.hpp"
#include "../src/eval_cheap.hpp"
#include "../src/eval_slow.hpp"
#include "../src/search.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace c4;

struct ValSample {
    std::string seq;
    Board board;
    int outcome; // -1, 0, +1
    std::array<int, WIDTH> solver_scores{};
    bool non_trivial = false;
};

inline int eval_cheap_fast(const Board& b) {
    const uint64_t me = b.current_position();
    const uint64_t opp = b.mask() ^ me;
    int score = 0;

    constexpr uint64_t center_mask = ((uint64_t{1} << HEIGHT) - 1) << (3 * H1);
    score += 3 * __builtin_popcountll(me & center_mask);
    score -= 3 * __builtin_popcountll(opp & center_mask);

    static constexpr int MY_W[5] = {0, 1, 3, 10, 0};
    static constexpr int OPP_W[5] = {0, -1, -3, -12, 0};

    const uint64_t* masks = WINDOWS.masks.data();
    for (int i = 0; i < 69; ++i) {
        const uint64_t w = masks[i];
        const uint64_t my_bits = me & w;
        const uint64_t opp_bits = opp & w;
        if (my_bits && !opp_bits) {
            score += MY_W[__builtin_popcountll(my_bits)];
        } else if (opp_bits && !my_bits) {
            score += OPP_W[__builtin_popcountll(opp_bits)];
        }
    }
    return score;
}

int score_to_outcome(int s) {
    if (s > 0) return 1;
    if (s < 0) return -1;
    return 0;
}

std::vector<ValSample> load_jsonl_strict(const std::string& path) {
    std::vector<ValSample> out;
    std::ifstream in(path);
    if (!in) {
        std::cerr << "FATAL: Cannot open " << path << "\n";
        std::exit(1);
    }
    std::string line;
    int line_no = 0;
    while (std::getline(in, line)) {
        ++line_no;
        if (line.empty()) continue;

        auto q1 = line.find("\"seq\": \"");
        if (q1 == std::string::npos) {
            std::cerr << "FATAL: Missing seq at " << path << ":" << line_no << "\n";
            std::exit(1);
        }
        q1 += 8;
        auto q2 = line.find('"', q1);
        if (q2 == std::string::npos) {
            std::cerr << "FATAL: Unterminated seq at " << path << ":" << line_no << "\n";
            std::exit(1);
        }
        std::string seq = line.substr(q1, q2 - q1);

        auto s1 = line.find("\"scores\": [");
        if (s1 == std::string::npos) {
            std::cerr << "FATAL: Missing scores at " << path << ":" << line_no << "\n";
            std::exit(1);
        }
        s1 += 11;
        auto s2 = line.find(']', s1);
        if (s2 == std::string::npos) {
            std::cerr << "FATAL: Unterminated scores at " << path << ":" << line_no << "\n";
            std::exit(1);
        }
        std::string scores_str = line.substr(s1, s2 - s1);
        for (char& ch : scores_str) {
            if (ch == ',') ch = ' ';
        }
        std::istringstream iss(scores_str);
        std::array<int, WIDTH> scores{};
        for (int c = 0; c < WIDTH; ++c) {
            if (!(iss >> scores[c])) {
                std::cerr << "FATAL: Bad scores at " << path << ":" << line_no << "\n";
                std::exit(1);
            }
        }

        auto o1 = line.find("\"outcome\": ");
        if (o1 == std::string::npos) {
            std::cerr << "FATAL: Missing outcome at " << path << ":" << line_no << "\n";
            std::exit(1);
        }
        o1 += 11;
        int outcome = std::stoi(line.substr(o1));

        Board b;
        if (!b.play_sequence(seq)) {
            std::cerr << "FATAL: Invalid move sequence \"" << seq << "\" at " << path << ":" << line_no << "\n";
            std::exit(1);
        }

        int best_out = -2;
        int worst_out = 2;
        for (int c = 0; c < WIDTH; ++c) {
            if (scores[c] == -1000) continue;
            int o = score_to_outcome(scores[c]);
            if (o > best_out) best_out = o;
            if (o < worst_out) worst_out = o;
        }
        bool non_trivial = (best_out > worst_out);

        out.push_back({seq, b, outcome, scores, non_trivial});
    }
    return out;
}

void print_ci(const char* name, int hits, int n) {
    double p = static_cast<double>(hits) / n;
    double se = std::sqrt(p * (1.0 - p) / n);
    double lo = (p - 1.96 * se) * 100.0;
    double hi = (p + 1.96 * se) * 100.0;
    std::cout << "  " << name << ": " << (p * 100.0) << "% (" << hits << "/" << n
              << ") [95% CI: " << lo << "%, " << hi << "%]\n";
}

int main() {
    SlowEvaluator slow;
    if (!slow.load("connect4-lazy-eval/data/nn_weights.txt")) {
        std::cerr << "FATAL: Failed to load nn_weights.txt\n";
        return 1;
    }

    auto train = load_jsonl_strict("connect4-lazy-eval/data/splits/train.jsonl");
    auto val = load_jsonl_strict("connect4-lazy-eval/data/splits/val.jsonl");
    std::cout << "Loaded train=" << train.size() << ", val=" << val.size() << " (strict loader)\n";

    // 1. Verify eval_cheap_fast == eval_cheap on 10,000 train positions
    for (size_t i = 0; i < train.size(); ++i) {
        int s1 = eval_cheap(train[i].board);
        int s2 = eval_cheap_fast(train[i].board);
        if (s1 != s2) {
            std::cerr << "FATAL: eval_cheap_fast mismatch at train " << i << ": " << s1 << " vs " << s2 << "\n";
            return 1;
        }
    }
    std::cout << "eval_cheap_fast == eval_cheap on all " << train.size() << " train positions [PASS]\n\n";

    // 2. Sign accuracy & cost per call on val
    int cheap_correct = 0, slow_correct = 0;
    for (const auto& s : val) {
        int c = eval_cheap_fast(s.board);
        int c_sign = (c > 0) ? 1 : (c < 0 ? -1 : 0);
        if (c_sign == s.outcome) ++cheap_correct;

        int sl = slow(s.board);
        int sl_sign = (sl > 0) ? 1 : (sl < 0 ? -1 : 0);
        if (sl_sign == s.outcome) ++slow_correct;
    }

    const int REPS = 500;
    volatile int64_t sink = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < REPS; ++r) {
        for (const auto& s : val) sink += eval_cheap_fast(s.board);
    }
    auto t1 = std::chrono::steady_clock::now();
    double cheap_ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / (REPS * val.size());

    auto t2 = std::chrono::steady_clock::now();
    for (int r = 0; r < REPS; ++r) {
        for (const auto& s : val) sink += slow(s.board);
    }
    auto t3 = std::chrono::steady_clock::now();
    double slow_ns = std::chrono::duration<double, std::nano>(t3 - t2).count() / (REPS * val.size());

    std::cout << "Validation Sign Accuracy (draws counted as exact 0):\n";
    std::cout << "  Cheap: " << (100.0 * cheap_correct / val.size()) << "% (" << cheap_correct << "/" << val.size() << ")\n";
    std::cout << "  Slow:  " << (100.0 * slow_correct / val.size()) << "% (" << slow_correct << "/" << val.size() << ")\n";
    std::cout << "Cost per call:\n";
    std::cout << "  Cheap (optimized): " << cheap_ns << " ns/call\n";
    std::cout << "  Slow:              " << slow_ns << " ns/call (" << (slow_ns / cheap_ns) << "x slower)\n\n";

    // 3. Move-level gate on non-trivial val positions at depths 1, 3, 5
    std::vector<ValSample> nt_val;
    for (const auto& s : val) {
        if (s.non_trivial) nt_val.push_back(s);
    }
    std::cout << "Move-level Gate (" << nt_val.size() << " non-trivial validation positions):\n";

    EvaluatorFn cheap_fn = [](const Board& b) { return eval_cheap_fast(b); };
    EvaluatorFn slow_fn = [&slow](const Board& b) { return slow(b); };

    for (int depth : {1, 3, 5}) {
        int cheap_hits = 0, slow_hits = 0;
        for (const auto& s : nt_val) {
            int best_out = -2;
            for (int c = 0; c < WIDTH; ++c) {
                if (s.solver_scores[c] != -1000) {
                    int o = score_to_outcome(s.solver_scores[c]);
                    if (o > best_out) best_out = o;
                }
            }

            TranspositionTable tt_c(1 << 16);
            SearchResult rc = iterative_deepening(s.board, depth, cheap_fn, &tt_c);
            if (score_to_outcome(s.solver_scores[rc.best_move]) == best_out) ++cheap_hits;

            TranspositionTable tt_s(1 << 16);
            SearchResult rs = iterative_deepening(s.board, depth, slow_fn, &tt_s);
            if (score_to_outcome(s.solver_scores[rs.best_move]) == best_out) ++slow_hits;
        }
        std::cout << "Depth " << depth << ":\n";
        print_ci("Cheap", cheap_hits, static_cast<int>(nt_val.size()));
        print_ci("Slow ", slow_hits, static_cast<int>(nt_val.size()));
    }

    (void)sink;
    return 0;
}
