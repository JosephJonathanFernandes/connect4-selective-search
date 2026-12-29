#include "../src/board.hpp"
#include "../src/eval_cheap.hpp"
#include "../src/eval_slow.hpp"
#include "../src/search.hpp"

#include <array>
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
    int outcome;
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

        auto o1 = line.find("\"outcome\": ") + 11;
        int outcome = std::stoi(line.substr(o1));

        Board b;
        if (!b.play_sequence(seq)) {
            std::cerr << "FATAL: Invalid seq at " << path << ":" << line_no << "\n";
            std::exit(1);
        }
        int best_out = -2, worst_out = 2;
        for (int c = 0; c < WIDTH; ++c) {
            if (scores[c] == -1000) continue;
            int o = score_to_outcome(scores[c]);
            if (o > best_out) best_out = o;
            if (o < worst_out) worst_out = o;
        }
        out.push_back({seq, b, outcome, scores, best_out > worst_out});
    }
    return out;
}

void print_ci(const char* name, int hits, int n) {
    double p = static_cast<double>(hits) / n;
    double se = std::sqrt(p * (1.0 - p) / n);
    std::cout << "  " << name << ": " << (p * 100.0) << "% (" << hits << "/" << n
              << ") [95% CI: " << ((p - 1.96 * se) * 100.0) << "%, "
              << ((p + 1.96 * se) * 100.0) << "%]\n";
}

int main() {
    SlowEvaluator slow;
    if (!slow.load("connect4-lazy-eval/data/nn_weights.txt")) return 1;

    auto val2 = load_jsonl_strict("connect4-lazy-eval/data/splits/val2.jsonl");
    std::vector<ValSample> nt;
    for (const auto& s : val2) if (s.non_trivial) nt.push_back(s);

    std::cout << "Loaded val2=" << val2.size() << ", non-trivial=" << nt.size() << "\n\n";

    EvaluatorFn cheap_fn = [](const Board& b) { return eval_cheap_fast(b); };
    EvaluatorFn slow_fn = [&slow](const Board& b) { return slow(b); };

    for (int depth : {1, 3, 5}) {
        int cheap_hits = 0, slow_hits = 0;
        int b_slow_only = 0, c_cheap_only = 0;
        for (const auto& s : nt) {
            int best_out = -2;
            for (int c = 0; c < WIDTH; ++c) {
                if (s.solver_scores[c] != -1000) {
                    best_out = std::max(best_out, score_to_outcome(s.solver_scores[c]));
                }
            }
            TranspositionTable tt_c(1 << 16), tt_s(1 << 16);
            SearchResult rc = iterative_deepening(s.board, depth, cheap_fn, &tt_c);
            SearchResult rs = iterative_deepening(s.board, depth, slow_fn, &tt_s);

            bool c_ok = (score_to_outcome(s.solver_scores[rc.best_move]) == best_out);
            bool s_ok = (score_to_outcome(s.solver_scores[rs.best_move]) == best_out);
            if (c_ok) ++cheap_hits;
            if (s_ok) ++slow_hits;
            if (s_ok && !c_ok) ++b_slow_only;
            if (c_ok && !s_ok) ++c_cheap_only;
        }
        double chi2 = 0.0;
        if (b_slow_only + c_cheap_only > 0) {
            double diff = std::abs(b_slow_only - c_cheap_only) - 1.0;
            if (diff < 0.0) diff = 0.0;
            chi2 = (diff * diff) / (b_slow_only + c_cheap_only);
        }
        double p_val = std::erfc(std::sqrt(chi2 / 2.0));
        std::cout << "Depth " << depth << ":\n";
        print_ci("Cheap", cheap_hits, static_cast<int>(nt.size()));
        print_ci("Slow ", slow_hits, static_cast<int>(nt.size()));
        std::cout << "  McNemar: slow_only=" << b_slow_only << ", cheap_only=" << c_cheap_only
                  << ", chi2=" << chi2 << ", p=" << p_val << "\n";
    }
    return 0;
}
