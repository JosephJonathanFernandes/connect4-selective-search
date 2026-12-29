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
    if (!in) {
        std::cerr << "FATAL: Cannot open " << path << "\n";
        std::exit(1);
    }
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
        if (!b.play_sequence(seq)) {
            std::cerr << "FATAL: Invalid seq " << seq << "\n";
            std::exit(1);
        }
        out.push_back({b, scores});
    }
    return out;
}

int main() {
    auto tune = load_tune("connect4-lazy-eval/data/splits/tune.jsonl");
    std::cout << "Loaded tune=" << tune.size() << " positions. Tuning at 5.0 ms/move:\n";

    const double BUDGET_MS = 5.0;
    const std::vector<int> M_grid = {5, 10, 20, 40};
    const std::vector<int> k_grid = {1, 2, 3};

    // Baseline uniform at 5 ms
    int uni_out = 0, uni_exact = 0, uni_over = 0;
    TranspositionTable tt_u(1 << 18);
    for (const auto& s : tune) {
        tt_u.clear();
        AgentResult r = run_uniform(s.board, BUDGET_MS, tt_u);
        int best_s = -1000;
        for (int c = 0; c < WIDTH; ++c) if (s.solver_scores[c] != -1000) best_s = std::max(best_s, s.solver_scores[c]);
        if (score_to_outcome(s.solver_scores[r.best_move]) == score_to_outcome(best_s)) ++uni_out;
        if (s.solver_scores[r.best_move] == best_s) ++uni_exact;
        if (r.overrun) ++uni_over;
    }
    std::cout << "Uniform baseline: outcome=" << (100.0 * uni_out / tune.size())
              << "% (" << uni_out << "/" << tune.size() << "), exact="
              << (100.0 * uni_exact / tune.size()) << "%, overruns=" << uni_over << "\n\n";

    int best_M = -1, best_k = -1, best_out = -1, best_exact = -1;
    TranspositionTable tt_s(1 << 18);

    for (int M : M_grid) {
        for (int k : k_grid) {
            int out_hits = 0, exact_hits = 0, overruns = 0;
            for (const auto& s : tune) {
                tt_s.clear();
                AgentResult r = run_selective(s.board, BUDGET_MS, tt_s, M, k);
                int best_s = -1000;
                for (int c = 0; c < WIDTH; ++c) if (s.solver_scores[c] != -1000) best_s = std::max(best_s, s.solver_scores[c]);
                if (score_to_outcome(s.solver_scores[r.best_move]) == score_to_outcome(best_s)) ++out_hits;
                if (s.solver_scores[r.best_move] == best_s) ++exact_hits;
                if (r.overrun) ++overruns;
            }
            std::cout << "M=" << M << ", k=" << k
                      << " -> outcome=" << (100.0 * out_hits / tune.size()) << "% (" << out_hits << "/" << tune.size() << ")"
                      << ", exact=" << (100.0 * exact_hits / tune.size()) << "%"
                      << ", overruns=" << overruns << "\n";

            if (out_hits > best_out || (out_hits == best_out && exact_hits > best_exact)) {
                best_out = out_hits;
                best_exact = exact_hits;
                best_M = M;
                best_k = k;
            }
        }
    }

    std::cout << "\nChosen (frozen): M=" << best_M << ", k=" << best_k
              << " (outcome=" << (100.0 * best_out / tune.size()) << "%, exact="
              << (100.0 * best_exact / tune.size()) << "%)\n";
    return 0;
}
