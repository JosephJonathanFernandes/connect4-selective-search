#include "../src/agents.hpp"
#include "../src/board.hpp"

#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace c4;

struct TestSample {
    Board board;
    std::array<int, WIDTH> solver_scores{};
};

int score_to_outcome(int s) {
    if (s > 0) return 1;
    if (s < 0) return -1;
    return 0;
}

std::vector<TestSample> load_test(const std::string& path) {
    std::vector<TestSample> out;
    std::ifstream in(path);
    if (!in) { std::cerr << "FATAL: Cannot open " << path << "\n"; std::exit(1); }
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
        if (!b.play_sequence(seq)) { std::cerr << "FATAL: Invalid seq " << seq << "\n"; std::exit(1); }
        out.push_back({b, scores});
    }
    return out;
}

// Play a single game from opening `start` between agent A (P1) and agent B (P2).
// Returns +1.0 if A wins, 0.5 for draw, 0.0 if B wins.
template <typename FnA, typename FnB>
double play_game(const Board& start, FnA&& agentA, FnB&& agentB,
                 TranspositionTable& ttA, TranspositionTable& ttB) {
    ttA.clear();
    ttB.clear();
    Board b = start;
    bool a_turn = true;
    while (!b.is_draw()) {
        AgentResult r = a_turn ? agentA(b, ttA) : agentB(b, ttB);
        int col = r.best_move;
        if (col < 0 || !b.can_play(col)) {
            for (int c : MOVE_ORDER) if (b.can_play(c)) { col = c; break; }
        }
        if (b.is_winning_move(col)) {
            return a_turn ? 1.0 : 0.0;
        }
        b.play(col);
        a_turn = !a_turn;
    }
    return 0.5;
}

void report_paired_diff(const char* label, int a_hits, int b_hits, int a_only, int b_only, int n) {
    double pa = static_cast<double>(a_hits) / n;
    double pb = static_cast<double>(b_hits) / n;
    double diff = pa - pb;
    double se_diff = std::sqrt(static_cast<double>(a_only + b_only) - std::pow(a_only - b_only, 2) / static_cast<double>(n)) / n;
    double chi2 = 0.0;
    if (a_only + b_only > 0) {
        double d = std::max(0.0, std::abs(a_only - b_only) - 1.0);
        chi2 = (d * d) / (a_only + b_only);
    }
    double p_val = std::erfc(std::sqrt(chi2 / 2.0));
    std::cout << "  " << label << ": A=" << (pa * 100.0) << "% (" << a_hits << "/" << n << "), "
              << "B=" << (pb * 100.0) << "% (" << b_hits << "/" << n << "), "
              << "diff=" << (diff * 100.0) << "% [95% CI: " << ((diff - 1.96 * se_diff) * 100.0)
              << "%, " << ((diff + 1.96 * se_diff) * 100.0) << "%], "
              << "McNemar (A_only=" << a_only << ", B_only=" << b_only << ") p=" << p_val << "\n";
}

int main(int argc, char** argv) {
    std::string test_path = (argc > 1) ? argv[1] : "connect4-lazy-eval/data/splits/test.jsonl";
    std::string openings_path = (argc > 2) ? argv[2] : "connect4-lazy-eval/data/splits/match_openings.jsonl";
    auto test = load_test(test_path);
    auto openings = load_test(openings_path);
    std::cout << "Loaded test=" << test.size() << ", match_openings=" << openings.size() << "\n";

    const int M = 10, k = 1;
    const std::vector<double> budgets = {5.0, 2.0, 10.0}; // 5 ms primary first
    const std::vector<uint64_t> rand_seeds = {101, 202, 303};

    for (double budget_ms : budgets) {
        std::cout << "\n==================== BUDGET: " << budget_ms << " ms "
                  << (budget_ms == 5.0 ? "(PRIMARY)" : "(SECONDARY)") << " ====================\n";

        int uni_out = 0, sel_out = 0;
        int sel_only = 0, uni_only = 0;
        double uni_depth = 0, sel_depth = 0;
        uint64_t uni_nodes = 0, sel_nodes = 0;
        double uni_ms = 0, sel_ms = 0;
        int uni_over = 0, sel_over = 0;

        TranspositionTable tt_u(1 << 18), tt_s(1 << 18);
        for (size_t i = 0; i < test.size(); ++i) {
            const auto& s = test[i];
            tt_u.clear();
            tt_s.clear();
            AgentResult ru, rs;
            if (i % 2 == 0) {
                ru = run_uniform(s.board, budget_ms, tt_u);
                rs = run_selective(s.board, budget_ms, tt_s, M, k);
            } else {
                rs = run_selective(s.board, budget_ms, tt_s, M, k);
                ru = run_uniform(s.board, budget_ms, tt_u);
            }

            int best_s = -1000;
            for (int c = 0; c < WIDTH; ++c) if (s.solver_scores[c] != -1000) best_s = std::max(best_s, s.solver_scores[c]);
            int best_o = score_to_outcome(best_s);

            bool u_ok = (score_to_outcome(s.solver_scores[ru.best_move]) == best_o);
            bool s_ok = (score_to_outcome(s.solver_scores[rs.best_move]) == best_o);
            if (u_ok) ++uni_out;
            if (s_ok) ++sel_out;
            if (s_ok && !u_ok) ++sel_only;
            if (u_ok && !s_ok) ++uni_only;

            uni_depth += ru.completed_depth; sel_depth += rs.completed_depth;
            uni_nodes += ru.nodes; sel_nodes += rs.nodes;
            uni_ms += ru.elapsed_ms; sel_ms += rs.elapsed_ms;
            if (ru.overrun) ++uni_over;
            if (rs.overrun) ++sel_over;
        }

        report_paired_diff("Selective vs Uniform (test.jsonl)", sel_out, uni_out, sel_only, uni_only, static_cast<int>(test.size()));
        std::cout << "  Uniform:   avg_depth=" << (uni_depth / test.size()) << ", avg_nodes=" << (uni_nodes / test.size())
                  << ", avg_ms=" << (uni_ms / test.size()) << ", overruns=" << uni_over << "\n";
        std::cout << "  Selective: avg_depth=" << (sel_depth / test.size()) << ", avg_nodes=" << (sel_nodes / test.size())
                  << ", avg_ms=" << (sel_ms / test.size()) << ", overruns=" << sel_over << "\n";

        // Random-control across 3 seeds
        for (uint64_t rseed : rand_seeds) {
            int rnd_out = 0, r_only = 0, u_only_r = 0;
            TranspositionTable tt_r(1 << 18);
            for (size_t i = 0; i < test.size(); ++i) {
                const auto& s = test[i];
                tt_u.clear(); tt_r.clear();
                AgentResult ru = run_uniform(s.board, budget_ms, tt_u);
                AgentResult rr = run_selective(s.board, budget_ms, tt_r, M, k, true, rseed + i);
                int best_s = -1000;
                for (int c = 0; c < WIDTH; ++c) if (s.solver_scores[c] != -1000) best_s = std::max(best_s, s.solver_scores[c]);
                bool u_ok = (score_to_outcome(s.solver_scores[ru.best_move]) == score_to_outcome(best_s));
                bool r_ok = (score_to_outcome(s.solver_scores[rr.best_move]) == score_to_outcome(best_s));
                if (r_ok) ++rnd_out;
                if (r_ok && !u_ok) ++r_only;
                if (u_ok && !r_ok) ++u_only_r;
            }
            std::cout << "  Random-control (seed=" << rseed << "): " << (100.0 * rnd_out / test.size())
                      << "% (" << rnd_out << "/" << test.size() << ") vs Uniform\n";
        }

        // Matches: 80 openings x 2 colour-swapped games, paired CI
        auto fn_u = [&](const Board& b, TranspositionTable& tt) { return run_uniform(b, budget_ms, tt); };
        auto fn_s = [&](const Board& b, TranspositionTable& tt) { return run_selective(b, budget_ms, tt, M, k); };

        std::vector<double> pair_scores;
        pair_scores.reserve(openings.size());
        for (size_t i = 0; i < openings.size(); ++i) {
            double g1 = play_game(openings[i].board, fn_s, fn_u, tt_s, tt_u);
            double g2 = 1.0 - play_game(openings[i].board, fn_u, fn_s, tt_u, tt_s);
            pair_scores.push_back(0.5 * (g1 + g2));
        }
        double mean_p = 0.0;
        for (double x : pair_scores) mean_p += x;
        mean_p /= pair_scores.size();
        double var_p = 0.0;
        for (double x : pair_scores) var_p += (x - mean_p) * (x - mean_p);
        var_p /= (pair_scores.size() - 1);
        double se_p = std::sqrt(var_p / pair_scores.size());
        std::cout << "  Match (Selective vs Uniform, " << openings.size() << " paired openings = "
                  << (openings.size() * 2) << " games): score=" << (mean_p * 100.0) << "% [95% CI: "
                  << ((mean_p - 1.96 * se_p) * 100.0) << "%, " << ((mean_p + 1.96 * se_p) * 100.0) << "%]\n";
    }
    return 0;
}
