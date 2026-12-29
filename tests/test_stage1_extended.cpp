#include "../src/board.hpp"
#include "../src/search.hpp"

#include <cassert>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

using namespace c4;

int test_eval(const Board& b) {
    uint64_t pos = b.current_position();
    uint64_t opp = b.mask() ^ pos;
    int score = 0;
    for (int col = 0; col < WIDTH; ++col) {
        int weight = 3 - std::abs(col - 3);
        for (int row = 0; row < HEIGHT; ++row) {
            uint64_t bit = uint64_t{1} << (col * H1 + row);
            if (pos & bit) score += weight;
            else if (opp & bit) score -= weight;
        }
    }
    return score;
}

std::vector<Board> generate_random_positions(int count, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<Board> positions;
    positions.reserve(count);

    while (static_cast<int>(positions.size()) < count) {
        Board b;
        int len = 6 + static_cast<int>(rng() % 9); // 6 to 14 plies
        bool ok = true;
        for (int i = 0; i < len; ++i) {
            std::vector<int> legal;
            for (int c = 0; c < WIDTH; ++c) {
                if (b.can_play(c) && !b.is_winning_move(c)) {
                    legal.push_back(c);
                }
            }
            if (legal.empty()) {
                ok = false;
                break;
            }
            int col = legal[rng() % legal.size()];
            b.play(col);
        }
        if (ok && !b.is_draw()) {
            positions.push_back(b);
        }
    }
    return positions;
}

int main() {
    const uint64_t SEED = 42;
    const int N_POS = 100;
    auto positions = generate_random_positions(N_POS, SEED);

    std::cout << "=== Extended Search Tests (100 seeded positions, seed=" << SEED << ") ===\n";

    // 1. Alpha-beta TT-on vs plain minimax at depths 5-7 (100 pos) and depth 8 (20 pos)
    for (int d = 5; d <= 7; ++d) {
        int mismatches = 0;
        for (int i = 0; i < N_POS; ++i) {
            SearchStats s_on, s_mm;
            TranspositionTable tt(1 << 18);
            int v_on = alphabeta(positions[i], d, -INF_SCORE, INF_SCORE, test_eval, &tt, s_on);
            int v_mm = plain_minimax(positions[i], d, test_eval, s_mm);
            if (v_on != v_mm) {
                ++mismatches;
                std::cerr << "Mismatch at pos " << i << " depth " << d
                          << ": TT-on=" << v_on << " minimax=" << v_mm << "\n";
            }
        }
        std::cout << "Depth " << d << " TT-on vs plain minimax (" << N_POS << " pos): "
                  << (mismatches == 0 ? "[PASS]" : "[FAIL]") << "\n";
        assert(mismatches == 0);
    }

    {
        const int N_D8 = 20;
        int mismatches = 0;
        for (int i = 0; i < N_D8; ++i) {
            SearchStats s_on, s_mm;
            TranspositionTable tt(1 << 18);
            int v_on = alphabeta(positions[i], 8, -INF_SCORE, INF_SCORE, test_eval, &tt, s_on);
            int v_mm = plain_minimax(positions[i], 8, test_eval, s_mm);
            if (v_on != v_mm) {
                ++mismatches;
                std::cerr << "Mismatch at pos " << i << " depth 8"
                          << ": TT-on=" << v_on << " minimax=" << v_mm << "\n";
            }
        }
        std::cout << "Depth 8 TT-on vs plain minimax (" << N_D8 << " pos): "
                  << (mismatches == 0 ? "[PASS]" : "[FAIL]") << "\n";
        assert(mismatches == 0);
    }

    // 2. Mate-score TT ply-invariance test (proven forced wins/losses several plies deep)
    std::cout << "\n=== TT Mate-Score Ply-Invariance Test ===\n";
    {
        // "4141" (4 plies): P1 has 2 in col 4, P2 has 2 in col 1.
        // At depth 3, P1 forces win-in-3 (total 6 plies -> WIN_SCORE - 6 = 99994? Wait:
        // "4141" -> P1 plays 4 (5th ply), P2 plays anything (6th ply), P1 plays 4 (7th ply, wins!)).
        // Actually P2 can block col 4! So "4141" is not a forced win.
        // Use a real forced win: P1 has 3 in a row with both ends open (e.g. cols 2,3,4 on row 0):
        // Sequence: P1:3, P2:1, P1:4, P2:1, P1:5 -> "31415" (5 plies, P2 to move, P1 threatens 2 and 6 -> forced loss for P2!).
        // Root A = "31415" (5 plies, P2 to move, forced loss in 2 plies -> -(WIN_SCORE - 6) = -99994).
        // Root B = "3141" (4 plies, P1 to move, reaches "31415" at ply 1 -> forced win in 3 plies -> +(WIN_SCORE - 6) = 99994).
        Board rootA, rootB;
        assert(rootA.play_sequence("31415"));
        assert(rootB.play_sequence("3141"));

        TranspositionTable tt(1 << 18);
        SearchStats sA, sB, sA_mm, sB_mm;
        int vA_tt = alphabeta(rootA, 4, -INF_SCORE, INF_SCORE, test_eval, &tt, sA);
        int vA_mm = plain_minimax(rootA, 4, test_eval, sA_mm);

        // Now search Root B with the SAME populated TT at depth 5 (reaches rootA at ply 1)
        int vB_tt = alphabeta(rootB, 5, -INF_SCORE, INF_SCORE, test_eval, &tt, sB);
        int vB_mm = plain_minimax(rootB, 5, test_eval, sB_mm);

        std::cout << "Root A (\"31415\", loss): TT=" << vA_tt << ", minimax=" << vA_mm << " "
                  << (vA_tt == vA_mm && vA_tt < -WIN_SCORE / 2 ? "[PASS]" : "[FAIL]") << "\n";
        std::cout << "Root B (\"3141\",  win):  TT=" << vB_tt << ", minimax=" << vB_mm << " "
                  << (vB_tt == vB_mm && vB_tt > WIN_SCORE / 2 ? "[PASS]" : "[FAIL]") << "\n";
        assert(vA_tt == vA_mm && vA_tt < -WIN_SCORE / 2);
        assert(vB_tt == vB_mm && vB_tt > WIN_SCORE / 2);
    }

    std::cout << "\nAll extended Stage 1 tests passed.\n";
    return 0;
}
