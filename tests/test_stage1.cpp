#include "../src/board.hpp"
#include "../src/search.hpp"

#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>

using namespace c4;

uint64_t perft(const Board& b, int depth) {
    if (depth == 0) return 1;
    if (b.is_draw()) return 0;
    uint64_t nodes = 0;
    for (int col = 0; col < WIDTH; ++col) {
        if (!b.can_play(col)) continue;
        if (b.is_winning_move(col)) {
            if (depth == 1) nodes += 1;
            continue;
        }
        Board next = b;
        next.play(col);
        nodes += perft(next, depth - 1);
    }
    return nodes;
}

// Simple deterministic position-based evaluator for testing minimax == alpha-beta.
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

int main() {
    // 1. Perft tests (depths 1-7)
    const std::array<uint64_t, 7> expected_perft = {
        7ULL, 49ULL, 343ULL, 2401ULL, 16807ULL, 117649ULL, 823536ULL
    };
    Board root;
    std::cout << "=== Perft Tests ===\n";
    for (int d = 1; d <= 7; ++d) {
        uint64_t got = perft(root, d);
        uint64_t exp = expected_perft[d - 1];
        std::cout << "Depth " << d << ": " << got << " (expected " << exp << ") "
                  << (got == exp ? "[PASS]" : "[FAIL]") << "\n";
        assert(got == exp);
    }

    // 2. Alpha-beta vs plain minimax at fixed depths
    std::cout << "\n=== Alpha-Beta vs Plain Minimax ===\n";
    std::vector<std::string> test_positions = {"", "4435", "444433", "1234567"};
    for (const auto& seq : test_positions) {
        Board b;
        assert(b.play_sequence(seq));
        for (int d = 1; d <= 4; ++d) {
            SearchStats s_mm, s_ab;
            TranspositionTable tt(1 << 16);
            int mm = plain_minimax(b, d, test_eval, s_mm);
            int ab = alphabeta(b, d, -INF_SCORE, INF_SCORE, test_eval, &tt, s_ab);
            std::cout << "Pos \"" << seq << "\" depth " << d
                      << ": minimax=" << mm << " (" << s_mm.nodes << " nodes)"
                      << ", alphabeta=" << ab << " (" << s_ab.nodes << " nodes) "
                      << (mm == ab ? "[PASS]" : "[FAIL]") << "\n";
            assert(mm == ab);
        }
    }

    // 3. Forced win-in-1
    std::cout << "\n=== Tactical Tests ===\n";
    {
        // Player 1 plays col 4 (idx 3) three times, Player 2 plays col 1 (idx 0) three times.
        Board b;
        assert(b.play_sequence("414141"));
        TranspositionTable tt(1 << 16);
        SearchResult res = iterative_deepening(b, 3, test_eval, &tt);
        std::cout << "Forced win-in-1: best_move=" << res.best_move
                  << " (expected 3), score=" << res.score << " "
                  << (res.best_move == 3 ? "[PASS]" : "[FAIL]") << "\n";
        assert(res.best_move == 3);
    }

    // 4. Forced block-in-1
    {
        // Player 1 has 3 in col 1 (idx 0) and it's Player 2's turn to block at col 1 (idx 0).
        // Sequence: P1:1, P2:4, P1:1, P2:4, P1:1 -> now P2 must play 1 (idx 0) to block.
        Board b;
        assert(b.play_sequence("14141"));
        TranspositionTable tt(1 << 16);
        SearchResult res = iterative_deepening(b, 3, test_eval, &tt);
        std::cout << "Forced block-in-1: best_move=" << res.best_move
                  << " (expected 0) "
                  << (res.best_move == 0 ? "[PASS]" : "[FAIL]") << "\n";
        assert(res.best_move == 0);
    }

    std::cout << "\nAll Stage 1 tests passed.\n";
    return 0;
}
