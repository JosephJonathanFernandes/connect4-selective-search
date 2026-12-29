#include "../src/board.hpp"

#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <random>

using namespace c4;

// Independent naive 6x7 array-based board & win checker
struct NaiveBoard {
    int grid[WIDTH][HEIGHT]{}; // 0=empty, 1=P1, 2=P2
    int heights[WIDTH]{};
    int moves = 0;

    bool can_play(int col) const { return heights[col] < HEIGHT; }

    bool check_win_at(int col, int row, int player) const {
        const int dirs[4][2] = {{1, 0}, {0, 1}, {1, 1}, {1, -1}};
        for (auto& d : dirs) {
            int cnt = 1;
            for (int s : {1, -1}) {
                int c = col + s * d[0];
                int r = row + s * d[1];
                while (c >= 0 && c < WIDTH && r >= 0 && r < HEIGHT && grid[c][r] == player) {
                    ++cnt;
                    c += s * d[0];
                    r += s * d[1];
                }
            }
            if (cnt >= 4) return true;
        }
        return false;
    }

    bool is_winning_move(int col) const {
        int player = (moves % 2 == 0) ? 1 : 2;
        return check_win_at(col, heights[col], player);
    }

    void play(int col) {
        int player = (moves % 2 == 0) ? 1 : 2;
        grid[col][heights[col]++] = player;
        ++moves;
    }

    bool is_draw() const { return moves == WIDTH * HEIGHT; }
};

uint64_t perft_bitboard(const Board& b, int depth) {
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
        nodes += perft_bitboard(next, depth - 1);
    }
    return nodes;
}

uint64_t perft_naive(const NaiveBoard& b, int depth) {
    if (depth == 0) return 1;
    if (b.is_draw()) return 0;
    uint64_t nodes = 0;
    for (int col = 0; col < WIDTH; ++col) {
        if (!b.can_play(col)) continue;
        if (b.is_winning_move(col)) {
            if (depth == 1) nodes += 1;
            continue;
        }
        NaiveBoard next = b;
        next.play(col);
        nodes += perft_naive(next, depth - 1);
    }
    return nodes;
}

int main() {
    // 1. Explicit tests for both diagonals (/ and \)
    {
        // '/' diagonal: (0,0), (1,1), (2,2), (3,3) for P1
        Board b;
        // Build up cols 1,2,3:
        // P1:1, P2:2, P1:2, P2:3, P1:4, P2:3, P1:3, P2:4, P1:5, P2:4 -> now P1 plays 4 (col 3, row 3)
        assert(b.play_sequence("1223433454"));
        assert(b.is_winning_move(3));
        std::cout << "Explicit '/' diagonal win test: [PASS]\n";
    }
    {
        // '\' diagonal: (3,0), (2,1), (1,2), (0,3) for P1
        Board b;
        // P1:4, P2:3, P1:3, P2:2, P1:1, P2:2, P1:2, P2:1, P1:5, P2:1 -> now P1 plays 1 (col 0, row 3)
        assert(b.play_sequence("4332122151"));
        assert(b.is_winning_move(0));
        std::cout << "Explicit '\\' diagonal win test: [PASS]\n";
    }

    // 2. Compare bitboard vs naive win checker on 1,000,000 random positions
    std::mt19937_64 rng(2026);
    uint64_t checked = 0;
    while (checked < 1000000) {
        Board bb;
        NaiveBoard nb;
        int len = 4 + static_cast<int>(rng() % 20);
        for (int i = 0; i < len && checked < 1000000; ++i) {
            std::vector<int> legal;
            for (int c = 0; c < WIDTH; ++c) {
                if (nb.can_play(c)) legal.push_back(c);
            }
            if (legal.empty()) break;
            int c = legal[rng() % legal.size()];
            bool w_bb = bb.is_winning_move(c);
            bool w_nb = nb.is_winning_move(c);
            assert(w_bb == w_nb);
            ++checked;
            if (w_nb) break;
            bb.play(c);
            nb.play(c);
        }
    }
    std::cout << "1,000,000 random win checks (bitboard vs naive): [PASS]\n";

    // 3. Perft to depth 9 against independent naive implementation
    Board root_bb;
    NaiveBoard root_nb;
    for (int d = 1; d <= 9; ++d) {
        uint64_t p_bb = perft_bitboard(root_bb, d);
        uint64_t p_nb = perft_naive(root_nb, d);
        std::cout << "Perft depth " << d << ": bitboard=" << p_bb << ", naive=" << p_nb
                  << " " << (p_bb == p_nb ? "[PASS]" : "[FAIL]") << "\n";
        assert(p_bb == p_nb);
    }

    return 0;
}
