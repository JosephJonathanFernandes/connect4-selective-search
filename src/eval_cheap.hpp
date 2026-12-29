#pragma once

#include "board.hpp"
#include <array>
#include <cstdint>

namespace c4 {

// Precomputed 69 4-in-a-row windows on a 6x7 Connect Four board.
struct WindowTable {
    std::array<uint64_t, 69> masks{};
    int count = 0;

    constexpr WindowTable() {
        int idx = 0;
        // Horizontal (4 cols x 6 rows = 24)
        for (int r = 0; r < HEIGHT; ++r) {
            for (int c = 0; c <= WIDTH - 4; ++c) {
                uint64_t m = 0;
                for (int k = 0; k < 4; ++k) m |= uint64_t{1} << ((c + k) * H1 + r);
                masks[idx++] = m;
            }
        }
        // Vertical (7 cols x 3 rows = 21)
        for (int c = 0; c < WIDTH; ++c) {
            for (int r = 0; r <= HEIGHT - 4; ++r) {
                uint64_t m = 0;
                for (int k = 0; k < 4; ++k) m |= uint64_t{1} << (c * H1 + (r + k));
                masks[idx++] = m;
            }
        }
        // Diagonal / (4 cols x 3 rows = 12)
        for (int c = 0; c <= WIDTH - 4; ++c) {
            for (int r = 0; r <= HEIGHT - 4; ++r) {
                uint64_t m = 0;
                for (int k = 0; k < 4; ++k) m |= uint64_t{1} << ((c + k) * H1 + (r + k));
                masks[idx++] = m;
            }
        }
        // Diagonal \ (4 cols x 3 rows = 12)
        for (int c = 0; c <= WIDTH - 4; ++c) {
            for (int r = 3; r < HEIGHT; ++r) {
                uint64_t m = 0;
                for (int k = 0; k < 4; ++k) m |= uint64_t{1} << ((c + k) * H1 + (r - k));
                masks[idx++] = m;
            }
        }
        count = idx;
    }
};

constexpr WindowTable WINDOWS{};

inline int eval_cheap(const Board& b) {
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

} // namespace c4
