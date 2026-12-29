#pragma once

#include <array>
#include <cstdint>
#include <string>

namespace c4 {

constexpr int WIDTH = 7;
constexpr int HEIGHT = 6;
constexpr int H1 = HEIGHT + 1; // 7 bits per column (6 cells + 1 sentinel bit)
constexpr std::array<int, WIDTH> MOVE_ORDER = {3, 2, 4, 1, 5, 0, 6};

class Board {
public:
    Board() = default;

    // Bitboard representation:
    // Column col occupies bits [col*7, col*7 + 5], with bit col*7 + 6 as sentinel.
    // current_position_ holds stones of the player to move.
    // mask_ holds all stones on the board.
    uint64_t current_position() const { return current_position_; }
    uint64_t mask() const { return mask_; }
    int moves_played() const { return moves_; }

    bool can_play(int col) const {
        return (mask_ & top_mask(col)) == 0;
    }

    bool is_winning_move(int col) const {
        uint64_t pos = current_position_ | ((mask_ + bottom_mask(col)) & column_mask(col));
        return alignment(pos);
    }

    void play(int col) {
        current_position_ ^= mask_;
        mask_ |= mask_ + bottom_mask(col);
        ++moves_;
    }

    bool is_draw() const {
        return moves_ == WIDTH * HEIGHT;
    }

    uint64_t key() const {
        return current_position_ + mask_;
    }

    // Play a 1-indexed move sequence string (e.g. "4435")
    bool play_sequence(const std::string& seq) {
        for (char c : seq) {
            if (c < '1' || c > '7') return false;
            int col = c - '1';
            if (!can_play(col) || is_winning_move(col)) return false;
            play(col);
        }
        return true;
    }

    static bool alignment(uint64_t pos) {
        // Horizontal
        uint64_t m = pos & (pos >> H1);
        if (m & (m >> (2 * H1))) return true;
        // Diagonal /
        m = pos & (pos >> (H1 - 1));
        if (m & (m >> (2 * (H1 - 1)))) return true;
        // Diagonal backslash
        m = pos & (pos >> (H1 + 1));
        if (m & (m >> (2 * (H1 + 1)))) return true;
        // Vertical
        m = pos & (pos >> 1);
        if (m & (m >> 2)) return true;
        return false;
    }

private:
    uint64_t current_position_ = 0;
    uint64_t mask_ = 0;
    int moves_ = 0;

    static constexpr uint64_t top_mask(int col) {
        return uint64_t{1} << ((HEIGHT - 1) + col * H1);
    }

    static constexpr uint64_t bottom_mask(int col) {
        return uint64_t{1} << (col * H1);
    }

    static constexpr uint64_t column_mask(int col) {
        return ((uint64_t{1} << HEIGHT) - 1) << (col * H1);
    }
};

} // namespace c4
