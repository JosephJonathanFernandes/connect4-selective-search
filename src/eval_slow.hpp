#pragma once

#include "board.hpp"
#include <array>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace c4 {

class SlowEvaluator {
public:
    bool load(const std::string& path) {
        std::ifstream in(path);
        if (!in) return false;
        auto read_mat = [&](std::vector<float>& buf, int rows, int cols) {
            int r = 0, c = 0;
            if (!(in >> r >> c) || r != rows || c != cols) return false;
            buf.resize(static_cast<size_t>(rows) * cols);
            for (float& v : buf) {
                if (!(in >> v)) return false;
            }
            return true;
        };
        if (!read_mat(W1_, 84, 128)) return false;
        if (!read_mat(b1_, 1, 128)) return false;
        if (!read_mat(W2_, 128, 64)) return false;
        if (!read_mat(b2_, 1, 64)) return false;
        if (!read_mat(W3_, 64, 1)) return false;
        if (!read_mat(b3_, 1, 1)) return false;
        return true;
    }

    int operator()(const Board& b) const {
        uint64_t me = b.current_position();
        uint64_t opp = b.mask() ^ me;

        std::array<float, 84> x{};
        int idx = 0;
        for (int c = 0; c < WIDTH; ++c) {
            for (int r = 0; r < HEIGHT; ++r) {
                uint64_t bit = uint64_t{1} << (c * H1 + r);
                if (me & bit) x[idx] = 1.0f;
                else if (opp & bit) x[42 + idx] = 1.0f;
                ++idx;
            }
        }

        std::array<float, 128> a1{};
        for (int j = 0; j < 128; ++j) {
            float s = b1_[j];
            for (int i = 0; i < 84; ++i) {
                if (x[i] != 0.0f) s += W1_[i * 128 + j];
            }
            a1[j] = s > 0.0f ? s : 0.0f;
        }

        std::array<float, 64> a2{};
        for (int j = 0; j < 64; ++j) {
            float s = b2_[j];
            for (int i = 0; i < 128; ++i) {
                s += a1[i] * W2_[i * 64 + j];
            }
            a2[j] = s > 0.0f ? s : 0.0f;
        }

        float z3 = b3_[0];
        for (int i = 0; i < 64; ++i) {
            z3 += a2[i] * W3_[i];
        }
        float out = std::tanh(z3);
        return static_cast<int>(std::lround(out * 1000.0f));
    }

private:
    std::vector<float> W1_, b1_, W2_, b2_, W3_, b3_;
};

} // namespace c4
