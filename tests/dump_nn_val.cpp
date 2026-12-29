#include "../src/board.hpp"
#include "../src/eval_slow.hpp"
#include <fstream>
#include <iostream>
#include <string>

using namespace c4;

int main() {
    SlowEvaluator slow;
    if (!slow.load("connect4-lazy-eval/data/nn_weights.txt")) return 1;
    std::ifstream in("connect4-lazy-eval/data/splits/val.jsonl");
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto q1 = line.find("\"seq\": \"") + 8;
        auto q2 = line.find('"', q1);
        std::string seq = line.substr(q1, q2 - q1);
        Board b;
        b.play_sequence(seq);
        std::cout << seq << " " << slow(b) << "\n";
    }
    return 0;
}
