# connect4-selective-search

Reproducible C++17 & Python empirical study of lazy evaluation and selective root deepening in Connect Four alpha-beta search, benchmarked against Pascal Pons' exact solver on a CPU-only laptop.

## External Solver (Ground Truth)
This project uses [Pascal Pons' Connect Four solver](https://github.com/PascalPons/connect4) as an external process (`external/c4solver.exe`) for generating ground-truth move scores.
- **Licence**: GNU Affero General Public License v3 (`AGPL-3.0`). Its source code is not included in this repository.
- **Setup**:
  ```bash
  git clone --depth 1 https://github.com/PascalPons/connect4.git external/connect4
  g++ -std=c++17 -O3 -static external/connect4/main.cpp external/connect4/Solver.cpp -o external/c4solver.exe
  ```
