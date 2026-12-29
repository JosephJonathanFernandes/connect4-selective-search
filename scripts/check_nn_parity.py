import json
import os
import subprocess
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WEIGHTS_PATH = os.path.join(ROOT, "data", "nn_weights.txt")
VAL_PATH = os.path.join(ROOT, "data", "splits", "val.jsonl")

def load_weights():
    with open(WEIGHTS_PATH, "r") as f:
        lines = [l.strip() for l in f if l.strip()]
    mats = []
    for i in range(0, len(lines), 2):
        shape = tuple(map(int, lines[i].split()))
        vals = np.array(list(map(float, lines[i + 1].split())), dtype=np.float32).reshape(shape)
        mats.append(vals)
    return mats

def seq_to_features(seq):
    board = [[0] * 6 for _ in range(7)]
    heights = [0] * 7
    for turn, ch in enumerate(seq):
        c = int(ch) - 1
        board[c][heights[c]] = 1 if turn % 2 == 0 else 2
        heights[c] += 1
    me = 1 if len(seq) % 2 == 0 else 2
    opp = 2 if me == 1 else 1
    feat = np.zeros(84, dtype=np.float32)
    idx = 0
    for c in range(7):
        for r in range(6):
            if board[c][r] == me:
                feat[idx] = 1.0
            elif board[c][r] == opp:
                feat[42 + idx] = 1.0
            idx += 1
    return feat

def main():
    W1, b1, W2, b2, W3, b3 = load_weights()
    out = subprocess.check_output([os.path.join(ROOT, "dump_nn_val.exe")], text=True)
    cpp_preds = {}
    for line in out.strip().splitlines():
        seq, val = line.split()
        cpp_preds[seq] = int(val)

    diffs = []
    with open(VAL_PATH, "r") as f:
        for line in f:
            seq = json.loads(line)["seq"]
            x = seq_to_features(seq).reshape(1, 84)
            a1 = np.maximum(0, x @ W1 + b1)
            a2 = np.maximum(0, a1 @ W2 + b2)
            py_val = int(round(float(np.tanh(a2 @ W3 + b3)[0, 0]) * 1000.0))
            diffs.append(abs(py_val - cpp_preds[seq]))

    print(f"Python vs C++ NN parity on {len(diffs)} val positions:")
    print(f"  Exact matches: {sum(d == 0 for d in diffs)}/{len(diffs)}")
    print(f"  Max abs diff:  {max(diffs)} (out of 1000)")

if __name__ == "__main__":
    main()
