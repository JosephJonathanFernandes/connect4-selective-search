import json
import os
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SPLITS_DIR = os.path.join(ROOT, "data", "splits")
WEIGHTS_PATH = os.path.join(ROOT, "data", "nn_weights.txt")
SEED = 20261230

def board_key_from_seq(seq, mirror=False):
    board = [[0] * 6 for _ in range(7)]
    heights = [0] * 7
    for turn, ch in enumerate(seq):
        c = int(ch) - 1
        if mirror:
            c = 6 - c
        board[c][heights[c]] = 1 if turn % 2 == 0 else 2
        heights[c] += 1
    b1 = tuple(tuple(board[c]) for c in range(7))
    b2 = tuple(tuple(board[6 - c]) for c in range(7))
    return (len(seq) % 2, min(b1, b2))

def seq_to_features(seq, mirror=False):
    board = [[0] * 6 for _ in range(7)]
    heights = [0] * 7
    for turn, ch in enumerate(seq):
        c = int(ch) - 1
        if mirror:
            c = 6 - c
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
    # Collect forbidden keys from val, tune, test, match_openings
    forbidden = set()
    for name in ["val", "tune", "test", "match_openings"]:
        path = os.path.join(SPLITS_DIR, f"{name}.jsonl")
        with open(path, "r") as f:
            for line in f:
                seq = json.loads(line)["seq"]
                forbidden.add(board_key_from_seq(seq))

    xs, ys = [], []
    excluded = 0
    with open(os.path.join(SPLITS_DIR, "train.jsonl"), "r") as f:
        for line in f:
            rec = json.loads(line)
            seq = rec["seq"]
            scores = rec["scores"]
            for c in range(7):
                if scores[c] == -1000:
                    continue
                child_seq = seq + str(c + 1)
                if board_key_from_seq(child_seq) in forbidden:
                    excluded += 1
                    continue
                # From child's side-to-move perspective, score is -scores[c]
                target = float(np.clip(-scores[c] / 18.0, -1.0, 1.0))
                xs.append(seq_to_features(child_seq, mirror=False))
                ys.append(target)
                xs.append(seq_to_features(child_seq, mirror=True))
                ys.append(target)

    X_train = np.array(xs, dtype=np.float32)
    y_train = np.array(ys, dtype=np.float32).reshape(-1, 1)
    print(f"Child training set: {len(X_train)} examples (excluded {excluded} matching val/tune/test/match_openings)")

    # Load val for epoch selection
    vx, vy = [], []
    with open(os.path.join(SPLITS_DIR, "val.jsonl"), "r") as f:
        for line in f:
            rec = json.loads(line)
            vx.append(seq_to_features(rec["seq"], mirror=False))
            vy.append(float(np.clip(rec["best_score"] / 18.0, -1.0, 1.0)))
    X_val = np.array(vx, dtype=np.float32)
    y_val = np.array(vy, dtype=np.float32).reshape(-1, 1)

    rng = np.random.default_rng(SEED)
    W1 = rng.normal(0, np.sqrt(2.0 / 84), (84, 128)).astype(np.float32)
    b1 = np.zeros((1, 128), dtype=np.float32)
    W2 = rng.normal(0, np.sqrt(2.0 / 128), (128, 64)).astype(np.float32)
    b2 = np.zeros((1, 64), dtype=np.float32)
    W3 = rng.normal(0, np.sqrt(1.0 / 64), (64, 1)).astype(np.float32)
    b3 = np.zeros((1, 1), dtype=np.float32)

    params = [W1, b1, W2, b2, W3, b3]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]

    lr = 1e-3
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    batch_size = 512
    epochs = 20
    t_step = 0
    best_val_loss = float("inf")
    best_params = None

    for epoch in range(1, epochs + 1):
        perm = rng.permutation(len(X_train))
        X_shuf = X_train[perm]
        y_shuf = y_train[perm]
        for start in range(0, len(X_train), batch_size):
            xb = X_shuf[start : start + batch_size]
            yb = y_shuf[start : start + batch_size]

            z1 = xb @ W1 + b1
            a1 = np.maximum(0, z1)
            z2 = a1 @ W2 + b2
            a2 = np.maximum(0, z2)
            out = np.tanh(a2 @ W3 + b3)

            n = len(xb)
            dout = 2.0 * (out - yb) / n
            dz3 = dout * (1.0 - out * out)
            dW3 = a2.T @ dz3
            db3 = np.sum(dz3, axis=0, keepdims=True)
            da2 = dz3 @ W3.T
            dz2 = da2 * (z2 > 0)
            dW2 = a1.T @ dz2
            db2 = np.sum(dz2, axis=0, keepdims=True)
            da1 = dz2 @ W2.T
            dz1 = da1 * (z1 > 0)
            dW1 = xb.T @ dz1
            db1 = np.sum(dz1, axis=0, keepdims=True)

            t_step += 1
            for i, (p, g) in enumerate(zip(params, [dW1, db1, dW2, db2, dW3, db3])):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t_step)
                v_hat = v[i] / (1 - beta2 ** t_step)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)

        a1 = np.maximum(0, X_val @ W1 + b1)
        a2 = np.maximum(0, a1 @ W2 + b2)
        val_out = np.tanh(a2 @ W3 + b3)
        val_loss = float(np.mean((val_out - y_val) ** 2))
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_params = [p.copy() for p in params]
        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:2d} | val_mse={val_loss:.4f}", flush=True)

    with open(WEIGHTS_PATH, "w") as f:
        for p in best_params:
            f.write(" ".join(map(str, p.shape)) + "\n")
            f.write(" ".join(f"{x:.7g}" for x in p.ravel()) + "\n")
    print(f"Saved weights to {WEIGHTS_PATH} (best_val_mse={best_val_loss:.4f})")

if __name__ == "__main__":
    main()
