import json
import os
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SPLITS_DIR = os.path.join(ROOT, "data", "splits")
WEIGHTS_PATH = os.path.join(ROOT, "data", "nn_weights.txt")

SEED = 20261229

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

def load_split(name, augment_mirror=False):
    path = os.path.join(SPLITS_DIR, f"{name}.jsonl")
    xs, ys = [], []
    with open(path, "r") as f:
        for line in f:
            rec = json.loads(line)
            # Target: outcome in {-1, 0, +1}
            y = float(rec["outcome"])
            xs.append(seq_to_features(rec["seq"], mirror=False))
            ys.append(y)
            if augment_mirror:
                xs.append(seq_to_features(rec["seq"], mirror=True))
                ys.append(y)
    return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32).reshape(-1, 1)

def main():
    rng = np.random.default_rng(SEED)
    X_train, y_train = load_split("train", augment_mirror=True)
    X_val, y_val = load_split("val", augment_mirror=False)

    # Architecture: 84 -> 128 (ReLU) -> 64 (ReLU) -> 1 (tanh)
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
    batch_size = 256
    epochs = 25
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

            # Forward
            z1 = xb @ W1 + b1
            a1 = np.maximum(0, z1)
            z2 = a1 @ W2 + b2
            a2 = np.maximum(0, z2)
            z3 = a2 @ W3 + b3
            out = np.tanh(z3)

            # MSE loss gradient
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

            grads = [dW1, db1, dW2, db2, dW3, db3]
            t_step += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t_step)
                v_hat = v[i] / (1 - beta2 ** t_step)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)

        # Validation
        a1 = np.maximum(0, X_val @ W1 + b1)
        a2 = np.maximum(0, a1 @ W2 + b2)
        val_out = np.tanh(a2 @ W3 + b3)
        val_loss = float(np.mean((val_out - y_val) ** 2))
        val_acc = float(np.mean(np.sign(val_out) == np.sign(y_val)))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_params = [p.copy() for p in params]

        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:2d} | val_mse={val_loss:.4f} | val_sign_acc={val_acc:.4f}")

    # Save best_params
    with open(WEIGHTS_PATH, "w") as f:
        for p in best_params:
            f.write(" ".join(map(str, p.shape)) + "\n")
            f.write(" ".join(f"{x:.7g}" for x in p.ravel()) + "\n")
    print(f"Saved weights to {WEIGHTS_PATH} (best_val_mse={best_val_loss:.4f})")

if __name__ == "__main__":
    main()
