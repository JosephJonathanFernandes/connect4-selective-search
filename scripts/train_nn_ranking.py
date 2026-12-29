import json
import os
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SPLITS_DIR = os.path.join(ROOT, "data", "splits")
WEIGHTS_PATH = os.path.join(ROOT, "data", "nn_weights.txt")
SEED = 20261231

def board_key_from_seq(seq):
    board = [[0] * 6 for _ in range(7)]
    heights = [0] * 7
    for turn, ch in enumerate(seq):
        c = int(ch) - 1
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
    forbidden = set()
    for name in ["val", "tune", "test", "match_openings", "val2"]:
        path = os.path.join(SPLITS_DIR, f"{name}.jsonl")
        if not os.path.exists(path):
            continue
        with open(path, "r") as f:
            for line in f:
                forbidden.add(board_key_from_seq(json.loads(line)["seq"]))

    # Build pairwise (better_child, worse_child) from train.jsonl
    # Note: parent wants max(scores[c]), which is min(-scores[c]) from child's perspective.
    # So if scores[i] > scores[j], then child_i has LOWER child-perspective value than child_j.
    # Thus we want f(child_i) < f(child_j), i.e. f(child_j) - f(child_i) > 0.
    x_better, x_worse = [], []
    with open(os.path.join(SPLITS_DIR, "train.jsonl"), "r") as f:
        for line in f:
            rec = json.loads(line)
            seq = rec["seq"]
            scores = rec["scores"]
            children = []
            for c in range(7):
                if scores[c] == -1000:
                    continue
                cseq = seq + str(c + 1)
                if board_key_from_seq(cseq) in forbidden:
                    continue
                children.append((cseq, scores[c]))
            for i in range(len(children)):
                for j in range(i + 1, len(children)):
                    s_i, s_j = children[i][1], children[j][1]
                    if s_i == s_j:
                        continue
                    # Parent prefers higher s, so child-to-move is WORSE for the higher-s move
                    if s_i > s_j:
                        # f(child_j) > f(child_i)
                        hi_seq, lo_seq = children[j][0], children[i][0]
                    else:
                        hi_seq, lo_seq = children[i][0], children[j][0]
                    x_better.append(seq_to_features(hi_seq, False))
                    x_worse.append(seq_to_features(lo_seq, False))
                    x_better.append(seq_to_features(hi_seq, True))
                    x_worse.append(seq_to_features(lo_seq, True))

    X_hi = np.array(x_better, dtype=np.float32)
    X_lo = np.array(x_worse, dtype=np.float32)
    print(f"Pairwise ranking examples: {len(X_hi)}")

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
    batch_size = 1024
    epochs = 12
    t_step = 0

    for epoch in range(1, epochs + 1):
        perm = rng.permutation(len(X_hi))
        total_loss = 0.0
        n_batches = 0
        for start in range(0, len(X_hi), batch_size):
            idx = perm[start : start + batch_size]
            xh = X_hi[idx]
            xl = X_lo[idx]

            # Forward hi
            z1h = xh @ W1 + b1; a1h = np.maximum(0, z1h)
            z2h = a1h @ W2 + b2; a2h = np.maximum(0, z2h)
            oh = a2h @ W3 + b3

            # Forward lo
            z1l = xl @ W1 + b1; a1l = np.maximum(0, z1l)
            z2l = a1l @ W2 + b2; a2l = np.maximum(0, z2l)
            ol = a2l @ W3 + b3

            # Logistic ranking loss: log(1 + exp(-(oh - ol)))
            diff = np.clip(oh - ol, -20.0, 20.0)
            sig = 1.0 / (1.0 + np.exp(diff)) # d(loss)/d(oh) = -sig / n
            loss = float(np.mean(np.log1p(np.exp(-diff))))
            total_loss += loss
            n_batches += 1

            n = len(xh)
            doh = -sig / n
            dol = sig / n

            dW3 = a2h.T @ doh + a2l.T @ dol
            db3 = np.sum(doh + dol, axis=0, keepdims=True)

            dz2h = (doh @ W3.T) * (z2h > 0)
            dz2l = (dol @ W3.T) * (z2l > 0)
            dW2 = a1h.T @ dz2h + a1l.T @ dz2l
            db2 = np.sum(dz2h + dz2l, axis=0, keepdims=True)

            dz1h = (dz2h @ W2.T) * (z1h > 0)
            dz1l = (dz2l @ W2.T) * (z1l > 0)
            dW1 = xh.T @ dz1h + xl.T @ dz1l
            db1 = np.sum(dz1h + dz1l, axis=0, keepdims=True)

            t_step += 1
            for i, (p, g) in enumerate(zip(params, [dW1, db1, dW2, db2, dW3, db3])):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t_step)
                v_hat = v[i] / (1 - beta2 ** t_step)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)

        if epoch % 3 == 0 or epoch == 1:
            print(f"Epoch {epoch:2d} | rank_loss={total_loss / n_batches:.4f}", flush=True)

    with open(WEIGHTS_PATH, "w") as f:
        for p in params:
            f.write(" ".join(map(str, p.shape)) + "\n")
            f.write(" ".join(f"{x:.7g}" for x in p.ravel()) + "\n")
    print(f"Saved ranking weights to {WEIGHTS_PATH}")

if __name__ == "__main__":
    main()
