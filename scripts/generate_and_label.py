import json
import os
import random
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SOLVER_PATH = os.path.join(ROOT, "external", "c4solver.exe")
DATA_DIR = os.path.join(ROOT, "data")
os.makedirs(DATA_DIR, exist_ok=True)

POOL_PATH = os.path.join(DATA_DIR, "labelled_pool.jsonl")
SPLITS_DIR = os.path.join(DATA_DIR, "splits")
os.makedirs(SPLITS_DIR, exist_ok=True)

SEED = 20261229

def check_win(board, col, row, player):
    dirs = [(1, 0), (0, 1), (1, 1), (1, -1)]
    for dc, dr in dirs:
        cnt = 1
        for s in (1, -1):
            c, r = col + s * dc, row + s * dr
            while 0 <= c < 7 and 0 <= r < 6 and board[c][r] == player:
                cnt += 1
                c += s * dc
                r += s * dr
        if cnt >= 4:
            return True
    return False

def board_key(board, turn):
    # Canonical key under horizontal mirror (col -> 6 - col)
    b1 = tuple(tuple(board[c]) for c in range(7))
    b2 = tuple(tuple(board[6 - c]) for c in range(7))
    return (turn % 2, min(b1, b2))

def outcome(score):
    if score > 0:
        return 1  # win
    if score < 0:
        return -1  # loss
    return 0  # draw

def main():
    # Target: 10000 train + 1000 val + 500 tune (filtered) + 1000 test (filtered) + 100 match_openings (draws)
    # Generate a pool of 15500 unique non-terminal, no-immediate-win positions (14-16 plies)
    target_pool = 15500
    existing = {}
    if os.path.exists(POOL_PATH):
        with open(POOL_PATH, "r") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                existing[rec["seq"]] = rec
        print(f"Resuming from {len(existing)} already-labelled positions.", flush=True)

    rng = random.Random(SEED)
    seen_keys = set()
    candidates = []

    # Reconstruct seen_keys from existing
    for seq, rec in existing.items():
        board = [[0] * 6 for _ in range(7)]
        heights = [0] * 7
        for turn, ch in enumerate(seq):
            c = int(ch) - 1
            board[c][heights[c]] = 1 if turn % 2 == 0 else 2
            heights[c] += 1
        seen_keys.add(board_key(board, len(seq)))

    while len(existing) + len(candidates) < target_pool:
        ply = rng.choice([14, 15, 16])
        board = [[0] * 6 for _ in range(7)]
        heights = [0] * 7
        seq = []
        ok = True
        for turn in range(ply):
            player = 1 if turn % 2 == 0 else 2
            legal = []
            for c in range(7):
                if heights[c] < 6:
                    r = heights[c]
                    if not check_win(board, c, r, player):
                        legal.append(c)
            if not legal:
                ok = False
                break
            c = rng.choice(legal)
            r = heights[c]
            board[c][r] = player
            heights[c] += 1
            seq.append(str(c + 1))
        if not ok:
            continue

        # Exclude positions with an immediate win-in-1 for the side to move
        next_player = 1 if ply % 2 == 0 else 2
        has_imm_win = False
        has_legal = False
        for c in range(7):
            if heights[c] < 6:
                has_legal = True
                if check_win(board, c, heights[c], next_player):
                    has_imm_win = True
                    break
        if not has_legal or has_imm_win:
            continue

        k = board_key(board, ply)
        if k in seen_keys:
            continue
        seen_keys.add(k)
        s = "".join(seq)
        if s not in existing:
            candidates.append(s)

    print(f"Generated {len(candidates)} new unique candidates to label.", flush=True)

    if candidates:
        proc = subprocess.Popen(
            [SOLVER_PATH, "-a"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        with open(POOL_PATH, "a") as out_f:
            for idx, seq in enumerate(candidates, 1):
                proc.stdin.write(seq + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline().strip()
                parts = line.split()
                if len(parts) != 8 or parts[0] != seq:
                    raise RuntimeError(f"Unexpected solver output: {line}")
                scores = [int(x) for x in parts[1:]]
                # -1000 is illegal (full) column
                legal_scores = [s for s in scores if s != -1000]
                best_score = max(legal_scores)
                rec = {
                    "seq": seq,
                    "scores": scores,
                    "best_score": best_score,
                    "outcome": outcome(best_score),
                }
                out_f.write(json.dumps(rec) + "\n")
                out_f.flush()
                existing[seq] = rec
                if idx % 1000 == 0:
                    print(f"Labelled {idx}/{len(candidates)}...", flush=True)
        proc.stdin.close()
        proc.wait()

    all_recs = list(existing.values())
    rng_split = random.Random(SEED + 1)
    rng_split.shuffle(all_recs)

    train = all_recs[:10000]
    val = all_recs[10000:11000]
    rest = all_recs[11000:]

    # Filter tune (500) and test (1000) to positions where at least one legal move is worse by outcome
    filtered = []
    rejected = 0
    unfiltered_draws = []
    for rec in rest:
        legal_outcomes = [outcome(s) for s in rec["scores"] if s != -1000]
        best_out = max(legal_outcomes)
        if any(o < best_out for o in legal_outcomes):
            filtered.append(rec)
        else:
            rejected += 1
            if rec["outcome"] == 0:
                unfiltered_draws.append(rec)

    tune = filtered[:500]
    test = filtered[500:1500]
    match_openings = [r for r in filtered[1500:] if r["outcome"] == 0]
    if len(match_openings) < 100:
        match_openings.extend(unfiltered_draws[: 100 - len(match_openings)])
    match_openings = match_openings[:100]

    print(f"\nNon-trivial outcome filter on {len(rest)} remaining positions:")
    print(f"  Kept: {len(filtered)}, Rejected: {rejected} ({100.0 * rejected / len(rest):.1f}%)")

    def save_split(name, data):
        path = os.path.join(SPLITS_DIR, f"{name}.jsonl")
        with open(path, "w") as f:
            for r in data:
                f.write(json.dumps(r) + "\n")
        w = sum(1 for r in data if r["outcome"] == 1)
        d = sum(1 for r in data if r["outcome"] == 0)
        l = sum(1 for r in data if r["outcome"] == -1)
        print(f"  {name:>14}: {len(data):>5} | W={w} D={d} L={l}")

    print("\nSplit summary:")
    save_split("train", train)
    save_split("val", val)
    save_split("tune", tune)
    save_split("test", test)
    save_split("match_openings", match_openings)

if __name__ == "__main__":
    main()
