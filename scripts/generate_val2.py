import json
import os
import random
import subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SOLVER_PATH = os.path.join(ROOT, "external", "c4solver.exe")
SPLITS_DIR = os.path.join(ROOT, "data", "splits")
VAL2_PATH = os.path.join(SPLITS_DIR, "val2.jsonl")
SEED = 999999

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

def outcome(score):
    if score > 0: return 1
    if score < 0: return -1
    return 0

def main():
    seen = set()
    for name in ["train", "val", "tune", "test", "match_openings"]:
        with open(os.path.join(SPLITS_DIR, f"{name}.jsonl"), "r") as f:
            for line in f:
                seen.add(board_key_from_seq(json.loads(line)["seq"]))

    rng = random.Random(SEED)
    candidates = []
    while len(candidates) < 1000:
        ply = rng.choice([14, 15, 16])
        board = [[0] * 6 for _ in range(7)]
        heights = [0] * 7
        seq = []
        ok = True
        for turn in range(ply):
            player = 1 if turn % 2 == 0 else 2
            legal = [c for c in range(7) if heights[c] < 6 and not check_win(board, c, heights[c], player)]
            if not legal:
                ok = False
                break
            c = rng.choice(legal)
            board[c][heights[c]] = player
            heights[c] += 1
            seq.append(str(c + 1))
        if not ok:
            continue
        next_player = 1 if ply % 2 == 0 else 2
        if any(heights[c] < 6 and check_win(board, c, heights[c], next_player) for c in range(7)):
            continue
        if not any(heights[c] < 6 for c in range(7)):
            continue
        s = "".join(seq)
        k = board_key_from_seq(s)
        if k in seen:
            continue
        seen.add(k)
        candidates.append(s)

    proc = subprocess.Popen(
        [SOLVER_PATH, "-a"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )
    with open(VAL2_PATH, "w") as out_f:
        for idx, seq in enumerate(candidates, 1):
            proc.stdin.write(seq + "\n")
            proc.stdin.flush()
            parts = proc.stdout.readline().strip().split()
            scores = [int(x) for x in parts[1:]]
            best_score = max(s for s in scores if s != -1000)
            rec = {"seq": seq, "scores": scores, "best_score": best_score, "outcome": outcome(best_score)}
            out_f.write(json.dumps(rec) + "\n")
            if idx % 250 == 0:
                print(f"val2: {idx}/1000...", flush=True)
    proc.stdin.close()
    proc.wait()
    print(f"Saved {len(candidates)} positions to {VAL2_PATH}")

if __name__ == "__main__":
    main()
