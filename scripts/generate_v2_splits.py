import json
import os
import random
import subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SOLVER_PATH = os.path.join(ROOT, "external", "c4solver.exe")
SPLITS_DIR = os.path.join(ROOT, "data", "splits")
TEST_V2_PATH = os.path.join(SPLITS_DIR, "test_v2.jsonl")
OPENINGS_V2_PATH = os.path.join(SPLITS_DIR, "match_openings_v2.jsonl")
SEED = 20261232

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
    for name in ["train", "val", "val2", "tune", "test", "match_openings"]:
        p = os.path.join(SPLITS_DIR, f"{name}.jsonl")
        if os.path.exists(p):
            with open(p, "r") as f:
                for line in f:
                    seen.add(board_key_from_seq(json.loads(line)["seq"]))

    rng = random.Random(SEED)
    proc = subprocess.Popen(
        [SOLVER_PATH, "-a"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )

    test_v2 = []
    openings_v2 = []
    total_labelled = 0

    while len(test_v2) < 1000 or len(openings_v2) < 80:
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

        proc.stdin.write(s + "\n")
        proc.stdin.flush()
        parts = proc.stdout.readline().strip().split()
        scores = [int(x) for x in parts[1:]]
        legal_scores = [x for x in scores if x != -1000]
        best_score = max(legal_scores)
        out = outcome(best_score)
        rec = {"seq": s, "scores": scores, "best_score": best_score, "outcome": out}
        total_labelled += 1

        legal_outcomes = [outcome(x) for x in legal_scores]
        is_non_trivial = any(o < out for o in legal_outcomes)

        if is_non_trivial and len(test_v2) < 1000:
            test_v2.append(rec)
        elif out == 0 and len(openings_v2) < 80:
            openings_v2.append(rec)

        if total_labelled % 500 == 0:
            print(f"Labelled {total_labelled}: test_v2={len(test_v2)}/1000, openings_v2={len(openings_v2)}/80", flush=True)

    proc.stdin.close()
    proc.wait()

    with open(TEST_V2_PATH, "w") as f:
        for r in test_v2:
            f.write(json.dumps(r) + "\n")
    with open(OPENINGS_V2_PATH, "w") as f:
        for r in openings_v2:
            f.write(json.dumps(r) + "\n")
    print(f"Done: test_v2={len(test_v2)}, openings_v2={len(openings_v2)}")

if __name__ == "__main__":
    main()
