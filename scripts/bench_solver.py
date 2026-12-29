import random
import subprocess
import time
import statistics
import os

SOLVER_PATH = os.path.join(os.path.dirname(__file__), "..", "external", "c4solver.exe")

def can_play(heights, col):
    return heights[col] < 6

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

def generate_positions(ply, count, seed):
    rng = random.Random(seed + ply)
    positions = []
    while len(positions) < count:
        board = [[0] * 6 for _ in range(7)]
        heights = [0] * 7
        seq = []
        ok = True
        for turn in range(ply):
            player = 1 if turn % 2 == 0 else 2
            legal = []
            for c in range(7):
                if can_play(heights, c):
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
        if ok:
            positions.append("".join(seq))
    return positions

def percentile(data, p):
    s = sorted(data)
    idx = int(len(s) * p / 100.0)
    idx = min(idx, len(s) - 1)
    return s[idx]

def main():
    plies = [16, 14, 12, 10, 8]
    n_pos = 200
    seed = 12345

    proc = subprocess.Popen(
        [SOLVER_PATH, "-a"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )

    # Warmup
    proc.stdin.write("443544354435\n")
    proc.stdin.flush()
    proc.stdout.readline()

    print(f"Benchmarking c4solver.exe -a on {n_pos} positions per ply (seed={seed}):")
    print(f"{'Ply':>4} | {'Median (ms)':>11} | {'p95 (ms)':>10} | {'Max (ms)':>10}")
    print("-" * 44)
    for ply in plies:
        positions = generate_positions(ply, n_pos, seed)
        times_ms = []
        for pos in positions:
            t0 = time.perf_counter()
            proc.stdin.write(pos + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            t1 = time.perf_counter()
            if not line:
                raise RuntimeError("Solver terminated unexpectedly")
            times_ms.append((t1 - t0) * 1000.0)
        med = statistics.median(times_ms)
        p95 = percentile(times_ms, 95)
        mx = max(times_ms)
        print(f"{ply:>4} | {med:>11.2f} | {p95:>10.2f} | {mx:>10.2f}")

    proc.stdin.close()
    proc.wait()

if __name__ == "__main__":
    main()
