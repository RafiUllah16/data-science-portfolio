"""Paired-opening tournament with an independent, list-based game referee."""

import csv
import random
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import matplotlib.pyplot as plt
from main import agent, choose

ROWS, COLS, TARGET = 6, 7, 4
CONFIG = SimpleNamespace(rows=ROWS, columns=COLS, inarow=TARGET)


def drop(board, col, mark):
    assert isinstance(col, int) and 0 <= col < COLS and board[col] == 0
    for row in reversed(range(ROWS)):
        if board[row * COLS + col] == 0:
            board[row * COLS + col] = mark
            return row


def wins(board, row, col):
    mark = board[row * COLS + col]
    for dr, dc in ((1, 0), (0, 1), (1, 1), (1, -1)):
        line = 1
        for sign in (-1, 1):
            r, c = row + sign * dr, col + sign * dc
            while 0 <= r < ROWS and 0 <= c < COLS and board[r * COLS + c] == mark:
                line += 1
                r, c = r + sign * dr, c + sign * dc
        if line >= TARGET:
            return True
    return False


def openings(count, seed):
    rng = random.Random(seed)
    seen = set()
    while len(seen) < count:
        moves = tuple(rng.randrange(COLS) for _ in range(4))
        if moves not in seen:
            seen.add(moves)
            yield moves


def play(moves, seat, depth):
    board = [0] * (ROWS * COLS)
    for i, col in enumerate(moves):
        drop(board, col, 1 + i % 2)
    timings = []
    for ply in range(len(moves), ROWS * COLS):
        mark = 1 + ply % 2
        if mark == seat:
            start = perf_counter()
            col = agent(SimpleNamespace(board=board, mark=mark), CONFIG)
            timings.append(perf_counter() - start)
        else:
            col = choose(board, mark, ROWS, COLS, TARGET, depth)
        row = drop(board, col, mark)
        if wins(board, row, col):
            return ('win' if mark == seat else 'loss'), ply + 1, timings
    return 'draw', ROWS * COLS, timings


def benchmark(folder):
    folder = Path(folder)
    games, timings = [], []
    for moves in openings(20, 2811):
        for depth in (1, 3):
            for seat in (1, 2):
                result, plies, seconds = play(moves, seat, depth)
                timings.extend(seconds)
                games.append(dict(opening=''.join(map(str, moves)), opponent_depth=depth,
                                  agent_seat=seat, outcome=result, plies=plies))
    with (folder / 'games.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=games[0])
        writer.writeheader()
        writer.writerows(games)
    fig, axis = plt.subplots(figsize=(7, 3.3), layout='constrained')
    for index, depth in enumerate((1, 3)):
        subset = [g for g in games if g['opponent_depth'] == depth]
        left = 0
        counts = []
        for outcome, color in zip(('win', 'draw', 'loss'), ('#14635c', '#d2d7d2', '#9d4c38')):
            n = sum(g['outcome'] == outcome for g in subset)
            counts.append(n)
            axis.barh(index, n, left=left, color=color, label=outcome.title() if index == 0 else None)
            if n:
                axis.text(left+n/2, index, str(n), ha='center', va='center',
                          color='#202626' if outcome == 'draw' else 'white')
            left += n
        print(f'Against depth {depth}: {counts[0]} wins, {counts[1]} draws, {counts[2]} losses')
    axis.set(yticks=[0, 1], yticklabels=['Depth 1 opponent', 'Depth 3 opponent'],
             xlabel='Games (20 openings played from both seats)', title='Depth 5 search in paired Connect X games')
    axis.legend(loc='lower center', bbox_to_anchor=(0.5, -0.5), ncol=3, frameon=False)
    fig.savefig(folder / 'outcomes.png', dpi=160)
    plt.close(fig)
    print(f'Depth 5 move time: median {median(timings):.4f}s, maximum {max(timings):.4f}s')


if __name__ == '__main__':
    benchmark(Path.cwd())
