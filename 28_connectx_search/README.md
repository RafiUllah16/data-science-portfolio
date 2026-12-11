# How far ahead should a Connect X player look?

Project 28 · Rafi Ullah

A player looking five moves ahead won 35 of 40 simulated games against one looking a single move ahead. Against a player looking three moves ahead, it won 23 of 40. Taking the second seat exposed the five-move player's main weakness.

| Opponent search depth | Depth 5 seat | Wins | Draws | Losses |
|---|---|---:|---:|---:|
| 1 | First | 20 | 0 | 0 |
| 1 | Second | 15 | 0 | 5 |
| 3 | First | 16 | 0 | 4 |
| 3 | Second | 7 | 2 | 11 |

![Game outcomes for the five-ply agent against each search depth](outcomes.png)

## Experiment

Each policy uses the same center-first move order, line-scoring heuristic and alpha-beta search. Depth counts individual moves across both players. At the search horizon, lines occupied by just one player earn increasing weight for each checker. Completed lines take precedence over the heuristic. A bitboard stores pieces. A separate list-based referee validates each move and checks for wins.

The benchmark draws 20 distinct four-move opening sequences with Python random seed 2811 on the standard 6 × 7 board. Neither player can have won after four moves. Each opponent plays from both seats after the same opening, for 80 games total. The CSV records each opening in zero-based column numbers and the outcome from the five-ply player's perspective.

The strongest opponent here shares the submission's heuristic. These results measure search depth on this sample of simulated openings. Kaggle evaluates agents against other entrants from an empty board and maintains a rolling leaderboard.

## Reproduce

Use Python 3.10 or later. From this folder, install the plotting dependency.

```bash
python -m pip install -r requirements.txt
```

Run the benchmark to regenerate the game records and figure.

```bash
python study.py
```

The self-contained notebook also regenerates the submission file, verifies tactical positions and renders the figure. The competition entry is the standalone Python file `main.py`. It uses only Python's standard library.

Game specification and evaluation come from [Kaggle Connect X](https://www.kaggle.com/competitions/connectx). The experiment and implementation are original to this project. The search uses the established alpha-beta algorithm described by [Knuth and Moore (1975)](https://doi.org/10.1016/0004-3702(75)90019-3).
