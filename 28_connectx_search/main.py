"""Connect X submission. Each board column has one extra sentinel bit."""

from functools import lru_cache


@lru_cache(maxsize=16)
def geometry(rows, columns, target):
    stride = rows + 1
    order = tuple(sorted(range(columns), key=lambda col: abs(2 * col - columns + 1)))
    bottom = tuple(1 << (col * stride) for col in range(columns))
    masks = tuple(((1 << rows) - 1) * base for base in bottom)
    windows = []
    for col in range(columns):
        for row in range(rows):
            for dc, dr in ((0, 1), (1, 0), (1, 1), (1, -1)):
                end_col, end_row = col + dc * (target - 1), row + dr * (target - 1)
                if 0 <= end_col < columns and 0 <= end_row < rows:
                    windows.append(sum(1 << ((col + dc*i)*stride + row + dr*i)
                                       for i in range(target)))
    return order, bottom, masks, tuple(windows)


def choose(board, mark, rows, columns, target, depth):
    order, bottom, masks, windows = geometry(rows, columns, target)
    own = other = 0
    for i, cell in enumerate(board):
        if cell:
            row, col = divmod(i, columns)
            bit = 1 << (col * (rows + 1) + rows - 1 - row)
            if cell == mark:
                own |= bit
            else:
                other |= bit

    directions = (1, rows + 1, rows, rows + 2)
    win_score = (len(windows) + 1) * 4**target + rows * columns

    def won(stones):
        for step in directions:
            run = stones
            for _ in range(1, target):
                run = (run >> step) & stones
            if run:
                return True
        return False

    def evaluate(player, opponent):
        score = 0
        for window in windows:
            a, b = player & window, opponent & window
            if a and not b:
                score += 4 ** a.bit_count()
            elif b and not a:
                score -= 4 ** b.bit_count()
        return score

    def search(player, opponent, remaining, alpha, beta):
        occupied = player | opponent
        if occupied.bit_count() == rows * columns:
            return 0, None
        if remaining == 0:
            return evaluate(player, opponent), None
        best_score, best_col = -2 * win_score, None
        for col in order:
            move = (occupied + bottom[col]) & masks[col]
            if not move:
                continue
            if won(player | move):
                return win_score + remaining, col
            reply, _ = search(opponent, player | move, remaining - 1, -beta, -alpha)
            score = -reply
            if score > best_score:
                best_score, best_col = score, col
            alpha = max(alpha, best_score)
            if alpha >= beta:
                break
        return best_score, best_col

    return search(own, other, depth, -2 * win_score, 2 * win_score)[1]


def agent(observation, configuration):
    """Kaggle calls this function for each turn."""
    return choose(observation.board, observation.mark, configuration.rows,
                  configuration.columns, configuration.inarow, depth=5)
