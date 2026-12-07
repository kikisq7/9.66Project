# model with priors
import numpy as np

BOARD_SIZE = 15
EMPTY, BLACK, WHITE = 0, 1, -1
PIECE_NAMES = {BLACK: "Black", WHITE: "White"}

# Score moves
LINE = 5
WINDOWS_PER_CELL = 4 * LINE  # 4 directions x 5 offsets
LOCAL_RADIUS = 2  # 5x5 area centered on the player's previous move
# Temperature schedule: [starting T, final T, moves taken to get there]
DEFAULT_T_SCHEDULE = [1.25, 0.5, 20]
# Exponent on (k + 1) in each window's score; 2 = squared
DEFAULT_GAMMA = 2.0

# One line per prior, shown at the top of the visualizer. Add new priors here
# (and pass their values through configure_model) and the page lists them too.
PRIOR_DESCRIPTIONS = {
    "forced": "Immediate wins and blocks, on. If a square completes five for the "
              "side to move, only those squares can be played. Otherwise, if the "
              "opponent can complete five, only the blocking squares can be played. "
              "When several squares qualify, the score below ranks them.",
    "alpha": "Aggression, 0 to 1. 1 = only extends its own lines, "
             "0 = only blocks the opponent, 0.5 = weighs both equally.",
    "beta": "Locality, 0 to 1. Weight on moves outside the 5x5 square around the "
            "player's own last move. 1 = no local preference; smaller = stays "
            "closer to its last move.",
    "gamma": "Line exponent, above 0. Each open line scores (stones + 1)^gamma. "
             "Larger = longer lines (threes, fours) dominate; 1 = linear in "
             "stone count; 2 = squared.",
    "T": "Temperature, above 0. Larger = more random play; "
         "near 0 = almost always the top-scoring move.",
    "T_schedule": "Temperature schedule [start T, end T, moves], off by default. "
                  "When on it replaces T: T falls linearly from start T to end T "
                  "over the first `moves` stones played, then stays at end T.",
}
_WINDOW_COORDINATES = {}


def _window_coordinates(size, length=LINE):
    key = (size, length)
    if key not in _WINDOW_COORDINATES:
        step = np.arange(length)
        bundles = []
        row_starts = np.arange(size)
        col_starts = np.arange(size - length + 1)
        bundles.append((row_starts, col_starts, np.zeros(length, dtype=int), step))
        bundles.append((col_starts, row_starts, step, np.zeros(length, dtype=int)))
        diag_starts = np.arange(size - length + 1)
        bundles.append((diag_starts, diag_starts, step, step))
        bundles.append((diag_starts, np.arange(length - 1, size), step, -step))

        rows, cols = [], []
        for row0, col0, row_step, col_step in bundles:
            rr = row0[:, None, None] + row_step
            cc = col0[None, :, None] + col_step
            rows.append(np.broadcast_to(rr, (len(row0), len(col0), length)).reshape(-1, length))
            cols.append(np.broadcast_to(cc, (len(row0), len(col0), length)).reshape(-1, length))
        _WINDOW_COORDINATES[key] = (
            np.concatenate(rows).copy(),
            np.concatenate(cols).copy(),
        )
    return _WINDOW_COORDINATES[key]


def forced_move_mask(board):
    """Squares the forced-move rule allows, from the current player's view.

    A square wins when a 5-cell window through it holds four of the current
    player's stones and nothing else. A square blocks when a window through it
    holds four opponent stones and nothing else. Winning squares replace the
    legal set when any exist; otherwise blocking squares do; otherwise every
    empty square is allowed.
    """
    board = np.asarray(board)
    rows, cols = _window_coordinates(board.shape[0])
    values = board[rows, cols]
    own_count = np.count_nonzero(values == 1, axis=1)
    opponent_count = np.count_nonzero(values == -1, axis=1)
    empty = values == EMPTY
    def cells(count, other):
        chosen = np.zeros(board.shape, dtype=bool)
        windows = (count == LINE - 1) & (other == 0)
        if np.any(windows):
            chosen[rows[windows][empty[windows]], cols[windows][empty[windows]]] = True
        return chosen

    winning = cells(own_count, opponent_count)
    if winning.any():
        return winning
    blocking = cells(opponent_count, own_count)
    if blocking.any():
        return blocking
    return board == EMPTY


def forced_support(own, opp, legal, incidence):
    """Batch form of forced_move_mask, for the training cache.

    own, opp: (positions, windows) stone counts. legal: (positions, cells).
    incidence: (windows, cells). Returns a boolean support of the same shape
    as legal.
    """
    win = ((own == LINE - 1) & (opp == 0)).astype(np.float64) @ incidence > 0
    block = ((opp == LINE - 1) & (own == 0)).astype(np.float64) @ incidence > 0
    win &= legal
    block &= legal
    has_win = win.any(axis=1)
    has_block = block.any(axis=1) & ~has_win
    support = legal.copy()
    support[has_win] = win[has_win]
    support[has_block] = block[has_block]
    return support


def score_components(board, gamma=DEFAULT_GAMMA):
    """
    Threat/opportunity map g(board) -> n x n x 2, from the current player's view
    (1 = current player, 0 = empty, -1 = opponent).

    Channel 0 (offense): every live 5-window through an empty cell (no opponent
    stone) adds (k + 1)^gamma, k = current-player stones in the window.
    Channel 1 (defense): same with roles swapped.
    Both are divided by 20, the most windows a cell can sit in. Occupied cells are 0.
    """
    board = np.asarray(board)
    g = np.zeros(board.shape + (2,), dtype=float)
    rows, cols = _window_coordinates(board.shape[0])
    values = board[rows, cols]
    own_count = np.count_nonzero(values == 1, axis=1)
    opponent_count = np.count_nonzero(values == -1, axis=1)
    empty = values == EMPTY

    own_line = np.where(opponent_count == 0, (own_count + 1.0) ** gamma, 0.0)
    opponent_line = np.where(own_count == 0, (opponent_count + 1.0) ** gamma, 0.0)
    np.add.at(g[:, :, 0], (rows, cols), np.where(empty, own_line[:, None], 0))
    np.add.at(g[:, :, 1], (rows, cols), np.where(empty, opponent_line[:, None], 0))
    return g / WINDOWS_PER_CELL


def score_map(board, last_move, alpha, beta, T, gamma=DEFAULT_GAMMA):
    """Score map f(board) -> n x n: aggression mix, locality discount, temperature."""
    board = np.asarray(board)
    g = score_components(board, gamma)
    scores = alpha * g[:, :, 0] + (1 - alpha) * g[:, :, 1]
    if last_move is not None:
        row, col = last_move
        size = board.shape[0]
        local = np.zeros(board.shape, dtype=bool)
        local[
            max(0, row - LOCAL_RADIUS):min(size, row + LOCAL_RADIUS + 1),
            max(0, col - LOCAL_RADIUS):min(size, col + LOCAL_RADIUS + 1),
        ] = True
        scores = np.where(local, scores, beta * scores)
    return scores / T


def scheduled_temperature(board, T_schedule):
    """
    Temperature for this position under T_schedule = [T_start, T_end, moves].

    T falls linearly from T_start on the empty board to T_end once `moves`
    stones (both colors) have been played, and stays at T_end after that.
    """
    if len(T_schedule) != 3:
        raise ValueError("T_schedule must be [T_start, T_end, moves]")
    T_start, T_end, moves = T_schedule
    if not (T_start > 0 and T_end > 0):
        raise ValueError("T_schedule temperatures must be positive")
    if not moves > 0:
        raise ValueError("T_schedule moves must be positive")
    progress = min(np.count_nonzero(board) / moves, 1.0)
    return T_start + (T_end - T_start) * progress


def predict_next_move(
    board, last_move, alpha, beta, T, T_schedule=None, gamma=DEFAULT_GAMMA
):
    """
    Probability of each cell being the current player's next move.

    board: n x n, 1 = current player, 0 = empty, -1 = opponent.
    last_move: (row, col) of the current player's previous move, or None.
    alpha: aggression, 1 = purely offensive, 0 = purely defensive.
    beta: locality, weight on moves outside the 5x5 area around last_move.
    T: temperature, larger = more random.
    T_schedule: optional [T_start, T_end, moves]; when given, T is ignored and
        the temperature comes from scheduled_temperature. Off by default.
    gamma: line exponent; each open window scores (k + 1)^gamma. Default 2.
    An immediate win is taken, and otherwise an immediate loss is blocked,
    before the softmax. Several such squares are ranked by the score.
    Returns an n x n array summing to 1, with 0 on occupied cells and on
    empty cells the forced-move rule rules out.
    """
    board = np.asarray(board)
    if T_schedule is not None:
        T = scheduled_temperature(board, T_schedule)
    if board.ndim != 2 or board.shape[0] != board.shape[1]:
        raise ValueError("board must be a square n x n array")
    if board.shape[0] < LINE:
        raise ValueError(f"board must be at least {LINE}x{LINE}")
    if not np.all(np.isin(board, (-1, EMPTY, 1))):
        raise ValueError("board entries must be -1, 0, or 1")
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    if not 0 < beta <= 1:
        raise ValueError("beta must be in (0, 1]")
    if not T > 0:
        raise ValueError("T must be positive")
    if not gamma > 0:
        raise ValueError("gamma must be positive")
    if last_move is not None:
        row, col = last_move
        if not (0 <= row < board.shape[0] and 0 <= col < board.shape[1]):
            raise ValueError(f"last_move {last_move} is off the board")
    if not np.any(board == EMPTY):
        raise ValueError("board has no empty cells")

    allowed = forced_move_mask(board)
    f = np.where(allowed, score_map(board, last_move, alpha, beta, T, gamma), -np.inf)
    weights = np.exp(f - f.max())
    return weights / weights.sum()


def move_probabilities(
    board, player, last_move=None, alpha=0.5, beta=1.0, T=1.0, T_schedule=None,
    gamma=DEFAULT_GAMMA,
):
    """
    Same input and output format as the base model, for the evaluation and
    visualization files: board holds BLACK/WHITE stones, player is the side to move.
    """
    board = np.asarray(board)
    if player not in (BLACK, WHITE):
        raise ValueError("player must be BLACK (1) or WHITE (-1)")
    if not np.any(board == EMPTY):
        return {}
    probabilities = predict_next_move(
        board * player, last_move, alpha, beta, T, T_schedule, gamma
    )
    return {
        (int(row), int(col)): float(probabilities[row, col])
        for row, col in np.argwhere(board == EMPTY)
    }
