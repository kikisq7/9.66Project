"""
Fit the priors model's parameters (gamma, alpha, beta, T) to human moves by
maximum likelihood: minimize mean negative log-likelihood (NLL) per move.

Outer loop: gamma over a fixed grid.
Inner loop: alpha x beta grid, with T solved exactly for each pair (the NLL is
convex in 1/T, so a few Newton steps find the optimum), then a finer
alpha x beta pass around the best point.
The forced-move rule is not fit: an immediate win, or else an immediate block,
is required before the softmax. Moves that miss one are left out of the mean,
the same way the evaluator drops probability-0 moves.
Every parameter, gamma included, is chosen on the training games; the test
games are only scored.

Run:  python train_model.py
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

import model_with_priors as model
from gomoku_eval import SGFParser, _iter_game_transitions, _sgf_ruleset, iter_sgf_texts

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "gomoku" / "human"
SIZE = 15
CELLS = SIZE * SIZE
BLACK, WHITE = 1, -1
STANDARD_GOMOKU = {"FREESTYLE", "SWAP2"}

GAMMAS = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]
ALPHAS = np.round(np.arange(0.0, 1.0001, 0.05), 4)
BETAS = np.round(np.concatenate([[0.05], np.arange(0.1, 1.0001, 0.1)]), 4)


# ---------------------------------------------------------------- data

def load_games(seed, train_games, test_games):
    """Eligible games, shuffled with `seed`, split into disjoint train/test."""
    games = []
    for source, text in iter_sgf_texts(DATA):
        for number, nodes in enumerate(SGFParser(text).games(), start=1):
            if _sgf_ruleset(nodes[0]) in STANDARD_GOMOKU:
                games.append((f"{source} game {number}", nodes))
    if train_games + test_games > len(games):
        raise ValueError(
            f"Asked for {train_games} + {test_games} games; only {len(games)} are eligible"
        )
    random.Random(seed).shuffle(games)
    return games[:train_games], games[train_games:train_games + test_games]


def positions_from_games(games):
    """
    Every move but each game's first, as arrays:
    boards (N, 225) from the mover's view (1 = mover, -1 = opponent),
    last_moves (N, 2) of the mover's previous move or (-1, -1),
    observed (N,) flat index of the square played.
    """
    boards, last_moves, observed = [], [], []
    for name, nodes in games:
        previous = {}
        for index, (board, player, move) in enumerate(
            _iter_game_transitions(nodes, SIZE, 0, BLACK, WHITE, name)
        ):
            last = previous.get(player)
            previous[player] = move
            if index == 0:
                continue
            boards.append((board * player).reshape(-1))
            last_moves.append(last if last is not None else (-1, -1))
            observed.append(move[0] * SIZE + move[1])
    return (
        np.array(boards, dtype=np.int8),
        np.array(last_moves, dtype=np.int64),
        np.array(observed, dtype=np.int64),
    )


# ---------------------------------------------------------------- features

def window_incidence():
    """(windows, 225) 0/1 matrix: which squares each 5-cell window covers."""
    rows, cols = model._window_coordinates(SIZE)
    incidence = np.zeros((len(rows), CELLS), dtype=np.float64)
    np.put_along_axis(incidence, rows * SIZE + cols, 1.0, axis=1)
    return incidence


def local_mask(last_moves):
    """(N, 225): 1 inside the 5x5 square around the mover's last move, else 0.
    Positions with no previous move count as all-local (beta does not apply)."""
    r = np.arange(SIZE)
    row_ok = np.abs(r[None, :] - last_moves[:, :1]) <= model.LOCAL_RADIUS
    col_ok = np.abs(r[None, :] - last_moves[:, 1:]) <= model.LOCAL_RADIUS
    mask = (row_ok[:, :, None] & col_ok[:, None, :]).reshape(len(last_moves), CELLS)
    mask[last_moves[:, 0] < 0] = True
    return mask.astype(np.float64)


class Dataset:
    """Positions with everything that does not depend on the parameters cached."""

    def __init__(self, games, incidence):
        boards, last_moves, self.observed = positions_from_games(games)
        self.n = len(boards)
        self.legal = boards == 0
        self.local = local_mask(last_moves)
        self.incidence = incidence
        # Stones per window, for every position at once.
        self.own = (boards == 1).astype(np.float64) @ incidence.T
        self.opp = (boards == -1).astype(np.float64) @ incidence.T
        self.rows = np.arange(self.n)
        # Softmax support. Immediate wins, otherwise immediate blocks.
        self.support = model.forced_support(self.own, self.opp, self.legal, self.incidence)

    def threat_maps(self, gamma):
        """g_off, g_def (N, 225) for this gamma, same as model.score_components
        on empty squares (occupied squares are masked out later)."""
        off = np.where(self.opp == 0, (self.own + 1.0) ** gamma, 0.0)
        dfn = np.where(self.own == 0, (self.opp + 1.0) ** gamma, 0.0)
        scale = 1.0 / model.WINDOWS_PER_CELL
        return (off @ self.incidence) * scale, (dfn @ self.incidence) * scale


# ---------------------------------------------------------------- likelihood

def scores(g_off, g_def, local, alpha, beta):
    """s = alpha g_off + (1 - alpha) g_def, times beta outside the local square."""
    s = alpha * g_off + (1.0 - alpha) * g_def
    return s * (beta + (1.0 - beta) * local)


def nll_and_derivatives(s, legal, observed, rows, theta):
    """
    Mean NLL of observed moves under softmax(theta * s) over `legal` squares,
    with its first and second derivatives in theta = 1 / T.

    `legal` is the forced-move support, so a human move outside it has
    probability 0. Those moves are left out of the mean, matching the
    evaluator, and they do not enter the derivatives.
    """
    z = np.where(legal, theta * s, -np.inf)
    z_max = z.max(axis=1, keepdims=True)
    w = np.exp(z - z_max)
    total = w.sum(axis=1)
    p = w / total[:, None]
    s_legal = np.where(legal, s, 0.0)
    mean_s = (p * s_legal).sum(axis=1)
    var_s = (p * s_legal * s_legal).sum(axis=1) - mean_s ** 2
    s_obs = s[rows, observed]
    inside = legal[rows, observed]
    if not np.any(inside):
        return np.inf, 0.0, 1e-12
    nll = (np.log(total) + z_max[:, 0] - theta * s_obs)[inside].mean()
    return nll, (mean_s - s_obs)[inside].mean(), max(var_s[inside].mean(), 1e-12)


def best_theta(s, data, theta, tol=1e-7, max_steps=30):
    """Newton's method on the convex NLL(theta); returns (nll, theta)."""
    nll, grad, hess = nll_and_derivatives(s, data.support, data.observed, data.rows, theta)
    for _ in range(max_steps):
        step = grad / hess
        new_theta = theta - step
        while new_theta <= 0:          # stay in T > 0
            step /= 2
            new_theta = theta - step
        new_nll, new_grad, new_hess = nll_and_derivatives(
            s, data.support, data.observed, data.rows, new_theta
        )
        if new_nll > nll:              # damp an overshoot
            step /= 2
            new_theta = theta - step
            new_nll, new_grad, new_hess = nll_and_derivatives(
                s, data.support, data.observed, data.rows, new_theta
            )
        theta, nll, grad, hess = new_theta, new_nll, new_grad, new_hess
        if abs(grad) < tol:
            break
    return nll, theta


def nll_at(data, maps, alpha, beta, T):
    s = scores(*maps, data.local, alpha, beta)
    return nll_and_derivatives(s, data.support, data.observed, data.rows, 1.0 / T)[0]


# ---------------------------------------------------------------- search

def grid_search(data, maps, alphas, betas, theta_start, record=None):
    """
    Best (nll, alpha, beta, theta) over the grid, T solved for each pair.
    If `record` is a dict, it gets the whole surface: train NLL and fitted T
    for every (beta, alpha) cell, rows = betas, columns = alphas.
    """
    best = (np.inf, None, None, None)
    nll_grid = np.zeros((len(betas), len(alphas)))
    T_grid = np.zeros((len(betas), len(alphas)))
    for row, beta in enumerate(betas):
        theta = theta_start
        for col, alpha in enumerate(alphas):
            s = scores(*maps, data.local, alpha, beta)
            nll, theta = best_theta(s, data, theta)
            nll_grid[row, col], T_grid[row, col] = nll, 1.0 / theta
            if nll < best[0]:
                best = (nll, float(alpha), float(beta), float(theta))
    if record is not None:
        record.update(
            alphas=[float(a) for a in alphas],
            betas=[float(b) for b in betas],
            train_nll=np.round(nll_grid, 6).tolist(),
            T=np.round(T_grid, 6).tolist(),
        )
    return best


def fit_gamma(train, gamma, theta_start):
    maps = train.threat_maps(gamma)
    grid = {}
    nll, alpha, beta, theta = grid_search(train, maps, ALPHAS, BETAS, theta_start, grid)
    fine_alphas = np.clip(np.round(np.arange(alpha - 0.05, alpha + 0.0501, 0.01), 4), 0.0, 1.0)
    fine_betas = np.clip(np.round(np.arange(beta - 0.1, beta + 0.1001, 0.02), 4), 0.01, 1.0)
    fine = grid_search(train, maps, np.unique(fine_alphas), np.unique(fine_betas), theta)
    if fine[0] < nll:
        nll, alpha, beta, theta = fine
    return {"gamma": gamma, "alpha": alpha, "beta": beta, "T": 1.0 / theta,
            "train_nll": float(nll), "grid": grid}


def temperature_curve(train, test, fit, train_maps, test_maps, points=41, span=8.0):
    """Train and test NLL against T (log-spaced, T*/span to T*·span), with
    gamma, alpha and beta held at their fitted values."""
    temperatures = fit["T"] * np.logspace(-np.log10(span), np.log10(span), points)
    return {
        "T": [float(T) for T in temperatures],
        "train_nll": [float(nll_at(train, train_maps, fit["alpha"], fit["beta"], T))
                      for T in temperatures],
        "test_nll": [float(nll_at(test, test_maps, fit["alpha"], fit["beta"], T))
                     for T in temperatures],
    }


def check_against_model(data, games, params, limit=2000):
    """
    NLL on the first `limit` moves of `data`, two ways: the cached fast path
    used for fitting, and model_with_priors.predict_next_move itself.
    """
    boards, last_moves, observed = positions_from_games(games)
    count = min(limit, len(boards))
    slow = np.empty(count)
    for index, (board, last, move) in enumerate(
        zip(boards[:count], last_moves[:count], observed[:count])
    ):
        p = model.predict_next_move(
            board.reshape(SIZE, SIZE), None if last[0] < 0 else (int(last[0]), int(last[1])),
            params["alpha"], params["beta"], params["T"], gamma=params["gamma"],
        )
        probability = p.reshape(-1)[move]
        slow[index] = -np.log(probability) if probability > 0 else np.inf
    g_off, g_def = data.threat_maps(params["gamma"])
    s = scores(g_off[:count], g_def[:count], data.local[:count], params["alpha"], params["beta"])
    support = data.support[:count]
    inside = support[np.arange(count), observed[:count]]
    if not np.array_equal(inside, np.isfinite(slow)):
        raise RuntimeError("forced-move support disagrees with predict_next_move")
    fast = nll_and_derivatives(
        s, support, observed[:count], np.arange(count), 1.0 / params["T"]
    )[0]
    finite = slow[inside]
    return fast, float(finite.mean()) if inside.any() else np.inf, count


# ---------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description="Fit gamma, alpha, beta, T by maximum likelihood")
    parser.add_argument("--train_games", type=int, default=500)
    parser.add_argument("--test_games", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gammas", type=float, nargs="+", default=GAMMAS)
    parser.add_argument("--out", default=str(ROOT / "train_results.json"))
    args = parser.parse_args()

    start = time.perf_counter()
    train_games, test_games = load_games(args.seed, args.train_games, args.test_games)
    incidence = window_incidence()
    train = Dataset(train_games, incidence)
    test = Dataset(test_games, incidence)
    def excluded(data):
        return int((~data.support[np.arange(data.n), data.observed]).sum())

    print(f"Train: {len(train_games)} games, {train.n} moves   "
          f"Test: {len(test_games)} games, {test.n} moves   "
          f"(loaded in {time.perf_counter() - start:.1f}s)")
    print(f"Forced-rule exclusions (missed win or block): "
          f"train {excluded(train)}, test {excluded(test)}\n")

    header = f"{'gamma':>6} {'alpha':>6} {'beta':>6} {'T':>9} {'train NLL':>10} {'test NLL':>9} {'time':>6}"
    print(header)
    print("-" * len(header))
    results, theta = [], 1.0
    for gamma in args.gammas:
        t0 = time.perf_counter()
        fit = fit_gamma(train, gamma, theta)
        theta = 1.0 / fit["T"]
        train_maps, test_maps = train.threat_maps(gamma), test.threat_maps(gamma)
        fit["test_nll"] = float(nll_at(test, test_maps, fit["alpha"], fit["beta"], fit["T"]))
        fit["T_curve"] = temperature_curve(train, test, fit, train_maps, test_maps)
        fit["seconds"] = round(time.perf_counter() - t0, 1)
        results.append(fit)
        print(f"{gamma:>6g} {fit['alpha']:>6.2f} {fit['beta']:>6.2f} {fit['T']:>9.4g} "
              f"{fit['train_nll']:>10.4f} {fit['test_nll']:>9.4f} {fit['seconds']:>5.1f}s")

    best = min(results, key=lambda fit: fit["train_nll"])
    fast_nll, model_nll, checked = check_against_model(test, test_games, best)
    print(f"\nBest on training NLL: gamma={best['gamma']:g}, alpha={best['alpha']:.2f}, "
          f"beta={best['beta']:.2f}, T={best['T']:.4g}")
    print(f"  train NLL {best['train_nll']:.4f}, test NLL {best['test_nll']:.4f}")
    print(f"  check on the first {checked} test moves: fast path NLL {fast_nll:.6f}, "
          f"model_with_priors NLL {model_nll:.6f}")
    print("\nView it:")
    print(f"  python gomoku_game_visualizer.py --model_type priors --gamma {best['gamma']:g} "
          f"--alpha {best['alpha']:.2f} --beta {best['beta']:.2f} --T {best['T']:.4g}")

    Path(args.out).write_text(json.dumps({
        "seed": args.seed,
        "train_games": len(train_games), "train_moves": train.n,
        "test_games": len(test_games), "test_moves": test.n,
        "selected_by": "train_nll",
        "best": {key: value for key, value in best.items() if key not in ("grid", "T_curve")},
        "per_gamma": results,
    }, indent=2))
    print(f"\nSaved {args.out}  (total {time.perf_counter() - start:.0f}s)")


if __name__ == "__main__":
    main()
