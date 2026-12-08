"""
Fit the priors model's parameters w = (alpha, beta, gamma, T) by computing
their posterior on a grid:

    p(w | D) = p(D | w) p(w) / p(D)

log p(D | w) is the TOTAL log-probability of every scored human move in the
training games. Each move's probability is the priors model's (threat maps,
score, temperature, forced-move rule, softmax) mixed with a lapse:
    P = (1 - eps) * P_model + eps / (number of empty squares),  eps = 0.01,
so no move has probability 0 and none is left out.
p(w) is uniform over the grid points, and p(D) is the sum over the grid.
After each round the grid is rebuilt around each parameter's 95% credible
interval and the posterior is recomputed.

Training games exclude the visualizer's evaluation subset, so its metrics
stay held out. The posterior-mean parameters are written to
train_results.json as "best"; train_model.py's fit is kept under "ml_fit",
and that is what the visualizer's --best flag uses.

Run:  python train_posterior.py --estimate    # time 20 games, write nothing
      python train_posterior.py
"""
import argparse
import itertools
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np

from gomoku_eval import SGFParser, _sgf_ruleset, iter_sgf_texts
from gomoku_game_visualizer import EVAL_GAMES, EVAL_SEED
from train_model import CELLS, DATA, ROOT, STANDARD_GOMOKU, Dataset, window_incidence

EPS = 0.01          # lapse rate
TRAIN_SEED = 1
ESTIMATE_GAMES = 20
NAMES = ("alpha", "beta", "gamma", "T")   # axis order of every 4D array
# name: (low, high, points, log-spaced, lowest valid value, highest valid value)
GRID = {
    "alpha": (0.0, 1.0, 11, False, 0.0, 1.0),
    "beta": (0.1, 1.0, 10, False, 0.01, 1.0),
    "gamma": (0.5, 4.0, 8, True, 0.0, np.inf),
    "T": (0.05, 2.0, 12, True, 0.0, np.inf),
}


def spaced(low, high, points, log):
    return np.geomspace(low, high, points) if log else np.linspace(low, high, points)


# ---------------------------------------------------------------- data

def split_games(n_train):
    """(training games, held-out games). Held-out is the subset
    evaluate_sgf_directory samples for the visualizer: same game order, same
    ruleset filter, same seed. Training is drawn from the rest."""
    games = []
    for source, text in iter_sgf_texts(DATA):
        for number, nodes in enumerate(SGFParser(text).games(), start=1):
            if _sgf_ruleset(nodes[0]) in STANDARD_GOMOKU:
                games.append((f"{source} game {number}", nodes))
    held_out = set(random.Random(EVAL_SEED).sample(range(len(games)), EVAL_GAMES))
    rest = [game for index, game in enumerate(games) if index not in held_out]
    if n_train > len(rest):
        raise ValueError(f"Asked for {n_train} training games; only {len(rest)} are left")
    return (random.Random(TRAIN_SEED).sample(rest, n_train),
            [games[index] for index in sorted(held_out)])


# ---------------------------------------------------------------- likelihood

def log_likelihood(data, grids, chunk_mb=64):
    """Total log p(D | w) at every grid point, shape (alpha, beta, gamma, T).

    The window stone counts, forced-move support and local mask are cached in
    `data`; each gamma only applies the power. All (alpha, beta, T)
    combinations are then scored together, a chunk of positions at a time.
    """
    alphas, betas, gammas, temperatures = (np.asarray(grids[name], float) for name in NAMES)
    a = alphas[:, None, None, None]
    b = betas[None, :, None, None]
    theta = (1.0 / temperatures)[:, None, None, None]
    log_lapse = np.log(EPS / data.legal.sum(axis=1))
    per_position = len(alphas) * len(betas) * len(temperatures) * CELLS * 8
    chunk = max(1, int(chunk_mb * 2 ** 20 // per_position))
    total = np.zeros((len(alphas), len(betas), len(gammas), len(temperatures)))
    for g, gamma in enumerate(gammas):
        g_off, g_def = data.threat_maps(gamma)
        for start in range(0, data.n, chunk):
            rows = slice(start, start + chunk)
            local = data.local[rows]
            s = (a * g_off[rows] + (1 - a) * g_def[rows]) * (b + (1 - b) * local)
            s = np.where(data.support[rows], s, -np.inf)       # (alpha, beta, n, cells)
            s -= s.max(axis=-1, keepdims=True)                 # stable log-softmax
            played = s[:, :, np.arange(s.shape[2]), data.observed[rows]]
            z = theta[..., None] * s                           # (T, alpha, beta, n, cells)
            np.exp(z, out=z)
            log_model = theta * played - np.log(z.sum(axis=-1))
            log_p = np.logaddexp(np.log1p(-EPS) + log_model, log_lapse[rows])
            total[:, :, g, :] += log_p.sum(axis=-1).transpose(1, 2, 0)
    return total


# ---------------------------------------------------------------- posterior

def posterior(log_lik):
    """(p(w | D) on the grid, log p(D)) under a prior uniform over grid points."""
    joint = log_lik - np.log(log_lik.size)                     # + log p(w)
    peak = joint.max()
    log_evidence = peak + np.log(np.exp(joint - peak).sum())   # log-sum-exp
    return np.exp(joint - log_evidence), log_evidence


def summarize(post, grids):
    """Per parameter: posterior mean, 95% credible interval (from the 1D
    marginal, with the grid indices of its ends) and the joint MAP value."""
    peak = np.unravel_index(post.argmax(), post.shape)
    summary = {}
    for axis, name in enumerate(NAMES):
        values = grids[name]
        marginal = post.sum(axis=tuple(i for i in range(4) if i != axis))
        cdf = np.cumsum(marginal)
        low = min(int(np.searchsorted(cdf, 0.025)), len(values) - 1)
        high = min(int(np.searchsorted(cdf, 0.975)), len(values) - 1)
        summary[name] = {
            "mean": float(marginal @ values),
            "ci95": [float(values[low]), float(values[high])],
            "map": float(values[peak[axis]]),
            "ci_index": (low, high),
        }
    return summary


def refine(grids, summary):
    """New grid per parameter: its 95% interval, one grid step wider on each
    side, clipped to the valid range, same point count and spacing."""
    new = {}
    for name in NAMES:
        _, _, points, log, valid_low, valid_high = GRID[name]
        values = np.log(grids[name]) if log else grids[name]
        step = values[1] - values[0]
        low_index, high_index = summary[name]["ci_index"]
        low, high = values[low_index] - step, values[high_index] + step
        if log:
            low, high = np.exp(low), np.exp(high)
        new[name] = spaced(max(low, valid_low), min(high, valid_high), points, log)
    return new


def warn_at_edges(grids, summary, initial):
    """Flag a 95% interval that reaches an end of the grid where the parameter
    could still go further. On the initial grid the range should be widened;
    on a refined grid the interval is cut short."""
    for name in NAMES:
        values, (valid_low, valid_high) = grids[name], GRID[name][4:]
        low_index, high_index = summary[name]["ci_index"]
        for at_edge, edge, side in (
            (low_index == 0 and values[0] > valid_low, values[0], "low"),
            (high_index == len(values) - 1 and values[-1] < valid_high, values[-1], "high"),
        ):
            if at_edge and initial:
                print(f"  WARNING: {name} has posterior mass at the {side} edge of the "
                      f"initial grid ({edge:.4g}); widen its range")
            elif at_edge:
                print(f"  note: {name}'s 95% interval reaches the {side} edge of this "
                      f"refined grid ({edge:.4g})")


def fit(data, refine_rounds):
    """Run round 0 and the refinements; returns the final round's
    (grids, log-likelihood, posterior, log p(D), summary) and all summaries."""
    grids = {name: spaced(*GRID[name][:4]) for name in NAMES}
    history = []
    for round_index in range(refine_rounds + 1):
        t0 = time.perf_counter()
        log_lik = log_likelihood(data, grids)
        post, log_evidence = posterior(log_lik)
        summary = summarize(post, grids)
        print(f"\nRound {round_index}: log p(D) = {log_evidence:.3f}   "
              f"(posterior sums to {post.sum():.6f}, {time.perf_counter() - t0:.1f}s)")
        for name in NAMES:
            s = summary[name]
            print(f"  {name:>5}: grid {grids[name][0]:.4g} to {grids[name][-1]:.4g}   "
                  f"mean {s['mean']:.4g}   95% CI [{s['ci95'][0]:.4g}, {s['ci95'][1]:.4g}]   "
                  f"MAP {s['map']:.4g}")
        warn_at_edges(grids, summary, initial=round_index == 0)
        history.append({
            "log_evidence": float(log_evidence),
            "grid": {name: grids[name].tolist() for name in NAMES},
            **{key: {name: summary[name][key] for name in NAMES}
               for key in ("mean", "ci95", "map")},
        })
        if round_index < refine_rounds:
            grids = refine(grids, summary)
    return grids, log_lik, post, log_evidence, history


# ---------------------------------------------------------------- main

def mean_nll(data, params):
    """Mean -log P per move (lapse included, every move counted) at one w."""
    point = {name: np.array([params[name]]) for name in NAMES}
    return float(-log_likelihood(data, point).item() / data.n)


def main():
    parser = argparse.ArgumentParser(description="Grid posterior over alpha, beta, gamma, T")
    parser.add_argument("--n_train", type=int, default=500, help="training games")
    parser.add_argument("--refine_rounds", type=int, default=2)
    parser.add_argument("--out_dir", default=str(ROOT), help="where the outputs are written")
    parser.add_argument(
        "--estimate", action="store_true",
        help=f"fit {ESTIMATE_GAMES} games only, print the time and an estimate "
             "for the full job, and write nothing",
    )
    args = parser.parse_args()

    start = time.perf_counter()
    train_games, held_out_games = split_games(args.n_train)
    incidence = window_incidence()
    train = Dataset(train_games, incidence)
    print(f"Train: {len(train_games)} games, {train.n} moves "
          f"(seed {TRAIN_SEED}, outside the visualizer's {len(held_out_games)}-game "
          f"evaluation subset)   loaded in {time.perf_counter() - start:.1f}s")

    if args.estimate:
        small = Dataset(train_games[:ESTIMATE_GAMES], incidence)
        print(f"Timing run on {min(ESTIMATE_GAMES, len(train_games))} games, {small.n} moves")
        t0 = time.perf_counter()
        fit(small, args.refine_rounds)
        elapsed = time.perf_counter() - t0
        estimate = elapsed * train.n / small.n
        print(f"\nElapsed: {elapsed:.1f}s for {small.n} moves, {args.refine_rounds + 1} rounds")
        print(f"Estimated full job ({len(train_games)} games, {train.n} moves): "
              f"{estimate:.0f}s = {estimate / 60:.1f} min")
        print("Nothing was written.")
        return

    t0 = time.perf_counter()
    grids, log_lik, post, log_evidence, history = fit(train, args.refine_rounds)
    seconds = time.perf_counter() - t0
    final = history[-1]

    held_out = Dataset(held_out_games, incidence)
    best = dict(final["mean"])
    best["train_nll"] = mean_nll(train, best)
    best["test_nll"] = mean_nll(held_out, best)
    best["seconds"] = round(seconds, 1)
    print(f"\nPosterior mean: alpha={best['alpha']:.4g}, beta={best['beta']:.4g}, "
          f"gamma={best['gamma']:.4g}, T={best['T']:.4g}")
    print(f"  mean NLL per move with the lapse: train {best['train_nll']:.4f}, "
          f"held-out {best['test_nll']:.4f} ({held_out.n} moves)")

    out_dir = Path(args.out_dir)
    results_path = out_dir / "train_results.json"
    old = {}
    if results_path.exists():
        old = json.loads(results_path.read_text())
        shutil.copy(results_path, out_dir / "train_results.backup.json")
        print(f"\nBacked up {results_path.name} to train_results.backup.json")
    # The maximum-likelihood charts keep working: train_model.py's per-gamma
    # fits are carried over, with the header fields that describe them.
    ml_fit = old.get("ml_fit") or {
        key: old[key] for key in ("seed", "train_games", "train_moves", "test_games",
                                  "test_moves", "selected_by", "best") if key in old
    }
    pairs = list(itertools.combinations(range(4), 2))
    results_path.write_text(json.dumps({
        "seed": TRAIN_SEED,
        "train_games": len(train_games), "train_moves": train.n,
        "test_games": len(held_out_games), "test_moves": held_out.n,
        "selected_by": "posterior_mean",
        "best": best,
        "per_gamma": old.get("per_gamma", []),
        "ml_fit": ml_fit,
        "posterior": {
            "eps": EPS,
            "train_games": len(train_games), "train_moves": train.n,
            "eval_seed": EVAL_SEED,
            "log_evidence": final["log_evidence"],
            "mean": final["mean"], "map": final["map"], "ci95": final["ci95"],
            "grid": final["grid"],
            # 2D marginals of the final round; marginals["alpha-beta"][i][j]
            # is p(alpha_i, beta_j | D), summed over the other two parameters.
            "marginals": {
                f"{NAMES[i]}-{NAMES[j]}":
                    post.sum(axis=tuple(k for k in range(4) if k not in (i, j))).tolist()
                for i, j in pairs
            },
            "rounds": history,
        },
    }, indent=2))
    np.savez(
        out_dir / "posterior_grid.npz",
        log_likelihood=log_lik, log_evidence=log_evidence,
        **{name: grids[name] for name in NAMES},
    )
    print(f"Saved {results_path} and {out_dir / 'posterior_grid.npz'}  "
          f"(total {time.perf_counter() - start:.0f}s)")
    print("View it:  python gomoku_game_visualizer.py --model_type priors "
          f"--alpha {best['alpha']:.3g} --beta {best['beta']:.3g} "
          f"--gamma {best['gamma']:.3g} --T {best['T']:.3g}")
    print("Results page: http://localhost:8000/gomoku_posterior.html")


if __name__ == "__main__":
    main()
