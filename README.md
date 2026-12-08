# Predicting human Gomoku moves

Two models give a probability for every legal next move on a 15×15 Gomoku board (five in a row wins). Both are scored against human games from Gomoku Party (CC0).

| File | Contents |
|---|---|
| `gomoku_base_model.ipynb` | Base model, plots, data download and full evaluation |
| `model_with_priors.py` | Priors model |
| `gomoku_eval.py` | SGF parsing, data download, evaluation metrics |
| `gomoku_game_visualizer.py` / `.html` | Local web viewer for either model |
| `gomoku_posterior.html` | Viewer page for `train_posterior.py`'s results |
| `data/gomoku/human/` | Monthly game archives (`.sgf.gz`) |

## Running

Use the project's virtual environment; the system Python has no numpy.

```bash
source .venv/bin/activate
```

**Visualizer:** starts a server and opens http://localhost:8000/gomoku_game_visualizer.html. Stop it with Ctrl+C.

```bash
python gomoku_game_visualizer.py --model_type base
python gomoku_game_visualizer.py --model_type priors --alpha 0.5 --beta 1.0 --T 0.25
python gomoku_game_visualizer.py --model_type priors --gamma 3
python gomoku_game_visualizer.py --best                                       # fitted parameters from train_results.json
python gomoku_game_visualizer.py --model_type priors --T_schedule            # default 1.25 0.5 20
python gomoku_game_visualizer.py --model_type priors --T_schedule 0.5 0.2 20
```

| Flag | Default | Meaning |
|---|---|---|
| `--model_type` | `base` | `base` or `priors` |
| `--best` | off | Priors model with `train_model.py`'s best alpha, beta, gamma and T from `train_results.json`, even after `train_posterior.py` has run; any of those flags given as well overrides its value |
| `--alpha`, `--beta`, `--T`, `--gamma` | 0.5, 1.0, 0.25, 2 | Priors model parameters (below) |
| `--T_schedule [T_start T_end moves]` | off | Turns on the temperature schedule, replacing `--T` |
| `--eval_games` | 500 | Games sampled for the metrics; 0 = all |
| `--seed` | 0 | Seed for the metric sample and for the 10 games in the viewer's dropdown |
| `--port` | 8000 | Server port |

The page lists the model and its parameter values, the metrics, a scatter plot of each player's rating against the model's mean NLL on that player's moves (one dot per side per rated game; players listed at exactly 1200, a placeholder most unrated players carry, are left out), with the least-squares line `NLL = intercept + slope × rating` and its R², a "Training results" section (when `train_results.json` exists, from `python train_model.py`) with NLL against gamma, NLL heatmaps over gamma × alpha and alpha × beta, and NLL against T, and 10 fixed games to step through. Each empty square is coloured by model probability, with the scale running from 0 to the position's highest probability. A white dot marks the model's top pick and a cyan ring marks the move the human played.

**Posterior fit:** `train_posterior.py` computes the posterior over (alpha, beta, gamma, T) on a grid, refines the grid around each parameter's 95% credible interval, and writes the posterior-mean values to `train_results.json` (`--best` still uses `train_model.py`'s fit; the posterior page shows the command for viewing the posterior mean). The previous file is copied to `train_results.backup.json`, and its `train_model.py` results are carried over, so the main page's "Training results" section still shows them. The posterior results (parameter table, log p(D) for each round, and 2D marginal heatmaps) are on a separate page, http://localhost:8000/gomoku_posterior.html, reached with the button in that section. It also writes `posterior_grid.npz` (final-round log-likelihood array, grid values, log p(D)). Training games are drawn from outside the visualizer's 500-game evaluation subset.

```bash
python train_posterior.py --estimate    # times 20 games, prints an estimate for the full job, writes nothing
python train_posterior.py               # --n_train 500 --refine_rounds 2
```

**Notebook:** running `gomoku_base_model.ipynb` top to bottom downloads any missing archives and evaluates the base model on all games.

**From Python:**

```python
from model_with_priors import predict_next_move
p = predict_next_move(board, last_move, alpha=0.5, beta=1.0, T=0.25, gamma=2.0)  # n×n array, sums to 1
```

## Base model

The base model has no parameters and ignores move history. For an empty square (i, j), take every 5-cell window (horizontal, vertical, both diagonals) that contains it and fits on the board, up to 20 windows. Let k_own and k_opp be the current player's and the opponent's stones in a window.

```
score(i, j) = Σ over windows through (i, j) of:   k_own  if k_opp = 0
                                                   k_opp  if k_own = 0
                                                   0      otherwise
P(i, j)     = score(i, j) / Σ score over empty squares
```

If every score is 0 (e.g. an empty board), all empty squares get equal probability. Occupied squares have probability 0.

## Priors model

The board is read from the mover's point of view: 1 = current player, −1 = opponent, 0 = empty. `last_move` is the current player's own previous move, or None.

**Step 1, threat map g.** For each empty square, over the same windows as above:

```
g_off(i, j) = (1/20) Σ (k_own + 1)^γ   over windows with no opponent stone
g_def(i, j) = (1/20) Σ (k_opp + 1)^γ   over windows with no current-player stone
```

**Step 2, score.**

```
s(i, j) = α · g_off(i, j) + (1 − α) · g_def(i, j)
s(i, j) ← β · s(i, j)   if last_move = (r, c) and (|i − r| > 2 or |j − c| > 2)
f(i, j) = s(i, j) / T
```

**Step 3, forced moves.** A square wins if a 5-cell window through it holds four stones of the side to move and no opponent stone. A square blocks if a window through it holds four opponent stones and no stone of the side to move. When any winning square exists, only those squares remain. Otherwise, when any blocking square exists, only those squares remain. Otherwise every empty square remains.

**Step 4, probabilities.** `P = softmax(f)` over the squares that remain. Every other square is set to −∞ before the softmax, so it gets 0. Several forced squares are still ranked by f.

| Parameter | Range | Meaning |
|---|---|---|
| α (alpha) | 0 to 1 | Aggression. 1 = only extends own lines, 0 = only blocks the opponent. |
| β (beta) | 0 < β ≤ 1 | Locality. Weight on moves outside the 5×5 square around the player's own last move. 1 = no local preference. |
| γ (gamma) | > 0, default 2 | Line exponent, shared by both channels. Larger = longer lines dominate; 1 = linear in stone count. |
| T | > 0 | Temperature. Larger = more random; near 0 = almost always the top-scoring square. |
| T_schedule | `[T_start, T_end, moves]`, off by default | Replaces T with `T = T_start + (T_end − T_start) · min(stones on board / moves, 1)`, where stones counts both colours. |

Parameter descriptions shown in the visualizer come from `PRIOR_DESCRIPTIONS` in `model_with_priors.py`.

## Evaluation

`evaluate_sgf_directory` in `gomoku_eval.py` replays each game's main line:

- **Rulesets:** only `FREESTYLE` and `SWAP2` games are scored (1,509 of 1,548).
- **First move skipped:** each game's opening move is not scored.
- **Repeated positions merged:** identical positions are grouped by (player to move, board, and for the priors model that player's last move). Where humans chose differently in the same position, they form an empirical distribution.
- **Subset:** the visualizer scores a random 500-game subset (seed 0); the notebook scores all games.

| Metric | Definition |
|---|---|
| Positions | Human moves scored |
| Unique positions | Distinct grouped positions |
| Mean TV distance | ½ Σ \|P_model − P_human\| per position, averaged over moves; 0 = identical, 1 = disjoint |
| Mean TV distance after opening | The same, over positions with at least 3 stones |
| Negative log-likelihood | Mean −ln P_model(human move), excluding moves the model gave probability 0 |
| Top-1 / 5 / 10 accuracy | Share of human moves within the model's k most likely squares |
| Top-1 after opening | Top-1 over positions with at least 3 stones |
| Median human-move rank | Median rank of the human move in the model's ordering (1 = top) |
| Mean observed-move probability | Mean P_model(human move) |
| Observed moves with zero score | Human moves the model gave probability 0. The base model does this for a move in no open line while some other square has one. The priors model does this when the human misses an immediate win or fails to block an immediate loss |

The evaluator also returns `per_player`, one entry for each side of each evaluated game: the player's colour and rating (from the SGF `BR`/`WR` fields), whether the game was rated, the game's length, and the mean NLL over that player's scored moves, plus how many of their moves were left out for having probability 0.

Ties in the model's ordering go to the lower row, then the lower column. Every metric is averaged over human moves, so a position played 20 times counts 20 times.
