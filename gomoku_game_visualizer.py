from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import argparse
import functools
import json
import random
import webbrowser

import numpy as np

from gomoku_eval import (
    evaluate_sgf_directory,
    iter_sgf_texts,
    SGFParser,
    _iter_game_transitions,
    _sgf_rating,
)
import model_with_priors

SIZE = 15
EMPTY, BLACK, WHITE = 0, 1, -1
ROOT = Path(__file__).resolve().parent
HTML = ROOT / "gomoku_game_visualizer.html"
POSTERIOR_HTML = ROOT / "gomoku_posterior.html"
DATA = ROOT / "data" / "gomoku" / "human"
TRAINING_RESULTS = ROOT / "train_results.json"

EVALUATION_CACHE = None
GAMES_CACHE = None
STANDARD_GOMOKU = {"FREESTYLE", "SWAP2"}
MODEL_TYPES = ("base", "priors")
# Set by configure_model: label, policy, and whether the policy takes last_move.
MODEL = {}
EVAL_GAMES = 500  # random subset used for the metrics; None = all games
EVAL_SEED = 0  # fixed, so every run evaluates the same subset
VIEW_GAMES = 10  # games offered in the page's dropdown


def score_moves(board, player):
    scores = [[0.0] * SIZE for _ in range(SIZE)]
    directions = ((0, 1), (1, 0), (1, 1), (1, -1))
    for row in range(SIZE):
        for col in range(SIZE):
            if board[row][col] != EMPTY:
                continue
            for dr, dc in directions:
                for start in range(-4, 1):
                    cells = [(row + (start + i) * dr, col + (start + i) * dc) for i in range(5)]
                    if not all(0 <= r < SIZE and 0 <= c < SIZE for r, c in cells):
                        continue
                    values = [board[r][c] for r, c in cells]
                    own = values.count(player)
                    opponent = values.count(-player)
                    if own and not opponent:
                        scores[row][col] += own
                    elif opponent and not own:
                        scores[row][col] += opponent

    legal = [(r, c) for r in range(SIZE) for c in range(SIZE) if board[r][c] == EMPTY]
    values = [scores[r][c] for r, c in legal]
    total = sum(values)
    if total == 0:
        values = [1.0] * len(legal)
        total = len(values)
    ranked = sorted(
        ((r, c, values[i] / total) for i, (r, c) in enumerate(legal)),
        key=lambda move: move[2],
        reverse=True,
    )
    return ranked


def load_random_games(count=VIEW_GAMES):
    """Return the same random games on every call: the sample is seeded."""
    global GAMES_CACHE
    if GAMES_CACHE is not None:
        return GAMES_CACHE
    candidates = []
    for source, text in iter_sgf_texts(DATA):
        parser = SGFParser(text)
        for game_number, nodes in enumerate(parser.games(), start=1):
            try:
                transitions = list(_iter_game_transitions(
                    nodes, SIZE, EMPTY, BLACK, WHITE, f"{source} game {game_number}"
                ))
                if transitions:
                    candidates.append((transitions, nodes[0]))
            except ValueError:
                continue

    if not candidates:
        raise RuntimeError("No valid games found under data/gomoku/human")

    selected = random.Random(EVAL_SEED).sample(candidates, min(count, len(candidates)))
    games = []
    for transitions, root in selected:
        positions = []
        last_moves = {}
        for move_index, (board, player, actual) in enumerate(transitions):
            last_move = last_moves.get(player)
            last_moves[player] = actual
            if move_index == 0:
                continue
            if MODEL["use_last_move"]:
                probabilities = MODEL["policy"](board, player, last_move)
            else:
                probabilities = MODEL["policy"](board, player)
            ranked = sorted(
                ((row, col, p) for (row, col), p in probabilities.items()),
                key=lambda move: move[2],
                reverse=True,
            )
            positions.append({
                "board": board.tolist(),
                "player": int(player),
                "predicted": [[int(r), int(c), float(p)] for r, c, p in ranked],
                "actual": [int(actual[0]), int(actual[1])],
            })
        games.append({
            "positions": positions,
            "black_rating": _sgf_rating(root, "BR"),
            "white_rating": _sgf_rating(root, "WR"),
            "rated": root.get("XRT", [""])[0] == "rated",
        })
    GAMES_CACHE = games
    return games


def move_probabilities(board, player):
    """Return the base model's policy in the evaluator's expected dict format."""
    board_array = np.asarray(board)
    ranked = score_moves(board_array, player)
    return {(row, col): probability for row, col, probability in ranked}


def describe_priors(values):
    """Pair each prior's current value with its description for the page header.

    Every prior in model_with_priors.PRIOR_DESCRIPTIONS is listed, so a new
    prior shows up as soon as it has a description; one without a value here
    reads "not set".
    """
    return [
        {"name": name, "value": values.get(name, "not set"), "description": text}
        for name, text in model_with_priors.PRIOR_DESCRIPTIONS.items()
    ]


def configure_model(
    model_type="base", alpha=0.5, beta=1.0, T=0.25, T_schedule=None,
    gamma=model_with_priors.DEFAULT_GAMMA,
):
    """Choose the model used for both the board predictions and the metrics."""
    global EVALUATION_CACHE, GAMES_CACHE
    GAMES_CACHE = None
    if model_type == "base":
        MODEL.update(
            label="base", policy=move_probabilities, use_last_move=False,
            info={
                "model_type": "base",
                "description": "Window-count model with no priors: each empty square "
                               "scores the stones in every open 5-in-a-row line "
                               "through it, normalized to probabilities.",
                "priors": [],
            },
        )
    elif model_type == "priors":
        # Validate once here, so a bad value fails at startup, not per request.
        model_with_priors.predict_next_move(
            np.zeros((SIZE, SIZE), dtype=int), None, alpha, beta, T, T_schedule, gamma
        )
        if T_schedule is None:
            temperature = f"T={T:g}"
        else:
            T_start, T_end, moves = T_schedule
            temperature = f"T={T_start:g}->{T_end:g} over {moves:g} moves"
        MODEL.update(
            label=f"priors (alpha={alpha:g}, beta={beta:g}, gamma={gamma:g}, {temperature})",
            policy=functools.partial(
                model_with_priors.move_probabilities,
                alpha=alpha, beta=beta, T=T, T_schedule=T_schedule, gamma=gamma,
            ),
            use_last_move=True,
            info={
                "model_type": "priors",
                "description": "Takes an immediate win, otherwise blocks an immediate "
                               "loss, and otherwise scores open lines for both "
                               "players, mixes offense and defense, favors local "
                               "moves, then softmax with a temperature.",
                "priors": describe_priors({
                    "forced": "on",
                    "alpha": f"{alpha:g}",
                    "beta": f"{beta:g}",
                    "gamma": f"{gamma:g}",
                    "T": f"{T:g}" if T_schedule is None else "replaced by T_schedule",
                    "T_schedule": "off" if T_schedule is None else
                                  f"{T_schedule[0]:g} → {T_schedule[1]:g} "
                                  f"over {T_schedule[2]:g} moves",
                }),
            },
        )
    else:
        raise ValueError(f"model_type must be one of {MODEL_TYPES}")
    EVALUATION_CACHE = None


def evaluate_all_games():
    global EVALUATION_CACHE
    if EVALUATION_CACHE is None:
        EVALUATION_CACHE = evaluate_sgf_directory(
            DATA,
            MODEL["policy"],
            board_size=SIZE,
            empty=EMPTY,
            black=BLACK,
            white=WHITE,
            allowed_rulesets=STANDARD_GOMOKU,
            use_last_move=MODEL["use_last_move"],
            max_games=EVAL_GAMES,
            seed=EVAL_SEED,
        )
    return EVALUATION_CACHE


class RequestHandler(BaseHTTPRequestHandler):
    def send_json(self, value):
        payload = json.dumps(value).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path == "/api/random-games":
            try:
                self.send_json(load_random_games())
            except Exception as error:
                self.send_error(500, str(error))
            return

        if self.path == "/api/player-nll":
            try:
                self.send_json(evaluate_all_games()["per_player"])
            except Exception as error:
                self.send_error(500, str(error))
            return

        if self.path == "/api/training":
            if not TRAINING_RESULTS.exists():
                self.send_error(404, "No training results yet: run python train_model.py")
                return
            payload = TRAINING_RESULTS.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        if self.path == "/api/model":
            self.send_json(MODEL["info"])
            return

        if self.path == "/api/metrics":
            try:
                results = evaluate_all_games()
                self.send_json({"model": MODEL["label"]} | {
                    key: value for key, value in results.items()
                    if key not in {"human_move_rank_counts", "choice_example", "per_player"}
                })
            except Exception as error:
                self.send_error(500, str(error))
            return

        if self.path in ("/", "/gomoku_game_visualizer.html", "/gomoku_posterior.html"):
            page = POSTERIOR_HTML if self.path == "/gomoku_posterior.html" else HTML
            payload = page.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        self.send_error(404)

    def log_message(self, format, *args):
        return


def run(server_class=ThreadingHTTPServer, handler_class=RequestHandler, port=8000):
    server_address = ("", port)
    httpd = server_class(server_address, handler_class)
    print(f"Starting server on port {port}...")
    httpd.serve_forever()


configure_model()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gomoku game visualizer")
    # Priors defaults, used when neither a flag nor --best sets a value.
    PRIOR_DEFAULTS = {"alpha": 0.5, "beta": 1.0, "T": 0.25,
                      "gamma": model_with_priors.DEFAULT_GAMMA}
    parser.add_argument(
        "--model_type", choices=MODEL_TYPES, default=None,
        help="base = window-count model, priors = model_with_priors (default: base, "
             "or priors with --best)",
    )
    parser.add_argument(
        "--best", action="store_true",
        help="use train_model.py's best alpha, beta, gamma and T from train_results.json "
             "(run train_model.py first); any of those flags given too overrides it",
    )
    parser.add_argument("--alpha", type=float, default=None, help="priors: aggression (default 0.5)")
    parser.add_argument("--beta", type=float, default=None, help="priors: locality (default 1.0)")
    parser.add_argument("--T", type=float, default=None, help="priors: temperature (default 0.25)")
    parser.add_argument(
        "--gamma", type=float, default=None,
        help="priors: line exponent, each open line scores (stones + 1)^gamma "
             f"(default {model_with_priors.DEFAULT_GAMMA:g})",
    )
    parser.add_argument(
        "--T_schedule", type=float, nargs="*", default=None,
        metavar=("T_START", "T_END"),
        help="priors: turn on the temperature schedule, which replaces --T. "
             "Give no values for the default "
             f"{model_with_priors.DEFAULT_T_SCHEDULE}, or three values: "
             "starting T, final T, and the number of moves taken to get there",
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--eval_games", type=int, default=EVAL_GAMES,
        help="random games used for the metrics; 0 = all games",
    )
    parser.add_argument(
        "--seed", type=int, default=EVAL_SEED,
        help="seed for the random evaluation subset",
    )
    args = parser.parse_args()
    priors = dict(PRIOR_DEFAULTS)
    if args.best:
        if args.model_type == "base":
            parser.error("--best sets the priors model's parameters; drop --model_type base")
        if not TRAINING_RESULTS.exists():
            parser.error(f"{TRAINING_RESULTS.name} not found: run python train_model.py first")
        results = json.loads(TRAINING_RESULTS.read_text())
        # After train_posterior.py, "best" holds the posterior mean and
        # train_model.py's fit is kept under "ml_fit"; --best uses the latter.
        best = (results.get("ml_fit", {}) if "posterior" in results else results).get("best")
        if best is None:
            parser.error(f"{TRAINING_RESULTS.name} has no train_model.py fit: "
                         "run python train_model.py first")
        priors.update({name: float(best[name]) for name in PRIOR_DEFAULTS})
        args.model_type = "priors"
        print(f"Using train_model.py's best parameters from {TRAINING_RESULTS.name} "
              f"(train NLL {best['train_nll']:.4f}, test NLL {best['test_nll']:.4f})")
    for name in PRIOR_DEFAULTS:
        if getattr(args, name) is not None:
            priors[name] = getattr(args, name)
    if args.model_type is None:
        args.model_type = "base"
    EVAL_GAMES = args.eval_games if args.eval_games > 0 else None
    EVAL_SEED = args.seed
    T_schedule = args.T_schedule
    if T_schedule is not None:
        if len(T_schedule) == 0:
            T_schedule = list(model_with_priors.DEFAULT_T_SCHEDULE)
        elif len(T_schedule) != 3:
            parser.error("--T_schedule takes no values or exactly three")
    try:
        configure_model(
            args.model_type, priors["alpha"], priors["beta"], priors["T"],
            T_schedule, priors["gamma"],
        )
    except ValueError as error:
        parser.error(str(error))
    print(f"Model: {MODEL['label']}")
    webbrowser.open(f"http://localhost:{args.port}/gomoku_game_visualizer.html")
    run(port=args.port)
