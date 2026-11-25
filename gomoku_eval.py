from collections import Counter
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from urllib.request import Request, urlopen
import gzip
import hashlib
import json
import zipfile

import numpy as np


def _open_url(url):
    request = Request(url, headers={"User-Agent": "GomokuResearch/1.0"})
    return urlopen(request, timeout=60)


class SGFParser:
    """Parse SGF collections and follow the first (main-line) variation."""

    def __init__(self, text):
        self.text = text
        self.index = 0

    def _skip_whitespace(self):
        while self.index < len(self.text) and self.text[self.index].isspace():
            self.index += 1

    def _parse_value(self):
        if self.text[self.index] != "[":
            raise ValueError(f"Expected '[' at SGF offset {self.index}")
        self.index += 1
        value = []
        while self.index < len(self.text):
            char = self.text[self.index]
            self.index += 1
            if char == "]":
                return "".join(value)
            if char == "\\":
                if self.index >= len(self.text):
                    raise ValueError("SGF ends with an incomplete escape")
                escaped = self.text[self.index]
                self.index += 1
                if escaped == "\r":
                    if self.index < len(self.text) and self.text[self.index] == "\n":
                        self.index += 1
                elif escaped != "\n":
                    value.append(escaped)
            else:
                value.append(char)
        raise ValueError("Unterminated SGF property value")

    def _parse_node(self):
        if self.text[self.index] != ";":
            raise ValueError(f"Expected ';' at SGF offset {self.index}")
        self.index += 1
        properties = {}
        while self.index < len(self.text):
            self._skip_whitespace()
            if self.index >= len(self.text) or self.text[self.index] in ";()":
                break
            start = self.index
            while self.index < len(self.text) and self.text[self.index].isalpha():
                self.index += 1
            key = self.text[start:self.index]
            if not key:
                raise ValueError(f"Invalid SGF property at offset {self.index}")
            values = []
            while self.index < len(self.text) and self.text[self.index] == "[":
                values.append(self._parse_value())
            if not values:
                raise ValueError(f"Property {key} has no value")
            properties[key] = values
        return properties

    def _parse_tree(self):
        self._skip_whitespace()
        if self.index >= len(self.text) or self.text[self.index] != "(":
            raise ValueError(f"Expected '(' at SGF offset {self.index}")
        self.index += 1
        self._skip_whitespace()
        sequence = []
        while self.index < len(self.text) and self.text[self.index] == ";":
            sequence.append(self._parse_node())
            self._skip_whitespace()
        variations = []
        while self.index < len(self.text) and self.text[self.index] == "(":
            variations.append(self._parse_tree())
            self._skip_whitespace()
        if self.index >= len(self.text) or self.text[self.index] != ")":
            raise ValueError(f"Expected ')' at SGF offset {self.index}")
        self.index += 1
        if not sequence and not variations:
            raise ValueError("SGF game tree contains no nodes")
        return sequence + (variations[0] if variations else [])

    def games(self):
        while True:
            self._skip_whitespace()
            if self.index == len(self.text):
                return
            yield self._parse_tree()


def _iter_game_transitions(nodes, board_size, empty, black, white, game_number):
    root = nodes[0]
    game_id = root.get("GM", ["4"])[0]
    if game_id not in {"4", "40"}:
        raise ValueError(f"SGF game {game_number} has unsupported game identifier GM[{game_id}]")
    size = root.get("SZ", [str(board_size)])[0]
    if size != str(board_size):
        raise ValueError(
            f"SGF game {game_number} has board size {size}; "
            f"this evaluator requires {board_size}x{board_size}"
        )

    board = np.zeros((board_size, board_size), dtype=np.int8)
    for node in nodes:
        if any(prop in node for prop in ("AB", "AW", "AE")):
            raise ValueError(
                f"SGF game {game_number} contains setup stones; "
                "only games starting from an empty board are supported"
            )
        move_colors = [color for color in ("B", "W") if color in node]
        if not move_colors:
            continue
        if len(move_colors) != 1:
            raise ValueError(f"SGF game {game_number} has both B and W moves in one node")

        coordinate = node[move_colors[0]][0]
        if len(coordinate) != 2 or not coordinate.islower():
            raise ValueError(f"Unsupported SGF move coordinate: {coordinate!r}")
        col = ord(coordinate[0]) - ord("a")
        row = ord(coordinate[1]) - ord("a")
        if not (0 <= row < board_size and 0 <= col < board_size):
            raise ValueError(
                f"SGF move {coordinate!r} is outside a {board_size}x{board_size} board"
            )
        if board[row, col] != empty:
            raise ValueError(f"SGF game {game_number} reuses occupied point {coordinate!r}")

        player = black if move_colors[0] == "B" else white
        yield board.copy(), player, (row, col)
        board[row, col] = player


def iter_sgf_games(text, board_size=15, empty=0, black=1, white=-1):
    """Yield board-before-move, player, and observed (row, column) triples."""
    for game_number, nodes in enumerate(SGFParser(text).games(), start=1):
        yield from _iter_game_transitions(
            nodes, board_size, empty, black, white, game_number
        )


def download_sgf_sources(source_urls, data_dir="data/gomoku", expected_sha256=None):
    """Download explicitly configured .sgf, .sgf.gz, or .zip sources."""
    allowed_suffixes = (".sgf", ".sgf.gz", ".zip")
    expected_sha256 = expected_sha256 or {}
    for source_name, urls in source_urls.items():
        target_dir = Path(data_dir) / source_name
        for index, url in enumerate(urls, start=1):
            parts = urlsplit(url)
            if parts.scheme not in ("http", "https") or not parts.netloc:
                raise ValueError(f"Expected an http(s) dataset URL, got {url!r}")
            filename = Path(parts.path).name
            if not filename.lower().endswith(allowed_suffixes):
                raise ValueError(
                    f"Dataset URL must end in .sgf, .sgf.gz, or .zip: {url}"
                )
            target_dir.mkdir(parents=True, exist_ok=True)
            destination = target_dir / f"{index:03d}-{filename}"
            expected = expected_sha256.get(url)
            if destination.exists():
                if expected:
                    actual = hashlib.sha256(destination.read_bytes()).hexdigest()
                    if actual.lower() != expected.lower():
                        raise ValueError(f"SHA-256 mismatch for existing file {destination}")
                print(f"Using existing download: {destination}")
                continue
            with _open_url(url) as response:
                payload = response.read()
            if expected and hashlib.sha256(payload).hexdigest().lower() != expected.lower():
                raise ValueError(f"SHA-256 mismatch for downloaded archive {url}")
            destination.write_bytes(payload)
            print(f"Downloaded {url} -> {destination} ({len(payload):,} bytes)")


def download_gomoku_party_archives(
    data_dir="data/gomoku",
    manifest_url="https://gomokuparty.com/api/v1/database",
):
    """Download and checksum-verify all monthly archives in the official manifest."""
    with _open_url(manifest_url) as response:
        manifest = json.loads(response.read().decode("utf-8"))
    months = manifest.get("months")
    if not isinstance(months, list):
        raise ValueError("Gomoku Party manifest is missing its monthly archive list")

    urls = []
    checksums = {}
    for archive in months:
        relative_url = archive.get("downloadUrl")
        checksum = archive.get("sha256")
        if not relative_url or not checksum or len(checksum) != 64:
            raise ValueError(f"Invalid archive entry in Gomoku Party manifest: {archive}")
        url = urljoin(manifest_url, relative_url)
        urls.append(url)
        checksums[url] = checksum
    download_sgf_sources(
        {"human": urls}, data_dir, expected_sha256=checksums
    )
    return {
        "months": len(months),
        "published_games": sum(archive.get("games", 0) for archive in months),
        "license": manifest.get("license", "unspecified"),
    }


def iter_sgf_texts(directory):
    """Read SGF files and archives without extracting archive paths."""
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {directory}")

    paths = sorted(
        path for path in directory.rglob("*")
        if path.is_file() and path.name.lower().endswith((".sgf", ".sgf.gz", ".zip"))
    )
    if not paths:
        raise FileNotFoundError(
            f"No .sgf, .sgf.gz, or .zip files found under {directory}"
        )

    for path in paths:
        if path.name.lower().endswith(".sgf.gz"):
            with gzip.open(path, "rt", encoding="utf-8-sig") as stream:
                yield str(path), stream.read()
        elif path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as archive:
                for member in sorted(archive.namelist()):
                    if member.lower().endswith(".sgf") and not member.endswith("/"):
                        with archive.open(member) as stream:
                            yield f"{path}!{member}", stream.read().decode("utf-8-sig")
        else:
            yield str(path), path.read_text(encoding="utf-8-sig")


def _sgf_ruleset(root):
    value = root.get("XR", root.get("RU", ["UNKNOWN"]))[0].strip().upper()
    if "FREESTYLE" in value:
        return "FREESTYLE"
    if "RENJU" in value:
        return "RENJU"
    return value.replace(" ", "_")


def evaluate_sgf_directory(
    directory,
    move_probabilities,
    board_size=15,
    empty=0,
    black=1,
    white=-1,
    allowed_rulesets=None,
):
    """Evaluate SGF main lines, optionally filtering to compatible rulesets."""
    states = {}
    games_seen = 0
    games_evaluated = 0
    games_skipped_ruleset = Counter()
    sources = 0

    for source, text in iter_sgf_texts(directory):
        sources += 1
        for game_moves in SGFParser(text).games():
            games_seen += 1
            root = game_moves[0]
            rule = _sgf_ruleset(root)
            if allowed_rulesets is not None and rule not in allowed_rulesets:
                games_skipped_ruleset[rule] += 1
                continue
            games_evaluated += 1
            for board, player, move in _iter_game_transitions(
                game_moves,
                board_size,
                empty,
                black,
                white,
                f"{source} game {games_seen}",
            ):
                state_key = (player, board.tobytes())
                state = states.setdefault(
                    state_key, [board.copy(), player, Counter()]
                )
                state[2][move] += 1

    if not states:
        raise ValueError(
            f"No eligible played moves found in SGF data under {directory}; "
            f"games seen={games_seen}, ruleset-filtered={dict(games_skipped_ruleset)}"
        )

    positions = sum(sum(move_counts.values()) for _, _, move_counts in states.values())
    tv_sum = 0.0
    nll_sum = 0.0
    nll_positions = 0
    top1_correct = 0
    top5_correct = 0
    top10_correct = 0
    observed_probability_sum = 0.0
    zero_score_moves = 0
    later_positions = 0
    later_tv_sum = 0.0
    later_top1 = 0
    rank_counts = np.zeros(board_size * board_size, dtype=np.int64)
    choice_example = None
    example_key = (-1, -1)
    for board, player, move_counts in states.values():
        probabilities = move_probabilities(board, player)
        total = sum(move_counts.values())
        stones_on_board = int(np.count_nonzero(board))
        # Equal probabilities keep a fixed order, so a flat policy has one first choice.
        ranked = sorted(
            probabilities,
            key=lambda move: (probabilities[move], -move[0], -move[1]),
            reverse=True,
        )
        rank_of = {move: rank for rank, move in enumerate(ranked)}
        empirical = {move: count / total for move, count in move_counts.items()}
        all_moves = set(probabilities) | set(empirical)
        position_tv = 0.5 * sum(
            abs(probabilities.get(move, 0.0) - empirical.get(move, 0.0))
            for move in all_moves
        )
        tv_sum += total * position_tv
        if stones_on_board >= 3:
            later_positions += total
            later_tv_sum += total * position_tv
        for move, count in move_counts.items():
            probability = probabilities.get(move)
            if probability is None:
                raise ValueError(f"Observed move {move} is not legal in its SGF position")
            rank = rank_of[move]
            rank_counts[rank] += count
            if probability == 0.0:
                zero_score_moves += count
            else:
                nll_sum -= count * np.log(probability)
                nll_positions += count
            observed_probability_sum += count * probability
            if rank == 0:
                top1_correct += count
                if stones_on_board >= 3:
                    later_top1 += count
            if rank < 5:
                top5_correct += count
            if rank < 10:
                top10_correct += count
        variety = (len(move_counts), total)
        if stones_on_board >= 4 and total >= 10 and variety > example_key:
            example_key = variety
            choice_example = {
                "board": board.copy(),
                "player": int(player),
                "human_counts": dict(move_counts),
                "model_probabilities": dict(probabilities),
            }

    median_at = int(np.searchsorted(np.cumsum(rank_counts), positions / 2))
    return {
        "source_files": sources,
        "games": games_evaluated,
        "games_seen": games_seen,
        "games_skipped_ruleset": dict(games_skipped_ruleset),
        "positions": positions,
        "unique_positions": len(states),
        "mean_tv_distance": tv_sum / positions,
        "mean_tv_distance_after_opening": later_tv_sum / later_positions,
        "mean_negative_log_likelihood": (
            nll_sum / nll_positions if nll_positions else None
        ),
        "top_1_accuracy": top1_correct / positions,
        "top_5_accuracy": top5_correct / positions,
        "top_10_accuracy": top10_correct / positions,
        "top_1_accuracy_after_opening": later_top1 / later_positions,
        "median_human_move_rank": median_at + 1,
        "mean_observed_move_probability": observed_probability_sum / positions,
        "observed_moves_with_zero_score": zero_score_moves,
        "human_move_rank_counts": rank_counts.tolist(),
        "choice_example": choice_example,
    }
