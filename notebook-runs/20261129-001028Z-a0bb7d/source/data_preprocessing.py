import io
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

MAX_FULL_MOVES = 200
SPLITS = ("train", "val", "test")
SPEEDS = ("Blitz", "Rapid")
ALIASES = {
    "result": "Result", "moves": "movetext", "site": "Site",
    "whiteelo": "WhiteElo", "blackelo": "BlackElo", "eco": "ECO",
    "opening": "Opening", "timecontrol": "TimeControl", "event": "Event",
}


def classify_speed(metadata):
    """Use the clock when available, then an explicit speed label."""
    clock = metadata.get("TimeControl", pd.Series(index=metadata.index, dtype="string"))
    clock = clock.astype("string").str.strip()
    parts = clock.str.extract(r"^(\d+)(?:\s*\+\s*(\d+))?$")
    seconds = pd.to_numeric(parts[0]) + 40 * pd.to_numeric(parts[1].fillna("0"))
    speed = pd.Series(pd.NA, index=metadata.index, dtype="string")
    speed.loc[seconds.between(180, 479)] = "Blitz"
    speed.loc[seconds.between(480, 1499)] = "Rapid"

    labels = clock.str.title().where(clock.str.title().isin(SPEEDS))
    missing = clock.isna() | clock.isin(["", "-", "?"])
    if "Event" in metadata and missing.any():
        events = metadata.loc[missing, "Event"].astype("string").str.lower()
        names = events.str.findall(r"\b(?:blitz|rapid|bullet|classical|correspondence)\b")
        explicit = names.str[0].astype("string").str.title().where(names.str.len().eq(1))
        labels = labels.fillna(explicit.where(explicit.isin(SPEEDS)))
    return speed.fillna(labels)


def sample_monthly_games(raw_dir, games_per_month, seed=42):
    """Sample up to the requested cap per file, retaining single-speed files."""
    raw_dir = Path(raw_dir)
    rng = np.random.default_rng(seed)
    samples = []
    for path in sorted(raw_dir.rglob("*.parquet")):
        parquet = pq.ParquetFile(path)
        columns = [name for name in parquet.schema_arrow.names
                   if name.lower() in ("result", "timecontrol", "event")]
        metadata = parquet.read(columns=columns).to_pandas().rename(columns=ALIASES)
        speed = classify_speed(metadata).where(metadata["Result"].isin(["1-0", "0-1", "1/2-1/2"]))
        groups = [np.flatnonzero(speed.eq(label).fillna(False)) for label in SPEEDS]
        total = min(games_per_month, sum(map(len, groups)))
        if total == 0:
            continue
        blitz = int(np.clip((total + rng.integers(2)) // 2,
                            max(0, total - len(groups[1])), len(groups[0])))
        selected = np.sort(np.concatenate([
            rng.choice(group, size=count, replace=False)
            for group, count in zip(groups, (blitz, total - blitz))
        ]))
        offset = 0
        for batch in parquet.iter_batches(batch_size=8192):
            end = offset + batch.num_rows
            left, right = np.searchsorted(selected, [offset, end])
            rows = selected[left:right]
            if len(rows):
                frame = batch.take(rows - offset).to_pandas().rename(columns=ALIASES)
                frame["Speed"] = speed.iloc[rows].to_numpy()
                if "TimeControl" not in frame:
                    frame["TimeControl"] = pd.NA
                frame["source_file"] = path.relative_to(raw_dir).as_posix()
                samples.append(frame)
            if right == total:
                break
            offset = end
    if samples:
        return pd.concat(samples, ignore_index=True)
    return pd.DataFrame(columns=["Result", "movetext", "Speed", "source_file"])


def balance_speeds(games, seed):
    """Downsample the larger speed group without duplicating games."""
    groups = [games.loc[games["Speed"].eq(speed)] for speed in SPEEDS]
    count = min(map(len, groups))
    paired = pd.concat([group.sample(n=count, random_state=seed) for group in groups])
    return paired.sample(frac=1, random_state=seed).reset_index(drop=True)


def parse_game(movetext):
    if not isinstance(movetext, str):
        return []
    game = chess.pgn.read_game(io.StringIO(movetext))
    if game is None or game.errors:
        return []
    moves = list(game.mainline_moves())
    if len(moves) > 2 * MAX_FULL_MOVES:
        return []

    board = game.board()
    positions = []
    for move in moves:
        board.push(move)
        positions.append(board.copy())
    return positions


def split_games(games, test_size=0.1, val_size=0.1, random_state=42):
    """Allocate identical split sizes to each speed in a balanced input."""
    rng = np.random.default_rng(random_state)
    frames = [[], [], []]
    for _, group in games.groupby("Speed"):
        shuffled = group.sample(frac=1, random_state=rng)
        n_test = round(len(group) * test_size)
        n_val = round(len(group) * val_size)
        frames[0].append(shuffled.iloc[n_test + n_val:])
        frames[1].append(shuffled.iloc[n_test:n_test + n_val])
        frames[2].append(shuffled.iloc[:n_test])
    return tuple(pd.concat(parts).sample(frac=1, random_state=rng).reset_index(drop=True)
                 if parts else games.iloc[:0].copy() for parts in frames)


def encode_board(board):
    tensor = np.zeros((8, 8, 14), dtype=np.uint8)

    for square, piece in board.piece_map().items():
        row = 7 - chess.square_rank(square)
        col = chess.square_file(square)

        channel = piece.piece_type - 1
        if piece.color == chess.BLACK:
            channel += 6

        tensor[row, col, channel] = 1

    if board.turn == chess.WHITE:
        tensor[:, :, 12] = 1

    if board.has_legal_en_passant():
        row = 7 - chess.square_rank(board.ep_square)
        col = chess.square_file(board.ep_square)
        tensor[row, col, 13] = 1

    return tensor


def encode_features(board):
    return np.array([
        board.has_kingside_castling_rights(chess.WHITE),
        board.has_queenside_castling_rights(chess.WHITE),
        board.has_kingside_castling_rights(chess.BLACK),
        board.has_queenside_castling_rights(chess.BLACK),
        board.is_repetition(2), board.is_repetition(3), board.is_repetition(4),
        board.can_claim_threefold_repetition(), board.can_claim_fifty_moves(),
        min(board.halfmove_clock, 150) / 150,
        np.log1p(board.fullmove_number) / np.log1p(100),
    ], dtype=np.float32)


def encode_game(positions):
    return (np.stack([encode_board(board) for board in positions]),
            np.stack([encode_features(board) for board in positions]))


def preprocess_games(games, number_positions_per_game=9, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for row in games.to_dict("records"):
        positions = [board for board in parse_game(row["movetext"])
                     if not board.is_game_over(claim_draw=False)]
        if len(positions) < number_positions_per_game:
            continue
        boards, features = encode_game(positions)
        bins = np.array_split(np.arange(len(boards)), number_positions_per_game)
        indices = [int(rng.choice(group)) for group in bins]
        rows.append(dict(row, boards=boards, features=features,
                         num_positions=len(boards), sampled_indices=indices))
    columns = [*games.columns, "boards", "features", "num_positions", "sampled_indices"]
    return pd.DataFrame(rows, columns=columns)


def split_path(root, source, split, version):
    population, number = source.split("_")
    folder = root / f"{population.title()} Games" / f"Set {number}"
    return folder / f"{split}__{version}.parquet"


def write_frame(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    frame.to_parquet(temp, index=False)
    temp.replace(path)


def save_raw_sets(raw_root, sampled_root, games_per_file, version, seed=42, set_numbers=(1, 2)):
    summary = []

    for population, count in games_per_file.items():
        sources = [f"{population}_{number}" for number in set_numbers]
        paths = [
            split_path(sampled_root, source, split, version)
            for source in sources for split in SPLITS
        ]

        if not all(path.exists() for path in paths):
            folder = raw_root / f"{population.title()} Games"
            pool = sample_monthly_games(folder, len(sources) * count, seed=seed)
            pool = pool.sample(frac=1, random_state=seed).reset_index(drop=True)
            assignment = pool.groupby(["source_file", "Speed"]).cumcount() % len(sources)

            for index, source in enumerate(sources):
                games = balance_speeds(pool.loc[assignment == index], seed)
                frames = split_games(games, random_state=seed)

                for split, frame in zip(SPLITS, frames):
                    write_frame(frame, split_path(sampled_root, source, split, version))

        for source in sources:
            for split in SPLITS:
                path = split_path(sampled_root, source, split, version)
                count_rows = pq.ParquetFile(path).metadata.num_rows
                summary.append({"source": source, "split": split, "games": count_rows})

    return pd.DataFrame(summary)


def save_encoded_sets(sampled_root, processed_root, sources, raw_version,
                      processed_version, positions_per_game, seed=42):
    summary = []

    for source in sources:
        for split in SPLITS:
            raw_path = split_path(sampled_root, source, split, raw_version)
            out_path = split_path(processed_root, source, split, processed_version)
            raw_count = pq.ParquetFile(raw_path).metadata.num_rows

            if not out_path.exists():
                raw = pd.read_parquet(raw_path)
                frame = preprocess_games(raw, positions_per_game, seed=seed)

                frame = balance_speeds(frame, seed)
                for column in ("boards", "features"):
                    frame[column] = [array.tobytes() for array in frame[column]]
                write_frame(frame, out_path)
                del raw, frame

            outcomes = pd.read_parquet(out_path, columns=["Result", "Speed"])
            accepted = len(outcomes)
            summary.append({
                "source": source,
                "split": split,
                "accepted": accepted,
                "blitz": outcomes["Speed"].eq("Blitz").sum(),
                "rapid": outcomes["Speed"].eq("Rapid").sum(),
                "removed_total": raw_count - accepted,
                "sampled_positions": accepted * positions_per_game,
                "draw_games": outcomes["Result"].eq("1/2-1/2").sum(),
            })

    return pd.DataFrame(summary)


def load_encoded_split(processed_root, source, split, version, columns=None):
    path = split_path(processed_root, source, split, version)
    frame = pd.read_parquet(path, columns=columns)

    if "boards" in frame:
        frame["boards"] = [
            np.frombuffer(x, dtype=np.uint8).reshape(-1, 8, 8, 14)
            for x in frame["boards"]
        ]
    if "features" in frame:
        frame["features"] = [
            np.frombuffer(x, dtype=np.float32).reshape(-1, 11)
            for x in frame["features"]
        ]
    return frame


def get_state_history(game, position_index, k=6):
    end = position_index + 1
    start = max(0, position_index - k)
    missing = max(0, k - position_index)
    boards = game["boards"][start:end]
    features = game["features"][start:end]
    if missing:
        boards = np.pad(boards, ((missing, 0), (0, 0), (0, 0), (0, 0)))
        features = np.pad(features, ((missing, 0), (0, 0)))
    return boards, features


def get_position_sample(
    processed_root, source, data_version, max_games=1000, bin_index=-1, seed=42
):
    games = load_encoded_split(
        processed_root,
        source,
        "train",
        data_version,
        columns=["boards", "sampled_indices", "Result"],
    )

    sample = games.sample(n=min(max_games, len(games)), random_state=seed)

    X = np.stack([
        game.boards[game.sampled_indices[bin_index], :, :, :12].reshape(-1)
        for game in sample.itertuples(index=False)
    ])

    outcomes = sample["Result"].reset_index(drop=True)
    return X, outcomes


def get_analysis_positions(
    processed_root, source, data_version, max_games=1000, seed=42,
    full_move=None, split="train",
):
    games = load_encoded_split(
        processed_root, source, split, data_version,
        columns=[
            "boards", "sampled_indices", "Result", "Opening", "ECO",
            "TimeControl", "WhiteElo", "BlackElo",
        ],
    )
    
    games = games.sample(n=min(max_games, len(games)), random_state=seed)

    positions = []
    rows = []

    for game_id, game in games.iterrows():
        if full_move is None:
            indices = enumerate(game["sampled_indices"], start=1)
        else:
            index = 2 * full_move - 1
            if index >= len(game["boards"]):
                continue
            indices = [(None, index)]

        for bin_number, index in indices:
            pieces = game["boards"][index, :, :, :12]
            positions.append(pieces.reshape(-1))
            rows.append({
                "game_id": game_id,
                "bin": bin_number,
                "ply": int(index) + 1,
                "move_number": int(index) // 2 + 1,
                "piece_count": int(pieces.sum()),
                "Result": game["Result"],
                "Opening": game["Opening"],
                "ECO": game["ECO"],
                "source": source,
                "TimeControl": game["TimeControl"],
                "WhiteElo": game["WhiteElo"],
                "BlackElo": game["BlackElo"],
            })

    return np.asarray(positions).reshape(-1, 768), pd.DataFrame(rows)


def get_phase_positions(source, split, phase, *, processed_root, data_version,
                        max_games, seed, positions_per_game):
    boards, meta = get_analysis_positions(
        processed_root, source, data_version, max_games=max_games, seed=seed, split=split
    )
    if phase == "all" or meta.empty:
        return boards, meta.reset_index(drop=True)
    groups = np.array_split(np.arange(1, positions_per_game + 1), 3)
    bins = dict(zip(("early", "middle", "late"), groups))[phase]
    mask = meta["bin"].isin(bins).to_numpy()
    return boards[mask], meta.loc[mask].reset_index(drop=True)
