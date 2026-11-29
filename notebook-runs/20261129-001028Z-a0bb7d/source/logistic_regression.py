from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, vstack
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from data_preprocessing import get_state_history, load_encoded_split, write_frame
from model_training import RESULT_TO_ID


def make_logistic_inputs(games, k, games_per_batch=256):
    blocks = []
    labels = []

    for start in range(0, len(games), games_per_batch):
        rows = []
        batch = games.iloc[start:start + games_per_batch]

        for _, game in batch.iterrows():
            outcome = RESULT_TO_ID[game["Result"]]

            for index in game["sampled_indices"]:
                history, _ = get_state_history(game, int(index), k=k)
                boards = history.transpose(0, 3, 1, 2).reshape(-1)
                features = game["features"][index]

                rows.append(np.concatenate((boards, features)))
                labels.append(outcome)

        if rows:
            blocks.append(csr_matrix(np.asarray(rows, dtype=np.float32)))

    return vstack(blocks, format="csr"), np.asarray(labels, dtype=np.int64)


def score_logistic_model(model, X, y):
    predicted = model.predict(X)
    class_ids = [RESULT_TO_ID[result] for result in ("1-0", "1/2-1/2", "0-1")]

    class_f1 = f1_score(
        y, predicted, labels=class_ids, average=None, zero_division=0
    )

    return {
        "accuracy": accuracy_score(y, predicted),
        "macro_f1": class_f1.mean(),
        "draw_f1": class_f1[1],
        "draw_positions": int((y == RESULT_TO_ID["1/2-1/2"]).sum()),
        "predicted_draws": int((predicted == RESULT_TO_ID["1/2-1/2"]).sum()),
    }

def train_logistic_grid(
    processed_root,
    data_version,
    model_root,
    sources,
    history_sizes,
    class_weights=(None, "balanced"),
    C=1.0,
    max_iter=2000,
):
    run_dir = (
        Path(model_root) / "Logistic Regression" / data_version
        / f"lbfgs_C{C}_iter{max_iter}_v1"
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    columns = ["boards", "features", "sampled_indices", "Result"]
    rows = []

    for source in sources:
        train_games = None
        val_games = None

        for k in history_sizes:
            X_train = None
            X_val = None

            for weight in class_weights:
                weight_name = "unweighted" if weight is None else weight
                path = run_dir / f"{source}__k{k}__{weight_name}.joblib"

                if path.exists():
                    rows.append(joblib.load(path)["validation"])
                    continue

                if train_games is None:
                    train_games = load_encoded_split(
                        processed_root, source, "train", data_version, columns=columns
                    )
                    val_games = load_encoded_split(
                        processed_root, source, "val", data_version, columns=columns
                    )

                if X_train is None:
                    X_train, y_train = make_logistic_inputs(train_games, k)
                    X_val, y_val = make_logistic_inputs(val_games, k)

                print(f"Training {source} | k={k} | {weight_name}", flush=True)

                model = LogisticRegression(
                    C=C,
                    class_weight=weight,
                    solver="lbfgs",
                    max_iter=max_iter,
                )
                model.fit(X_train, y_train)

                row = {
                    "source": source,
                    "k": k,
                    "class_weight": weight_name,
                    "C": C,
                    "features": X_train.shape[1],
                    "train_positions": len(y_train),
                    "val_positions": len(y_val),
                    "iterations": int(model.n_iter_.max()),
                    "model_path": str(path),
                    **score_logistic_model(model, X_val, y_val),
                }

                temp = path.with_suffix(".tmp")
                joblib.dump({"model": model, "validation": row}, temp)
                temp.replace(path)
                rows.append(row)

    results = pd.DataFrame(rows)
    write_frame(results, run_dir / "validation_scores.parquet")
    return results


