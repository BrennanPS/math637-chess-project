from copy import deepcopy

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from advanced_models import OneBoardCNN, OneBoardResNet
from data_preprocessing import get_state_history, load_encoded_split, write_frame

RESULT_TO_ID = {"1-0": 0, "1/2-1/2": 1, "0-1": 2}
CLASS_NAMES = ["White win", "Draw", "Black win"]
CONFIG_COLS = ["backbone", "k", "kernel_size", "training_loss", "head"]
MODEL_CLASSES = {"CNN": OneBoardCNN, "ResNet": OneBoardResNet}


def make_loader(games, k=0, batch_size=64, shuffle=False, seed=42):
    boards = []
    features = []
    labels = []

    for _, game in games.iterrows():
        for index in game["sampled_indices"]:
            history, _ = get_state_history(game, index, k=k)

            board = history.transpose(0, 3, 1, 2).reshape(-1, 8, 8)

            boards.append(board)
            features.append(game["features"][index])
            labels.append(RESULT_TO_ID[game["Result"]])

    dataset = TensorDataset(
        torch.from_numpy(np.stack(boards)),
        torch.from_numpy(np.asarray(features, dtype=np.float32)),
        torch.tensor(labels, dtype=torch.long),
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed),
    )


def focal_loss(logits, labels, gamma=2.0):
    ce = nn.functional.cross_entropy(logits, labels, reduction="none")
    probability_correct = torch.exp(-ce)
    return ((1 - probability_correct).pow(gamma) * ce).mean()


def make_training_loss(name, train_labels):
    if name == "weighted_cross_entropy":
        counts = torch.bincount(train_labels, minlength=len(CLASS_NAMES))
        weights = counts.sum() / (counts.count_nonzero() * counts.clamp_min(1))
        return nn.CrossEntropyLoss(weight=weights)

    return {
        "cross_entropy": nn.CrossEntropyLoss(),
        "focal": focal_loss,
    }[name]


def run_epoch(model, loader, device, optimizer=None, criterion=None):
    training = optimizer is not None
    model.train(training)

    if criterion is None:
        criterion = nn.CrossEntropyLoss()

    class_weights = getattr(criterion, "weight", None)
    total_loss = 0.0
    total_weight = 0.0
    actual = []
    predicted = []

    with torch.set_grad_enabled(training):
        for boards, features, labels in loader:
            boards = boards.to(device, dtype=torch.float32)
            features = features.to(device)
            labels = labels.to(device)

            if training:
                optimizer.zero_grad()

            logits = model(boards, features)
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                optimizer.step()

            batch_weight = labels.size(0)
            if class_weights is not None:
                batch_weight = class_weights[labels].sum().item()

            total_loss += loss.item() * batch_weight
            total_weight += batch_weight

            actual.extend(labels.tolist())
            predicted.extend(logits.argmax(dim=1).tolist())

    return total_loss / total_weight, np.array(actual), np.array(predicted)


def fit_model(
    model, train_loader, val_loader, device,
    epochs=5, lr=0.001, loss_name="cross_entropy",
    restore_metrics=("cross_entropy",),
):
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    train_labels = train_loader.dataset.tensors[-1].to(device)
    criterion = make_training_loss(loss_name, train_labels)

    checkpoints = {}
    best_keys = {}
    history = []

    for epoch in range(1, epochs + 1):
        train_loss, train_y, train_pred = run_epoch(
            model, train_loader, device,
            optimizer=optimizer, criterion=criterion,
        )
        val_loss, val_y, val_pred = run_epoch(model, val_loader, device)

        class_f1 = f1_score(
            val_y, val_pred,
            labels=[0, 1, 2], average=None, zero_division=0,
        )
        scores = {
            "cross_entropy": val_loss,
            "macro_f1": float(class_f1.mean()),
            "draw_f1": float(class_f1[1]),
        }

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_macro_f1": scores["macro_f1"],
            "val_draw_f1": scores["draw_f1"],
            "train_accuracy": (train_y == train_pred).mean(),
            "val_accuracy": (val_y == val_pred).mean(),
        })

        keys = {
            "cross_entropy": (-val_loss,),
            "macro_f1": (scores["macro_f1"], -val_loss),
            "draw_f1": (scores["draw_f1"], -val_loss),
        }
        improved = [
            rule for rule in restore_metrics
            if rule not in best_keys or keys[rule] > best_keys[rule]
        ]

        if improved:
            snapshot = {
                "selected_epoch": epoch,
                "scores": scores,
                "model": deepcopy(model).cpu(),
            }
            for rule in improved:
                checkpoints[rule] = snapshot
                best_keys[rule] = keys[rule]

    return checkpoints, pd.DataFrame(history)


def test_model(model, test_loader, device):
    loss, actual, predicted = run_epoch(model, test_loader, device)
    class_ids = [0, 1, 2]

    report = classification_report(
        actual,
        predicted,
        labels=class_ids,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    per_class = pd.DataFrame(report).T.loc[
        CLASS_NAMES, ["precision", "recall", "f1-score", "support"]
    ]
    matrix = pd.DataFrame(
        confusion_matrix(actual, predicted, labels=class_ids),
        index=pd.Index(CLASS_NAMES, name="Actual"),
        columns=pd.Index(CLASS_NAMES, name="Predicted"),
    )

    summary = {
        "test_loss": loss,
        "accuracy": (actual == predicted).mean(),
        "macro_f1": report["macro avg"]["f1-score"],
        "draw_recall": per_class.loc["Draw", "recall"],
        "draw_precision": per_class.loc["Draw", "precision"],
        "draw_f1": per_class.loc["Draw", "f1-score"],
        "draw_positions": int(per_class.loc["Draw", "support"]),
    }
    return summary, per_class, matrix


def select_configurations(scores, metrics, top_n, *, final_stage=False):
    config_cols = CONFIG_COLS if final_stage else CONFIG_COLS[:-1]

    rankings = {}

    for source, group in scores.groupby("source", sort=False):
        for metric in metrics:
            ranked = (
                group.assign(matches_rule=group["restored_on"].eq(metric))
                .sort_values(
                    [metric, "matches_rule", "cross_entropy",
                     *config_cols, "selected_epoch", "restored_on"],
                    ascending=[False, False, True] + [True] * (len(config_cols) + 2),
                )
                .drop_duplicates(config_cols)
                .drop(columns="matches_rule")
            )
            rankings[source, metric] = enumerate(
                ranked.to_dict("records"), start=1
            )

    used = set()
    picks = []

    for pick in range(1, top_n + 1):
        for (source, metric), candidates in rankings.items():
            for rank, row in candidates:
                config = tuple(row[col] for col in config_cols)

                if not final_stage and config in used:
                    continue

                used.add(config)
                picks.append({
                    **row,
                    "selected_by": metric,
                    "pick": pick,
                    "rank": rank,
                })
                break

    details = pd.DataFrame(picks)
    unique_configs = details[config_cols].drop_duplicates().reset_index(drop=True)
    return details, unique_configs


def _save_checkpoints(checkpoints, config, source, score_path):
    rows = []
    saved_epochs = set()
    for rule, checkpoint in checkpoints.items():
        epoch = checkpoint["selected_epoch"]
        path = score_path.parent / f"epoch_{epoch:02d}.pt"
        if epoch not in saved_epochs:
            temp = path.with_suffix(".tmp")
            with temp.open("wb") as stream:
                torch.save(checkpoint["model"].state_dict(), stream)
            temp.replace(path)
            saved_epochs.add(epoch)
        rows.append({
            "source": source, **config._asdict(),
            "restored_on": rule, "selected_epoch": epoch,
            "weights_path": path.as_posix(), **checkpoint["scores"],
        })
    write_frame(pd.DataFrame(rows), score_path)


def train_saved_stage(configs, sources, stage_dir, processed_root, data_version,
                      epochs, seed, restore_metrics, device):
    configs = configs[CONFIG_COLS].drop_duplicates()
    score_tables = []

    for source in sources:
        train_games = val_games = None

        for k, group in configs.groupby("k", sort=True):
            train_loader = val_loader = None

            for cfg in group.itertuples(index=False):
                run_name = (
                    f"{source}__{cfg.backbone}__k{k}__kernel{cfg.kernel_size}"
                    f"__{cfg.training_loss}__{cfg.head}__seed{seed}"
                )
                run_dir = stage_dir / cfg.backbone / run_name
                score_path = run_dir / "checkpoints.parquet"

                if not score_path.exists():
                    if train_games is None:
                        train_games = load_encoded_split(
                            processed_root, source, "train", data_version
                        )
                        val_games = load_encoded_split(
                            processed_root, source, "val", data_version
                        )
                    if train_loader is None:
                        train_loader = make_loader(train_games, k=k, shuffle=True, seed=seed)
                        val_loader = make_loader(val_games, k=k, seed=seed)

                    torch.manual_seed(seed)
                    train_loader.generator.manual_seed(seed)
                    model = MODEL_CLASSES[cfg.backbone](
                        k=k, kernel_size=cfg.kernel_size, head_type=cfg.head
                    )
                    checkpoints, history = fit_model(
                        model, train_loader, val_loader, device,
                        epochs=epochs, loss_name=cfg.training_loss,
                        restore_metrics=restore_metrics,
                    )
                    write_frame(history, run_dir / "history.parquet")

                    _save_checkpoints(checkpoints, cfg, source, score_path)
                    del model, checkpoints

                score_tables.append(pd.read_parquet(score_path))

    scores = pd.concat(score_tables, ignore_index=True)
    write_frame(scores, stage_dir / "validation_scores.parquet")
    return scores


def evaluate_saved_winners(scores, winners, processed_root, data_version,
                           device, seed=42):
    selected = scores.merge(
        winners[CONFIG_COLS].drop_duplicates(), on=CONFIG_COLS, how="inner"
    )
    rows = []

    for sample in (1, 2):
        sources = [f"normal_{sample}", f"master_{sample}"]
        subset = selected[selected["source"].isin(sources)]

        for test_source in sources:
            games = load_encoded_split(processed_root, test_source, "test", data_version)

            for k, group in subset.groupby("k", sort=True):
                loader = make_loader(games, k=k, seed=seed)

                for path, entries in group.groupby("weights_path", sort=False):
                    cfg = entries.iloc[0]
                    model = MODEL_CLASSES[cfg["backbone"]](
                        k=k, kernel_size=int(cfg["kernel_size"]), head_type=cfg["head"]
                    )
                    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
                    summary, _, _ = test_model(model.to(device), loader, device)
                    del model

                    for entry in entries.to_dict("records"):
                        rows.append({
                            "train": entry["source"], "test": test_source,
                            **{col: entry[col] for col in CONFIG_COLS},
                            "restored_on": entry["restored_on"],
                            "selected_epoch": entry["selected_epoch"],
                            **summary,
                        })

    return pd.DataFrame(rows)
