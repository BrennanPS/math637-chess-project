from hashlib import sha256
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

import model_training as mt
from data_preprocessing import load_encoded_split, write_frame
from logistic_regression import make_logistic_inputs


def predict_logistic_positions(
    checkpoint, test_source, processed_root, data_version,
    games_per_chunk=64, split="test",
):
    games = load_encoded_split(
        processed_root, test_source, split, data_version,
        columns=["boards", "features", "sampled_indices", "Result"],
    )

    k = int(checkpoint["k"])
    model = joblib.load(checkpoint["model_path"])["model"]

    chunks = []

    for start in range(0, len(games), games_per_chunk):
        chunk = games.iloc[start:start + games_per_chunk]

        X, actual = make_logistic_inputs(chunk, k)
        predicted = model.predict(X)

        rows = [
            (start + game_number, bin_number, int(position_index))
            for game_number, indices in enumerate(chunk["sampled_indices"])
            for bin_number, position_index in enumerate(indices, start=1)
        ]

        positions = pd.DataFrame(
            rows,
            columns=["game_number", "bin", "position_index"],
        )

        positions["actual"] = actual
        positions["predicted"] = predicted

        chunks.append(positions)

    return pd.concat(chunks, ignore_index=True).assign(
        train=checkpoint["source"],
        test=test_source,
        model_path=checkpoint["model_path"],
        k=k,
        class_weight=checkpoint["class_weight"],
        C=checkpoint["C"],
    )


def saved_logistic_predictions(
    checkpoint, source, split, processed_root,
    data_version, folder,
):
    model_path = Path(checkpoint["model_path"])

    key = sha256(str((
        model_path.resolve(),
        model_path.stat().st_mtime_ns,
        source,
        split,
        data_version,
    )).encode()).hexdigest()[:20]

    path = Path(folder) / f"logistic_pred_{key}.parquet"

    if not path.exists():
        pred = predict_logistic_positions(
            checkpoint,
            source,
            processed_root,
            data_version,
            split=split,
        )

        write_frame(pred, path)

    return pd.read_parquet(path)


def selected_logistic_scores(
    winners, sources, split, processed_root,
    data_version, folder,
):
    rows = []

    for path, group in winners.groupby("model_path", sort=False):
        for source in sources:

            pred = saved_logistic_predictions(
                group.iloc[0],
                source,
                split,
                processed_root,
                data_version,
                folder,
            )

            a = pred["actual"]
            p = pred["predicted"]

            f = f1_score(
                a, p,
                labels=[0, 1, 2],
                average=None,
                zero_division=0,
            )

            scores = dict(
                games=pred["game_number"].nunique(),
                positions=len(a),
                draw_positions=int(a.eq(1).sum()),
                accuracy=a.eq(p).mean(),
                macro_f1=f.mean(),
                draw_f1=f[1],
            )

            for _, winner in group.iterrows():
                rows.append({
                    **winner[[
                        "source", "selected_by", "k",
                        "class_weight", "C",
                    ]].to_dict(),
                    "evaluated_on": source,
                    **scores,
                })

    return pd.DataFrame(rows)



def select_logistic_models(scores, metrics, top_n=1):
    rows = []

    for source, group in scores.groupby("source"):
        for metric in metrics:
            selected = (
                group.sort_values(metric, ascending=False)
                .head(top_n)
                .copy()
            )

            selected["selected_by"] = metric
            selected["rank"] = np.arange(1, len(selected) + 1)

            rows.append(selected)

    return pd.concat(rows, ignore_index=True)


def compare_logistic_regularization(scores, metric="macro_f1"):
    regularization = scores.pivot(
        index=["source", "k", "class_weight"],
        columns="C",
        values=metric,
    ).dropna()

    gains = regularization.sub(
        regularization[1.0], axis="index"
    )

    mean_scores = regularization.groupby(
        level=["source", "class_weight"]
    ).mean().T

    mean_gains = gains.groupby(
        level=["source", "class_weight"]
    ).mean().T

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 4),
        constrained_layout=True,
    )

    mean_scores.plot(ax=axes[0], marker="o")

    axes[0].set(
        title="Performance across regularization strengths",
        xlabel="C",
        ylabel=f"Mean validation {metric}",
        xscale="log",
    )

    mean_gains.plot(ax=axes[1], marker="o")

    axes[1].axhline(0, color="gray", linewidth=1)

    axes[1].set(
        title="Performance relative to C = 1",
        xlabel="C",
        ylabel=f"Change in validation {metric}",
        xscale="log",
    )

    for ax in axes:
        ax.set_xticks(mean_scores.index)
        ax.set_xticklabels(mean_scores.index)

    return fig, mean_scores, mean_gains


def compare_initial_models(scores, metric="macro_f1", restore="cross_entropy"):
    screen = scores.loc[
        scores["head"].eq("standard") & scores["restored_on"].eq(restore)
    ]

    history = screen.pivot(
        index=["source", "backbone", "kernel_size", "training_loss"],
        columns="k",
        values=metric,
    ).dropna()

    backbone = screen.pivot(
        index=["source", "k", "kernel_size", "training_loss"],
        columns="backbone",
        values=metric,
    ).dropna(subset=["CNN", "ResNet"])

    gains = history.sub(history[0], axis="index")
    backbone["resnet_minus_cnn"] = backbone["ResNet"] - backbone["CNN"]

    mean_scores = history.groupby(level=["source", "backbone"]).mean().T
    mean_gains = gains.groupby(level=["source", "backbone"]).mean().T
    paired = backbone.groupby(level=["source", "k"])["resnet_minus_cnn"]
    backbone_summary = paired.agg(
        mean_difference="mean",
        resnet_wins=lambda x: (x > 0).sum(),
        ties=lambda x: (x == 0).sum(),
        matched_pairs="size",
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)

    mean_scores.plot(ax=axes[0], marker="o")
    axes[0].set(
        title="Performance across history sizes",
        xlabel="Past board states (k)",
        ylabel=f"Mean validation {metric}",
        xticks=mean_scores.index,
    )

    backbone_summary["mean_difference"].unstack("source").plot(
        ax=axes[1], marker="o"
    )
    axes[1].axhline(0, color="gray", linewidth=1)
    axes[1].set(
        title="Matched backbone comparison",
        xlabel="Past board states (k)",
        ylabel=f"ResNet minus CNN validation {metric}",
        xticks=mean_scores.index,
    )

    return fig, mean_gains, backbone_summary


def predict_test_positions(
    checkpoint, test_source, processed_root, data_version, device,
    games_per_chunk=64, split="test",
):
    games = load_encoded_split(
        processed_root, test_source, split, data_version,
        columns=["boards", "features", "sampled_indices", "Result"],
    )

    k = int(checkpoint["k"])
    model = mt.MODEL_CLASSES[checkpoint["backbone"]](
        k=k,
        kernel_size=int(checkpoint["kernel_size"]),
        head_type=checkpoint["head"],
    )
    weights = torch.load(
        checkpoint["weights_path"], map_location="cpu", weights_only=True
    )
    model.load_state_dict(weights)
    model.to(device)
    del weights

    chunks = []
    for start in range(0, len(games), games_per_chunk):
        chunk = games.iloc[start:start + games_per_chunk]
        loader = mt.make_loader(chunk, k=k, shuffle=False)
        _, actual, predicted = mt.run_epoch(model, loader, device)

        rows = [
            (start + game_number, bin_number, int(position_index))
            for game_number, indices in enumerate(chunk["sampled_indices"])
            for bin_number, position_index in enumerate(indices, start=1)
        ]
        positions = pd.DataFrame(
            rows, columns=["game_number", "bin", "position_index"]
        )
        positions["actual"] = actual
        positions["predicted"] = predicted
        chunks.append(positions)

    return pd.concat(chunks, ignore_index=True).assign(
        train=checkpoint["source"],
        test=test_source,
        weights_path=checkpoint["weights_path"],
        restored_on=checkpoint["restored_on"],
        selected_epoch=checkpoint["selected_epoch"],
    )




def plot_outcomes(predictions, title, ax=None):
    ids = [0, 1, 2]
    actual = predictions["actual"]
    predicted = predictions["predicted"]

    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=ids, zero_division=0,
    )
    per_class = pd.DataFrame(
        {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "actual_positions": support,
            "predicted_positions": predicted.value_counts()
                                            .reindex(ids, fill_value=0)
                                            .to_numpy(),
        },
        index=mt.CLASS_NAMES,
    )

    counts = confusion_matrix(actual, predicted, labels=ids)
    shares = confusion_matrix(actual, predicted, labels=ids, normalize="true")

    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 4), constrained_layout=True)
    else:
        fig = ax.figure


    display = ConfusionMatrixDisplay(shares, display_labels=mt.CLASS_NAMES)
    display.plot(ax=ax, cmap="Blues", colorbar=False, include_values=False)
    display.im_.set_clim(0, 1)
    for row in ids:
        for col in ids:
            label = (
                f"{counts[row, col]}\n{shares[row, col]:.0%}"
                if support[row] else "0\n—"
            )
            ax.text(
                col, row, label, ha="center", va="center",
                color="white" if shares[row, col] > 0.5 else "black",
            )
    ax.set_title(title)
    return fig, per_class


def plot_game_progress(predictions, title, ax=None):
    rows = []
    for bin_number, group in predictions.groupby("bin", sort=True):
        actual = group["actual"]
        predicted = group["predicted"]
        _, _, f1, support = precision_recall_fscore_support(
            actual, predicted, labels=[0, 1, 2], zero_division=0,
        )
        rows.append({
            "bin": bin_number,
            "games": group["game_number"].nunique(),
            "draw_positions": int(support[1]),
            "accuracy": actual.eq(predicted).mean(),
            "macro_f1": f1.mean(),
            "draw_f1": f1[1] if support[1] else np.nan,
        })

    summary = pd.DataFrame(rows).set_index("bin")

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    else:
        fig = ax.figure

    summary[["accuracy", "macro_f1", "draw_f1"]].plot(ax=ax, marker="o")
    ax.set(
        title=title,
        xlabel="Position bin (early → late)",
        ylabel="Held-out score",
        xticks=summary.index,
        ylim=(0, 1.02),
    )
    return fig, summary



def compare_stability(results, metric="macro_f1", restore="cross_entropy"):
    scores = results.loc[results["restored_on"].eq(restore)].copy()

    scores[["train_population", "sample"]] = scores["train"].str.rsplit(
        "_", n=1, expand=True
    )
    scores["test_population"] = scores["test"].str.rsplit("_", n=1).str[0]

    within = scores.loc[scores["train"].eq(scores["test"])]
    stability = within.pivot(
        index=["train_population", *mt.CONFIG_COLS],
        columns="sample",
        values=metric,
    ).reindex(columns=["1", "2"])
    stability.columns = ["set_1", "set_2"]
    stability["set_2_minus_set_1"] = stability["set_2"] - stability["set_1"]

    transfer = scores.pivot(
        index=["sample", "test_population", *mt.CONFIG_COLS],
        columns="train_population",
        values=metric,
    ).reindex(columns=["normal", "master"])
    transfer.columns = ["trained_on_normal", "trained_on_master"]
    transfer["master_minus_normal"] = (
        transfer["trained_on_master"] - transfer["trained_on_normal"]
    )

    return stability, transfer

def saved_predictions(checkpoint, source, split, processed_root, data_version, device, folder):
    from hashlib import sha256
    from pathlib import Path
    from data_preprocessing import write_frame

    weights = Path(checkpoint["weights_path"])
    key = sha256(str((weights.resolve(), weights.stat().st_mtime_ns, source,
                      split, data_version)).encode()).hexdigest()[:20]
    path = folder / f"pred_{key}.parquet"
    if not path.exists():
        pred = predict_test_positions(checkpoint, source, processed_root, data_version,
                                      device, split=split)
        write_frame(pred, path)
    return pd.read_parquet(path)


def selected_scores(winners, sources, split, processed_root, data_version, device, folder):
    from sklearn.metrics import f1_score

    rows = []
    for path, group in winners.groupby("weights_path", sort=False):
        for source in sources:
            pred = saved_predictions(group.iloc[0], source, split, processed_root, data_version, device, folder)
            a, p = pred["actual"], pred["predicted"]
            f = f1_score(a, p, labels=[0,1,2], average=None, zero_division=0)
            scores = dict(games=pred["game_number"].nunique(), positions=len(a),
                          draw_positions=int(a.eq(1).sum()), accuracy=a.eq(p).mean(),
                          macro_f1=f.mean(), draw_f1=f[1])
            for _, winner in group.iterrows():
                rows.append({**winner[["source","selected_by",*mt.CONFIG_COLS,
                                      "restored_on","selected_epoch"]].to_dict(),
                             "evaluated_on":source, **scores})
    return pd.DataFrame(rows)
