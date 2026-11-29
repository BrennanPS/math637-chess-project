import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score

TASK_CLASSES = {
    "outcome": ["White win", "Draw", "Black win"],
    "opening": list("ABCDE"),
}


def run_kmeans(X, n_clusters=10, seed=42):

    kmeans = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init=10,
        random_state=seed
    )

    labels = kmeans.fit_predict(X)

    return kmeans, labels


def plot_kmeans_center(kmeans, cluster):
    piece_names = [
        "White pawn", "White knight", "White bishop",
        "White rook", "White queen", "White king",
        "Black pawn", "Black knight", "Black bishop",
        "Black rook", "Black queen", "Black king"
    ]

    center = kmeans.cluster_centers_[cluster].reshape(8, 8, 12)

    fig, axes = plt.subplots(2, 6, figsize=(15, 5.5), constrained_layout=True)

    for channel, ax in enumerate(axes.flat):
        image = ax.imshow(center[:, :, channel], cmap="viridis", vmin=0, vmax=1)
        ax.set_title(piece_names[channel])
        ax.set_xticks([])
        ax.set_yticks([])

    fig.colorbar(
        image, ax=axes.ravel().tolist(),
        location="right", pad=0.02, shrink=0.8,
        label="Fraction of cluster positions",
    )
    fig.suptitle(f"Cluster {cluster}: average piece occupancy")
    plt.show()


def make_cluster_targets(meta):
    targets = pd.DataFrame(index=meta.index)

    targets["outcome"] = meta["Result"].map({
        "1-0": "White win",
        "1/2-1/2": "Draw",
        "0-1": "Black win",
    })

    targets["opening"] = (
        meta["ECO"].astype("string").str.strip().str.upper()
        .str.extract(r"^([A-E])\d{2}$", expand=False)
    )

    return targets.reset_index(drop=True)


def score_forecasts(actual, probabilities, prior, task):
    valid = actual.notna()
    y = actual.loc[valid].to_numpy(dtype=str)
    p = probabilities.loc[valid.to_numpy()].to_numpy()
    classes = prior.index.to_numpy(dtype=str)

    if len(y) == 0:
        return {"games": 0, "macro_f1": np.nan}

    predicted = classes[p.argmax(axis=1)]

    labels = classes if task == "outcome" else np.unique(y)

    scores = {
        "games": len(y),
        "macro_f1": f1_score(
            y, predicted, labels=labels, average="macro", zero_division=0
        ),
    }

    if task == "outcome":
        scores["draw_games"] = int((y == "Draw").sum())
        scores["draw_f1"] = f1_score(
            y == "Draw", predicted == "Draw", zero_division=0
        )

    return scores


def cluster_sweep(splits, cluster_counts=range(2, 11), seed=42, tasks=None):
    if tasks is None:
        tasks = tuple(TASK_CLASSES)

    X_train, train = splits["train"]
    X_val, val = splits["val"]
    X_test, test = splits["test"]

    fits = {}
    rows = []
    distinct_boards = len(np.unique(X_train, axis=0))

    for k in sorted(set(cluster_counts)):
        if k > distinct_boards:
            continue

        model, train_groups = run_kmeans(X_train, n_clusters=k, seed=seed)
        val_groups = model.predict(X_val)
        tables = {}

        for task in tasks:
            classes = TASK_CLASSES[task]
            counts = pd.crosstab(pd.Series(train_groups), train[task]).reindex(
                index=range(k), columns=classes, fill_value=0
            )
            total = counts.to_numpy().sum()
            if total == 0:
                continue

            prior = counts.sum() / total
            cluster_sizes = counts.sum(axis=1).replace(0, np.nan)
            probabilities = counts.div(cluster_sizes, axis=0).fillna(prior)
            tables[task] = (counts, probabilities, prior)

            scores = score_forecasts(
                val[task], probabilities.iloc[val_groups], prior, task
            )
            rows.append({"k": k, "task": task, "train_inertia": model.inertia_, **scores})

        fits[k] = (model, tables)

    validation = pd.DataFrame(rows)
    if validation.empty:
        return validation, pd.DataFrame(), fits

    winners = (
        validation.dropna(subset=["macro_f1"])
        .sort_values(["macro_f1", "k"], ascending=[False, True])
        .drop_duplicates("task")
    )

    test_rows = []
    for winner in winners.itertuples():
        model, tables = fits[winner.k]
        _, probabilities, prior = tables[winner.task]
        test_groups = model.predict(X_test)

        scores = score_forecasts(
            test[winner.task], probabilities.iloc[test_groups], prior, winner.task
        )
        test_rows.append({
            "task": winner.task,
            "k": winner.k,
            "train_inertia": model.inertia_,
            "val_macro_f1": winner.macro_f1,
            **scores,
        })

    return validation, pd.DataFrame(test_rows), fits


def plot_cluster_percentages(counts, title, unit="games"):
    totals = counts.copy()
    totals.loc[f"All {unit}"] = counts.sum(axis=0)

    sizes = totals.sum(axis=1)
    percentages = totals.div(sizes.replace(0, np.nan), axis=0).mul(100)

    fig, ax = plt.subplots(
        figsize=(9, 2.2 + 0.38 * len(totals)),
        constrained_layout=True,
    )
    percentages.fillna(0).plot.barh(
        stacked=True, width=0.65, colormap="tab10", ax=ax
    )

    ax.set_yticklabels([
        f"{cluster} (n={n})" for cluster, n in sizes.items()
    ])
    ax.invert_yaxis()
    ax.set(xlim=(0, 100), xlabel=f"{unit.capitalize()} (%)", ylabel="Cluster", title=title)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=len(counts.columns),
    )
    plt.show()



def run_board_experiment(
    experiment, sources, processed_root, data_version,
    max_games, cluster_counts, seed, positions_per_game, opening_move=10,
):
    from data_preprocessing import get_analysis_positions, get_phase_positions

    tasks = {
        "opening": ("opening",),
        "early": ("opening",),
        "late": ("outcome",),
        "all": ("opening", "outcome"),
    }[experiment]
    results = []

    for source in sources:
        splits = {}
        for split in ("train", "val", "test"):
            if experiment == "opening":
                boards, meta = get_analysis_positions(
                    processed_root, source, data_version,
                    max_games=max_games, seed=seed, full_move=opening_move, split=split,
                )
            else:
                boards, meta = get_phase_positions(
                    source, split, experiment,
                    processed_root=processed_root,
                    data_version=data_version,
                    max_games=max_games,
                    seed=seed,
                    positions_per_game=positions_per_game,
                )

            if len(boards):
                splits[split] = boards, make_cluster_targets(meta)
                if split == "test":
                    test_ids = meta["game_id"].reset_index(drop=True)

        if len(splits) != 3:
            print(f"{source} · {experiment}: a split has no eligible positions.")
            continue

        _, scores, fits = cluster_sweep(splits, cluster_counts, seed, tasks)
        if scores.empty:
            print(f"{source} · {experiment}: insufficient data for selection.")
            continue

        scores = scores.rename(columns={"games": "scored_positions", "draw_games": "draw_positions"})
        scores["test_games"] = [
            test_ids[splits["test"][1][task].notna()].nunique() for task in scores["task"]
        ]
        results.append(scores.assign(source=source, experiment=experiment))

        for row in scores.itertuples():
            counts = fits[row.k][1][row.task][0]
            plot_cluster_percentages(
                counts, f"{source} · {experiment} · {row.task} · k={row.k}",
                unit="games" if experiment == "opening" else "positions",
            )

    return pd.concat(results, ignore_index=True) if results else pd.DataFrame()
