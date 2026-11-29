import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


def run_pca(X, n_components=10, seed=None):
    pca = PCA(n_components=n_components, random_state=seed)

    X_pca = pca.fit_transform(X)

    return pca, X_pca


def plot_pca_piece_loadings(pca, component=0):
    piece_names = [
        "White pawn", "White knight", "White bishop",
        "White rook", "White queen", "White king",
        "Black pawn", "Black knight", "Black bishop",
        "Black rook", "Black queen", "Black king"
    ]

    weights = pca.components_[component].reshape(8, 8, 12)
    limit = np.abs(weights).max()

    fig, axes = plt.subplots(2, 6, figsize=(17, 6), constrained_layout=True )

    for channel, ax in enumerate(axes.flat):
        image = ax.imshow(
            weights[:, :, channel],
            cmap="coolwarm",
            vmin=-limit,
            vmax=limit
        )
        ax.set_title(piece_names[channel])
        ax.set_xticks([])
        ax.set_yticks([])

    fig.colorbar(
        image,
        ax=list(axes.flat),
        label="Loading",
        location="right",
        shrink=0.85,
        pad=0.02
    )
    fig.suptitle(f"PC{component + 1}: piece-square loadings")
        
    plt.show()


def plot_explained_variance(pca):
    variance = pd.Series(
        pca.explained_variance_ratio_,
        index=np.arange(1, len(pca.components_) + 1),
    )

    ax = variance.plot.bar(figsize=(7, 3.5), rot=0)
    ax.set(
        title="Variation explained by the principal components",
        xlabel="Principal component",
        ylabel="Fraction of total variance",
    )
    plt.tight_layout()
    plt.show()


def plot_pc1_progress(coordinates, metadata):
    frame = metadata.assign(PC1=coordinates[:, 0])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)

    points = axes[0].scatter(
        frame["move_number"], frame["PC1"],
        c=frame["piece_count"], cmap="viridis", s=12, alpha=0.55,
    )
    axes[0].set(
        xlabel="Full move number", ylabel="PC1 score",
        title="Does PC1 track game progress?",
    )
    fig.colorbar(points, ax=axes[0], label="Pieces remaining")

    frame.boxplot(column="PC1", by="bin", ax=axes[1], grid=False)
    axes[1].set(
        xlabel="Relative game bin", ylabel="PC1 score",
        title="PC1 across the same games",
    )
    fig.suptitle("")
    plt.show()

    return (
        frame[["PC1", "piece_count", "ply"]]
        .corr(method="spearman")
        .loc[["PC1"], ["piece_count", "ply"]]
    )


def plot_pc1_scatter(scores, meta, source):
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)

    points = ax.scatter(
        meta["move_number"],
        scores[:, 0],
        c=meta["piece_count"],
        cmap="viridis",
        vmin=2,
        vmax=32,
        s=14,
        alpha=0.7,
        linewidths=0,
    )

    ax.set(
        title=f"Does PC1 track game progress? · {source}",
        xlabel="Full move number",
        ylabel="PC1 score",
    )
    fig.colorbar(points, ax=ax, label="Pieces remaining")
    plt.show()


def component_summary(boards, meta, model, scores):
    # Each square has 12 piece channels: six White, then six Black.
    piece_counts = boards.reshape(-1, 64, 12).sum(axis=1).astype(int)
    white_pieces = piece_counts[:, :6].sum(axis=1)
    black_pieces = piece_counts[:, 6:].sum(axis=1)

    board_stats = pd.DataFrame({
        "ply": meta["ply"].to_numpy(),
        "total_pieces": white_pieces + black_pieces,
        "white_pieces": white_pieces,
        "black_pieces": black_pieces,
        "piece_count_difference": white_pieces - black_pieces,
    })

    pc_scores = pd.DataFrame(
        scores,
        columns=[f"PC{i + 1}" for i in range(scores.shape[1])],
    )

    correlations = (
        pd.concat([pc_scores, board_stats], axis=1)
        .corr(method="spearman")
        .loc[pc_scores.columns, board_stats.columns]
    )

    correlations.insert(0, "variance_pct", 100 * model.explained_variance_ratio_)
    return correlations.rename_axis("component").reset_index()
