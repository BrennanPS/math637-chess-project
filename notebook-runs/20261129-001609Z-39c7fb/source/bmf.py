import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PyBMF.models import Asso


def run_bmf(X, n_factors=10, tau=0.5):

    model = Asso(tau=tau, k=n_factors)

    # Disable automatic visualization
    model.show_matrix = lambda *args, **kwargs: None

    model.fit(
        X.astype(np.int32),
        task="reconstruction",
        save_model=False,
        show_result=False,
        show_logs=False,
        display=False
    )

    return model, model.U, model.V


def plot_bmf_factor(V, factor_index, ax=None, title=None):

    factor = V[:, factor_index]

    if hasattr(factor, "toarray"):
        factor = factor.toarray()

    factor = np.asarray(factor).reshape(8, 8, 12)

    symbols = [
        "♙", "♘", "♗", "♖", "♕", "♔",
        "♟", "♞", "♝", "♜", "♛", "♚"
    ]

    standalone = ax is None
    if standalone:
        _, ax = plt.subplots(figsize=(6, 6))

    for row in range(8):
        for col in range(8):

            color = "#EEEED2" if (row + col) % 2 == 0 else "#769656"

            ax.add_patch(
                plt.Rectangle((col, row), 1, 1, color=color)
            )

            active = np.flatnonzero(factor[row, col])

            for i, channel in enumerate(active):
                ax.text(
                    col + 0.5,
                    row + 0.5 + 0.17 * i,
                    symbols[channel],
                    ha="center",
                    va="center",
                    fontsize=22
                )

    ax.set_xlim(0, 8)
    ax.set_ylim(8, 0)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(8) + 0.5, list("abcdefgh"))
    ax.set_yticks(np.arange(8) + 0.5, list("87654321"))

    ax.set_title(title if title is not None else f"BMF Factor {factor_index + 1}")

    if standalone:
        plt.show()

    return ax


def summarize_factors(U):
    activations = U.toarray() if hasattr(U, "toarray") else np.asarray(U)
    counts = np.count_nonzero(activations, axis=0)

    summary = pd.DataFrame({
        "Factor": np.arange(1, activations.shape[1] + 1),
        "Active positions": counts,
        "Coverage (%)": 100 * counts / len(activations),
    }).set_index("Factor")

    return activations, summary


def plot_top_factors_side_by_side(normal, master, phase, top_n=5):
    """Compare the most prevalent factors within each population."""
    populations = [("Normal", normal), ("Master", master)]
    n_rows = min(top_n, max(len(summary) for _, (_, summary) in populations))

    if n_rows == 0:
        return

    phase_titles = {
        "all": "All positions",
        "early": "Early positions",
        "middle": "Middle positions",
        "late": "Late positions",
    }

    fig, axes = plt.subplots(
        n_rows, 2,
        figsize=(9, 3.8 * n_rows),
        squeeze=False,
        layout="constrained",
    )
    fig.suptitle(f"Most prevalent BMF factors — {phase_titles[phase]}", fontsize=16)

    for column, (population, (patterns, summary)) in enumerate(populations):
        # Factor number breaks ties when two factors have equal coverage.
        ranked = (
            summary.reset_index()
            .sort_values(["Active positions", "Factor"], ascending=[False, True])
            .head(n_rows)
        )

        for row, (_, factor) in enumerate(ranked.iterrows()):
            factor_id = int(factor["Factor"])
            coverage = factor["Coverage (%)"]
            title = (
                f"{population} #{row + 1} · Factor {factor_id}\n"
                f"{coverage:.1f}% of positions"
            )

            plot_bmf_factor(
                patterns,
                factor_id - 1,
                ax=axes[row, column],
                title=title,
            )

        for row in range(len(ranked), n_rows):
            axes[row, column].set_visible(False)

    plt.show()


def saved_factors(path, boards, meta, n_factors, tau):
    if not path.exists():
        _, u, v = run_bmf(boards, n_factors=min(n_factors, len(boards)), tau=tau)
        activity, _ = summarize_factors(u)
        patterns = v.toarray() if hasattr(v, "toarray") else np.asarray(v)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, activity=activity, patterns=patterns)
        tmp.replace(path)
    with np.load(path) as saved:
        activity, patterns = saved["activity"], saved["patterns"]
    _, summary = summarize_factors(activity)
    games = meta["game_id"].to_numpy()
    summary["distinct_games"] = [
        np.unique(games[col.astype(bool)]).size for col in activity.T
    ]
    return patterns, summary.sort_values("Active positions", ascending=False)


def compare_patterns(normal, master):
    a, b = normal.astype(int), master.astype(int)
    overlap = a.T @ b
    union = a.sum(axis=0)[:, None] + b.sum(axis=0) - overlap
    table = pd.DataFrame(overlap / np.maximum(union, 1),
                         index=np.arange(1, a.shape[1]+1), columns=np.arange(1, b.shape[1]+1))
    return table.stack().rename_axis(["normal_factor", "master_factor"]).rename("jaccard").nlargest(5)


def encode_patterns(boards, patterns):
    dictionary = (patterns != 0).astype(np.int16)
    active = np.zeros((len(boards), dictionary.shape[1]), dtype=np.uint8)
    for start in range(0, len(boards), 128):
        residual = 2 * boards[start:start+128].astype(np.int16) - 1
        ids = np.arange(len(residual))
        for _ in range(dictionary.shape[1]):
            gain = residual @ dictionary
            choice = gain.argmax(axis=1)
            improve = gain[ids, choice] > 0
            if not improve.any():
                break
            i, j = ids[improve], choice[improve]
            active[start+i, j] = 1
            residual[i] *= 1 - dictionary[:, j].T
    return active
