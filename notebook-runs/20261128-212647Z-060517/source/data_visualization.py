import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_outcomes(games):
    counts = games["Result"].value_counts()

    counts.plot(kind="bar")

    plt.title("Game Outcome Distribution")
    plt.xlabel("Result")
    plt.ylabel("Number of Games")
    plt.tight_layout()
    plt.show()


def plot_ratings(games):
    plt.hist(games["WhiteElo"].dropna(), bins=30, alpha=0.6, label="White")
    plt.hist(games["BlackElo"].dropna(), bins=30, alpha=0.6, label="Black")

    plt.title("Player Rating Distribution")
    plt.xlabel("Elo Rating")
    plt.ylabel("Number of Players")
    plt.legend()
    plt.tight_layout()
    plt.show()



def plot_elo_difference_vs_outcome(games, bin_width=100):

    data = games[["WhiteElo", "BlackElo", "Result"]].copy()

    # Convert ratings to numeric values
    data["WhiteElo"] = pd.to_numeric(data["WhiteElo"], errors="coerce")
    data["BlackElo"] = pd.to_numeric(data["BlackElo"], errors="coerce")

    # Keep decisive games only
    data = data[data["Result"].isin(["1-0", "0-1"])].dropna()

    # Elo difference and White win indicator
    data["elo_diff"] = data["WhiteElo"] - data["BlackElo"]
    data["white_win"] = (data["Result"] == "1-0").astype(int)

    # Group games by Elo difference
    data["elo_bin"] = (
        np.floor(data["elo_diff"] / bin_width) * bin_width
    )

    grouped = data.groupby("elo_bin")["white_win"].agg(
        ["mean", "count"]
    )

    # Remove bins with too few games
    grouped = grouped[grouped["count"] >= 10]

    plt.figure(figsize=(9, 5))
    plt.plot(grouped.index, grouped["mean"], marker="o")

    plt.axhline(0.5, linestyle="--", color="gray")
    plt.axvline(0, linestyle="--", color="gray")

    plt.xlabel("White Elo - Black Elo")
    plt.ylabel("White Win Rate")
    plt.title("Elo Difference vs. Game Outcome")
    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()




def get_top_openings(games, n=10):

    counts = (
        games.groupby(["ECO", "Opening"])
        .size()
        .reset_index(name="Games")
        .sort_values("Games", ascending=False)
        .head(n)
        .reset_index(drop=True)
    )

    return counts


def get_top_openings_by_category(games, n=5):

    data = games[["ECO", "Opening"]].dropna().copy()

    # Keep valid ECO codes
    data["ECO"] = data["ECO"].astype(str).str.strip()
    data = data[data["ECO"].str.fullmatch(r"[A-E]\d{2}")]

    # Extract category letter
    data["Category"] = data["ECO"].str[0]

    # Count games by category, ECO, and opening
    counts = (
        data.groupby(["Category", "ECO", "Opening"])
        .size()
        .reset_index(name="Games")
    )

    # Select top N openings from each category
    top_openings = (
        counts.sort_values(
            ["Category", "Games"],
            ascending=[True, False]
        )
        .groupby("Category")
        .head(n)
        .reset_index(drop=True)
    )

    return top_openings


def plot_opening_distribution(games):

    # Extract valid ECO codes
    data = games["ECO"].dropna().astype(str).str.strip()
    data = data[data.str.fullmatch(r"[A-E]\d{2}")]

    # Separate ECO letter and number
    letters = data.str[0]
    numbers = data.str[1:].astype(int)

    # Count games for every ECO code
    counts = pd.crosstab(letters, numbers)

    # Include all possible ECO codes, even if absent
    counts = counts.reindex(
        index=list("ABCDE"),
        columns=range(100),
        fill_value=0
    )

    # Plot heatmap
    plt.figure(figsize=(20, 4))

    sns.heatmap(
        counts,
        cmap="Blues",
        cbar_kws={"label": "Number of Games"},
        xticklabels=5,
        yticklabels=True
    )

    plt.title("Opening Distribution by ECO Code")
    plt.xlabel("ECO Number")
    plt.ylabel("ECO Letter")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()


def plot_eco_category_distribution(games):

    eco = games["ECO"].dropna().astype(str).str.strip()
    eco = eco[eco.str.fullmatch(r"[A-E]\d{2}")]

    # Count ECO categories A-E
    counts = eco.str[0].value_counts().reindex(
        list("ABCDE"), fill_value=0
    )

    plt.figure(figsize=(8, 5))
    plt.bar(counts.index, counts.values)

    plt.title("Opening Distribution by ECO Category")
    plt.xlabel("ECO Category")
    plt.ylabel("Number of Games")
    plt.tight_layout()
    plt.show()


def plot_eco_category_details(games):

    eco = games["ECO"].dropna().astype(str).str.strip()
    eco = eco[eco.str.fullmatch(r"[A-E]\d{2}")]

    fig, axes = plt.subplots(5, 1, figsize=(16, 14))

    for i, letter in enumerate("ABCDE"):

        category = eco[eco.str[0] == letter]
        numbers = category.str[1:].astype(int)

        counts = numbers.value_counts().reindex(
            range(100), fill_value=0
        )

        axes[i].bar(counts.index, counts.values, width=1)

        axes[i].set_title(f"ECO Category {letter}")
        axes[i].set_xlabel("ECO Number")
        axes[i].set_ylabel("Games")
        axes[i].set_xlim(-1, 100)
        axes[i].set_xticks(range(0, 100, 5))

    plt.tight_layout()
    plt.show()



def plot_time_control_distribution(games):

    # Separate base time and increment
    times = games["TimeControl"].astype(str).str.extract(
        r"^(\d+)\+(\d+)$"
    ).astype(float)

    times.columns = ["Base", "Increment"]
    times = times.dropna()

    # Convert base time from seconds to minutes
    times["Base"] = times["Base"] / 60

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Base time distribution
    base_counts = times["Base"].value_counts().sort_index()

    axes[0].bar(
        range(len(base_counts)),
        base_counts.values
    )
    axes[0].set_xticks(range(len(base_counts)))
    axes[0].set_xticklabels(
        [f"{x:g}" for x in base_counts.index],
        rotation=90
    )
    axes[0].set_title("Base Time Distribution")
    axes[0].set_xlabel("Initial Time (Minutes)")
    axes[0].set_ylabel("Number of Games")

    # Increment distribution
    increment_counts = times["Increment"].value_counts().sort_index()

    axes[1].bar(
        range(len(increment_counts)),
        increment_counts.values
    )
    axes[1].set_xticks(range(len(increment_counts)))
    axes[1].set_xticklabels(
        [f"{x:g}" for x in increment_counts.index],
        rotation=90
    )
    axes[1].set_title("Increment Distribution")
    axes[1].set_xlabel("Increment (Seconds)")
    axes[1].set_ylabel("Number of Games")

    plt.tight_layout()
    plt.show()


def plot_event_distribution(games):

    counts = games["Event"].value_counts()

    plt.figure(figsize=(10, 5))
    counts.plot(kind="bar")

    plt.title("Game Event Distribution")
    plt.xlabel("Event")
    plt.ylabel("Number of Games")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.show()



def plot_game_lengths(games, parse_game):

    lengths = []

    for movetext in games["movetext"]:
        try:
            positions = parse_game(movetext)
            lengths.append(len(positions))
        except (ValueError, TypeError):
            continue

    plt.figure(figsize=(10, 5))
    plt.hist(lengths, bins=40, edgecolor="black")

    plt.axvline(
        9, color="red", linestyle="--",
        label="Minimum for 9 bins"
    )

    plt.title("Game Length Distribution")
    plt.xlabel("Number of Plies (Half-Moves)")
    plt.ylabel("Number of Games")
    plt.legend()
    plt.tight_layout()
    plt.show()


def compare_training_games(normal_games, master_games):
    games = pd.concat(
        [
            normal_games.assign(population="Normal"),
            master_games.assign(population="Master"),
        ],
        ignore_index=True,
    )
    populations = ["Normal", "Master"]
    colors = ["tab:blue", "tab:orange"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)

    # Outcome proportions within each population.
    outcomes = pd.crosstab(games["Result"], games["population"], normalize="columns")
    
    
    outcomes = outcomes.reindex(
        index=["1-0", "1/2-1/2", "0-1"], columns=populations, fill_value=0
    )
    outcomes.index = ["White win", "Draw", "Black win"]
    (100 * outcomes).plot.bar(ax=axes[0, 0], color=colors, rot=0)
    axes[0, 0].set(title="Game outcomes", xlabel="", ylabel="Games (%)")

    # Choose the displayed openings using both populations with equal weight.
    opening_names = games["Opening"].astype("string").str.strip()
    opening_names = opening_names.replace({"": pd.NA, "?": pd.NA})

    openings = pd.crosstab(
        opening_names,
        games["population"],
        normalize="columns",
    ).reindex(columns=populations, fill_value=0)


    top = openings.mean(axis=1).nlargest(6).index
    if len(top):
        (100 * openings.loc[top].iloc[::-1]).plot.barh(
            ax=axes[0, 1], color=colors
        )
    axes[0, 1].set(
        title="Six most common openings", xlabel="Games with known opening (%)",
        ylabel="",
    )

    white = pd.to_numeric(games["WhiteElo"], errors="coerce")
    black = pd.to_numeric(games["BlackElo"], errors="coerce")
    ratings = pd.concat([white, black]).dropna()
    if len(ratings):
        bins = np.histogram_bin_edges(ratings, bins=25)
        for population, color in zip(populations, colors):
            mask = games["population"].eq(population)
            values = pd.concat([white[mask], black[mask]]).dropna()
            if len(values):
                axes[1, 0].hist(
                    values, bins=bins, density=True, histtype="step",
                    linewidth=2, color=color, label=population,
                )
        axes[1, 0].legend()
    axes[1, 0].set(title="Player ratings", xlabel="Elo", ylabel="Density")

    games["elo_bin"] = ((white - black) // 100) * 100 + 50
    games["white_score"] = games["Result"].map({
        "1-0": 1.0, "1/2-1/2": 0.5, "0-1": 0.0,
    })
    grouped = games.groupby(["population", "elo_bin"])["white_score"].agg(
        ["mean", "count"]
    ).reset_index()

    for population, color in zip(populations, colors):
        points = grouped[
            grouped["population"].eq(population) & grouped["count"].ge(5)
        ]
        axes[1, 1].plot(
            points["elo_bin"], points["mean"], ".-",
            color=color, label=population,
        )
    axes[1, 1].axhline(0.5, color="gray", linestyle="--", linewidth=1)
    axes[1, 1].set(
        title="Elo difference vs. outcome",
        xlabel="White Elo − Black Elo (100-point bins, ≥5 games)",
        ylabel="Mean White score", ylim=(0, 1),
    )
    axes[1, 1].legend()
    plt.show()