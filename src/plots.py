"""Charts of the project.

Every function returns a matplotlib Figure and never saves or shows it:
the command line saves it as PNG (fig.savefig) and the Streamlit app
draws it (st.pyplot). Both interfaces get the same charts.

Figure is used directly instead of pyplot, so no global state is kept
between charts and no window is opened.
"""

from matplotlib.figure import Figure  # ONE INDEPENDENT FIGURE PER CHART
from matplotlib.patches import Patch  # COLOUR SQUARES FOR A LEGEND
import numpy as np  # POLYFIT: STRAIGHT LINE OF A SCATTER

# COMMON STYLE: SAME COLOURS IN THE PNGS AND IN THE APP
BLUE = "#2a78d6"  # MAIN SERIES (PREDICTED, CORRECT, POSITIVE)
ORANGE = "#eb6834"  # SECOND SERIES (REAL, MISSED, NEGATIVE)
INK = "#52514e"  # AXES AND TEXT
GRID = "#e4e3df"  # BACKGROUND GRID


def _new_chart(title, width=8, height=5):
    """Create a figure with one axes in the common style."""

    fig = Figure(figsize=(width, height), layout="constrained")
    ax = fig.add_subplot()
    _style(ax, title)

    return fig, ax


def _style(ax, title):
    """Light grid, no top/right border, grey text."""

    ax.set_title(title, loc="left", color="black")
    ax.spines[["top", "right"]].set_visible(False)  # ONLY THE AXES THAT MATTER
    ax.spines[["left", "bottom"]].set_color(INK)
    ax.tick_params(colors=INK)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)  # GRID BEHIND THE BARS


def season_chart(prediction, top=5):
    """Predicted vs real share of the top players of one season.

    Args:
        prediction: DataFrame returned by model.predict_season.
        top: number of players shown.

    Returns:
        Figure with horizontal bars, best player at the top.
    """

    rows = prediction.head(top).iloc[::-1]  # REVERSED: BARH DRAWS FROM THE BOTTOM
    season = int(prediction["Year"].iloc[0])

    fig, ax = _new_chart(f"Season {season}: predicted vs real MVP share", height=1 + 0.6 * len(rows))

    y = range(len(rows))  # ONE POSITION PER PLAYER
    ax.barh([i + 0.2 for i in y], rows["Predicted"], height=0.38, color=BLUE, label="Predicted")
    ax.barh([i - 0.2 for i in y], rows["Share"], height=0.38, color=ORANGE, label="Real")

    ax.set_yticks(list(y), rows["Player"])
    ax.set_xlabel("MVP vote share")
    ax.set_xlim(0, 1)  # SHARE IS ALWAYS 0..1
    ax.grid(axis="y", visible=False)  # ONLY VERTICAL GRID LINES
    ax.legend(frameon=False, loc="lower right")

    return fig


def accuracy_chart(summary):
    """Rank the model gave to the real MVP in every season.

    Args:
        summary: first value returned by model.evaluate.

    Returns:
        Figure with one bar per season; rank 1 = correct prediction.
    """

    fig, ax = _new_chart("Rank of the real MVP in the model's prediction", width=10, height=4)

    colors = [BLUE if correct else ORANGE for correct in summary["Correct"]]  # HIT / MISS
    ax.bar(summary["Year"], summary["MVP rank"], color=colors, width=0.7)

    legend = [Patch(color=BLUE, label="Correct (rank 1)"), Patch(color=ORANGE, label="Missed")]
    ax.legend(handles=legend, frameon=False, loc="upper left")  # ONE BAR CALL -> LEGEND BY HAND

    ax.set_xlabel("Season (end year)")
    ax.set_ylabel("Rank of the real MVP")
    ax.yaxis.get_major_locator().set_params(integer=True)  # RANKS ARE WHOLE NUMBERS
    ax.grid(axis="x", visible=False)

    return fig


def coefficients_chart(weights):
    """Weight of each statistic in the model.

    Args:
        weights: Series returned by model.coefficients.

    Returns:
        Figure with horizontal bars, biggest effect at the top.
    """

    fig, ax = _new_chart("What the model weighs (standardised coefficients)", height=5)

    weights = weights.iloc[::-1]  # BIGGEST AT THE TOP
    colors = [BLUE if w > 0 else ORANGE for w in weights]  # RAISES / LOWERS THE SHARE
    ax.barh(weights.index, weights.values, color=colors)

    ax.axvline(0, color=INK, linewidth=0.8)  # ZERO LINE
    ax.set_xlabel("Effect of +1 standard deviation on the predicted share")
    ax.grid(axis="y", visible=False)

    return fig


def actual_vs_predicted_chart(predictions):
    """Real share against predicted share of every vote receiver.

    A perfect model would put every point on the dashed line y = x.

    Args:
        predictions: second value returned by model.evaluate.

    Returns:
        Scatter Figure, the MVP of each season in orange.
    """

    candidates = predictions[predictions["Share"] > 0]  # PLAYERS WITH VOTES (THE REST ARE ALL 0)
    mvps = candidates.loc[candidates.groupby("Year")["Share"].idxmax()]  # HIGHEST SHARE OF EACH SEASON

    fig, ax = _new_chart("Real vs predicted MVP share (each season predicted by the others)", width=7, height=6)

    ax.scatter(candidates["Predicted"], candidates["Share"], s=14, alpha=0.5, color=BLUE, label="Vote receivers")
    ax.scatter(mvps["Predicted"], mvps["Share"], s=30, color=ORANGE, label="MVP of the season")
    ax.plot([0, 1], [0, 1], linestyle="--", color=INK, label="Perfect prediction (y = x)")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted share")
    ax.set_ylabel("Real share")
    ax.legend(frameon=False, loc="upper left")

    return fig


def residuals_chart(predictions):
    """Model diagnostics: residuals vs fitted values and histogram of residuals.

    Residual = real share - predicted share. A good linear model has
    residuals around 0 with no pattern.

    Args:
        predictions: second value returned by model.evaluate.

    Returns:
        Figure with two charts side by side.
    """

    candidates = predictions[predictions["Share"] > 0]  # SAME PLAYERS THE MODEL IS TRAINED ON
    residuals = candidates["Share"] - candidates["Predicted"]

    fig = Figure(figsize=(11, 4.5), layout="constrained")
    left, right = fig.subplots(1, 2)  # TWO CHARTS IN ONE FIGURE

    _style(left, "Residuals vs predicted")
    left.scatter(candidates["Predicted"], residuals, s=14, alpha=0.5, color=BLUE)
    left.axhline(0, linestyle="--", color=ORANGE)  # 0 = NO ERROR
    left.set_xlabel("Predicted share")
    left.set_ylabel("Residual (real - predicted)")

    _style(right, "Histogram of residuals")
    right.hist(residuals, bins=30, color=BLUE)
    right.axvline(0, linestyle="--", color=ORANGE)
    right.set_xlabel("Residual (real - predicted)")
    right.set_ylabel("Number of players")
    right.grid(axis="x", visible=False)

    return fig


def stat_vs_share_chart(df, stats=("PTS", "W/L%")):
    """Scatter of one statistic against the MVP share, with its straight line.

    Args:
        df: DataFrame returned by data.eligible_players.
        stats: statistics to show, one chart each.

    Returns:
        Figure with one scatter per statistic (vote receivers only).
    """

    candidates = df[df["Share"] > 0]  # PLAYERS WITH VOTES

    fig = Figure(figsize=(5 * len(stats), 4.5), layout="constrained")
    axes = fig.subplots(1, len(stats), sharey=True)  # SAME SHARE SCALE ON EVERY CHART

    for ax, stat in zip(axes, stats):
        x, y = candidates[stat], candidates["Share"]
        r = x.corr(y)  # PEARSON CORRELATION

        _style(ax, f"{stat} vs MVP share (r = {r:.2f})")
        ax.scatter(x, y, s=14, alpha=0.5, color=BLUE)

        slope, intercept = np.polyfit(x, y, 1)  # LEAST SQUARES LINE: y = slope * x + intercept
        ax.plot([x.min(), x.max()], [slope * x.min() + intercept, slope * x.max() + intercept], color=ORANGE)

        ax.set_xlabel(stat)

    axes[0].set_ylabel("MVP vote share")

    return fig
