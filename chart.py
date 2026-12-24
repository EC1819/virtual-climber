"""Draw the progress of one evolution run as an image file."""

from matplotlib.figure import Figure

LINE_COLOR = "#257de0"
TEXT_COLOR = "#333333"
QUIET_COLOR = "#767676"
GRID_COLOR = "#e4e4e4"


def save_chart(path, seed, heights, first_finish, random_height):
    """Save a chart with the best height per generation.

    heights has one number per generation. first_finish is a generation number
    (counting from 1), or None. random_height is the best random climber.
    """
    generations = range(1, len(heights) + 1)

    # Using Figure directly, instead of pyplot, means no window can ever open.
    figure = Figure(figsize=(8, 4.5), layout="constrained")
    axes = figure.subplots()

    axes.axhline(
        random_height, color=QUIET_COLOR, linestyle="--", linewidth=1.5,
        label=f"Best random climber ({random_height:.1f} cm)",
    )
    axes.plot(
        generations, heights, color=LINE_COLOR, linewidth=2,
        label="Best climber of the generation",
    )
    if first_finish is not None:
        height = heights[first_finish - 1]
        axes.plot(
            first_finish, height, "o", color=LINE_COLOR, markersize=10,
            markeredgecolor="white", markeredgewidth=2,
            label=f"First finish (generation {first_finish})",
        )

    axes.set_title(f"Evolution compared with random climbers, seed {seed}", loc="left")
    axes.set_xlabel("Generation")
    axes.set_ylabel("Highest average hold height (cm)")
    axes.set_xlim(0, len(heights) + 1)
    axes.margins(y=0.12)
    axes.grid(axis="y", color=GRID_COLOR)
    axes.set_axisbelow(True)
    axes.spines[["top", "right"]].set_visible(False)
    axes.tick_params(colors=TEXT_COLOR)
    axes.legend(loc="lower right", frameon=False, labelcolor=TEXT_COLOR)

    figure.savefig(path, dpi=150)
