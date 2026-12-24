"""Draw charts of evolution and of training as image files."""

from matplotlib.figure import Figure

LINE_COLOR = "#257de0"
TEXT_COLOR = "#333333"
QUIET_COLOR = "#767676"
GRID_COLOR = "#e4e4e4"

# The dots are only as wide as the line, so they show up only when a line has a
# single point and would otherwise be invisible.
LINE_STYLE = {
    "color": LINE_COLOR,
    "linewidth": 2,
    "marker": "o",
    "markersize": 2,
    "markeredgewidth": 0,
}


def make_chart(seed, heights, energies, first_finish, random_height, starting_energy):
    """Make a chart with two panels: height before the first finish, energy after.

    Before a finish the score is the height, and after it the energy left. So
    each panel shows what evolution was improving at that point.

    heights and energies have one number per generation, for its best climber.
    first_finish is a generation number (counting from 1), or None.
    """
    generations = list(range(1, len(heights) + 1))
    # How many generations come before the first finish.
    unfinished = len(heights) if first_finish is None else first_finish - 1

    # Using Figure directly, instead of pyplot, means no window can ever open.
    figure = Figure(figsize=(8, 6), layout="constrained")
    top, bottom = figure.subplots(2, 1, sharex=True)
    figure.suptitle(
        f"Evolution compared with random climbers, seed {seed}", color=TEXT_COLOR
    )

    top.axhline(
        random_height, color=QUIET_COLOR, linestyle="--", linewidth=1.5,
        label=f"Best random climber ({random_height:.1f} cm)",
    )
    top.plot(
        generations[:unfinished], heights[:unfinished],
        label="Best climber of the generation", **LINE_STYLE,
    )
    top.set_ylabel("Highest average\nhold height (cm)")
    top.margins(y=0.12)
    top.legend(loc="lower right", frameon=False, labelcolor=TEXT_COLOR)

    bottom.set_ylabel("Energy left\nat the finish")
    bottom.set_ylim(0, starting_energy)
    bottom.set_xlabel("Generation")
    bottom.set_xlim(0, len(heights) + 1)

    if first_finish is None:
        bottom.text(
            0.5, 0.5, "did not finish", transform=bottom.transAxes,
            ha="center", va="center", color=TEXT_COLOR, fontsize=14,
        )
    else:
        bottom.plot(generations[unfinished:], energies[unfinished:], **LINE_STYLE)
        for axes in (top, bottom):
            axes.axvline(first_finish, color=QUIET_COLOR, linewidth=1)
        # x is a generation, y is a part of the panel's height: just above the top.
        top.text(
            first_finish, 1.02, f"First finish: generation {first_finish}",
            transform=top.get_xaxis_transform(), ha="center", color=TEXT_COLOR,
        )

    for axes in (top, bottom):
        axes.grid(axis="y", color=GRID_COLOR)
        axes.set_axisbelow(True)
        axes.spines[["top", "right"]].set_visible(False)
        axes.tick_params(colors=TEXT_COLOR)
    return figure


def save_chart(path, *chart_values):
    """Make a chart and save it. Takes the same values as make_chart."""
    make_chart(*chart_values).savefig(path, dpi=150)


def save_loss_chart(path, training_losses, validation_losses):
    """Save a chart with the loss after every epoch. Lower is better."""
    epochs = range(1, len(training_losses) + 1)
    figure = Figure(figsize=(8, 4.5), layout="constrained")
    axes = figure.subplots()
    axes.plot(epochs, validation_losses, label="Validation", **LINE_STYLE)
    axes.plot(
        epochs, training_losses, color=QUIET_COLOR, linestyle="--", linewidth=2,
        label="Training",
    )

    axes.set_title("Loss of the network after every epoch", loc="left")
    axes.set_xlabel("Epoch")
    axes.set_ylabel("Loss (lower is better)")
    axes.set_ylim(bottom=0)
    axes.set_xticks(epochs)
    axes.grid(axis="y", color=GRID_COLOR)
    axes.set_axisbelow(True)
    axes.spines[["top", "right"]].set_visible(False)
    axes.tick_params(colors=TEXT_COLOR)
    axes.legend(loc="upper right", frameon=False, labelcolor=TEXT_COLOR)
    figure.savefig(path, dpi=150)
