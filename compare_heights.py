"""Do rescaled distances help the chosen climber when its height changes?

    python compare_heights.py           on the validation walls
    python compare_heights.py --test    the fair test, which runs only once

The solver first finds which walls each height can climb. Then the chosen climber
gets one attempt on each of those walls, with and without rescaled distances (see
features.py).

Compare the two rows of one height with each other, not one height with another:
every height has its own list of climbable walls.

The test uses walls that nothing has used before. This was fixed before it ran:
- The question: over all seven heights together, does the chosen climber finish
  more walls with rescaled distances than without?
- Every height is shown, and no height, wall or setting changes afterwards.
"""

from dataclasses import replace

from body import build_body, scale_measurements
from comparison import PROJECT_FOLDER, Comparison, run_script
from features import describe_body
from random_wall import HEIGHT_TEST_SEEDS
from secret_walls import HEIGHT_TEST

NOT_RESCALED = "not rescaled"
RESCALED = "rescaled"


def body_of_height(measurements, height):
    return build_body(scale_measurements(measurements, height))


def own_bodies(body, practiced_height):
    rescaled = describe_body(body, practiced_height)
    return {NOT_RESCALED: replace(rescaled, scale=1.0), RESCALED: rescaled}


HEIGHTS = Comparison(
    description="Compare climbers of seven heights.",
    values=(140, 150, 160, 170, 180, 190, 200),
    make_body=body_of_height,
    own_bodies=own_bodies,
    own_weight=True,
    validation_file=PROJECT_FOLDER / "results" / "height_walls.json",
    test_seeds=HEIGHT_TEST_SEEDS,
    test_file=HEIGHT_TEST,
    solving="{} cm",
    value_title="height",
    value_label="{}",
    version_title="distances",
    only_finished={NOT_RESCALED: "without rescaling", RESCALED: "with rescaling"},
)


def main(arguments=None):
    run_script(HEIGHTS, arguments)


if __name__ == "__main__":
    main()
