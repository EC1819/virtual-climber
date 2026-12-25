"""Does it help the chosen climber to know how strong it is?

    python compare_strengths.py           on the validation walls
    python compare_strengths.py --test    the fair test, which runs only once

One hand can hold 25, 33, 50, 75 or 100% of the climber's weight. The solver first
finds which walls each of these climbers can climb. Then the chosen climber gets one
attempt on each of those walls, in two versions: one knows its real strength, and
one always thinks that one hand can hold half of its weight.

Compare the two rows of one strength with each other, not one strength with another:
every strength has its own list of climbable walls.

The test uses walls that nothing has used before. This was fixed before it ran:
- The question: over all five strengths together, does the climber finish more walls
  if it knows its strength?
- Every strength is shown, and no strength, wall or setting changes afterwards.
- At 50% the guess is right, so both versions make the same climbs. Any difference
  comes from the other four strengths.
"""

from dataclasses import replace

from body import build_body
from comparison import PROJECT_FOLDER, Comparison, run_script
from features import describe_body
from random_wall import STRENGTH_TEST_SEEDS
from secret_walls import STRENGTH_TEST

# Only strength / weight matters. At 100 kg, a percentage is also a number of kg.
WEIGHT = 100

ALWAYS_HALF = "always 50%"
KNOWS = "real strength"


def body_of_strength(measurements, percent):
    """My lengths, and hands that can each hold this percentage of the weight."""
    return build_body({**measurements, "weight": WEIGHT, "hand_strength": percent})


def own_bodies(body, practiced_height):
    knows = describe_body(body, practiced_height)
    return {ALWAYS_HALF: replace(knows, strength_ratio=0.5), KNOWS: knows}


STRENGTHS = Comparison(
    description="Compare climbers of five strengths.",
    values=(25, 33, 50, 75, 100),
    make_body=body_of_strength,
    own_bodies=own_bodies,
    own_weight=False,
    validation_file=PROJECT_FOLDER / "results" / "strength_walls.json",
    test_seeds=STRENGTH_TEST_SEEDS,
    test_file=STRENGTH_TEST,
    solving="hands that hold {}% of the weight",
    value_title="strength",
    value_label="{}%",
    version_title="it uses",
    only_finished={
        ALWAYS_HALF: "if it always uses 50%",
        KNOWS: "if it knows its strength",
    },
)


def main(arguments=None):
    run_script(STRENGTHS, arguments)


if __name__ == "__main__":
    main()
