"""Does the climber finish more walls after practicing on its own climbs?

    python compare_practice.py           on the validation walls
    python compare_practice.py --test    the fair test, which runs only once

The climbers have the five strengths of compare_strengths.py, and the solver first
finds which walls each of them can climb. Then two versions of the climber get one
attempt on each of those walls. Before practice, it has the networks of round 0. After
practice, it has the networks of the chosen round in climbing.json. Each version uses
the level of its own round, and both know their real strength.

Compare the two rows of one strength with each other, not one strength with another:
every strength has its own list of climbable walls.

The test uses walls that nothing has used before. This was fixed before it ran:
- The question: over all five strengths together, does the climber finish more walls
  after practicing on its own climbs?
- Every strength is shown, and no strength, wall, round, level or other setting
  changes afterwards, also if practice didn't help.
"""

import sys

from chosen_climber import load_climbing_settings
from compare_strengths import STRENGTHS, body_of_strength
from comparison import Comparison, run_script
from features import describe_body
from random_wall import PRACTICE_TEST_SEEDS
from secret_walls import PRACTICE_TEST

BEFORE = "before practice"
AFTER = "after practice"


def own_bodies(body, practiced_height):
    """Both versions know the same about themselves. Only their rounds differ."""
    knows = describe_body(body, practiced_height)
    return {BEFORE: knows, AFTER: knows}


def rounds():
    chosen = load_climbing_settings()["round"]
    if chosen == 0:
        sys.exit("The chosen round is 0, so there is no practice to compare.")
    return {BEFORE: 0, AFTER: chosen}


PRACTICE = Comparison(
    description="Compare the climber before and after practice on its own climbs.",
    values=STRENGTHS.values,
    make_body=body_of_strength,
    own_bodies=own_bodies,
    own_weight=False,
    # The same climbers on the same validation walls, so the same answers.
    validation_file=STRENGTHS.validation_file,
    test_seeds=PRACTICE_TEST_SEEDS,
    test_file=PRACTICE_TEST,
    solving=STRENGTHS.solving,
    value_title=STRENGTHS.value_title,
    value_label=STRENGTHS.value_label,
    version_title="climber",
    only_finished={BEFORE: "before practice", AFTER: "after practice"},
    rounds=rounds,
)


def main(arguments=None):
    run_script(PRACTICE, arguments)


if __name__ == "__main__":
    main()
