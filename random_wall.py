"""Make random walls from a seed, in separate groups."""

import math
import random

from rules import find_position, start_state
from wall import Wall

# A wall is known by its seed. The groups share no seeds, so a climber is never
# tested on a wall it has practiced on.
TRAINING_SEEDS = range(1000, 1500)
VALIDATION_SEEDS = range(20000, 20130)
TEST_SEEDS = range(40000, 40250)
HEIGHT_TEST_SEEDS = range(50000, 50130)  # only for the test of other heights
STRENGTH_TEST_SEEDS = range(60000, 60130)  # only for the test of other strengths
PRACTICE_TEST_SEEDS = range(70000, 70130)  # only for the test of practice in rounds

# Where the climber practices on its own climbs: new walls in every round.
FIRST_OWN_CLIMB_SEED = 2000
OWN_CLIMB_WALLS = 500  # in one round
MOST_ROUNDS = 36  # one more would use the validation walls

WIDTH = 200
HEIGHT = 340
FINISH_HOLD = 4
MIN_HOLD_DISTANCE = 22  # cm; added holds must be further than this from all others


def own_climb_seeds(round_number):
    """The walls of one round of practice on own climbs. The first round is 1."""
    if not 1 <= round_number <= MOST_ROUNDS:
        raise ValueError(f"There is no round {round_number}, only 1 to {MOST_ROUNDS}")
    first = FIRST_OWN_CLIMB_SEED + (round_number - 1) * OWN_CLIMB_WALLS
    return range(first, first + OWN_CLIMB_WALLS)


def make_random_wall(seed):
    """Make a wall from a seed. The same seed always gives the same wall.

    Holds 0 to 3 are the start for the left foot, right foot, left hand and
    right hand. Hold 4 is the finish for both hands.
    """
    rng = random.Random(seed)
    center = rng.randint(60, 140)
    holds = {
        0: (center - rng.randint(12, 25), 30),
        1: (center + rng.randint(12, 25), 30),
        2: (center - rng.randint(10, 25), rng.randint(130, 149)),
        3: (center + rng.randint(10, 25), rng.randint(130, 149)),
        FINISH_HOLD: (rng.randint(40, 160), rng.randint(285, 310)),
    }

    # Try random places, and keep only those that are far enough from every hold.
    # There is always room: even 14 holds cover only a small part of the wall.
    hold_count = len(holds) + rng.randint(3, 9)
    while len(holds) < hold_count:
        place = (rng.randint(25, 175), rng.randint(60, 299))
        if all(math.dist(place, hold) > MIN_HOLD_DISTANCE for hold in holds.values()):
            holds[len(holds)] = place

    return Wall(
        width=WIDTH,
        height=HEIGHT,
        holds=holds,
        start={"left_foot": 0, "right_foot": 1, "left_hand": 2, "right_hand": 3},
        finish={"left_hand": FINISH_HOLD, "right_hand": FINISH_HOLD},
    )


def is_usable(wall, body, config):
    """Whether the climber can hold the start position."""
    position, _ = find_position(start_state(wall, config), body, wall, config)
    return position is not None
