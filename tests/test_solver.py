from dataclasses import replace
from itertools import product
from pathlib import Path

import pytest

from attempt import FINISHED, run_attempt
from rules import LIMBS, Move, PositionCache
from solver import cheapest_finish
from test_rules import BODY, CONFIG, WALL
from wall import Wall, load_wall

# The start holds of wall 1, and one hold above the hands to finish on.
TINY_WALL = Wall(
    width=200,
    height=340,
    holds={0: (80, 30), 1: (120, 30), 2: (85, 140), 3: (115, 145), 4: (100, 175)},
    start={"left_foot": 0, "right_foot": 1, "left_hand": 2, "right_hand": 3},
    finish={"left_hand": 4, "right_hand": 4},
)
IMPOSSIBLE = load_wall(
    Path(__file__).parent.parent / "walls" / "wall_impossible.json"
)


def test_tiny_wall_by_hand():
    # Every move costs 5. Both hands have to move once, so the best is 2 x 5.
    flat_cost = replace(CONFIG, bend_cost=0)
    solution = cheapest_finish(BODY, TINY_WALL, flat_cost)

    assert solution.cost == pytest.approx(10)
    assert set(solution.moves) == {Move("left_hand", 4), Move("right_hand", 4)}
    assert len(solution.moves) == 2
    assert solution.fits_budget


def test_tiny_wall_against_trying_everything():
    solution = cheapest_finish(BODY, TINY_WALL, CONFIG)
    # A move costs at least 5, so 4 moves cost at least 20. The best costs less,
    # so it is enough to try every list of up to 3 moves.
    assert solution.cost < 20

    cache = PositionCache(BODY, TINY_WALL, CONFIG)
    all_moves = [Move(limb, hold) for limb in LIMBS for hold in TINY_WALL.holds]
    attempts = [
        run_attempt(moves, BODY, TINY_WALL, CONFIG, cache)
        for moves in product(all_moves, repeat=3)
    ]
    most_left = max(a.state.energy for a in attempts if a.ending == FINISHED)
    assert CONFIG.starting_energy - solution.cost == pytest.approx(most_left)


def test_finish_that_costs_more_than_the_budget():
    little_energy = replace(CONFIG, bend_cost=0, starting_energy=9)
    solution = cheapest_finish(BODY, TINY_WALL, little_energy)

    assert solution.cost == pytest.approx(10)  # still found
    assert not solution.fits_budget


def test_solution_on_wall_1_can_really_be_climbed():
    solution = cheapest_finish(BODY, WALL, CONFIG)
    attempt = run_attempt(solution.moves, BODY, WALL, CONFIG)

    assert attempt.ending == FINISHED
    assert attempt.moves == solution.moves
    energy_used = CONFIG.starting_energy - attempt.state.energy
    assert energy_used == pytest.approx(solution.cost)


def test_impossible_wall_has_no_finish():
    assert cheapest_finish(BODY, IMPOSSIBLE, CONFIG) is None


def test_impossible_wall_is_wall_1_with_the_top_moved_up():
    moved = {
        hold: (x, y + 120 if y >= 200 else y) for hold, (x, y) in WALL.holds.items()
    }
    assert IMPOSSIBLE == replace(WALL, height=460, holds=moved)
