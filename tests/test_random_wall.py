import math
from dataclasses import replace

import pytest

from attempt import FINISHED, run_attempt
from random_wall import (
    HEIGHT_TEST_SEEDS,
    PRACTICE_TEST_SEEDS,
    STRENGTH_TEST_SEEDS,
    TEST_SEEDS,
    TRAINING_SEEDS,
    VALIDATION_SEEDS,
    is_usable,
    make_random_wall,
    own_climb_seeds,
)
from solve_walls import solve_seed
from solver import cheapest_finish
from test_rules import BODY, CONFIG

MANY_SEEDS = range(500)  # not in any of the six groups


def test_same_seed_gives_the_same_wall():
    assert make_random_wall(1) == make_random_wall(1)
    assert make_random_wall(1) != make_random_wall(2)


def test_added_holds_are_never_too_close_to_another_hold():
    for seed in MANY_SEEDS:
        holds = make_random_wall(seed).holds
        for added in range(5, len(holds)):
            for other in holds:
                if other != added:
                    assert math.dist(holds[added], holds[other]) > 22


def test_holds_follow_the_recipe():
    hold_counts = set()
    for seed in MANY_SEEDS:
        wall = make_random_wall(seed)
        (left_foot, right_foot, left_hand, right_hand, finish) = (
            wall.holds[hold] for hold in range(5)
        )
        added = [wall.holds[hold] for hold in range(5, len(wall.holds))]
        hold_counts.add(len(added))

        assert (wall.width, wall.height) == (200, 340)
        assert left_foot[1] == right_foot[1] == 30
        assert 24 <= right_foot[0] - left_foot[0] <= 50
        assert 20 <= right_hand[0] - left_hand[0] <= 50
        assert all(130 <= y <= 149 for _, y in (left_hand, right_hand))
        assert 40 <= finish[0] <= 160 and 285 <= finish[1] <= 310
        assert all(25 <= x <= 175 and 60 <= y <= 299 for x, y in added)
        assert all(isinstance(n, int) for hold in wall.holds.values() for n in hold)
    assert hold_counts == set(range(3, 10))


GROUPS = (
    TRAINING_SEEDS,
    VALIDATION_SEEDS,
    TEST_SEEDS,
    HEIGHT_TEST_SEEDS,
    STRENGTH_TEST_SEEDS,
    PRACTICE_TEST_SEEDS,
)


def test_groups_share_no_seeds():
    assert [len(seeds) for seeds in GROUPS] == [500, 130, 250, 130, 130, 130]
    assert len(set().union(*GROUPS)) == 500 + 130 + 250 + 130 + 130 + 130


def test_groups_never_change():
    assert [(seeds[0], seeds[-1]) for seeds in GROUPS] == [
        (1000, 1499),
        (20000, 20129),
        (40000, 40249),
        (50000, 50129),
        (60000, 60129),
        (70000, 70129),
    ]


def test_own_climbs_have_their_own_walls():
    assert own_climb_seeds(1) == range(2000, 2500)
    assert own_climb_seeds(2) == range(2500, 3000)

    rounds = [own_climb_seeds(number) for number in range(1, 11)]
    assert len(set().union(*rounds)) == 10 * 500  # the rounds share no walls either
    assert set().union(*rounds).isdisjoint(set().union(*GROUPS))


def test_the_last_round_stops_before_the_validation_walls():
    assert own_climb_seeds(36)[-1] == VALIDATION_SEEDS[0] - 1
    for number in (0, 37):
        with pytest.raises(ValueError, match=f"no round {number}"):
            own_climb_seeds(number)


def test_wall_with_a_start_nobody_can_hold_is_not_usable():
    wall = make_random_wall(1)
    hands_out_of_reach = {**wall.holds, 2: (90, 330), 3: (110, 330)}

    assert is_usable(wall, BODY, CONFIG)
    assert not is_usable(replace(wall, holds=hands_out_of_reach), BODY, CONFIG)


@pytest.mark.parametrize("seed", range(8))
def test_climbable_means_the_solver_moves_really_work(seed):
    answer = solve_seed(seed, BODY, CONFIG)
    wall = make_random_wall(seed)
    solution = cheapest_finish(BODY, wall, CONFIG)

    if answer["climbable"]:
        attempt = run_attempt(solution.moves, BODY, wall, CONFIG)
        assert attempt.ending == FINISHED
        assert attempt.state.energy == pytest.approx(answer["best_energy_left"])
    else:
        assert solution is None or not solution.fits_budget
        assert answer["best_energy_left"] is None
