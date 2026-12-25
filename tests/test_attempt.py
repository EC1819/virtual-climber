import random
from dataclasses import replace

import pytest

from attempt import FINISHED, OUT_OF_MOVES, average_hold_height, run_attempt
from random_wall import make_random_wall
from rules import (
    BALANCE,
    LIMBS,
    REACH,
    Move,
    PositionCache,
    State,
    find_position,
    is_legal_move,
    start_state,
    try_move,
)
from run_random import run_seed
from test_rules import BODY, CONFIG, START, WALL

START_SCORE = 86.25  # average of the start holds: (30 + 30 + 140 + 145) / 4
CLIMB_TO_FINISH = [
    Move("left_foot", 5),
    Move("right_foot", 8),
    Move("left_hand", 6),
    Move("left_foot", 2),
    Move("right_hand", 12),
    Move("left_hand", 12),
]


def run(candidate):
    return run_attempt(candidate, BODY, WALL, CONFIG)


def test_same_seed_gives_the_same_result():
    def run_with(seed):
        cache = PositionCache(BODY, WALL, CONFIG)
        return run_seed(seed, 300, BODY, WALL, CONFIG, cache)

    assert run_with(3) == run_with(3)
    assert run_with(3) != run_with(4)


def test_illegal_move_is_skipped_at_no_cost():
    illegal = Move("left_foot", 1)  # the right foot is on hold 1
    legal = Move("left_foot", 5)
    assert not is_legal_move(START, illegal)

    attempt = run([illegal, legal])

    assert attempt == run([legal])
    assert attempt.moves == (legal,)
    assert attempt.ending == OUT_OF_MOVES
    assert run([illegal]).state.energy == CONFIG.starting_energy


def test_a_fall_ends_the_attempt():
    too_far = Move("left_hand", 12)
    attempt = run([too_far, *CLIMB_TO_FINISH])

    assert attempt.ending == REACH
    assert attempt.moves == (too_far,)
    assert attempt.score == START_SCORE


def test_score_is_the_highest_average_not_the_last():
    # Up with the left foot, then back down to where it started.
    attempt = run([Move("left_foot", 5), Move("left_foot", 0)])

    assert attempt.ending == OUT_OF_MOVES
    assert average_hold_height(attempt.state, WALL) == START_SCORE
    assert attempt.score == (80 + 30 + 140 + 145) / 4


def test_a_finish_scores_above_1000():
    unused = Move("left_foot", 0)
    attempt = run([*CLIMB_TO_FINISH, unused])

    assert attempt.ending == FINISHED
    assert attempt.moves == tuple(CLIMB_TO_FINISH)
    assert attempt.score > 1000
    assert attempt.score == pytest.approx(1000 + attempt.state.energy)
    # The feet end on holds 2 and 8, and both hands on hold 12.
    assert attempt.best_height == (140 + 115 + 300 + 300) / 4


def test_cache_gives_the_same_answers_as_find_position():
    rng = random.Random(0)
    choices = [None, *WALL.holds]
    cache = PositionCache(BODY, WALL, CONFIG)
    states = [
        State(*(rng.choice(choices) for _ in LIMBS), energy=rng.uniform(0, 100))
        for _ in range(2000)
    ]
    # Purely random holds are nearly always out of reach, so add states from
    # around the start, where many positions are allowed.
    states += [
        replace(START, **{limb: hold, other: other_hold})
        for limb in LIMBS
        for other in LIMBS
        for hold in choices
        for other_hold in choices
    ]

    answers = [find_position(state, BODY, WALL, CONFIG) for state in states]
    assert {reason for _, reason in answers} >= {None, REACH, "balance"}

    assert [cache.find_position(state) for state in states] == answers
    # The second time, every answer comes from the cache.
    stored = len(cache.answers)
    assert [cache.find_position(state) for state in states] == answers
    assert len(cache.answers) == stored


def test_kept_limb_tables_give_the_same_answers_as_new_ones():
    wall = make_random_wall(1000)  # a training wall
    start = start_state(wall, CONFIG)
    rng = random.Random(0)
    choices = [None, *wall.holds]
    states = [
        State(*(rng.choice(choices) for _ in LIMBS), energy=100) for _ in range(1000)
    ]
    # As above, add states around the start, where many positions are allowed.
    states += [
        replace(start, **{limb: hold, other: other_hold})
        for limb in LIMBS
        for other in LIMBS
        for hold in choices
        for other_hold in choices
    ]

    # Without a cache, every question makes its own tables.
    answers = [find_position(state, BODY, wall, CONFIG) for state in states]
    assert {reason for _, reason in answers} == {None, REACH, BALANCE}

    # Calling the function itself skips the kept answers, so all of these come
    # from the same few tables. The second round shows that using them changed nothing.
    cache = PositionCache(BODY, wall, CONFIG)
    for _ in range(2):
        with_tables = [
            find_position(state, BODY, wall, CONFIG, cache) for state in states
        ]
        assert with_tables == answers
    assert len(cache.limb_tables) == len(LIMBS) * len(wall.holds)


def test_try_move_gives_the_same_result_with_a_cache():
    cache = PositionCache(BODY, WALL, CONFIG)
    state = start_state(WALL, CONFIG)
    for move in CLIMB_TO_FINISH[:3]:
        expected = try_move(state, move, BODY, WALL, CONFIG)
        assert try_move(state, move, BODY, WALL, CONFIG, cache) == expected
        state = expected.state

    fall = Move("left_hand", 1)  # far below, out of reach
    expected = try_move(state, fall, BODY, WALL, CONFIG)
    assert expected.fall_reason is not None
    assert try_move(state, fall, BODY, WALL, CONFIG, cache) == expected
