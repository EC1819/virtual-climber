"""The body, costs and most walls are fixed here, so tuning config.json or
filling in climber.json does not break these tests.

The hands here never get tired: they have endless strength, and effort and
crossing cost nothing. test_strength.py is about those rules."""

import math
from dataclasses import replace
from pathlib import Path

import pytest

from body import build_body
from features import OwnBody
from rules import (
    BALANCE,
    ENERGY,
    REACH,
    Config,
    Move,
    State,
    find_position,
    is_finished,
    is_legal_move,
    start_state,
    try_move,
)
from wall import Wall, load_wall

BODY = build_body({"height": 160.7, "hand_strength": math.inf})
# What the networks are told about BODY. They can't work with an endless number.
OWN_BODY = OwnBody(strength_ratio=0.5, scale=1.0)
CONFIG = Config(
    starting_energy=100,
    move_cost=5,
    bend_cost=10,
    grid_step=5,
    balance_margin=10,
    min_leg_fold=0.4,
    centering_distance=50,
    effort_cost=0,
    crossing_cost=0,
    effort_weight=0.5,
    wall_distance=0.15,
)
WALL = load_wall(Path(__file__).parent.parent / "walls" / "wall_1.json")
START = start_state(WALL, CONFIG)


def make_wall(holds):
    return Wall(width=200, height=340, holds=holds, start={}, finish={})


def test_start_position_is_allowed():
    position, reason = find_position(START, BODY, WALL, CONFIG)

    assert reason is None
    assert position.hip_center == (100, 110)


def test_a_move_that_works():
    result = try_move(START, Move("left_hand", 6), BODY, WALL, CONFIG)

    assert result.fall_reason is None
    assert result.state.left_hand == 6
    assert result.state.right_hand == START.right_hand
    position, _ = find_position(result.state, BODY, WALL, CONFIG)
    assert result.state.energy == pytest.approx(100 - 5 - 10 * position.bend)
    assert START.left_hand == 2  # the old state is unchanged


def test_hold_out_of_reach():
    result = try_move(START, Move("left_hand", 12), BODY, WALL, CONFIG)

    assert result.state is None
    assert result.fall_reason == REACH


def test_unbalanced_position():
    # Left hand and left foot are in one column, almost a full stretch apart.
    # That forces the body to the right of both holds. The right foot, further
    # right, keeps the climber balanced until it is lifted.
    wall = make_wall({0: (98, 20), 1: (98, 215), 2: (130, 40), 3: (120, 40)})
    state = State(1, None, 0, 2, energy=100)
    assert find_position(state, BODY, wall, CONFIG)[1] is None

    result = try_move(state, Move("right_foot", 3), BODY, wall, CONFIG)

    assert result.state is None
    assert result.fall_reason == BALANCE


def test_lifting_the_only_hand_is_a_balance_fall():
    state = replace(START, right_hand=None)
    result = try_move(state, Move("left_hand", 6), BODY, WALL, CONFIG)

    assert result.fall_reason == BALANCE


def test_running_out_of_energy():
    tired = replace(START, energy=5)  # enough for the base cost, not the bend
    result = try_move(tired, Move("left_hand", 6), BODY, WALL, CONFIG)

    assert result.state is None
    assert result.fall_reason == ENERGY


def test_hold_can_be_too_close():
    # A coarse grid leaves (80, 80) as the only point the foot allows. The left
    # shoulder is then at about (64, 126).
    coarse = replace(CONFIG, grid_step=80)
    state = State(1, None, 0, None, energy=100)

    at_shoulder = make_wall({0: (80, 0), 1: (64, 126)})
    assert find_position(state, BODY, at_shoulder, coarse) == (None, REACH)

    a_bit_higher = make_wall({0: (80, 0), 1: (64, 150)})
    assert find_position(state, BODY, a_bit_higher, coarse)[0].hip_center == (80, 80)


def test_leg_cannot_fold_past_the_limit():
    # As above, (80, 80) is the only possible point, so the left hip is at
    # (72, 80). The limit is 0.4 x leg length = 34.1 cm.
    coarse = replace(CONFIG, grid_step=80)
    state = State(1, None, 0, None, energy=100)

    folded_too_far = make_wall({0: (72, 46.5), 1: (64, 150)})  # 33.5 cm away
    assert find_position(state, BODY, folded_too_far, coarse) == (None, REACH)

    just_enough_room = make_wall({0: (72, 45.5), 1: (64, 150)})  # 34.5 cm away
    assert find_position(state, BODY, just_enough_room, coarse)[1] is None


def test_centering_keeps_the_body_near_the_middle_of_its_holds():
    # Both holds are at x = 100. Without centering, the straightest position is
    # as far left as the 10 cm balance margin allows.
    wall = make_wall({0: (100, 40), 1: (100, 220)})
    state = State(1, None, 0, None, energy=100)

    weak = replace(CONFIG, centering_distance=1_000_000)
    strong = replace(CONFIG, centering_distance=1)

    assert find_position(state, BODY, wall, weak)[0].hip_center[0] == 90
    assert find_position(state, BODY, wall, strong)[0].hip_center[0] == 100


def test_feet_must_be_below_the_hips():
    wall = make_wall({0: (100, 100), 1: (100, 40)})
    assert find_position(State(0, None, 1, None, 100), BODY, wall, CONFIG)[1] is None

    foot_above_hand = State(1, None, 0, None, 100)
    assert find_position(foot_above_hand, BODY, wall, CONFIG) == (None, REACH)


def test_only_two_hands_may_share_a_hold():
    assert is_legal_move(START, Move("left_hand", 3))
    assert not is_legal_move(START, Move("left_foot", 1))  # the other foot is there
    assert not is_legal_move(START, Move("left_hand", 0))  # a foot is there
    assert not is_legal_move(START, Move("left_hand", 2))  # already on it


def test_climbing_to_the_finish():
    moves = [
        Move("left_foot", 5),
        Move("right_foot", 8),
        Move("left_hand", 6),
        Move("left_foot", 2),
        Move("right_hand", 12),
        Move("left_hand", 12),
    ]
    state = START
    for move in moves:
        assert not is_finished(state, WALL)
        result = try_move(state, move, BODY, WALL, CONFIG)
        assert result.fall_reason is None
        state = result.state

    assert is_finished(state, WALL)
    assert state.energy == pytest.approx(55.7, abs=0.1)
