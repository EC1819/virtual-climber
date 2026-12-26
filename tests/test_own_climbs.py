"""These tests don't need the trained networks in models/."""

import math
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest
import torch

import own_climbs
from chosen_climber import build_climbers
from features import OwnBody, move_features, waste_features
from network import MoveNetwork, WasteNetwork
from network_climber import climb, peeking_chooser
from own_climbs import (
    Examples,
    add_climb,
    climb_round,
    own_climbers,
    wall_examples,
    watch_climb,
)
from random_wall import is_usable, make_random_wall
from rules import (
    BALANCE,
    ENERGY,
    REACH,
    STRENGTH,
    PositionCache,
    find_position,
    legal_moves,
    try_move,
)
from solver import cheapest_finish
from test_rules import BODY, CONFIG

SEEDS = range(6)  # not in any group
CLIMBING = {
    "confidence_level": 0.5,
    "round": 0,
    "waste_confidence_levels": [0.5],
    "use_waste_network": True,
}


@pytest.fixture
def networks():
    torch.manual_seed(0)
    return MoveNetwork(), WasteNetwork()


def rested(state):
    return replace(state, energy=math.inf)


def works(state, move, climber, wall):
    """What the rules say when they are asked directly, without a cache."""
    return try_move(rested(state), move, climber, wall, CONFIG).state is not None


def clumsy_chooser(wall, climber, safe_moves):
    """Makes some safe moves, and then one that is a fall.

    Untrained networks fall at once, so with them there is not much to watch.
    """
    choose_safe = peeking_chooser(wall, climber, CONFIG)
    asked = 0

    def choose(situation):
        nonlocal asked
        asked += 1
        if asked <= safe_moves:
            return choose_safe(situation)
        for move in situation.moves:
            if not works(situation.state, move, climber, wall):
                return move

    return choose


def usable_climbers(seeds):
    for seed in seeds:
        wall = make_random_wall(seed)
        for climber in own_climbers(1, seed, BODY):
            if is_usable(wall, climber, CONFIG):
                yield wall, climber


def examples_of(situations, wall, climber):
    examples = Examples()
    add_climb(examples, situations, wall, climber, CONFIG)
    return examples


def least_energy(state, wall, climber, cache):
    """The energy needed to finish from here, found by the other search."""
    start = {limb: getattr(state, limb) for limb in wall.start}
    solution = cheapest_finish(climber, replace(wall, start=start), CONFIG, cache)
    return math.inf if solution is None else solution.cost


def test_first_network_examples_match_the_rules():
    labels = Counter()
    for wall, climber in usable_climbers(SEEDS):
        choose = clumsy_chooser(wall, climber, 3)
        _, situations = watch_climb(wall, climber, CONFIG, choose)
        examples = examples_of(situations, wall, climber)

        own_body = OwnBody(climber.hand_strength / climber.weight, scale=1.0)
        features, worked = [], []
        for situation in situations:
            state = situation.state
            position, _ = find_position(state, climber, wall, CONFIG)
            for move in legal_moves(state, wall):
                about = (state, move, wall, position.hip_center, own_body)
                features.append(move_features(*about))
                worked.append(int(works(state, move, climber, wall)))
        assert examples.move_features == features
        assert examples.worked == worked
        labels.update(worked)
    assert labels[0] > 100 and labels[1] > 100


def test_energy_examples_match_the_other_search():
    checked = 0
    # Searching again is slow. Three of these four climbers can finish their wall.
    for wall, climber in usable_climbers((1, 5)):
        cache = PositionCache(climber, wall, CONFIG)
        choose = clumsy_chooser(wall, climber, 1)
        _, situations = watch_climb(wall, climber, CONFIG, choose)
        examples = examples_of(situations, wall, climber)

        own_body = OwnBody(climber.hand_strength / climber.weight, scale=1.0)
        features, wastes = [], []
        for situation in situations:
            state = rested(situation.state)
            best = least_energy(state, wall, climber, cache)
            if best == math.inf:
                continue
            position, _ = find_position(state, climber, wall, CONFIG)
            for move in legal_moves(state, wall):
                # With 1000 energy instead of endless, we can see what a move costs.
                full = replace(state, energy=1000)
                after = try_move(full, move, climber, wall, CONFIG).state
                if after is None:
                    continue
                about = (state, move, wall, position.hip_center, own_body)
                features.append(waste_features(*about))
                total = 1000 - after.energy + least_energy(after, wall, climber, cache)
                wastes.append(min(total - best, 30))
        assert examples.waste_features == features
        assert examples.wastes == pytest.approx(wastes, abs=1e-9)
        checked += len(wastes)
    assert checked == 24 + 33 + 34


def test_the_situation_before_a_fall_is_included():
    falls = 0
    for wall, climber in usable_climbers(SEEDS):
        choose = clumsy_chooser(wall, climber, 3)
        attempt, situations = watch_climb(wall, climber, CONFIG, choose)
        if attempt.ending not in (REACH, BALANCE, STRENGTH):
            continue
        assert len(situations) == len(attempt.moves)
        assert situations[-1].state == attempt.state  # the last one on the wall

        examples = examples_of(situations[-1:], wall, climber)
        moves = legal_moves(attempt.state, wall)
        assert len(examples.worked) == len(moves)
        assert examples.worked[moves.index(attempt.moves[-1])] == 0
        falls += 1
    assert falls >= 5


def test_a_move_that_only_costs_too_much_energy_works():
    tired = replace(CONFIG, starting_energy=12)
    falls = 0
    for wall, climber in usable_climbers(SEEDS):
        choose = peeking_chooser(wall, climber, tired)
        attempt, situations = watch_climb(wall, climber, tired, choose)
        if attempt.ending != ENERGY:
            continue
        examples = Examples()
        add_climb(examples, situations[-1:], wall, climber, tired)
        moves = legal_moves(attempt.state, wall)
        assert examples.worked[moves.index(attempt.moves[-1])] == 1
        falls += 1
    assert falls >= 5


def test_watching_does_not_change_the_climb(networks):
    for wall, climber in usable_climbers(SEEDS):
        own_body = OwnBody(climber.hand_strength / climber.weight, scale=1.0)
        for choose in (
            build_climbers(*networks, CLIMBING, own_body).chosen,
            peeking_chooser(wall, climber, CONFIG),
        ):
            watched, _ = watch_climb(wall, climber, CONFIG, choose)
            assert watched == climb(wall, climber, CONFIG, choose)


def test_without_a_way_to_the_finish_there_are_no_energy_examples():
    wall = make_random_wall(1)
    # The finish is far out of reach of every other hold.
    wall = replace(wall, holds={hold: wall.holds[hold] for hold in range(5)})
    climber = replace(BODY, weight=60, hand_strength=50)
    assert cheapest_finish(climber, wall, CONFIG) is None

    choose = clumsy_chooser(wall, climber, 0)
    _, situations = watch_climb(wall, climber, CONFIG, choose)
    examples = examples_of(situations, wall, climber)
    assert len(examples.worked) == len(examples.move_features) > 0
    assert examples.waste_features == examples.wastes == []


def test_round_and_wall_decide_the_climbers():
    climbers = own_climbers(1, 2000, BODY)
    assert climbers == own_climbers(1, 2000, BODY)
    assert len(climbers) == 2
    assert climbers[0] != climbers[1]
    assert climbers != own_climbers(2, 2000, BODY)
    assert climbers != own_climbers(1, 2001, BODY)

    for climber in climbers:
        assert 40 <= climber.weight <= 100
        assert 10 <= climber.hand_strength <= 50
        # Everything else is the same as my own body.
        own = {"weight": BODY.weight, "hand_strength": BODY.hand_strength}
        assert replace(climber, **own) == BODY


def test_a_climber_that_cannot_hold_the_start_is_skipped(networks, monkeypatch):
    monkeypatch.setattr(own_climbs, "is_usable", lambda *about: False)
    assert wall_examples(1, 1, BODY, CONFIG, *networks, CLIMBING) == Examples()


def test_a_round_is_the_same_as_its_walls_one_by_one(networks, monkeypatch):
    monkeypatch.setattr(own_climbs, "own_climb_seeds", lambda number: SEEDS)
    result = climb_round(3, BODY, CONFIG, *networks, CLIMBING)

    walls = [
        wall_examples(seed, 3, BODY, CONFIG, *networks, CLIMBING) for seed in SEEDS
    ]
    for group, features, labels in (
        ("moves", "move_features", "worked"),
        ("waste", "waste_features", "wastes"),
    ):
        data = result[group]
        rows = [row for wall in walls for row in getattr(wall, features)]
        np.testing.assert_array_equal(data["features"], np.array(rows, np.float32))
        answers = [label for wall in walls for label in getattr(wall, labels)]
        np.testing.assert_array_equal(
            data["labels"], np.array(answers, data["labels"].dtype)
        )
        assert list(data["seeds"]) == [
            seed for seed, wall in zip(SEEDS, walls) for _ in getattr(wall, labels)
        ]
    endings = [ending for wall in walls for ending in wall.endings]
    assert result["endings"] == Counter(endings)
    assert len(endings) > len(SEEDS)
