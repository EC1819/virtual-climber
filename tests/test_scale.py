"""Climbers of another height: do the networks get distances they understand?"""

import math
from dataclasses import asdict, replace

import pytest
import torch

import chosen_climber
import train_network
from body import build_body, scale_measurements
from features import OwnBody, describe_body, move_features, waste_features
from network import WASTE_SCALE, MoveNetwork, WasteNetwork, save_network
from network_climber import Situation, climb, lowest_waste_chooser, network_chooser
from random_wall import make_random_wall
from rules import Move, State
from test_rules import BODY, CONFIG, OWN_BODY, START, WALL, make_wall

OWN = {"height": 160.7, "hand_strength": math.inf}  # BODY in test_rules.py is made from this
SEEDS = range(12)  # not in any of the three groups

# One position, to work out by hand. The hips are at (100, 100).
HIPS = (100, 100)
HAND_WALL = replace(
    make_wall(
        {0: (90, 40), 1: (110, 40), 2: (80, 150), 3: (120, 150), 4: (150, 200), 5: (100, 290)}
    ),
    finish={"left_hand": 5, "right_hand": 5},
)
HAND_STATE = State(left_hand=2, right_hand=3, left_foot=0, right_foot=1, energy=100)


def test_numbers_of_a_taller_climber_worked_out_by_hand():
    # The networks practiced at 160 cm and the climber is 200 cm: 160 / 200 = 0.8.
    own_body = OwnBody(strength_ratio=0.6, scale=160 / 200)
    about = (HAND_STATE, Move("left_hand", 4), HAND_WALL, HIPS, own_body)

    # After the move the limbs are at (150, 200), (120, 150), (90, 40) and (110, 40).
    # Their average is (117.5, 107.5). So the left hand is 32.5 cm to the right of
    # it: 0.325 m, and 0.325 * 0.8 = 0.26.
    after = [0.26, 0.74, 0.02, 0.34, -0.22, -0.54, -0.06, -0.54]
    current = [-0.16, 0.4, 0.16, 0.4, -0.08, -0.48, 0.08, -0.48]  # from the hips
    target = [0.4, 0.8]  # 50 cm right and 100 cm up from the hips
    # These are not distances, so they are not scaled: the limb and the strength.
    others = [1, 0, 0, 0, 0.6]
    assert move_features(*about) == pytest.approx(after + current + target + others)

    finish_from_hips = [0, 1.52]  # 190 cm up
    finish_from_target = [-0.4, 0.72]  # 50 cm left and 90 cm up
    assert waste_features(*about) == pytest.approx(
        after + current + target + others + finish_from_hips + finish_from_target + [0]
    )


def test_finish_number_is_not_scaled():
    own_body = OwnBody(strength_ratio=0.6, scale=0.8)
    move = Move("right_hand", 5)
    features = waste_features(HAND_STATE, move, HAND_WALL, HIPS, own_body)

    assert features[18:22] == [0, 1, 0, 0]
    assert features[22] == 0.6
    assert features[27] == 1


def test_own_height_gives_a_scale_of_exactly_1():
    climber = replace(BODY, weight=60, hand_strength=30)
    assert describe_body(climber, 160.7) == OwnBody(strength_ratio=0.5, scale=1.0)

    # So the distances are only divided by 100. This is the left hand's hold.
    numbers = move_features(
        HAND_STATE, Move("left_hand", 4), HAND_WALL, (95.0, 105.0), OWN_BODY
    )
    assert numbers[8:10] == [(80 - 95) / 100, (150 - 105) / 100]


def test_every_network_gets_the_scaled_numbers():
    moves = [Move("left_hand", 6), Move("left_hand", 9)]
    situation = Situation(WALL, START, (100, 110), moves)
    own_body = OwnBody(strength_ratio=0.6, scale=0.8)
    about = [(START, move, WALL, (100, 110), own_body) for move in moves]
    asked = []

    def fake_network(features):
        asked.append(features)
        return torch.full((len(features),), 10.0)  # very sure about every move

    def fake_waste_network(features):
        asked.append(features)
        return torch.zeros(len(features)) / WASTE_SCALE

    move_numbers = torch.tensor([move_features(*one) for one in about])
    waste_numbers = torch.tensor([waste_features(*one) for one in about])

    network_chooser(fake_network, 0.9, own_body)(situation)
    assert len(asked) == 1
    assert torch.equal(asked[0], move_numbers)

    asked.clear()
    lowest_waste_chooser(fake_network, fake_waste_network, 0.9, own_body)(situation)
    assert len(asked) == 2
    assert torch.equal(asked[0], move_numbers)
    assert torch.equal(asked[1], waste_numbers)


@pytest.fixture
def saved_networks(tmp_path, monkeypatch):
    """Two untrained networks, saved as if they were trained for OWN."""
    monkeypatch.setattr(train_network, "MODELS_FOLDER", tmp_path)
    torch.manual_seed(0)
    networks = MoveNetwork(), WasteNetwork()
    for path, network in zip(chosen_climber.network_paths(), networks):
        path.parent.mkdir(exist_ok=True)
        save_network(path, network, OWN, asdict(CONFIG))


def test_climbs_at_own_height_are_exactly_the_same(saved_networks):
    body = build_body(scale_measurements(OWN, 160.7))
    assert body == BODY
    # A slider at my own height gives the same climber as no slider at all.
    limited = {**OWN, "hand_strength": 40}
    before, now = (
        chosen_climber.load_climbers(OWN, asdict(CONFIG), describe_body(climber, 160.7))
        for climber in (build_body(limited), build_body(scale_measurements(limited, 160.7)))
    )

    for seed in SEEDS:
        wall = make_random_wall(seed)
        for rule in ("height_rule", "energy_rule"):
            assert climb(wall, body, CONFIG, getattr(now, rule)) == climb(
                wall, BODY, CONFIG, getattr(before, rule)
            )


def test_what_a_taller_climber_knows_about_itself(saved_networks):
    measured = {"height": 160.7, "weight": 60, "hand_strength": 45}
    taller = build_body(scale_measurements(measured, 200))
    own_body = describe_body(taller, 160.7)
    # The weight and strength stay the same: 45 / 60. The scale is 160.7 / 200.
    assert own_body == OwnBody(strength_ratio=0.75, scale=pytest.approx(0.8035))

    climbers = chosen_climber.load_climbers(OWN, asdict(CONFIG), own_body)
    assert climbers.own_body == own_body
