"""Climbers of another height: do the networks get distances they understand?"""

import math
from dataclasses import asdict, replace

import pytest
import torch

import chosen_climber
from body import build_body, scale_measurements
from features import move_features, waste_features
from network import WASTE_SCALE, MoveNetwork, WasteNetwork, save_network
from network_climber import Situation, climb, lowest_waste_chooser, network_chooser
from random_wall import make_random_wall
from rules import Move, State
from test_rules import BODY, CONFIG, START, WALL, make_wall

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
    about = (HAND_STATE, Move("left_hand", 4), HAND_WALL, HIPS, 160 / 200)

    # After the move the limbs are at (150, 200), (120, 150), (90, 40) and (110, 40).
    # Their average is (117.5, 107.5). So the left hand is 32.5 cm to the right of
    # it: 0.325 m, and 0.325 * 0.8 = 0.26.
    after = [0.26, 0.74, 0.02, 0.34, -0.22, -0.54, -0.06, -0.54]
    current = [-0.16, 0.4, 0.16, 0.4, -0.08, -0.48, 0.08, -0.48]  # from the hips
    target = [0.4, 0.8]  # 50 cm right and 100 cm up from the hips
    limb = [1, 0, 0, 0]  # not a distance, so not scaled
    assert move_features(*about) == pytest.approx(after + current + target + limb)

    finish_from_hips = [0, 1.52]  # 190 cm up
    finish_from_target = [-0.4, 0.72]  # 50 cm left and 90 cm up
    assert waste_features(*about) == pytest.approx(
        after + current + target + limb + finish_from_hips + finish_from_target + [0]
    )


def test_finish_number_is_not_scaled():
    features = waste_features(HAND_STATE, Move("right_hand", 5), HAND_WALL, HIPS, 0.8)

    assert features[18:22] == [0, 1, 0, 0]
    assert features[26] == 1


def test_scale_1_gives_exactly_the_same_numbers():
    move = Move("left_hand", 4)
    for hips in (HIPS, (95.0, 105.0)):
        about = (HAND_STATE, move, HAND_WALL, hips)
        assert move_features(*about, 160.7 / 160.7) == move_features(*about)
        assert waste_features(*about, 160.7 / 160.7) == waste_features(*about)


def test_every_network_gets_the_scaled_numbers():
    moves = [Move("left_hand", 6), Move("left_hand", 9)]
    situation = Situation(WALL, START, (100, 110), moves)
    about = [(START, move, WALL, (100, 110), 0.8) for move in moves]
    asked = []

    def fake_network(features):
        asked.append(features)
        return torch.full((len(features),), 10.0)  # very sure about every move

    def fake_waste_network(features):
        asked.append(features)
        return torch.zeros(len(features)) / WASTE_SCALE

    move_numbers = torch.tensor([move_features(*one) for one in about])
    waste_numbers = torch.tensor([waste_features(*one) for one in about])

    network_chooser(fake_network, 0.9, 0.8)(situation)
    assert len(asked) == 1
    assert torch.equal(asked[0], move_numbers)

    asked.clear()
    lowest_waste_chooser(fake_network, fake_waste_network, 0.9, 0.8)(situation)
    assert len(asked) == 2
    assert torch.equal(asked[0], move_numbers)
    assert torch.equal(asked[1], waste_numbers)


@pytest.fixture
def saved_networks(tmp_path, monkeypatch):
    """Two untrained networks, saved as if they were trained for OWN."""
    torch.manual_seed(0)
    for name, network in (
        ("MOVE_NETWORK_PATH", MoveNetwork()),
        ("WASTE_NETWORK_PATH", WasteNetwork()),
    ):
        path = tmp_path / f"{name}.pt"
        save_network(path, network, OWN, asdict(CONFIG))
        monkeypatch.setattr(chosen_climber, name, path)


def test_climbs_at_own_height_are_exactly_the_same(saved_networks):
    before = chosen_climber.load_climbers(OWN, asdict(CONFIG))
    now = chosen_climber.load_climbers(OWN, asdict(CONFIG), height=160.7)
    body = build_body(scale_measurements(OWN, 160.7))
    assert body == BODY

    for seed in SEEDS:
        wall = make_random_wall(seed)
        for rule in ("height_rule", "energy_rule"):
            assert climb(wall, body, CONFIG, getattr(now, rule)) == climb(
                wall, BODY, CONFIG, getattr(before, rule)
            )


def test_load_climbers_works_out_the_scale(saved_networks, monkeypatch):
    scales = []
    monkeypatch.setattr(
        chosen_climber,
        "build_climbers",
        lambda network, waste_network, climbing, scale: scales.append(scale),
    )

    chosen_climber.load_climbers(OWN, asdict(CONFIG))
    chosen_climber.load_climbers(OWN, asdict(CONFIG), height=160.7)
    chosen_climber.load_climbers(OWN, asdict(CONFIG), height=200)

    assert scales == [1.0, 1.0, pytest.approx(0.8035)]  # 160.7 / 200
