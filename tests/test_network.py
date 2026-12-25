import json
from dataclasses import asdict

import numpy as np
import pytest
import torch

import compare_climbers
import train_network
from body import lengths_only
from features import FEATURE_COUNT
from network import (
    LogisticRegression,
    MoveNetwork,
    OutOfDateError,
    chance_works,
    load_network,
    save_network,
)
from practice_data import wall_examples
from test_rules import BODY, CONFIG
from train_network import Examples, measure, train

MEASUREMENTS = {"height": 160.7, "weight": 60, "hand_strength": 30}
SETTINGS = asdict(CONFIG)


@pytest.fixture
def examples():
    """100 practice moves from a wall that is in none of the groups."""
    features, labels = wall_examples(1, BODY, CONFIG)
    return Examples(torch.tensor(features[:100]), torch.tensor(labels[:100]).float())


@pytest.fixture
def network():
    torch.manual_seed(0)
    return MoveNetwork()


@pytest.mark.parametrize("count", [1, 7])
@pytest.mark.parametrize("kind", [MoveNetwork, LogisticRegression])
def test_one_number_per_move(kind, count):
    features = torch.zeros(count, FEATURE_COUNT)

    assert kind()(features).shape == (count,)
    chances = chance_works(kind(), features)
    assert ((0 <= chances) & (chances <= 1)).all()


def test_training_makes_the_loss_go_down(network, examples):
    loss_before, _ = measure(network, examples)
    history = train(network, examples, examples)

    assert len(history) == 15
    assert history[0].training_loss < loss_before
    assert history[-1].training_loss < history[0].training_loss


def test_same_seed_trains_the_same_network(examples):
    def trained():
        torch.manual_seed(5)
        network = MoveNetwork()
        train(network, examples, examples)
        return network(examples.features)

    assert torch.equal(trained(), trained())


def test_saved_network_gives_the_same_answers(network, examples, tmp_path):
    train(network, examples, examples)  # so it is not just a fresh network
    path = tmp_path / "network.pt"
    save_network(path, network, MEASUREMENTS, SETTINGS)
    loaded = load_network(path, MEASUREMENTS, SETTINGS)

    assert torch.equal(loaded(examples.features), network(examples.features))


def test_network_still_loads_after_my_weight_or_strength_changes(network, tmp_path):
    path = tmp_path / "network.pt"
    save_network(path, network, MEASUREMENTS, SETTINGS)

    for changed in ({"weight": 70}, {"hand_strength": None}, {"weight": 1, "hand_strength": 2}):
        load_network(path, {**MEASUREMENTS, **changed}, SETTINGS)
    load_network(path, {"height": 160.7}, SETTINGS)  # as if I never measured them
    # They are not even in the file.
    saved = torch.load(path, weights_only=True)
    assert saved["measurements"] == {"height": 160.7}


def test_practice_data_is_compared_like_a_network(tmp_path, monkeypatch):
    monkeypatch.setattr(train_network, "DATA_FOLDER", tmp_path)
    np.savez(
        tmp_path / "training.npz",
        measurements=json.dumps(lengths_only(MEASUREMENTS)),
        config=json.dumps(SETTINGS),
        features=np.zeros((1, FEATURE_COUNT), dtype=np.float32),
        labels=np.zeros(1, dtype=np.uint8),
    )

    train_network.load_examples("training", {**MEASUREMENTS, "weight": 70}, SETTINGS)
    with pytest.raises(OutOfDateError):
        taller = {**MEASUREMENTS, "height": 170}
        train_network.load_examples("training", taller, SETTINGS)


def test_solved_walls_still_depend_on_my_weight(tmp_path, monkeypatch):
    monkeypatch.setattr(compare_climbers, "PROJECT_FOLDER", tmp_path)
    solved = {"measurements": MEASUREMENTS, "config": SETTINGS, "validation": []}
    (tmp_path / "results").mkdir()
    path = tmp_path / "results" / "random_walls.json"
    path.write_text(json.dumps(solved), encoding="utf-8")

    assert compare_climbers.climbable_walls(MEASUREMENTS, SETTINGS) == {}
    with pytest.raises(OutOfDateError):
        compare_climbers.climbable_walls({**MEASUREMENTS, "weight": 70}, SETTINGS)


def test_network_for_another_body_is_an_error(network, tmp_path):
    path = tmp_path / "network.pt"
    save_network(path, network, MEASUREMENTS, SETTINGS)

    with pytest.raises(OutOfDateError):
        load_network(path, {**MEASUREMENTS, "height": 170}, SETTINGS)
    with pytest.raises(OutOfDateError):
        load_network(path, MEASUREMENTS, {**SETTINGS, "bend_cost": 11})
