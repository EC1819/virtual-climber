from dataclasses import asdict

import pytest
import torch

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

MEASUREMENTS = {"height": 160.7}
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


def test_network_for_another_body_is_an_error(network, tmp_path):
    path = tmp_path / "network.pt"
    save_network(path, network, MEASUREMENTS, SETTINGS)

    with pytest.raises(OutOfDateError):
        load_network(path, {"height": 100}, SETTINGS)
    with pytest.raises(OutOfDateError):
        load_network(path, MEASUREMENTS, {**SETTINGS, "bend_cost": 11})
