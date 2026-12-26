"""The rounds of practice, and which networks and level belong to a round."""

import json
from dataclasses import asdict

import numpy as np
import pytest
import torch

import chosen_climber
import own_climbs
import practice_rounds
import train_network
from body import build_body, lengths_only, load_climber_measurements
from chosen_climber import (
    UnknownRoundError,
    load_climbers,
    load_climbing_settings,
    network_paths,
)
from features import FEATURE_COUNT, WASTE_FEATURE_COUNT, describe_body
from network import (
    MoveNetwork,
    OutOfDateError,
    WasteNetwork,
    load_network,
    save_network,
)
from network_climber import climb, lowest_waste_chooser
from random_wall import VALIDATION_SEEDS, make_random_wall
from rules import load_config
from test_rules import CONFIG, OWN_BODY
from train_network import PROJECT_FOLDER, move_network_path, train_move_network
from train_waste_network import (
    WASTE_NETWORK_SEEDS,
    train_energy_network,
    waste_network_path,
)

OWN = {"height": 160.7, "weight": 60, "hand_strength": 45}
SETTINGS = asdict(CONFIG)
FILES = ["move_network.pt"] + [f"waste_network_{seed}.pt" for seed in range(3)]


def same_weights(network, other):
    weights, others = network.state_dict(), other.state_dict()
    return all(torch.equal(weights[name], others[name]) for name in weights)


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """Models, data and climbing.json in a folder of their own."""
    monkeypatch.setattr(train_network, "MODELS_FOLDER", tmp_path / "models")
    monkeypatch.setattr(train_network, "DATA_FOLDER", tmp_path)
    monkeypatch.setattr(chosen_climber, "CLIMBING_CONFIG", tmp_path / "climbing.json")
    return tmp_path


def write_climbing(folder, round_number, levels):
    climbing = {
        "confidence_level": 0.9,
        "use_waste_network": True,
        "round": round_number,
        "waste_confidence_levels": levels,
    }
    (folder / "climbing.json").write_text(json.dumps(climbing), encoding="utf-8")


def save_untrained(round_number):
    """Save the four networks of a round, each with other random weights."""
    train_network.models_folder(round_number).mkdir(parents=True, exist_ok=True)
    save_network(move_network_path(round_number), MoveNetwork(), OWN, SETTINGS)
    for seed in WASTE_NETWORK_SEEDS:
        path = waste_network_path(seed, round_number)
        save_network(path, WasteNetwork(), OWN, SETTINGS)


def test_round_0_makes_the_same_climbs_as_before_there_were_rounds():
    """The climber built by hand, as it was before, against load_climbers."""
    models = PROJECT_FOLDER / "models"
    move_path, waste_path = models / "move_network.pt", models / "waste_network_0.pt"
    if not (move_path.exists() and waste_path.exists()):
        pytest.skip("The trained networks are not in Git")

    measurements = load_climber_measurements(PROJECT_FOLDER)
    config = load_config(PROJECT_FOLDER / "config.json")
    body = build_body(measurements)
    about = (measurements, asdict(config))
    own_body = describe_body(body, measurements["height"])
    try:
        network = load_network(move_path, *about)
        waste_network = load_network(waste_path, *about, WasteNetwork)
    except OutOfDateError:
        pytest.skip("The networks are for another body or other settings")
    level = load_climbing_settings()["waste_confidence_levels"][0]
    before = lowest_waste_chooser(network, waste_network, level, own_body)
    now = load_climbers(*about, own_body, round_number=0).energy_rule

    for seed in VALIDATION_SEEDS[:20]:
        wall = make_random_wall(seed)
        assert climb(wall, body, config, now) == climb(wall, body, config, before)


def test_climbers_get_the_networks_and_level_of_their_round(folder, monkeypatch):
    torch.manual_seed(0)
    for round_number in range(3):
        save_untrained(round_number)
    levels = [0.8, 0.9, 0.95]
    write_climbing(folder, 1, levels)

    used_levels = []
    real_chooser = chosen_climber.lowest_waste_chooser

    def watched_chooser(network, waste_network, level, own_body):
        used_levels.append(level)
        return real_chooser(network, waste_network, level, own_body)

    monkeypatch.setattr(chosen_climber, "lowest_waste_chooser", watched_chooser)

    # Without a number it is round 1, as in the file.
    for asked, expected in ((None, 1), (0, 0), (1, 1), (2, 2)):
        climbers = load_climbers(OWN, SETTINGS, OWN_BODY, asked)
        models = folder / "models"
        place = models if expected == 0 else models / f"round_{expected}"
        assert network_paths(asked) == (place / FILES[0], place / FILES[1])
        network = load_network(place / FILES[0], OWN, SETTINGS)
        waste_network = load_network(place / FILES[1], OWN, SETTINGS, WasteNetwork)
        assert same_weights(climbers.network, network)
        assert same_weights(climbers.waste_network, waste_network)
        assert used_levels.pop() == levels[expected]
        assert climbers.round_number == expected


@pytest.mark.parametrize("round_number", [-1, 1])
def test_a_round_without_a_level_is_an_error(folder, round_number):
    save_untrained(round_number)
    write_climbing(folder, 0, [0.8])
    message = f"no round {round_number}. The last round in climbing.json is round 0"
    with pytest.raises(UnknownRoundError, match=message):
        load_climbers(OWN, SETTINGS, OWN_BODY, round_number)


def save_random_practice(folder):
    """A few made-up examples, so that training takes no time."""
    rng = np.random.default_rng(0)
    for name, columns, kind in (
        ("training", FEATURE_COUNT, np.uint8),
        ("validation", FEATURE_COUNT, np.uint8),
        ("waste_training", WASTE_FEATURE_COUNT, np.float32),
    ):
        np.savez(
            folder / f"{name}.npz",
            measurements=json.dumps(lengths_only(OWN)),
            config=json.dumps(SETTINGS),
            features=rng.random((50, columns), dtype=np.float32),
            labels=rng.integers(0, 2, 50).astype(kind),
        )


@pytest.fixture
def one_thread():
    """As in the processes that train, to get exactly the same weights."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def test_a_small_run(folder, monkeypatch, one_thread, capsys):
    save_random_practice(folder)
    torch.manual_seed(0)
    save_untrained(0)
    # Practice starts from round 0, also when another round is chosen.
    write_climbing(folder, 1, [0.3, 0.9])
    kept = [*(folder / "models").iterdir(), folder / "climbing.json"]
    before = {path: path.read_bytes() for path in kept}

    # Two walls in each round. These seeds are not in any group.
    monkeypatch.setattr(
        own_climbs, "own_climb_seeds", lambda number: range(2 * number, 2 * number + 2)
    )
    rounds = []

    def watched_climb_round(*about):
        result = own_climbs.climb_round(*about)
        rounds.append((about, result))
        return result

    monkeypatch.setattr(practice_rounds, "climb_round", watched_climb_round)
    practice_rounds.practice(2, OWN, CONFIG)

    assert {path: path.read_bytes() for path in kept} == before
    models = folder / "models"
    assert {path.name for path in models.iterdir()} == {*FILES, "round_1", "round_2"}

    moves = train_network.load_examples("training", OWN, SETTINGS)
    validation = train_network.load_examples("validation", OWN, SETTINGS)
    wastes = train_network.load_examples("waste_training", OWN, SETTINGS)
    assert len(rounds) == 2
    for number, (about, result) in enumerate(rounds, start=1):
        round_number, _, _, network, waste_network, climbing = about
        assert round_number == number
        assert chosen_climber.waste_confidence_level(climbing) == 0.3
        # The climber of the round before, with the energy network of seed 0.
        move_path = move_network_path(number - 1)
        waste_path = waste_network_path(0, number - 1)
        assert same_weights(network, load_network(move_path, OWN, SETTINGS))
        assert same_weights(
            waste_network, load_network(waste_path, OWN, SETTINGS, WasteNetwork)
        )

        # Training here on all examples so far gives the networks that were saved.
        assert len(result["moves"]["labels"]) > 0
        moves = practice_rounds.add_examples(moves, result["moves"])
        wastes = practice_rounds.add_examples(wastes, result["waste"])
        place = models / f"round_{number}"
        assert sorted(path.name for path in place.iterdir()) == FILES
        saved = load_network(place / FILES[0], OWN, SETTINGS)
        assert same_weights(saved, train_move_network(moves, validation)[0])
        for seed in WASTE_NETWORK_SEEDS:
            path = place / f"waste_network_{seed}.pt"
            saved = load_network(path, OWN, SETTINGS, WasteNetwork)
            assert same_weights(saved, train_energy_network(seed, wastes))
    assert len(moves.labels) == 50 + sum(len(r["moves"]["labels"]) for _, r in rounds)

    printed = capsys.readouterr().out
    for number, (_, result) in enumerate(rounds, start=1):
        climbs = result["endings"].total()
        title = f"Round {number}: {climbs} climbs by the climber of round {number - 1}"
        assert title in printed


def test_new_examples_come_after_the_old_ones():
    old = train_network.Examples(torch.tensor([[1.0], [2.0]]), torch.tensor([0.0, 1.0]))
    new = {
        "features": np.array([[3]], dtype=np.float32),
        "labels": np.array([1], dtype=np.uint8),
    }
    both = practice_rounds.add_examples(old, new)
    assert both.features.tolist() == [[1], [2], [3]]
    assert both.labels.tolist() == [0, 1, 1]
    assert both.labels.dtype == torch.float32
