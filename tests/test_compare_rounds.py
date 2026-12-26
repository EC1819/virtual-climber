"""Choosing a round of practice, and watching the climber of any round."""

import json
from dataclasses import asdict, replace

import pytest
import torch

import body_options
import compare_rounds
import replay_network
from attempt import FINISHED
from body import build_body, lengths_only
from compare_climbers import count_endings
from compare_rounds import CONFIDENCE_LEVELS, changed_walls, choose_round
from features import describe_body
from network import WasteNetwork, load_network
from network_climber import climb, lowest_waste_chooser
from random_wall import make_random_wall
from rules import BALANCE, ENERGY, REACH, STRENGTH
from test_practice_rounds import (  # noqa: F401 (folder is a fixture)
    OWN,
    SETTINGS,
    folder,
    same_weights,
    save_untrained,
    write_climbing,
)
from test_rules import CONFIG
from train_network import move_network_path
from train_waste_network import waste_network_path

SEED = 3  # not in any group


def counts(*finished_and_fell):
    """Made-up counts of one level, one for each seed."""
    return [{"finished": done, "fell": fell} for done, fell in finished_and_fell]


def test_the_most_finishes_win_and_every_round_gets_its_own_level():
    results = {
        0: {0.8: counts((80, 9), (82, 9)), 0.9: counts((70, 1), (70, 1))},
        1: {0.8: counts((60, 9), (60, 9)), 0.9: counts((90, 9), (91, 9))},
        # The luckiest seed is here, but the average is lower than in round 1.
        2: {0.8: counts((99, 0), (80, 0)), 0.9: counts((70, 0), (70, 0))},
    }
    assert choose_round(results) == (1, [0.8, 0.9, 0.8])


def test_equal_levels():
    results = {
        0: {0.8: counts((80, 5)), 0.9: counts((80, 6)), 0.95: counts((80, 7))},
        1: {0.8: counts((70, 5)), 0.9: counts((70, 5)), 0.95: counts((69, 0))},
    }
    # Round 0: fewer falls. Round 1: as many falls, so the higher level.
    assert choose_round(results) == (0, [0.8, 0.9])


def test_equal_rounds_give_the_earliest():
    results = {
        0: {0.8: counts((79, 0))},
        1: {0.8: counts((80, 9))},
        2: {0.8: counts((80, 1))},  # fewer falls don't count between rounds
        3: {0.8: counts((80, 1))},
    }
    assert choose_round(results)[0] == 1


@pytest.mark.parametrize("others", [80, 79])
def test_round_0_stays_if_practice_did_not_help(others):
    results = {0: {0.8: counts((80, 9))}}
    results |= {number: {0.8: counts((others, 0))} for number in (1, 2, 3)}
    assert choose_round(results)[0] == 0


def test_only_falls_and_finishes_are_in_the_lists():
    pairs = [
        (REACH, FINISHED),
        (STRENGTH, FINISHED),
        (BALANCE, ENERGY),
        (ENERGY, FINISHED),
        (FINISHED, REACH),
        (FINISHED, ENERGY),
        (REACH, REACH),
    ]
    before = {seed: pair[0] for seed, pair in enumerate(pairs)}
    after = {seed: pair[1] for seed, pair in enumerate(pairs)}
    assert changed_walls(before, after) == ([0, 1], [4])


@pytest.fixture
def small(folder, monkeypatch):  # noqa: F811
    """Untrained networks for every round, and two walls for every strength."""
    torch.manual_seed(0)
    for number in range(4):
        save_untrained(number)
    write_climbing(folder, 1, [0.8, 0.9])
    monkeypatch.setattr(compare_rounds, "CLIMBING_CONFIG", folder / "climbing.json")
    monkeypatch.setattr(compare_rounds, "load_config", lambda path: CONFIG)
    monkeypatch.setattr(
        compare_rounds, "load_climber_measurements", lambda folder: dict(OWN)
    )
    path = folder / "strength_walls.json"
    monkeypatch.setattr(
        compare_rounds,
        "STRENGTHS",
        replace(compare_rounds.STRENGTHS, validation_file=path),
    )
    answers = [
        {"seed": 1, "climbable": True},
        {"seed": 2, "climbable": False},
        {"seed": 5, "climbable": True},
    ]
    solved = {
        "measurements": lengths_only(OWN),
        "config": SETTINGS,
        "answers": {str(percent): answers for percent in (25, 33, 50, 75, 100)},
    }
    path.write_text(json.dumps(solved), encoding="utf-8")
    return folder


def test_a_small_run_saves_the_choice(small, monkeypatch, capsys):
    results = []
    real_choose_round = compare_rounds.choose_round

    def watched_choose_round(counts):
        results.append(counts)
        return real_choose_round(counts)

    monkeypatch.setattr(compare_rounds, "choose_round", watched_choose_round)
    compare_rounds.main()

    assert list(results[0]) == [0, 1, 2, 3]
    # Climb here with one combination, to check that nothing is mixed up.
    network = load_network(move_network_path(2), OWN, SETTINGS)
    waste_network = load_network(waste_network_path(1, 2), OWN, SETTINGS, WasteNetwork)
    attempts = []
    for percent in (25, 33, 50, 75, 100):
        body = build_body({**OWN, "weight": 100, "hand_strength": percent})
        own_body = describe_body(body, OWN["height"])
        choose = lowest_waste_chooser(network, waste_network, 0.9, own_body)
        attempts += [climb(make_random_wall(s), body, CONFIG, choose) for s in (1, 5)]
    assert results[0][2][0.9][1] == count_endings(attempts)
    for by_level in results[0].values():
        assert list(by_level) == list(CONFIDENCE_LEVELS)
        for by_seed in by_level.values():
            assert [sum(count.values()) for count in by_seed] == [10, 10, 10]

    chosen, levels = real_choose_round(results[0])
    saved = json.loads((small / "climbing.json").read_text(encoding="utf-8"))
    assert saved == {
        "confidence_level": 0.9,
        "use_waste_network": True,
        "round": chosen,
        "waste_confidence_levels": levels,
    }
    assert f"Chosen: round {chosen}, level {levels[chosen]}" in capsys.readouterr().out


def test_without_solved_walls_nothing_is_saved(small):
    (small / "strength_walls.json").unlink()
    before = (small / "climbing.json").read_bytes()
    with pytest.raises(SystemExit, match="Run compare_strengths.py first"):
        compare_rounds.main()
    assert (small / "climbing.json").read_bytes() == before


def test_the_two_lists_of_another_round(small, capsys, monkeypatch):
    asked = []

    def fake_climb_all(paths, levels, bodies, measurements, config):
        asked.append((paths, levels, bodies[0]))
        endings = (REACH, FINISHED) if len(asked) == 1 else (FINISHED, BALANCE)
        attempts = climb_here(paths, levels, bodies, measurements, config)[levels[0]]
        return {
            levels[0]: [replace(a, ending=e) for a, e in zip(attempts, endings)]
        }

    climb_here = compare_rounds.climb_all
    monkeypatch.setattr(compare_rounds, "climb_all", fake_climb_all)
    levels = [0.8, 0.9, 0.95, 0.9]
    compare_rounds.print_changed_walls(2, levels, [1, 5], lengths_only(OWN), CONFIG)

    # Round 0 and round 2, each with its own level and the energy network of seed 0.
    for (paths, used, (body, seeds)), number in zip(asked, (0, 2)):
        assert paths == (move_network_path(number), waste_network_path(0, number))
        assert used == [levels[number]]
        assert (body.weight, body.hand_strength, seeds) == (60, 30, [1, 5])
    printed = capsys.readouterr().out
    assert "Falls in round 0, finishes in round 2 (1): [1]" in printed
    assert "Finishes in round 0, falls in round 2 (1): [5]" in printed


@pytest.fixture
def watched(folder, monkeypatch):  # noqa: F811
    """replay_network.py with three rounds of networks. Gives what it would show."""
    torch.manual_seed(0)
    for number in range(3):
        save_untrained(number)
    write_climbing(folder, 1, [0.8, 0.9, 0.95])
    shown = []
    loaded = []
    real_make_replay = replay_network.make_replay

    def watched_make_replay(seed, body, config, climbers):
        loaded.append(climbers)
        return real_make_replay(seed, body, config, climbers)

    monkeypatch.setattr(replay_network, "make_replay", watched_make_replay)
    monkeypatch.setattr(replay_network, "show", shown.append)
    monkeypatch.setattr(replay_network, "load_config", lambda path: CONFIG)
    monkeypatch.setattr(
        body_options, "load_climber_measurements", lambda folder: dict(OWN)
    )
    return shown, loaded


@pytest.mark.parametrize(
    "arguments, expected",
    [([], 1), (["--round", "0"], 0), (["--round", "2"], 2)],
)
def test_round_loads_the_networks_of_that_round(watched, arguments, expected):
    shown, loaded = watched
    replay_network.main(["--seed", str(SEED), *arguments])

    assert shown[0].round_number == expected
    network = load_network(move_network_path(expected), OWN, SETTINGS)
    waste_network = load_network(
        waste_network_path(0, expected), OWN, SETTINGS, WasteNetwork
    )
    assert same_weights(loaded[0].network, network)
    assert same_weights(loaded[0].waste_network, waste_network)
    body = shown[0].player.run.body
    assert (body.weight, body.hand_strength) == (60, 45)  # my own


def test_weight_and_strength_in_the_replay(watched):
    shown, loaded = watched
    replay_network.main(["--seed", str(SEED), "--weight", "80", "--strength", "40"])
    body = shown[0].player.run.body
    assert (body.weight, body.hand_strength) == (80, 40)
    assert loaded[0].own_body.strength_ratio == 0.5


@pytest.mark.parametrize("wrong", ["3", "-1"])
def test_a_round_that_does_not_exist(watched, wrong):
    shown, _ = watched
    message = f"There is no round {wrong}. The last round in climbing.json is round 2."
    with pytest.raises(SystemExit, match=message):
        replay_network.main(["--seed", str(SEED), "--round", wrong])
    assert shown == []
