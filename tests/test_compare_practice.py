"""The new test walls are never made here: see watch_script."""

import json
from dataclasses import asdict

import pytest
import torch

import chosen_climber
import compare_practice
import comparison
import train_network
from compare_practice import AFTER, BEFORE, PRACTICE
from compare_strengths import STRENGTHS
from features import OwnBody
from final_comparison import describe_attempt
from network import MoveNetwork, WasteNetwork, load_network, save_network
from network_climber import climb, lowest_waste_chooser
from random_wall import PRACTICE_TEST_SEEDS, VALIDATION_SEEDS, make_random_wall
from test_compare_heights import OWN, solver_calls, watch_script  # noqa: F401
from test_compare_strengths import printed_rows
from test_practice_rounds import folder, write_climbing  # noqa: F401
from test_rules import CONFIG

LEVELS = [0.3, 0.8, 0.9]  # another one for every round
SETTINGS = asdict(CONFIG)


@pytest.fixture
def script(folder, solver_calls, monkeypatch):  # noqa: F811
    """The whole script with two strengths and three rounds of untrained networks."""
    did = watch_script(
        monkeypatch, folder / "results", compare_practice, "PRACTICE", (25, 50)
    )
    torch.manual_seed(1)
    for number in range(3):
        train_network.models_folder(number).mkdir(parents=True)
        paths = chosen_climber.network_paths(number)
        for path, network in zip(paths, (MoveNetwork(), WasteNetwork())):
            save_network(path, network, OWN, SETTINGS)
    write_climbing(folder, 2, LEVELS)

    # Unlike the other scripts, this one is about which networks are loaded.
    did.rounds = []

    def watched_load_climbers(measurements, settings, own_body, round_number):
        did.rounds.append((round_number, own_body))
        return chosen_climber.load_climbers(
            measurements, settings, own_body, round_number
        )

    monkeypatch.setattr(comparison, "load_climbers", watched_load_climbers)
    monkeypatch.setattr(
        comparison, "fingerprint", lambda path: f"{path.parent.name}/{path.name}"
    )
    return did


def test_only_the_round_differs_from_the_strength_test():
    assert PRACTICE.values == STRENGTHS.values
    assert PRACTICE.make_body is STRENGTHS.make_body
    assert PRACTICE.validation_file == STRENGTHS.validation_file
    body = PRACTICE.make_body({"height": 160}, 25)
    knows = OwnBody(strength_ratio=0.25, scale=1.0)
    assert PRACTICE.own_bodies(body, 160) == {BEFORE: knows, AFTER: knows}


@pytest.mark.parametrize(
    "arguments, seeds, file_name",
    [
        ([], VALIDATION_SEEDS, "strength_walls.json"),
        (["--test"], PRACTICE_TEST_SEEDS, "practice_test.json"),
    ],
    ids=["validation", "test"],
)
def test_whole_script_uses_only_its_own_walls_and_file(
    arguments,
    seeds,
    file_name,
    script,
    solver_calls,  # noqa: F811
    capsys,
):
    compare_practice.main(arguments)

    assert [solved for solved, _ in solver_calls] == [list(seeds)] * 2
    assert script.rounds == [
        (number, OwnBody(ratio, 1.0)) for ratio in (0.25, 0.5) for number in (0, 2)
    ]
    assert [(seed, body.hand_strength) for seed, body in script.climbs] == [
        (seed, kg) for kg in (25, 50) for _ in range(2) for seed in seeds[:3]
    ]
    assert [file.name for file in script.folder.iterdir()] == [file_name]
    rows = printed_rows(capsys.readouterr().out)
    assert [row[0] for row in rows] == ["25%", "25%", "50%", "50%", "all", "all"]
    assert [row[2] for row in rows] == ["before", "after"] * 3


def test_each_version_climbs_with_its_own_networks_and_level(script):
    compare_practice.main(["--test"])
    text = (script.folder / "practice_test.json").read_text(encoding="utf-8")
    data = json.loads(text)

    assert data["networks"] == {
        version: {
            "round": number,
            "waste_confidence_level": LEVELS[number],
            "files": {
                name: f"{place}/{name}"
                for name in ("move_network.pt", "waste_network_0.pt")
            },
        }
        for version, number, place in ((BEFORE, 0, "models"), (AFTER, 2, "round_2"))
    }

    # Climb here with the networks and levels that the file talks about.
    for percent, by_version in data["climbs"].items():
        body = PRACTICE.make_body(OWN, int(percent))
        for version, number in ((BEFORE, 0), (AFTER, 2)):
            move_path, waste_path = chosen_climber.network_paths(number)
            choose = lowest_waste_chooser(
                load_network(move_path, OWN, SETTINGS),
                load_network(waste_path, OWN, SETTINGS, WasteNetwork),
                LEVELS[number],
                OwnBody(int(percent) / 100, 1.0),
            )
            expected = [
                describe_attempt(
                    70000 + seed, climb(make_random_wall(seed), body, CONFIG, choose)
                )
                for seed in range(3)
            ]
            assert by_version[version] == json.loads(json.dumps(expected))
        assert by_version[BEFORE] != by_version[AFTER]


def test_the_fair_test_runs_once_and_is_then_only_shown(
    script,
    folder,  # noqa: F811
    solver_calls,  # noqa: F811
    capsys,
):
    compare_practice.main(["--test"])
    path = script.folder / "practice_test.json"
    before = path.read_bytes()
    first = capsys.readouterr().out
    solver_calls.clear()
    script.climbs.clear()

    # Also if another round is chosen later, even round 0.
    write_climbing(folder, 0, LEVELS)
    compare_practice.main(["--test"])

    assert path.read_bytes() == before
    assert (solver_calls, script.climbs) == ([], [])
    printed = capsys.readouterr().out
    assert "already run" in printed
    assert printed_rows(printed) == printed_rows(first) != []


@pytest.mark.parametrize("arguments", [[], ["--test"]])
def test_without_practice_there_is_nothing_to_compare(
    script,
    folder,  # noqa: F811
    arguments,
):
    write_climbing(folder, 0, LEVELS)
    with pytest.raises(SystemExit, match="The chosen round is 0"):
        compare_practice.main(arguments)
    assert script.climbs == []
    assert not script.folder.exists()
