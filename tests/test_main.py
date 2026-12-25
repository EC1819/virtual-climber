"""The window never opens here: a list catches the game that would be shown."""

import json

import pytest

import body_options
import main
from body import load_climber_measurements
from test_rules import CONFIG
from test_secret_walls import no_results  # noqa: F401 (a fixture)

OWN = {"height": 160, "weight": 60, "hand_strength": 30}


@pytest.fixture
def games(tmp_path, monkeypatch):
    path = tmp_path / "climber.json"
    path.write_text(json.dumps(OWN), encoding="utf-8")
    before = path.read_bytes()

    shown = []
    monkeypatch.setattr(main, "run", shown.append)
    monkeypatch.setattr(main, "load_config", lambda path: CONFIG)
    monkeypatch.setattr(
        body_options,
        "load_climber_measurements",
        lambda folder: load_climber_measurements(tmp_path),
    )
    yield shown
    assert path.read_bytes() == before  # no option ever changes the file


@pytest.mark.parametrize(
    "arguments, weight, strength, percent",
    [
        ([], 60, 30, "50%"),
        (["--weight", "80"], 80, 30, "38%"),  # 37.5
        (["--strength", "45"], 60, 45, "75%"),
        (["--weight", "70.5", "--strength", "70.5"], 70.5, 70.5, "100%"),
    ],
)
def test_weight_and_strength(games, capsys, arguments, weight, strength, percent):
    main.main(arguments)

    assert (games[0].body.weight, games[0].body.hand_strength) == (weight, strength)
    line = f"One hand can hold {percent} of the climber's weight"
    assert line in capsys.readouterr().out.splitlines()


def test_the_game_knows_its_effort(games):
    main.main([])
    # Wall 1: the hands are at 140 and 145 cm, 112.5 above the feet on average.
    # 0.15 x 160 = 24 cm from the wall, so 24 / 112.5 x 60 = 12.8 kg, 6.4 each.
    assert games[0].effort == pytest.approx(6.4 / 30)


@pytest.mark.parametrize("arguments", [[], ["--seed", "3"]])
def test_too_weak_for_the_start(games, arguments):
    with pytest.raises(SystemExit, match="cannot hold the start"):
        main.main([*arguments, "--strength", "1"])
    assert games == []


def test_a_test_wall_is_refused_until_its_test_was_run(games, no_results):
    with pytest.raises(SystemExit, match="test wall"):
        main.main(["--seed", "60000"])
    assert games == []


@pytest.mark.parametrize("wrong", ["0", "-5", "nan", "inf", "heavy"])
def test_only_numbers_above_0(games, capsys, wrong):
    with pytest.raises(SystemExit):
        main.main([f"--weight={wrong}"])
    assert "is not a number above 0" in capsys.readouterr().err
    assert games == []
