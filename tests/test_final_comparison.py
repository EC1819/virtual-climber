"""None of these tests climbs a test wall."""

import json
from dataclasses import asdict

import pytest
import torch

import final_comparison
from attempt import FINISHED, OUT_OF_MOVES, run_attempt
from body import load_climber_measurements
from chosen_climber import build_climbers
from evolution import EvolutionConfig
from final_comparison import (
    ENERGY_RULE,
    HEIGHT_RULE,
    PROJECT_FOLDER,
    energy_and_best,
    finished_by_one,
    main,
    run_climbers,
    save,
    show,
)
from network import MoveNetwork, WasteNetwork
from network_climber import NO_NEW_MOVES
from random_wall import TEST_SEEDS, VALIDATION_SEEDS, make_random_wall
from rules import BALANCE, ENERGY, REACH, STRENGTH, Move, load_config
from test_rules import BODY, CONFIG, OWN_BODY

SEEDS = [0, 1, 2, 3]  # not in any of the three groups
CLIMBING = {
    "confidence_level": 0.5,
    "round": 0,
    "waste_confidence_levels": [0.5],
    "use_waste_network": True,
}
SMALL_EVOLUTION = EvolutionConfig(
    generations=3, population=10, elites=2, parents=4, mutation_rate=0.08
)


def climber(name, *endings_and_energy, chosen=False):
    """A made-up saved climber. Its walls are numbered 0, 1, 2, ..."""
    return {
        "name": name,
        "attempts_per_wall": 1,
        "chosen": chosen,
        "fair": True,
        "attempts": [
            {"seed": seed, "ending": ending, "energy_left": energy, "moves": []}
            for seed, (ending, energy) in enumerate(endings_and_energy)
        ],
    }


@pytest.fixture
def files(tmp_path, monkeypatch):
    """Point the script at a temporary folder, and forbid it to climb."""

    def no_climbing(*_):
        raise AssertionError("the script tried to run the climbers")

    monkeypatch.setattr(final_comparison, "RESULT_FILE", tmp_path / "final.json")
    monkeypatch.setattr(final_comparison, "TRIAL_FILE", tmp_path / "trial.json")
    monkeypatch.setattr(final_comparison, "SOLVED_WALLS", tmp_path / "walls.json")
    monkeypatch.setattr(final_comparison, "run_climbers", no_climbing)
    return tmp_path


def save_solved_walls(folder, test_seeds):
    def answers(seeds):
        return [
            {"seed": seed, "usable": True, "climbable": True, "best_energy_left": 50}
            for seed in seeds
        ]

    solved = {
        "measurements": load_climber_measurements(PROJECT_FOLDER),
        "config": asdict(load_config(PROJECT_FOLDER / "config.json")),
        "validation": answers(VALIDATION_SEEDS),
        "test": answers(test_seeds),
    }
    (folder / "walls.json").write_text(json.dumps(solved), encoding="utf-8")


def test_a_saved_result_is_shown_and_never_replaced(files, capsys):
    saved = {
        "group": "test",
        "walls": [{"seed": 0, "best_energy_left": 61.5}],
        "climbers": [
            climber(HEIGHT_RULE, (REACH, 10)),
            climber(ENERGY_RULE, (FINISHED, 43.21), chosen=True),
        ],
    }
    path = files / "final.json"
    path.write_text(json.dumps(saved), encoding="utf-8")
    before = path.read_bytes()

    main([])  # would fail if it ran the climbers

    assert path.read_bytes() == before
    printed = capsys.readouterr().out
    assert "already run" in printed
    assert "43.21" in printed and "61.50" in printed
    assert f"{ENERGY_RULE} (CHOSEN)" in printed


def test_saving_twice_is_an_error_except_for_a_trial(tmp_path):
    path = tmp_path / "final.json"
    save(path, {"number": 1}, may_replace=False)
    with pytest.raises(FileExistsError):
        save(path, {"number": 2}, may_replace=False)
    assert json.loads(path.read_text()) == {"number": 1}

    save(path, {"number": 3}, may_replace=True)
    assert json.loads(path.read_text()) == {"number": 3}


@pytest.mark.parametrize("arguments", [[], ["--trial"]])
@pytest.mark.parametrize(
    "seeds", [range(30000, 30250), TEST_SEEDS[:-1], [*TEST_SEEDS, 40250]]
)
def test_wrong_test_seeds_stop_the_script(files, arguments, seeds):
    save_solved_walls(files, seeds)
    with pytest.raises(SystemExit, match="Run solve_walls.py"):
        main(arguments)
    assert not (files / "final.json").exists()
    assert not (files / "trial.json").exists()


def test_all_climbers_get_the_same_walls(monkeypatch):
    climbed = []
    real_climb = final_comparison.climb

    def watched_climb(wall, *others):
        climbed.append(wall)
        return real_climb(wall, *others)

    monkeypatch.setattr(final_comparison, "climb", watched_climb)
    torch.manual_seed(0)
    climbers = build_climbers(MoveNetwork(), WasteNetwork(), CLIMBING, OWN_BODY)
    results = run_climbers(SEEDS, climbers, SMALL_EVOLUTION, BODY, CONFIG)

    walls = [make_random_wall(seed) for seed in SEEDS]
    assert climbed == walls * 5  # five climbers without evolution
    assert len(results) == 6
    for result in results:
        assert [attempt["seed"] for attempt in result["attempts"]] == SEEDS
        # Playing the saved moves on those walls ends the same way.
        for wall, saved in zip(walls, result["attempts"]):
            moves = [Move(limb, hold) for limb, hold in saved["moves"]]
            again = run_attempt(moves, BODY, wall, CONFIG)
            ending = OUT_OF_MOVES if saved["ending"] == NO_NEW_MOVES else saved["ending"]
            assert again.ending == ending
            assert again.state.energy == saved["energy_left"]

    assert [result["attempts_per_wall"] for result in results] == [1] * 5 + [30]
    assert [r["name"] for r in results if r["chosen"]] == [ENERGY_RULE]
    assert [r["name"] for r in results if not r["fair"]] == [
        "height rule, peeks at the rules"
    ]


def test_the_decision_picks_the_chosen_climber():
    network, waste_network = MoveNetwork(), WasteNetwork()
    kept = build_climbers(network, waste_network, CLIMBING, OWN_BODY)
    dropped = build_climbers(
        network, waste_network, {**CLIMBING, "use_waste_network": False}, OWN_BODY
    )
    assert kept.chosen is kept.energy_rule
    assert dropped.chosen is dropped.height_rule


def test_energy_is_only_compared_on_finished_walls():
    best_energy = {0: 50, 1: 70, 2: 90}
    some = climber("some", (FINISHED, 40), (ENERGY, 1), (FINISHED, 60))
    none = climber("none", (ENERGY, 1), (REACH, 50), (REACH, 50))

    assert energy_and_best(some, best_energy) == (50, 70)
    assert energy_and_best(none, best_energy) == (None, None)


def test_all_three_falls_are_counted(capsys):
    falls = [(REACH, 1), (BALANCE, 1), (STRENGTH, 1), (ENERGY, 1)]
    show(
        {
            "group": "test",
            "walls": [{"seed": seed, "best_energy_left": 50} for seed in range(4)],
            "climbers": [climber(HEIGHT_RULE, *falls), climber(ENERGY_RULE, *falls)],
        }
    )

    rows = [row for row in capsys.readouterr().out.splitlines() if " 1 " in row]
    # attempts per wall, finished, fell, no energy, no new moves, out of moves,
    # and no energy left or best possible, because nothing finished
    assert [row.split()[-8:] for row in rows] == [
        ["1", "0", "3", "1", "0", "0", "-", "-"]
    ] * 2


def test_walls_that_only_one_network_climber_finished():
    done, fell = (FINISHED, 10), (REACH, 10)
    height = climber(HEIGHT_RULE, done, done, fell, fell, fell)
    energy = climber(ENERGY_RULE, done, fell, done, done, fell)

    assert finished_by_one([height, energy]) == (1, 2)
