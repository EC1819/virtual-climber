import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

import compare_heights
from attempt import FINISHED
from chosen_climber import build_climbers
from network import MoveNetwork, OutOfDateError, WasteNetwork
from random_wall import HEIGHT_TEST_SEEDS, VALIDATION_SEEDS, make_random_wall
from rules import BALANCE, ENERGY, REACH, STRENGTH
from test_rules import CONFIG

OWN = {"height": 160, "arm_span": None}
CLIMBING = {
    "confidence_level": 0.9,
    "use_waste_network": True,
    "waste_confidence_level": 0.9,
}


@pytest.fixture
def solver_calls(monkeypatch):
    """Replaces the slow solver: only the first three walls can be climbed.

    Returns a list with the seeds and body of every call.
    """
    calls = []

    def fake_solve_all(seeds, body, config):
        calls.append((list(seeds), body))
        return [
            {"seed": seed, "climbable": number < 3} for number, seed in enumerate(seeds)
        ]

    monkeypatch.setattr(compare_heights, "solve_all", fake_solve_all)
    return calls


def test_every_height_is_solved_once_with_its_own_body(tmp_path, solver_calls):
    path = tmp_path / "height_walls.json"
    solved = compare_heights.solve_heights(path, OWN, CONFIG)

    assert list(solved) == [140, 150, 160, 170, 180, 190, 200]
    for height, (seeds, body) in zip(solved, solver_calls):
        assert seeds == list(VALIDATION_SEEDS)
        assert body.height == pytest.approx(height)
        assert body.arm_length == pytest.approx(0.4 * height)

    # The second time, everything comes from the file.
    solver_calls.clear()
    assert compare_heights.solve_heights(path, OWN, CONFIG) == solved
    assert solver_calls == []


def test_an_interrupted_run_continues_where_it_stopped(tmp_path, solver_calls):
    path = tmp_path / "height_walls.json"
    compare_heights.solve_heights(path, OWN, CONFIG)
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["heights"]["190"], data["heights"]["200"]
    path.write_text(json.dumps(data), encoding="utf-8")

    solver_calls.clear()
    compare_heights.solve_heights(path, OWN, CONFIG)

    assert [body.height for _, body in solver_calls] == [190, 200]


def test_answers_for_another_body_are_refused_and_kept(tmp_path, solver_calls):
    path = tmp_path / "height_walls.json"
    compare_heights.solve_heights(path, OWN, CONFIG)
    before = path.read_bytes()

    with pytest.raises(OutOfDateError):
        compare_heights.solve_heights(path, {**OWN, "arm_span": 170}, CONFIG)
    assert path.read_bytes() == before


@pytest.fixture
def script(tmp_path, solver_calls, monkeypatch):
    """The whole script with two heights, untrained networks and temporary files.

    Returns what it did. The new test walls are never made here: another wall that
    is in no group takes their place.
    """
    torch.manual_seed(0)
    networks = MoveNetwork(), WasteNetwork()
    did = SimpleNamespace(own_bodies=[], climbs=[], folder=tmp_path / "results")
    seed_of = {}  # wall number in memory -> seed

    def fake_load_climbers(measurements, settings, own_body):
        assert measurements == OWN  # the networks belong to my own body
        did.own_bodies.append(own_body)
        return build_climbers(*networks, CLIMBING, own_body)

    def watched_wall(seed):
        wall = make_random_wall(seed % 10000)
        seed_of[id(wall)] = seed, wall  # keeping the wall keeps its number unique
        return wall

    def watched_climb(wall, body, config, choose):
        did.climbs.append((seed_of[id(wall)][0], round(body.height)))
        return real_climb(wall, body, config, choose)

    real_climb = compare_heights.climb
    for name, value in {
        "HEIGHT_WALLS": did.folder / "height_walls.json",
        "HEIGHT_TEST": did.folder / "height_test.json",
        "HEIGHTS": (150, 200),
        "load_climber_measurements": lambda folder: OWN,
        "load_config": lambda path: CONFIG,
        "load_climbers": fake_load_climbers,
        "make_random_wall": watched_wall,
        "climb": watched_climb,
        "fingerprint": lambda path: "fingerprint of " + path.name,
    }.items():
        monkeypatch.setattr(compare_heights, name, value)
    return did


def printed_rows(text):
    rows = [line.split() for line in text.splitlines()]
    return [row for row in rows if row and row[0] in ("150", "200", "all")]


@pytest.mark.parametrize(
    "arguments, seeds, file_name",
    [
        ([], VALIDATION_SEEDS, "height_walls.json"),
        (["--test"], HEIGHT_TEST_SEEDS, "height_test.json"),
    ],
    ids=["validation", "test"],
)
def test_whole_script_uses_only_its_own_walls_and_file(
    arguments, seeds, file_name, script, solver_calls, capsys
):
    compare_heights.main(arguments)

    assert [solved for solved, _ in solver_calls] == [list(seeds)] * 2
    # Each height, without and with rescaling. The networks practiced at 160 cm, and
    # the estimated hand strength is always half of the weight.
    assert [(own.strength_ratio, own.scale) for own in script.own_bodies] == [
        (0.5, 1),
        (0.5, pytest.approx(160 / 150)),
        (0.5, 1),
        (0.5, pytest.approx(0.8)),
    ]
    # Only the walls that height can climb, once without and once with rescaling.
    assert script.climbs == [
        (seed, height)
        for height in (150, 200)
        for _ in range(2)
        for seed in seeds[:3]
    ]
    assert [file.name for file in script.folder.iterdir()] == [file_name]
    data = json.loads((script.folder / file_name).read_text(encoding="utf-8"))
    assert data["config"] == asdict(CONFIG)
    assert data["measurements"] == OWN

    # Two rows for each height and two for all of them. Every climb is counted.
    rows = printed_rows(capsys.readouterr().out)
    assert [row[0] for row in rows] == ["150", "150", "200", "200", "all", "all"]
    for row in rows:
        walls = 6 if row[0] == "all" else 3
        assert int(row[1]) == sum(int(number) for number in row[-4:]) == walls


def test_the_fair_test_runs_once_and_is_then_only_shown(script, solver_calls, capsys):
    compare_heights.main(["--test"])
    path = script.folder / "height_test.json"
    before = path.read_bytes()
    first_rows = printed_rows(capsys.readouterr().out)
    solver_calls.clear()
    script.climbs.clear()

    compare_heights.main(["--test"])

    assert path.read_bytes() == before
    assert (solver_calls, script.climbs) == ([], [])
    printed = capsys.readouterr().out
    assert "already run" in printed
    assert printed_rows(printed) == first_rows


def test_the_fair_test_saves_every_climb_and_what_was_frozen(script):
    compare_heights.main(["--test"])
    data = json.loads((script.folder / "height_test.json").read_text(encoding="utf-8"))

    assert list(data["solver"]) == list(data["climbs"]) == ["150", "200"]
    assert len(data["solver"]["150"]) == 130
    for by_name in data["climbs"].values():
        assert list(by_name) == ["not rescaled", "rescaled"]
        for attempts in by_name.values():
            assert [attempt["seed"] for attempt in attempts] == [50000, 50001, 50002]
            assert all(attempt["moves"] for attempt in attempts)
    assert "confidence_level" in data["climbing"]
    assert list(data["networks"]) == ["move_network.pt", "waste_network_0.pt"]


def test_an_interrupted_test_saves_and_shows_nothing(script, monkeypatch, capsys):
    def interrupted(*about):
        raise KeyboardInterrupt

    monkeypatch.setattr(compare_heights, "climb", interrupted)
    with pytest.raises(KeyboardInterrupt):
        compare_heights.main(["--test"])
    assert not (script.folder / "height_test.json").exists()
    assert printed_rows(capsys.readouterr().out) == []


def test_all_three_falls_are_counted(capsys):
    attempts = [{"ending": ending} for ending in (REACH, BALANCE, STRENGTH, ENERGY)]
    compare_heights.show({150: {"not rescaled": attempts, "rescaled": attempts}})

    rows = printed_rows(capsys.readouterr().out)
    # finished, fell, no energy, no new moves
    assert [row[-4:] for row in rows] == [["0", "3", "1", "0"]] * 4


def test_walls_that_finished_only_one_way():
    def attempts(*endings):
        return [{"ending": ending} for ending in endings]

    climbs = {
        150: {
            "not rescaled": attempts(REACH, REACH, FINISHED, FINISHED),
            "rescaled": attempts(FINISHED, FINISHED, REACH, FINISHED),
        },
        200: {
            "not rescaled": attempts(ENERGY, REACH),
            "rescaled": attempts(FINISHED, REACH),
        },
    }
    assert compare_heights.finished_by_one(climbs) == (1, 3)
