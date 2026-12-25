import json
from dataclasses import asdict

import pytest
import torch

import compare_heights
from chosen_climber import build_climbers
from network import MoveNetwork, OutOfDateError, WasteNetwork
from random_wall import VALIDATION_SEEDS, make_random_wall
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


def test_whole_script_uses_only_validation_walls(
    tmp_path, solver_calls, monkeypatch, capsys
):
    torch.manual_seed(0)
    networks = MoveNetwork(), WasteNetwork()
    asked_heights = []
    climbs = []  # (seed of the wall, height of the climber)
    seed_of = {}  # wall number in memory -> seed

    def fake_load_climbers(measurements, settings, height=None):
        assert measurements == OWN  # the networks belong to my own body
        asked_heights.append(height)
        scale = 1.0 if height is None else measurements["height"] / height
        return build_climbers(*networks, CLIMBING, scale)

    def watched_wall(seed):
        wall = make_random_wall(seed)
        seed_of[id(wall)] = seed, wall  # keeping the wall keeps its number unique
        return wall

    def watched_climb(wall, body, config, choose):
        climbs.append((seed_of[id(wall)][0], round(body.height)))
        return real_climb(wall, body, config, choose)

    real_climb = compare_heights.climb
    path = tmp_path / "results" / "height_walls.json"
    monkeypatch.setattr(compare_heights, "HEIGHT_WALLS", path)
    monkeypatch.setattr(compare_heights, "HEIGHTS", (150, 200))
    monkeypatch.setattr(compare_heights, "load_climber_measurements", lambda _: OWN)
    monkeypatch.setattr(compare_heights, "load_config", lambda _: CONFIG)
    monkeypatch.setattr(compare_heights, "load_climbers", fake_load_climbers)
    monkeypatch.setattr(compare_heights, "make_random_wall", watched_wall)
    monkeypatch.setattr(compare_heights, "climb", watched_climb)

    compare_heights.main()

    assert asked_heights == [None, 150, 200]
    # Only the walls that height can climb, once without and once with rescaling.
    first_three = list(VALIDATION_SEEDS)[:3]
    assert climbs == [
        (seed, height) for height in (150, 200) for _ in range(2) for seed in first_three
    ]
    # It writes one file, and nothing else.
    written = [file for file in tmp_path.rglob("*") if file.is_file()]
    assert written == [path]
    assert json.loads(path.read_text(encoding="utf-8"))["config"] == asdict(CONFIG)
    # Two rows for each height, and every climb is counted.
    rows = [line.split() for line in capsys.readouterr().out.splitlines()]
    rows = [row for row in rows if row and row[0] in ("150", "200")]
    assert len(rows) == 4
    assert all(sum(int(number) for number in row[-4:]) == 3 for row in rows)
