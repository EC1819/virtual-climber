"""The new test walls are never made here: see watch_script."""

import json

import pytest

import compare_strengths
import comparison
from attempt import FINISHED
from body import build_body
from compare_strengths import STRENGTHS
from features import OwnBody
from random_wall import STRENGTH_TEST_SEEDS, VALIDATION_SEEDS
from rules import ENERGY, REACH
from test_compare_heights import OWN, solver_calls, watch_script  # noqa: F401


@pytest.fixture
def script(tmp_path, solver_calls, monkeypatch):  # noqa: F811
    """The whole script with two strengths."""
    # My own weight and strength, which this script should never use.
    monkeypatch.setitem(OWN, "weight", 71.5)
    monkeypatch.setitem(OWN, "hand_strength", 33.25)
    folder = tmp_path / "results"
    return watch_script(monkeypatch, folder, compare_strengths, "STRENGTHS", (25, 50))


def printed_rows(text):
    rows = [line.split() for line in text.splitlines()]
    return [row for row in rows if row and row[0] in ("25%", "50%", "all")]


def test_five_strengths_in_two_versions():
    """Worked out by hand: the ratio is the percentage / 100, or always 0.5."""
    assert STRENGTHS.values == (25, 33, 50, 75, 100)
    ratios = {}
    for percent in STRENGTHS.values:
        body = STRENGTHS.make_body({"height": 160}, percent)
        # My lengths, and only the weight and strength are different.
        weights = {"weight": 100, "hand_strength": percent}
        assert body == build_body({"height": 160, **weights})
        ratios[percent] = STRENGTHS.own_bodies(body, 160)

    assert ratios == {
        percent: {
            "always 50%": OwnBody(strength_ratio=0.5, scale=1.0),
            "real strength": OwnBody(strength_ratio=real, scale=1.0),
        }
        for percent, real in ((25, 0.25), (33, 0.33), (50, 0.5), (75, 0.75), (100, 1.0))
    }


@pytest.mark.parametrize(
    "arguments, seeds, file_name",
    [
        ([], VALIDATION_SEEDS, "strength_walls.json"),
        (["--test"], STRENGTH_TEST_SEEDS, "strength_test.json"),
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
    compare_strengths.main(arguments)

    assert [solved for solved, _ in solver_calls] == [list(seeds)] * 2
    assert [own.strength_ratio for own in script.own_bodies] == [0.5, 0.25, 0.5, 0.5]
    # Both versions climb with the hands they really have.
    assert [
        (seed, body.weight, body.hand_strength) for seed, body in script.climbs
    ] == [(seed, 100, kg) for kg in (25, 50) for _ in range(2) for seed in seeds[:3]]

    assert [file.name for file in script.folder.iterdir()] == [file_name]
    text = (script.folder / file_name).read_text(encoding="utf-8")
    # My own weight and strength are not saved, not even with the measurements.
    assert json.loads(text)["measurements"] == {"height": 160, "arm_span": None}
    assert "71.5" not in text and "33.25" not in text

    rows = printed_rows(capsys.readouterr().out)
    assert [row[0] for row in rows] == ["25%", "25%", "50%", "50%", "all", "all"]
    assert rows[2][-4:] == rows[3][-4:]  # at 50% both versions are the same
    for row in rows:
        walls = 6 if row[0] == "all" else 3
        assert int(row[1]) == sum(int(number) for number in row[-4:]) == walls


def test_the_fair_test_runs_once_and_is_then_only_shown(
    script,
    solver_calls,  # noqa: F811
    capsys,
):
    compare_strengths.main(["--test"])
    path = script.folder / "strength_test.json"
    before = path.read_bytes()
    first = capsys.readouterr().out
    solver_calls.clear()
    script.climbs.clear()

    compare_strengths.main(["--test"])

    assert path.read_bytes() == before
    assert (solver_calls, script.climbs) == ([], [])
    printed = capsys.readouterr().out
    assert "already run" in printed
    assert printed_rows(printed) == printed_rows(first) != []


def test_an_interrupted_test_saves_and_shows_nothing(script, monkeypatch, capsys):
    def interrupted(*about):
        raise KeyboardInterrupt

    monkeypatch.setattr(comparison, "climb", interrupted)
    with pytest.raises(KeyboardInterrupt):
        compare_strengths.main(["--test"])
    assert not (script.folder / "strength_test.json").exists()
    assert printed_rows(capsys.readouterr().out) == []


def test_climbs_that_only_one_version_finished(capsys):
    def attempts(*endings):
        return [{"ending": ending} for ending in endings]

    comparison.show(
        STRENGTHS,
        {
            25: {
                "always 50%": attempts(FINISHED, REACH, REACH),
                "real strength": attempts(ENERGY, FINISHED, FINISHED),
            }
        },
    )
    printed = capsys.readouterr().out.splitlines()
    assert "Finished only if it always uses 50%: 1" in printed
    assert "Finished only if it knows its strength: 2" in printed
