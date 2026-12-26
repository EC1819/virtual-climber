"""None of these tests makes a test wall."""

import pytest

import secret_walls
from secret_walls import SecretWallError, check_not_secret


@pytest.fixture
def no_results(tmp_path, monkeypatch):
    """As if no test was run yet. Gives the folder where the results would be."""
    tests = tuple(
        (seeds, tmp_path / result_file.name, command)
        for seeds, result_file, command in secret_walls.TESTS
    )
    monkeypatch.setattr(secret_walls, "TESTS", tests)
    return tmp_path


@pytest.mark.parametrize(
    "first, last, result, command",
    [
        (40000, 40249, "final_comparison.json", "final_comparison.py"),
        (50000, 50129, "height_test.json", "compare_heights.py --test"),
        (60000, 60129, "strength_test.json", "compare_strengths.py --test"),
        (70000, 70129, "practice_test.json", "compare_practice.py --test"),
    ],
)
def test_walls_are_secret_until_their_own_test_was_run(
    first, last, result, command, no_results
):
    for other in (
        "final_comparison.json",
        "height_test.json",
        "strength_test.json",
        "practice_test.json",
    ):
        if other != result:
            (no_results / other).write_text("{}", encoding="utf-8")
    for seed in (first, last):
        with pytest.raises(SecretWallError, match=f"Run {command} before"):
            check_not_secret(seed)
    for seed in (first - 1, last + 1):  # just outside the group
        check_not_secret(seed)

    (no_results / result).write_text("{}", encoding="utf-8")
    check_not_secret(first)


def test_other_walls_are_never_secret(no_results):
    for seed in (0, 1000, 20000, 20129):
        check_not_secret(seed)
