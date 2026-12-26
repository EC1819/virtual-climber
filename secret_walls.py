"""Test walls stay secret until their test was run, so nobody peeks by accident."""

from pathlib import Path

from random_wall import (
    HEIGHT_TEST_SEEDS,
    PRACTICE_TEST_SEEDS,
    STRENGTH_TEST_SEEDS,
    TEST_SEEDS,
)

RESULTS_FOLDER = Path(__file__).parent / "results"
FINAL_TEST = RESULTS_FOLDER / "final_comparison.json"
HEIGHT_TEST = RESULTS_FOLDER / "height_test.json"
STRENGTH_TEST = RESULTS_FOLDER / "strength_test.json"
PRACTICE_TEST = RESULTS_FOLDER / "practice_test.json"

# The walls of each test, the file with its result, and how to run it
TESTS = (
    (TEST_SEEDS, FINAL_TEST, "final_comparison.py"),
    (HEIGHT_TEST_SEEDS, HEIGHT_TEST, "compare_heights.py --test"),
    (STRENGTH_TEST_SEEDS, STRENGTH_TEST, "compare_strengths.py --test"),
    (PRACTICE_TEST_SEEDS, PRACTICE_TEST, "compare_practice.py --test"),
)


class SecretWallError(Exception):
    """The test of this wall was not run yet. The message says how to run it."""


def check_not_secret(seed):
    for seeds, result_file, command in TESTS:
        if seed in seeds and not result_file.exists():
            raise SecretWallError(
                f"Wall {seed} is a test wall. Run {command} before watching it."
            )
